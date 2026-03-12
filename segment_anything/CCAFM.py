import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.ops import deform_conv2d
import math

# -----------------------------------
# 基础工具
def get_norm(channels, num_groups=32):
    return nn.GroupNorm(num_groups if channels >= num_groups else 1, channels)

class DynamicIntegratorModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.smooth_weight = nn.Parameter(torch.full((channels, 1, 3, 3), 1.0/9.0))
        self.norm = get_norm(channels)

    def forward(self, x):
        smooth_kernel = torch.softmax(self.smooth_weight.view(-1,9), dim=1).view_as(self.smooth_weight)
        integrated = F.conv2d(x, smooth_kernel, padding=1, groups=x.size(1))
        return self.norm(x + integrated)

class DeformableMultiDirectionDifferentiator(nn.Module):
    def __init__(self, channels, out_range=(0,1.5)):
        super().__init__()
        self.base_kernel = nn.Parameter(torch.zeros(channels,1,3,3))
        self.offset_conv = nn.Sequential(
            nn.Conv2d(channels, 18, 3, padding=1, bias=False),
            nn.GroupNorm(1,18)
        )
        nn.init.constant_(self.offset_conv[0].weight, 0)
        self.norm = get_norm(channels)
        self.out_range = out_range
        self._init_base_kernel()

    def _init_base_kernel(self):
        diff_kernel = torch.tensor([[[[0,0,0],[-1,0,1],[0,0,0]]]],dtype=torch.float)
        with torch.no_grad():
            self.base_kernel.copy_(diff_kernel.repeat(self.base_kernel.size(0),1,1,1))

    def forward(self, x):
        offset = self.offset_conv(x)
        diff   = deform_conv2d(x, offset, self.base_kernel, padding=1)
        out    = self.norm(x + diff)
        lo, hi = self.out_range
        return torch.sigmoid(out)*(hi-lo)+lo

class AdaptiveScaleGating(nn.Module):
    def __init__(self, channels, reduction=16, out_range=(0.0, 2.0)):
        super().__init__()
        self.out_lo, self.out_hi = out_range
        self.gate_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 2, 1, bias=False)
        )
    def forward(self, x):
        g = self.gate_fc(x).view(x.size(0),2)
        g_soft = F.softmax(g, dim=1)
        g_scaled = g_soft * (self.out_hi - self.out_lo) + self.out_lo
        return (g_scaled[:,0].view(-1,1,1,1), g_scaled[:,1].view(-1,1,1,1))

# -----------------------------------
# 条件 PID 反馈单元
# -----------------------------------
class ConditionalPIDFeedbackUnit(nn.Module):
    def __init__(self, channels,
                 amp_scale_init=1.0, meta_init=1.0,
                 threshold_init=1.0, leak_factor_init=0.5,
                 dyn_thr_lo_init=0.1, dyn_thr_hi_init=3.0,
                 differentiator_lo=0.0, differentiator_hi=1.5, use_feedback=True):
        super().__init__()
        self.use_feedback = use_feedback
        if self.use_feedback:
            self.integrator = DynamicIntegratorModule(channels)
            self.differentiator = DeformableMultiDirectionDifferentiator(
                channels, out_range=(differentiator_lo, differentiator_hi)
            )
            diff_kernel = torch.tensor([[[[0,0,0],[-1,0,1],[0,0,0]]]],dtype=torch.float)
            with torch.no_grad():
                self.differentiator.base_kernel.copy_(diff_kernel.repeat(channels,1,1,1))

            self.amp_scale = nn.Parameter(torch.ones(1,channels,1,1) * amp_scale_init)
            self.meta      = nn.Parameter(torch.ones(1,channels,1,1) * meta_init)
            self.threshold = nn.Parameter(torch.tensor(threshold_init))
            self.leak_factor = nn.Parameter(torch.tensor(leak_factor_init))
            self.norm = get_norm(channels)
            self.dyn_thr_lo = nn.Parameter(torch.tensor(dyn_thr_lo_init))
            self.dyn_thr_hi = nn.Parameter(torch.tensor(dyn_thr_hi_init))

    def forward(self, x, loss=None, positive: bool = True):
        if not self.use_feedback:
            return x  # If feedback is disabled, return input as is.

        ite  = self.integrator(x)
        diff = self.differentiator(x)
        fb = (ite + diff) * F.softplus(self.amp_scale)
        if not positive:
            fb = -fb

        v = fb.abs().mean()
        fb = torch.where(
            v > self.threshold,
            fb * torch.sigmoid(self.leak_factor),
            fb
        )
        return self.norm(x + fb)

# -----------------------------------
# 复合反馈单元：内层 PID + 外层 Cascade PID + 自适应门控
# -----------------------------------
class CompositeFeedbackUnit(nn.Module):
    def __init__(self, channels: int,
                 gate_lo: float = 0.0, gate_hi: float = 2.0,
                 cascade_scale_init: float = 0.1,
                 pid_amp_scale_init: float = 1.0, pid_meta_init: float = 1.0,
                 pid_threshold_init: float = 1.0, pid_leak_factor_init: float = 0.5,
                 pid_diff_lo: float = 0.0, pid_diff_hi: float = 1.5, use_feedback=True):
        super().__init__()
        self.use_feedback = use_feedback
        if self.use_feedback:
            self.scale_gate = AdaptiveScaleGating(channels, out_range=(gate_lo, gate_hi))
            self.pid_pos = ConditionalPIDFeedbackUnit(
                channels, pid_amp_scale_init, pid_meta_init,
                pid_threshold_init, pid_leak_factor_init,
                pid_diff_lo, pid_diff_hi
            )
            self.pid_neg = ConditionalPIDFeedbackUnit(
                channels, pid_amp_scale_init, pid_meta_init,
                pid_threshold_init, pid_leak_factor_init,
                pid_diff_lo, pid_diff_hi
            )
            self.cascade_pos  = ConditionalPIDFeedbackUnit(
                channels, pid_amp_scale_init, pid_meta_init,
                pid_threshold_init, pid_leak_factor_init,
                pid_diff_lo, pid_diff_hi
            )
            self.cascade_neg = ConditionalPIDFeedbackUnit(
                channels, pid_amp_scale_init, pid_meta_init,
                pid_threshold_init, pid_leak_factor_init,
                pid_diff_lo, pid_diff_hi
            )
            self.cascade_scale = nn.Parameter(torch.tensor(cascade_scale_init))
            self.mask_proj = nn.Conv2d(channels, 1, 1)
            self.norm = get_norm(channels)

    def forward(self, x, loss=None):
        if not self.use_feedback:
            return x  # If feedback is disabled, return input as is.

        # 1) inner stage 正负分支融合
        gp, gn = self.scale_gate(x)                   # 用最原始的 x 计算 inner 的门控
        x_p = self.pid_pos(x, loss, positive=True)
        x_n = self.pid_neg(x, loss, positive=False)
        inner = gp * x_p + gn * x_n

        # detach inner & loss 用于 mask 计算（保持不传播到 gate）
        with torch.no_grad():
            inner_d = inner.detach()
            loss_d  = loss.detach() if loss is not None else None

        # 2) cascade stage，同样正负两路
        gp_c, gn_c = self.scale_gate(inner_d)        # <<— 复用 scale_gate
        c_p = self.cascade_pos(inner, loss, positive=True)
        c_n = self.cascade_neg(inner, loss, positive=False)
        cascade_feat = gp_c * c_p + gn_c * c_n

        # 3) mask & combine
        mask = torch.sigmoid(self.mask_proj(cascade_feat.detach()))
        out = x + self.cascade_scale * (mask * cascade_feat)
        return self.norm(out)

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, gain=0.5, temperature=None,
                 pid_amp_scale_init=1., pid_meta_init=1.,
                 pid_threshold_init=1., pid_leak_factor_init=0.5,
                 pid_diff_lo=0., pid_diff_hi=1.5,
                 comp_gate_lo=0., comp_gate_hi=2., comp_cascade_scale=0.1,
                 chunk_size=128, use_pid_feedback=True, use_composite_feedback=True):
        super().__init__()
        assert dim % num_heads == 0
        self.heads = num_heads
        self.head_dim = dim // num_heads
        self.gain = gain
        self.temperature = temperature
        self.chunk_size = chunk_size

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

        # === 在这里为 Q/K/V 各自创建 PID + Composite + gate ===
        self.q_pid  = ConditionalPIDFeedbackUnit(dim,
                        amp_scale_init=pid_amp_scale_init,
                        meta_init=pid_meta_init,
                        threshold_init=pid_threshold_init,
                        leak_factor_init=pid_leak_factor_init,
                        differentiator_lo=pid_diff_lo,
                        differentiator_hi=pid_diff_hi, use_feedback=use_pid_feedback)
        self.q_comp = CompositeFeedbackUnit(dim,
                        gate_lo=comp_gate_lo,
                        gate_hi=comp_gate_hi,
                        cascade_scale_init=comp_cascade_scale,
                        pid_amp_scale_init=pid_amp_scale_init,
                        pid_meta_init=pid_meta_init,
                        pid_threshold_init=pid_threshold_init,
                        pid_leak_factor_init=pid_leak_factor_init,
                        pid_diff_lo=pid_diff_lo,
                        pid_diff_hi=pid_diff_hi, use_feedback=use_composite_feedback)
        self.q_gate = nn.Parameter(torch.tensor(0.5))

        self.k_pid  = ConditionalPIDFeedbackUnit(dim,
                        amp_scale_init=pid_amp_scale_init,
                        meta_init=pid_meta_init,
                        threshold_init=pid_threshold_init,
                        leak_factor_init=pid_leak_factor_init,
                        differentiator_lo=pid_diff_lo,
                        differentiator_hi=pid_diff_hi, use_feedback=use_pid_feedback)
        self.k_comp = CompositeFeedbackUnit(dim,
                        gate_lo=comp_gate_lo,
                        gate_hi=comp_gate_hi,
                        cascade_scale_init=comp_cascade_scale,
                        pid_amp_scale_init=pid_amp_scale_init,
                        pid_meta_init=pid_meta_init,
                        pid_threshold_init=pid_threshold_init,
                        pid_leak_factor_init=pid_leak_factor_init,
                        pid_diff_lo=pid_diff_lo,
                        pid_diff_hi=pid_diff_hi, use_feedback=use_composite_feedback)
        self.k_gate = nn.Parameter(torch.tensor(0.5))

        self.v_pid  = ConditionalPIDFeedbackUnit(dim,
                        amp_scale_init=pid_amp_scale_init,
                        meta_init=pid_meta_init,
                        threshold_init=pid_threshold_init,
                        leak_factor_init=pid_leak_factor_init,
                        differentiator_lo=pid_diff_lo,
                        differentiator_hi=pid_diff_hi, use_feedback=use_pid_feedback)
        self.v_comp = CompositeFeedbackUnit(dim,
                        gate_lo=comp_gate_lo,
                        gate_hi=comp_gate_hi,
                        cascade_scale_init=comp_cascade_scale,
                        pid_amp_scale_init=pid_amp_scale_init,
                        pid_meta_init=pid_meta_init,
                        pid_threshold_init=pid_threshold_init,
                        pid_leak_factor_init=pid_leak_factor_init,
                        pid_diff_lo=pid_diff_lo,
                        pid_diff_hi=pid_diff_hi, use_feedback=use_composite_feedback)
        self.v_gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, query, key_value, loss=None, return_attn=False):
        # 1) 展开成序列
        if query.dim() == 4:
            B, C, H, W = query.shape
            N = H * W
            q_seq  = rearrange(query, 'b c h w -> b (h w) c')
            kv_seq = rearrange(key_value, 'b c h w -> b (h w) c')
        else:
            B, N, C = query.shape
            H = W = int(math.sqrt(N))
            q_seq, kv_seq = query, key_value

        # 2) Linear 投影
        q_lin = self.to_q(q_seq)
        k_lin = self.to_k(kv_seq)
        v_lin = self.to_v(kv_seq)

        # 3) 在原始投影上做 PID/Composite + 混合
        def apply_feedback(x_lin, pid, comp, gate):
            x_map = rearrange(x_lin, 'b (h w) c -> b c h w', h=H, w=W)
            x_pid  = pid(x_map, loss)
            x_comp = comp(x_map, loss)
            # (gate * pid + (1-gate) * comp)
            x_mix  = gate * x_pid + (1 - gate) * x_comp
            return rearrange(x_mix, 'b c h w -> b (h w) c', h=H, w=W)

        q_fb_seq = apply_feedback(q_lin, self.q_pid, self.q_comp, self.q_gate)
        k_fb_seq = apply_feedback(k_lin, self.k_pid, self.k_comp, self.k_gate)
        v_fb_seq = apply_feedback(v_lin, self.v_pid, self.v_comp, self.v_gate)

        # 4) Multi-head + chunked attention
        qh = rearrange(q_fb_seq, 'b n (h d) -> b h n d', h=self.heads)
        kh = rearrange(k_fb_seq, 'b n (h d) -> b h n d', h=self.heads)
        vh = rearrange(v_fb_seq, 'b n (h d) -> b h n d', h=self.heads)
        scale = self.gain * (self.head_dim ** -0.5)
        if self.temperature:
            scale /= self.temperature

        all_out, all_attn = [], [] if return_attn else None
        for i in range(0, N, self.chunk_size):
            j = min(N, i + self.chunk_size)
            q_chunk = qh[:, :, i:j, :]
            dots = torch.einsum('b h i d, b h j d -> b h i j', q_chunk * scale, kh)
            attn = dots.softmax(dim=-1)
            out = torch.einsum('b h i j, b h j d -> b h i d', attn, vh)
            all_out.append(out)
            if return_attn:
                all_attn.append(attn)

        out_heads = torch.cat(all_out, dim=2)
        out = rearrange(out_heads, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        if query.dim() == 4:
            out = rearrange(out, 'b (h w) c -> b c h w', h=H, w=W)

        return (out, all_attn) if return_attn else out

class CCAFM(nn.Module):
    def __init__(self, channels, num_heads=8, attn_gain=0.5, attn_temp=None,
                 pid_amp_scale_init=1., pid_meta_init=1.,
                 pid_threshold_init=1., pid_leak_factor_init=0.5,
                 pid_diff_lo=0., pid_diff_hi=1.5,
                 comp_gate_lo=0., comp_gate_hi=2., comp_cascade_scale=0.1,
                 chunk_size=128, use_pid_feedback=False, use_composite_feedback=True):
        super().__init__()
        self.cross = Attention(
            dim=channels,
            num_heads=num_heads,
            gain=attn_gain,
            temperature=attn_temp,
            pid_amp_scale_init=pid_amp_scale_init,
            pid_meta_init=pid_meta_init,
            pid_threshold_init=pid_threshold_init,
            pid_leak_factor_init=pid_leak_factor_init,
            pid_diff_lo=pid_diff_lo,
            pid_diff_hi=pid_diff_hi,
            comp_gate_lo=comp_gate_lo,
            comp_gate_hi=comp_gate_hi,
            comp_cascade_scale=comp_cascade_scale,
            chunk_size=chunk_size,
            use_pid_feedback=use_pid_feedback,
            use_composite_feedback=use_composite_feedback
        )

    def forward(self, f1: torch.Tensor, f2: torch.Tensor, loss: torch.Tensor = None):
        B, C, H, W = f1.shape
        q = rearrange(f1, 'b c h w -> b (h w) c')
        kv = rearrange(f2, 'b c h w -> b (h w) c')
        o_seq = self.cross(q, kv, loss)
        o = rearrange(o_seq, 'b (h w) c -> b c h w', h=H, w=W)
        return o
