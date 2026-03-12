# -*- coding: utf-8 -*-
"""
Train the image encoder and mask decoder
Freeze prompt image encoder
Use an 80/10/10 split for train/val/test
确保同一个病人的所有图片都在同一个集合中，避免数据泄露
"""

import os
import glob
import random
import shutil
import re
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage import transform

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import monai
from segment_anything import sam_model_registry
import argparse

# %% Setup environment
torch.manual_seed(2023)
torch.cuda.empty_cache()

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "6"


# %% Helper functions: visualize masks and boxes
def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([251 / 255, 252 / 255, 30 / 255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='blue', facecolor=(0, 0, 0, 0), lw=2))


def extract_patient_id(filename):
    """
    从文件名中提取患者ID
    处理类似 '100105A-0...npy' 的格式，提取前面的 '100105A' 部分
    """
    # 移除文件扩展名
    base_name = os.path.splitext(filename)[0]
    
    # 使用正则表达式匹配患者ID部分
    match = re.match(r'^([A-Za-z0-9]+)[-_]', base_name)
    if match:
        return match.group(1)
    
    # 如果无法提取患者ID，返回整个基础文件名
    return base_name


# %% Dataset definition
class NpyDataset(Dataset):
    def __init__(self, data_root, bbox_shift=20):
        self.data_root = data_root
        self.gt_path = os.path.join(data_root, "gts")
        self.img_path = os.path.join(data_root, "imgs")
        self.bbox_shift = bbox_shift

        self.gt_files = sorted(glob.glob(os.path.join(self.gt_path, "**/*.npy"), recursive=True))
        self.gt_files = [f for f in self.gt_files if os.path.isfile(
            os.path.join(self.img_path, os.path.basename(f)))]
        print(f"[NpyDataset] total images in {data_root}: {len(self.gt_files)}")

    def __len__(self):
        return len(self.gt_files)

    def __getitem__(self, idx):
        while True:
            gt_file = self.gt_files[idx]
            img_name = os.path.basename(gt_file)

            # load
            img_np = np.load(os.path.join(self.img_path, img_name), allow_pickle=True)
            gt_np = np.load(gt_file, allow_pickle=True)

            # HWC -> CHW
            if img_np.ndim == 3 and img_np.shape[2] == 3:
                img_np = img_np.transpose(2, 0, 1)
            elif img_np.ndim == 3 and img_np.shape[0] == 3:
                pass
            else:
                raise RuntimeError(f"Unexpected image shape {img_np.shape} for {img_name}")

            assert 0.0 <= img_np.min() <= img_np.max() <= 1.0, "Image values must be in [0,1]"

            labels = np.unique(gt_np)
            labels = labels[labels != 0]
            if len(labels) == 0:
                idx = random.randint(0, len(self) - 1)
                continue

            choice = random.choice(labels.tolist())
            gt_mask = (gt_np == choice).astype(np.uint8)

            ys, xs = np.where(gt_mask)
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            H, W = gt_mask.shape
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))

            box = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)
            img_tensor = torch.tensor(img_np, dtype=torch.float32)
            gt_tensor = torch.tensor(gt_mask[None, :, :], dtype=torch.long)
            box_tensor = torch.tensor(box, dtype=torch.float32)

            return img_tensor, gt_tensor, box_tensor, img_name


# %% Metrics
def calculate_dice(pred, target, threshold=0.5):
    prob = torch.sigmoid(pred)
    pred_bin = (prob > threshold).float()
    target_bin = target.float()
    inter = (pred_bin * target_bin).sum(dim=(1, 2, 3))
    dice = (2 * inter + 1e-6) / (pred_bin.sum(dim=(1, 2, 3)) + target_bin.sum(dim=(1, 2, 3)) + 1e-6)
    return dice.mean()


def calculate_miou(pred, target, threshold=0.5):
    prob = torch.sigmoid(pred)
    pred_bin = (prob > threshold).float()
    target_bin = target.float()
    inter = (pred_bin * target_bin).sum(dim=(1, 2, 3))
    union = (pred_bin + target_bin - pred_bin * target_bin).sum(dim=(1, 2, 3))
    miou = (inter + 1e-6) / (union + 1e-6)
    return miou.mean()


class MedSAM(nn.Module):
    def __init__(self, image_encoder, mask_decoder, prompt_encoder):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        # freeze prompt encoder
        for param in self.prompt_encoder.parameters():
            param.requires_grad = False
        # freeze image encoder
        for param in self.image_encoder.parameters():
            param.requires_grad = False

    def forward(self, image, box):
        image_embedding = self.image_encoder(image)  # (B, 256, 64, 64)
        with torch.no_grad():
            box_torch = torch.as_tensor(box, dtype=torch.float32, device=image.device)
            if box_torch.ndim == 2:
                box_torch = box_torch[:, None, :]  # (B, 1, 4)
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=box_torch,
                masks=None,
            )
        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        ori_res_masks = F.interpolate(
            low_res_masks,
            size=(image.shape[2], image.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        return ori_res_masks


def evaluate(model, loader, device):
    model.eval()
    dices, mious = [], []
    with torch.no_grad():
        for images, gts, boxes, _ in loader:
            images, gts = images.to(device), gts.to(device)
            preds = model(images, boxes.cpu().numpy())
            dices.append(calculate_dice(preds, gts).item())
            mious.append(calculate_miou(preds, gts).item())
    return np.mean(dices), np.mean(mious)


def main():
    parser = argparse.ArgumentParser(description="Train MedSAM with 80/10/10 train/val/test split and full W&B logging")
    parser.add_argument("-tr", "--train_npy_path", type=str,
                        default="/home/zhangxiaoqing/LM/MedSAM-main/data/tarinnode/train",
                        help="Path to training dataset (contains 'imgs/' and 'gts/' subfolders).")
    parser.add_argument("-val", "--val_npy_path", type=str,
                        default="/home/zhangxiaoqing/LM/MedSAM-main/data/tarinnode/val",
                        help="Path to validation dataset (contains 'imgs/' and 'gts/' subfolders).")
    parser.add_argument("-task_name", type=str, default="MedSAM-ViT-B")
    parser.add_argument("-model_type", type=str, default="vit_b")
    parser.add_argument("-checkpoint", type=str,
                        default="/home/zhangxiaoqing/LM/MedSAM-main/work_dir/SAM/sam_vit_b_01ec64.pth")
    parser.add_argument("-num_epochs", type=int, default=100)
    parser.add_argument("-batch_size", type=int, default=10)
    parser.add_argument("-lr", type=float, default=1e-4)
    parser.add_argument("-weight_decay", type=float, default=1e-4)
    parser.add_argument("-num_workers", type=int, default=4)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--resume", type=str, default="", help="path to checkpoint")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    # W&B init
    if args.use_wandb:
        import wandb
        wandb.init(
            project="MedSAM-801010",
            name=f"{args.task_name}-{datetime.now():%Y%m%d-%H%M}",
            config=vars(args)
        )

    # prepare save dir
    run_id = datetime.now().strftime("%Y%m%d-%H%M")
    save_dir = os.path.join("work_dir", f"{args.task_name}-{run_id}")
    os.makedirs(save_dir, exist_ok=True)
    shutil.copy(__file__, os.path.join(save_dir, f"{run_id}_{os.path.basename(__file__)}"))

    device = torch.device(args.device)
    sam_model = sam_model_registry[args.model_type](checkpoint=args.checkpoint)

    seg_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")
    ce_loss = nn.BCEWithLogitsLoss(reduction="mean")

    # 收集所有图像和标注文件（同时从train和val文件夹）
    all_img_files = []
    all_gt_files = []
    
    # 从train文件夹收集
    train_img_path = os.path.join(args.train_npy_path, "imgs")
    train_gt_path = os.path.join(args.train_npy_path, "gts")
    train_gt_files = sorted(glob.glob(os.path.join(train_gt_path, "**/*.npy"), recursive=True))
    train_img_files = [os.path.join(train_img_path, os.path.basename(f)) for f in train_gt_files]
    all_img_files.extend(train_img_files)
    all_gt_files.extend(train_gt_files)
    
    # 从val文件夹收集
    val_img_path = os.path.join(args.val_npy_path, "imgs")
    val_gt_path = os.path.join(args.val_npy_path, "gts")
    val_gt_files = sorted(glob.glob(os.path.join(val_gt_path, "**/*.npy"), recursive=True))
    val_img_files = [os.path.join(val_img_path, os.path.basename(f)) for f in val_gt_files]
    all_img_files.extend(val_img_files)
    all_gt_files.extend(val_gt_files)
    
    # 按患者ID分组，确保同一个患者的所有图片都在同一个集合中
    patient_dict = {}
    for img_file, gt_file in zip(all_img_files, all_gt_files):
        filename = os.path.basename(img_file)
        patient_id = extract_patient_id(filename)
        
        if patient_id not in patient_dict:
            patient_dict[patient_id] = []
        patient_dict[patient_id].append((img_file, gt_file))
    
    print(f"Total patients: {len(patient_dict)}")
    print(f"Total images: {len(all_img_files)}")
    
    # 将患者分组后，将所有图片重新组合成一个列表，但保持同一个患者的图片连续
    all_files_sorted_by_patient = []
    for patient_id in patient_dict:
        all_files_sorted_by_patient.extend(patient_dict[patient_id])
    
    # 按图片数量划分 (80/10/10)，但由于同一个患者的图片是连续的，所以不会被打散
    num_total = len(all_files_sorted_by_patient)
    t_end = int(0.8 * num_total)
    v_end = int(0.9 * num_total)
    
    train_files = all_files_sorted_by_patient[:t_end]
    val_files = all_files_sorted_by_patient[t_end:v_end]
    test_files = all_files_sorted_by_patient[v_end:]
    
    print(f"Train: {len(train_files)} images")
    print(f"Val: {len(val_files)} images")
    print(f"Test: {len(test_files)} images")
    
    # 验证同一个患者的图片是否都在同一个集合中
    patient_in_train = set()
    patient_in_val = set()
    patient_in_test = set()
    
    for img_file, _ in train_files:
        patient_id = extract_patient_id(os.path.basename(img_file))
        patient_in_train.add(patient_id)
    
    for img_file, _ in val_files:
        patient_id = extract_patient_id(os.path.basename(img_file))
        patient_in_val.add(patient_id)
    
    for img_file, _ in test_files:
        patient_id = extract_patient_id(os.path.basename(img_file))
        patient_in_test.add(patient_id)
    
    # 检查是否有患者出现在多个集合中
    overlap_train_val = patient_in_train.intersection(patient_in_val)
    overlap_train_test = patient_in_train.intersection(patient_in_test)
    overlap_val_test = patient_in_val.intersection(patient_in_test)
    
    print(f"Patients in both train and val: {len(overlap_train_val)}")
    print(f"Patients in both train and test: {len(overlap_train_test)}")
    print(f"Patients in both val and test: {len(overlap_val_test)}")
    
    if len(overlap_train_val) > 0 or len(overlap_train_test) > 0 or len(overlap_val_test) > 0:
        print("Warning: Some patients appear in multiple sets! This may indicate data leakage.")
    else:
        print("Good: No patients appear in multiple sets. Data leakage prevented.")
    
    # 创建数据集 - 使用文件列表而不是目录
    class FileListDataset(Dataset):
        def __init__(self, file_list, bbox_shift=20):
            self.file_list = file_list
            self.bbox_shift = bbox_shift
            print(f"[FileListDataset] total images: {len(self.file_list)}")
        
        def __len__(self):
            return len(self.file_list)
        
        def __getitem__(self, idx):
            img_path, gt_path = self.file_list[idx]
            img_name = os.path.basename(img_path)
            
            # load
            img_np = np.load(img_path, allow_pickle=True)
            gt_np = np.load(gt_path, allow_pickle=True)
            
            # HWC -> CHW
            if img_np.ndim == 3 and img_np.shape[2] == 3:
                img_np = img_np.transpose(2, 0, 1)
            elif img_np.ndim == 3 and img_np.shape[0] == 3:
                pass
            else:
                raise RuntimeError(f"Unexpected image shape {img_np.shape} for {img_name}")
            
            assert 0.0 <= img_np.min() <= img_np.max() <= 1.0, "Image values must be in [0,1]"
            
            labels = np.unique(gt_np)
            labels = labels[labels != 0]
            if len(labels) == 0:
                # 如果找不到有效标签，随机选择另一个样本
                return self.__getitem__(random.randint(0, len(self) - 1))
            
            choice = random.choice(labels.tolist())
            gt_mask = (gt_np == choice).astype(np.uint8)
            
            ys, xs = np.where(gt_mask)
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            H, W = gt_mask.shape
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))
            
            box = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)
            img_tensor = torch.tensor(img_np, dtype=torch.float32)
            gt_tensor = torch.tensor(gt_mask[None, :, :], dtype=torch.long)
            box_tensor = torch.tensor(box, dtype=torch.float32)
            
            return img_tensor, gt_tensor, box_tensor, img_name
    
    # 创建数据集
    train_ds = FileListDataset(train_files)
    val_ds = FileListDataset(val_files)
    test_ds = FileListDataset(test_files)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                             num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # model & optimizer
    medsam_model = MedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
    ).to(device)
    medsam_model.train()

    # 打印参数数量
    total_params = sum(p.numel() for p in medsam_model.parameters())
    trainable_params = sum(p.numel() for p in medsam_model.parameters() if p.requires_grad)
    print("Number of total parameters: ", total_params)
    print("Number of trainable parameters: ", trainable_params)
    # 这里我们只训练 mask_decoder 部分
    img_mask_encdec_params = list(medsam_model.mask_decoder.parameters())
    mask_decoder_params = sum(p.numel() for p in img_mask_encdec_params if p.requires_grad)
    print("Number of mask decoder parameters: ", mask_decoder_params)

    optimizer = torch.optim.AdamW(
        img_mask_encdec_params, lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler() if args.use_amp else None

    best_val_miou = 0.0
    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        medsam_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])

    losses, dices, mious = [], [], []

    for epoch in range(start_epoch, args.num_epochs):
        medsam_model.train()
        epoch_loss = epoch_dice = epoch_miou = 0.0
        steps = 0

        for images, gts, boxes, _ in tqdm(train_loader, desc=f"Epoch {epoch}"):
            images, gts = images.to(device), gts.to(device)
            optimizer.zero_grad()
            if args.use_amp:
                with torch.cuda.amp.autocast():
                    preds = medsam_model(images, boxes.cpu().numpy())
                    loss = seg_loss(preds, gts) + ce_loss(preds, gts.float())
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                preds = medsam_model(images, boxes.cpu().numpy())
                loss = seg_loss(preds, gts) + ce_loss(preds, gts.float())
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item()
            epoch_dice += calculate_dice(preds, gts).item()
            epoch_miou += calculate_miou(preds, gts).item()
            steps += 1

            if args.use_wandb and steps % 50 == 0:
                wandb.log({
                    "batch/loss": loss.item(),
                    "batch/dice": epoch_dice/steps,
                    "batch/miou": epoch_miou/steps
                }, step=epoch * len(train_loader) + steps)

        # 训练集当前 epoch 指标
        epoch_loss /= steps
        epoch_dice /= steps
        epoch_miou /= steps
        losses.append(epoch_loss)
        dices.append(epoch_dice)
        mious.append(epoch_miou)

        print(f"{datetime.now():%Y%m%d-%H%M}, Epoch {epoch}: "
              f"Train Loss={epoch_loss:.4f}, Train Dice={epoch_dice:.4f}, Train mIoU={epoch_miou:.4f}")

        # validation
        val_dice, val_miou = evaluate(medsam_model, val_loader, device)
        print(f"  Val Dice={val_dice:.4f}, Val mIoU={val_miou:.4f}")
        if args.use_wandb:
            wandb.log({
                "epoch/train_loss": epoch_loss,
                "epoch/val_dice": val_dice,
                "epoch/val_miou": val_miou
            }, step=epoch)

        # test evaluation 每轮也做
        test_dice, test_miou = evaluate(medsam_model, test_loader, device)
        print(f"  Test Dice={test_dice:.4f}, Test mIoU={test_miou:.4f}")
        if args.use_wandb:
            wandb.log({
                "epoch/test_dice": test_dice,
                "epoch/test_miou": test_miou
            }, step=epoch)

        # save checkpoints
        torch.save({
            "model": medsam_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch
        }, os.path.join(save_dir, "medsam_latest.pth"))

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            torch.save({
                "model": medsam_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch
            }, os.path.join(save_dir, "medsam_best.pth"))

    # Plot training曲线
    epochs_range = range(start_epoch, start_epoch + args.num_epochs)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(epochs_range, losses, marker='o')
    plt.title("Training Loss"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.grid(True)
    plt.subplot(1, 3, 2)
    plt.plot(epochs_range, dices, marker='o')
    plt.title("Dice Coefficient"); plt.xlabel("Epoch"); plt.ylabel("Dice"); plt.grid(True)
    plt.subplot(1, 3, 3)
    plt.plot(epochs_range, mious, marker='o')
    plt.title("Mean IoU"); plt.xlabel("Epoch"); plt.ylabel("mIoU"); plt.grid(True)
    plt.tight_layout()
    fig_path = os.path.join(save_dir, f"{args.task_name}_training_metrics.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    if args.use_wandb:
        wandb.log({"training_plots": wandb.Image(fig_path)})

    # 最终在测试集上评估：加载最佳验证集权重再评估
    best_path = os.path.join(save_dir, "medsam_best.pth")
    if os.path.isfile(best_path):
        best_ckpt = torch.load(best_path, map_location=device)
        medsam_model.load_state_dict(best_ckpt["model"])
        test_dice, test_miou = evaluate(medsam_model, test_loader, device)
        print(f"Final Test (best-val) | Dice={test_dice:.4f}, mIoU={test_miou:.4f}")
        if args.use_wandb:
            wandb.log({"test/dice": test_dice, "test/miou": test_miou})
    else:
        # 如果没有最佳模型，就用最后一轮权重
        test_dice, test_miou = evaluate(medsam_model, test_loader, device)
        print(f"Final Test (latest) | Dice={test_dice:.4f}, mIoU={test_miou:.4f}")
        if args.use_wandb:
            wandb.log({"test/dice": test_dice, "test/miou": test_miou})


if __name__ == "__main__":
    main()