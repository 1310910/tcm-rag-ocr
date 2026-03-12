# -*- coding: utf-8 -*-
import sys
import os
import time
from PyQt5.QtGui import (
    QBrush,
    QPainter,
    QPen,
    QPixmap,
    QKeySequence,
    QPen,
    QBrush,
    QColor,
    QImage,
)
from PyQt5.QtWidgets import (
    QFileDialog,
    QApplication,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QGraphicsPixmapItem,
    QHBoxLayout,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
    QShortcut,
    QComboBox,
    QMainWindow,
    QLabel
)
from PyQt5.QtCore import Qt
import numpy as np
from skimage import transform, io
import torch
import torch.nn as nn
from torch.nn import functional as F
from PIL import Image
from segment_anything import sam_model_registry

# freeze seeds
torch.manual_seed(2023)
torch.cuda.empty_cache()
torch.cuda.manual_seed(2023)
np.random.seed(2023)

SAM_MODEL_TYPE = "vit_b"
MedSAM_CKPT_PATH = "work_dir/MedSAM/medsam_vit_b.pth"
MEDSAM_IMG_INPUT_SIZE = 1024

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def medsam_inference(medsam_model, img_embed, box_1024, height, width):
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)

    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed,  # (B, 256, 64, 64)
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
        sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
        dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
        multimask_output=False,
    )

    low_res_pred = torch.sigmoid(low_res_logits)  # (1, 1, 256, 256)

    low_res_pred = F.interpolate(
        low_res_pred,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )  # (1, 1, gt.shape)
    low_res_pred = low_res_pred.squeeze().cpu().numpy()  # (256, 256)
    medsam_seg = (low_res_pred > 0.5).astype(np.uint8)
    return medsam_seg


print("Loading MedSAM model, a sec.")
tic = time.perf_counter()

# set up model
medsam_model = sam_model_registry["vit_b"](checkpoint=MedSAM_CKPT_PATH).to(device)
medsam_model.eval()

print(f"Done, took {time.perf_counter() - tic}")


def np2pixmap(np_img):
    height, width, channel = np_img.shape
    bytesPerLine = 3 * width
    qImg = QImage(np_img.data, width, height, bytesPerLine, QImage.Format_RGB888)
    return QPixmap.fromImage(qImg)


colors = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (128, 0, 0),
    (0, 128, 0),
    (0, 0, 128),
    (128, 128, 0),
    (128, 0, 128),
    (0, 128, 128),
    (255, 255, 255),
    (192, 192, 192),
    (64, 64, 64),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 0),
    (0, 0, 127),
    (192, 0, 192),
]

class Window(QMainWindow):
    def __init__(self):
        super().__init__()

        # 标签列表
        self.labels = ["巩膜", "雾漫", "月晕", "斑", "点", "丘"]

        # 初始化保存路径
        self.base_save_path = "/media/admini/新加卷/MedSAM-main/data/chulishuju"

        # 配置相关参数
        self.half_point_size = 5  # 定义框选点的半径
        self.point_size = self.half_point_size * 2  # 点的直径
        self.start_point = None
        self.end_point = None
        self.start_pos = (None, None)
        self.embedding = None
        self.prev_mask = None
        self.image_paths = []  # 用于保存文件夹中的所有图像路径
        self.current_index = -1  # 当前加载的图片索引
        self.img_3c = None
        self.is_mouse_down = False
        self.color_idx = 0
        self.rect = None

        # 设置窗口标题和大小
        self.setWindowTitle("分割工具")
        self.resize(1000, 700)

        # 创建主窗口的中央小部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QVBoxLayout()

        # 顶部布局：下拉菜单和标签
        top_layout = QHBoxLayout()
        label_title = QLabel("选择标签:")
        self.label_selector = QComboBox()
        self.label_selector.addItems(self.labels)

        top_layout.addWidget(label_title)
        top_layout.addWidget(self.label_selector)
        main_layout.addLayout(top_layout)

        # 图形视图
        self.view = QGraphicsView()
        self.view.setRenderHint(QPainter.Antialiasing)
        main_layout.addWidget(self.view)

        # 按钮布局
        button_layout = QHBoxLayout()
        load_button = QPushButton("Load Image")
        save_button = QPushButton("Save Mask")
        prev_button = QPushButton("Previous Image")
        next_button = QPushButton("Next Image")

        button_layout.addWidget(load_button)
        button_layout.addWidget(save_button)
        button_layout.addWidget(prev_button)
        button_layout.addWidget(next_button)
        main_layout.addLayout(button_layout)

        # 设置主布局到中央小部件
        central_widget.setLayout(main_layout)

        # 键盘快捷键
        self.quit_shortcut = QShortcut(QKeySequence("Ctrl+Q"), self)
        self.quit_shortcut.activated.connect(lambda: quit())

        self.undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self.undo_shortcut.activated.connect(self.undo)

        # 按钮绑定事件
        load_button.clicked.connect(self.load_image)
        save_button.clicked.connect(self.save_mask)
        prev_button.clicked.connect(self.prev_image)
        next_button.clicked.connect(self.next_image)

    def undo(self):
        if self.prev_mask is None:
            print("No previous mask record")
            return

        self.color_idx -= 1

        bg = Image.fromarray(self.img_3c.astype("uint8"), "RGB")
        mask = Image.fromarray(self.prev_mask.astype("uint8"), "RGB")
        img = Image.blend(bg, mask, 0.2)

        self.scene.removeItem(self.bg_img)
        self.bg_img = self.scene.addPixmap(np2pixmap(np.array(img)))

        self.mask_c = self.prev_mask
        self.prev_mask = None

    def resizeEvent(self, event):
        # 确保在 img_3c 存在时才调用 resize_and_update_scene
        if hasattr(self, "img_3c") and self.img_3c is not None:
            self.resize_and_update_scene(Image.fromarray(self.img_3c))
        super().resizeEvent(event)

    def resize_and_update_scene(self, img):
        """根据窗口大小调整图片显示"""
        if img is None:
            return

        # 获取 QGraphicsView 的实际显示区域大小
        view_width = self.view.viewport().width()
        view_height = self.view.viewport().height()

        # 确保根据视图大小缩放图片
        scaled_img = img.resize((view_width, view_height), Image.Resampling.LANCZOS)
        pixmap = np2pixmap(np.array(scaled_img))

        # 更新 QGraphicsScene 和背景图片
        self.scene.setSceneRect(0, 0, view_width, view_height)
        self.bg_img.setPixmap(pixmap)
        self.bg_img.setPos(0, 0)

    def load_image(self):
        file_path, file_type = QFileDialog.getOpenFileName(
            self, "Choose Image to Segment", ".", "Image Files (*.png *.jpg *.bmp)"
        )

        if not file_path:
            print("No image path specified, please select an image.")
            return

        # 获取文件夹内所有图片路径
        folder_path = os.path.dirname(file_path)
        self.image_paths = [
            os.path.join(folder_path, file)
            for file in os.listdir(folder_path)
            if file.endswith(('.png', '.jpg', '.bmp'))
        ]

        self.current_index = self.image_paths.index(file_path)
        self._load_current_image()

    def _load_current_image(self):
        """加载当前索引的图片并更新视图"""
        file_path = self.image_paths[self.current_index]
        img_np = io.imread(file_path)

        if img_np.ndim == 2:  # 如果是灰度图，转为伪彩色图
            img_np = np.stack([img_np] * 3, axis=-1)

        self.img_3c = img_np
        self.image_path = file_path
        self.get_embeddings()

        # 创建新的 QPixmap 并设置到场景
        pixmap = np2pixmap(self.img_3c)

        if not hasattr(self, 'scene') or self.scene is None:
            self.scene = QGraphicsScene()  # 如果场景不存在，则创建新场景
            self.view.setScene(self.scene)

        self.scene.clear()  # 清除之前的内容
        self.bg_img = self.scene.addPixmap(pixmap)
        # 调整图片显示大小以适应窗口
        self.resize_and_update_scene(Image.fromarray(self.img_3c))

        # 初始化一些状态变量
        self.end_point = None
        self.rect = None
        self.mask_c = np.zeros((*self.img_3c.shape[:2], 3), dtype="uint8")

    def prev_image(self):
        """加载上一张图片"""
        if self.current_index > 0:
            self.current_index -= 1
            self._load_current_image()

    def next_image(self):
        """加载下一张图片"""
        if self.current_index < len(self.image_paths) - 1:
            self.current_index += 1
            self._load_current_image()

    def _load_current_image(self):
        current_image_path = self.image_paths[self.current_index]
        img_np = io.imread(current_image_path)

        # 处理图像
        if len(img_np.shape) == 2:
            img_3c = np.repeat(img_np[:, :, None], 3, axis=-1)
        else:
            img_3c = img_np

        self.img_3c = img_3c
        self.image_path = current_image_path
        self.get_embeddings()

        pixmap = np2pixmap(self.img_3c)
        H, W, _ = self.img_3c.shape

        self.scene = QGraphicsScene(0, 0, W, H)
        self.end_point = None
        self.rect = None
        self.bg_img = self.scene.addPixmap(pixmap)
        self.bg_img.setPos(0, 0)
        self.mask_c = np.zeros((*self.img_3c.shape[:2], 3), dtype="uint8")
        self.view.setScene(self.scene)

        # events
        self.scene.mousePressEvent = self.mouse_press
        self.scene.mouseMoveEvent = self.mouse_move
        self.scene.mouseReleaseEvent = self.mouse_release
    def mouse_press(self, ev):
        x, y = ev.scenePos().x(), ev.scenePos().y()
        self.is_mouse_down = True
        self.start_pos = ev.scenePos().x(), ev.scenePos().y()
        self.start_point = self.scene.addEllipse(
            x - self.half_point_size,
            y - self.half_point_size,
            self.point_size,
            self.point_size,
            pen=QPen(QColor("red")),
            brush=QBrush(QColor("red")),
        )

    def mouse_move(self, ev):
        if not self.is_mouse_down:
            return

        x, y = ev.scenePos().x(), ev.scenePos().y()

        if self.end_point is not None:
            self.scene.removeItem(self.end_point)
        self.end_point = self.scene.addEllipse(
            x - self.half_point_size,
            y - self.half_point_size,
            self.point_size,
            self.point_size,
            pen=QPen(QColor("red")),
            brush=QBrush(QColor("red")),
        )

        if self.rect is not None:
            self.scene.removeItem(self.rect)
        sx, sy = self.start_pos
        xmin = min(x, sx)
        xmax = max(x, sx)
        ymin = min(y, sy)
        ymax = max(y, sy)
        self.rect = self.scene.addRect(
            xmin, ymin, xmax - xmin, ymax - ymin, pen=QPen(QColor("red"))
        )

    def mouse_release(self, ev):
        x, y = ev.scenePos().x(), ev.scenePos().y()
        sx, sy = self.start_pos
        xmin, ymin = min(x, sx), min(y, sy)
        xmax, ymax = max(x, sx), max(y, sy)

        self.is_mouse_down = False

        # 计算缩放比例，映射到原始图片尺寸
        scene_width = self.scene.width()
        scene_height = self.scene.height()
        img_height, img_width, _ = self.img_3c.shape
        scale_x = img_width / scene_width
        scale_y = img_height / scene_height

        # 转换为原始图片的坐标
        xmin_original = int(xmin * scale_x)
        xmax_original = int(xmax * scale_x)
        ymin_original = int(ymin * scale_y)
        ymax_original = int(ymax * scale_y)

        # 使用原始图片的坐标计算分割区域
        H, W, _ = self.img_3c.shape
        box_np = np.array([[xmin_original, ymin_original, xmax_original, ymax_original]])
        box_1024 = box_np / np.array([W, H, W, H]) * 1024

        # 调用分割模型
        sam_mask = medsam_inference(medsam_model, self.embedding, box_1024, H, W)

        # 创建一个新的遮罩图像，仅保留分割区域
        mask_black = np.zeros_like(self.img_3c, dtype=np.uint8)
        mask_black[sam_mask.squeeze() != 0] = self.img_3c[sam_mask.squeeze() != 0]

        # 更新遮罩
        self.prev_mask = self.mask_c.copy()
        self.mask_c = mask_black

        # 混合分割结果与原始图片
        bg = Image.fromarray(self.img_3c.astype("uint8"), "RGB")
        mask = Image.fromarray(self.mask_c.astype("uint8"), "RGB")
        blended_img = Image.blend(bg, mask, 0.2)

        # 更新场景中的背景图片
        self.scene.removeItem(self.bg_img)
        self.bg_img = self.scene.addPixmap(np2pixmap(np.array(blended_img)))
        self.resize_and_update_scene(blended_img)

    def save_mask(self):
        # 获取当前选择的标签
        selected_label = self.label_selector.currentText()
        save_dir = os.path.join(self.base_save_path, selected_label)

        # 检查路径是否存在，不存在则创建
        os.makedirs(save_dir, exist_ok=True)

        # 保存掩码图像
        save_path = os.path.join(save_dir, f"mask_{int(time.time())}.png")
        mask_image = Image.fromarray(self.mask_c.astype("uint8"), "RGB")
        mask_image.save(save_path)

        print(f"掩码已保存到: {save_path}")

    @torch.no_grad()
    def get_embeddings(self):
        print("Calculating embedding, gui may be unresponsive.")
        img_1024 = transform.resize(
            self.img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
        ).astype(np.uint8)
        img_1024 = (img_1024 - img_1024.min()) / np.clip(
            img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
        )  # normalize to [0, 1], (H, W, 3)
        # convert the shape to (3, H, W)
        img_1024_tensor = (
            torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
        )

        # if self.embedding is None:
        with torch.no_grad():
            self.embedding = medsam_model.image_encoder(
                img_1024_tensor
            )  # (1, 256, 64, 64)
        print("Done.")


app = QApplication(sys.argv)

w = Window()
w.show()

app.exec()