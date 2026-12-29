import cv2
import numpy as np

from app.attention_rules import COGNITIVE_STATES

WEIGHTS_PATH = "weights/micro_noattn_final@128.onnx"
MODEL_SIZE = 128

# 训练数据的对齐模板（100×100）：左右虹膜中心与嘴部中心的目标位置。模型只认识按它对齐过的人脸，不能改动
ALIGN_SIZE = 100
ALIGN_TEMPLATE = np.array([[24.2, 33.9], [73.1, 33.9], [49.0, 74.4]], dtype=np.float64)


def _similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """最小二乘相似变换（Umeyama：旋转 + 等比缩放 + 平移），返回 2×3 矩阵"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(d.T @ s / len(src))
    sign = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ sign @ vt
    scale = np.trace(np.diag(sig) @ sign) / (s ** 2).sum(1).mean()
    m = np.zeros((2, 3))
    m[:, :2] = scale * rot
    m[:, 2] = mu_d - scale * rot @ mu_s
    return m


def align_face(frame: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    把原始画面中的人脸对齐到训练模板，返回 100×100 的 BGR 图像。
    :param points: 3×2 像素坐标，依次为两眼虹膜中心（FaceMesh 468、473）与嘴部中心
    """
    m = _similarity_transform(np.asarray(points, dtype=np.float64), ALIGN_TEMPLATE)
    return cv2.warpAffine(frame, m, (ALIGN_SIZE, ALIGN_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


class ExpressionClassifier:
    """4 类表情分类（YOLO26-micro 迁移学习模型）。用 OpenCV 运行 ONNX，不需要 PyTorch"""

    def __init__(self, weights_path: str = WEIGHTS_PATH):
        self.classes = dict(enumerate(COGNITIVE_STATES))  # ONNX 文件不含类别名，顺序见模型的 manifest.json
        try:
            print(f"正在加载表情模型: {weights_path}...")
            self.model = cv2.dnn.readNetFromONNX(weights_path)
            # 试跑一次：换成类别数或输入尺寸不同的模型时在加载阶段就报错，而不是监控中静默失效
            shape = self._forward(np.zeros((1, 3, MODEL_SIZE, MODEL_SIZE), np.float32)).shape
            if shape != (len(self.classes),):
                raise ValueError(f"模型输出形状为 {shape}，应为 {len(self.classes)} 类")
            print(f"✅ 表情模型加载成功：{', '.join(COGNITIVE_STATES)}")
        except Exception as e:
            print(f"❌ 表情模型加载失败: {e}")
            self.model = None

    def _forward(self, x: np.ndarray) -> np.ndarray:
        self.model.setInput(x)
        return self.model.forward()[0].copy()

    def process_face(self, face_img):
        """
        :param face_img: align_face 对齐后的人脸图像 (BGR)
        :return: (最高概率类别名称, 置信度, 所有类别的概率数组)
        """
        if self.model is None or face_img is None or face_img.size == 0:
            return "Unknown", 0.0, None

        resized = cv2.resize(face_img, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        probs = self._forward(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255)
        top1 = int(probs.argmax())
        return self.classes[top1], float(probs[top1]), probs
