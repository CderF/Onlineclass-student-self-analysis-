"""4 类表情模型（#26）：人脸对齐、加载检查、推理输出"""
import cv2
import numpy as np
import pytest

from app import yolo_inference as yi
from app.attention_rules import COGNITIVE_STATE_SCORES, COGNITIVE_STATE_LABELS_JA, COGNITIVE_STATES
from tests.conftest import needs_weights


def test_state_tables_cover_the_same_classes():
    assert set(COGNITIVE_STATE_SCORES) == set(COGNITIVE_STATE_LABELS_JA) == set(COGNITIVE_STATES)


@pytest.mark.parametrize("angle, scale, shift", [(0, 1.0, (0, 0)), (25, 2.4, (120, 60)), (-40, 0.7, (30, 200))])
def test_align_maps_points_onto_template(angle, scale, shift):
    """旋转、缩放、平移后的人脸，3 个点都对齐到模板位置"""
    c, s = np.cos(np.radians(angle)) * scale, np.sin(np.radians(angle)) * scale
    points = yi.ALIGN_TEMPLATE @ np.array([[c, s], [-s, c]]) + np.array([200, 200]) + shift
    frame = np.zeros((800, 800, 3), np.uint8)
    for (x, y), color in zip(points, [(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        cv2.circle(frame, (round(x), round(y)), max(2, round(3 * scale)), color, -1)
    out = yi.align_face(frame, points)
    assert out.shape == (100, 100, 3)
    for channel, target in enumerate(yi.ALIGN_TEMPLATE):
        ys, xs = np.nonzero(out[..., channel] > 128)
        assert np.hypot(xs.mean() - target[0], ys.mean() - target[1]) < 1.5


def test_missing_weights_disable_model():
    c = yi.ExpressionClassifier("weights/no_such_model.onnx")
    assert c.model is None and c.process_face(np.zeros((100, 100, 3), np.uint8)) == ("Unknown", 0.0, None)


def test_model_with_other_class_count_is_rejected(monkeypatch):
    """换成 7 类模型时加载失败（CameraThread 据此提示），而不是监控中静默失效"""
    class SevenClasses:
        def setInput(self, x):
            pass

        def forward(self):
            return np.full((1, 7), 1 / 7, np.float32)

    monkeypatch.setattr(yi.cv2.dnn, "readNetFromONNX", lambda path: SevenClasses())
    assert yi.ExpressionClassifier().model is None


@needs_weights
def test_real_face_through_mesh_and_model(fake_camera):
    from app.mediapipe_inference import FaceMeshInference
    mesh, classifier = FaceMeshInference(), yi.ExpressionClassifier()
    face = fake_camera.face()
    before = face.copy()
    *_, bbox, aligned, display = mesh.process_frame(face)
    assert (face == before).all() and (display != before).any()   # 网格不画在送入模型的画面上
    assert bbox is not None and aligned.shape == (100, 100, 3)
    name, conf, probs = classifier.process_face(aligned)
    assert probs.shape == (4,) and probs.sum() == pytest.approx(1.0, abs=1e-4)
    assert name == COGNITIVE_STATES[int(probs.argmax())] and conf == pytest.approx(probs.max())

    *_, bbox, aligned, _ = mesh.process_frame(np.zeros_like(face))
    assert bbox is None and aligned is None and classifier.process_face(aligned)[2] is None
