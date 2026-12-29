"""
#26 4 类表情模型接入的专项验证（补充 tests/test_expression_model.py、tests/test_attention_rules.py）

运行：在仓库根目录执行（无窗口，约 30 秒；需要 weights/ 下的 ONNX，模型交付目录 Model_Final_result/ 存在时多做两项核对）
    python test-scripts/verify_issue26_four_class_model.py

检查项：
  1. weights/ 下的 ONNX 与交付的 manifest.json 的 SHA-256 一致
  2. 程序的推理（OpenCV）与源权重 .pt（Ultralytics）在 200 张图上逐张一致
  3. 程序的前处理（跟踪模式、不补黑边）与交付说明的前处理（逐张检测、补黑边）相比，人脸移动、缩放、旋转、
     明暗变化时预测相同的比例。素材只有一张人脸，只能说明实现正确，不能代表精度
  4. 真实 CameraThread + 假摄像头记录一节课：认知状态都是 4 类之一，且与逐帧预测一致
  5. 报告页的认知状态色带显示对应的日语名称，没有 JS 错误
数据库写在临时目录，不碰 data/。任一检查失败时退出码为 1。
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # ExpressionClassifier 以相对路径加载 weights/ 下的模型

import PyQt5.QtWebEngineWidgets  # noqa: E402,F401  必须早于创建 QApplication
import cv2  # noqa: E402
import numpy as np  # noqa: E402

DELIVERY = ROOT / "Model_Final_result"
failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        failures.append(name)


def test_face():
    import ultralytics
    # 保留真实背景：只取人脸贴在黑底上时，补黑边的逐张检测会定位错，无法作参照
    return cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"))[0:480, 640:1280]


def verify_weights(classifier, aligned):
    from app.yolo_inference import WEIGHTS_PATH
    manifest = json.loads((DELIVERY / "final_onnx" / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(Path(WEIGHTS_PATH).read_bytes()).hexdigest()
    check("ONNX 与交付文件的 SHA-256 一致", digest == manifest["sha256"], digest[:16])
    check("类别顺序与 manifest 一致", list(classifier.classes.values()) == manifest["classes"])

    import torch
    from ultralytics import YOLO
    pt = YOLO(str(DELIVERY / "micronoattn_final_last.pt")).model.eval().float()
    rng = np.random.default_rng(26)
    worst, same = 0.0, 0
    n = 200
    for i in range(n):
        noise = rng.integers(0, 256, (100, 100, 3)).astype(np.float64)
        img = (aligned * (1 - i / n) + noise * (i / n)).astype(np.uint8)  # 从真实人脸逐渐过渡到噪声
        _, _, ours = classifier.process_face(img)
        rgb = cv2.cvtColor(cv2.resize(img, (128, 128), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            out = pt(torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255))
        theirs = (out[0] if isinstance(out, (tuple, list)) else out).numpy()[0]
        worst = max(worst, float(np.abs(ours - theirs).max()))
        same += ours.argmax() == theirs.argmax()
    check("与源权重 .pt 的预测逐张一致", same == n and worst < 1e-4, f"{same}/{n} 张，概率最大差 {worst:.1e}")


def moving_frames(face, n=120):
    """640×480 画面里的人脸：缓慢移动、缩放、旋转、明暗变化"""
    for i in range(n):
        a = 2 * np.pi * i / n
        m = cv2.getRotationMatrix2D((320, 240), 12 * np.sin(a), 1.05 + 0.15 * np.cos(2 * a))
        m[:, 2] += [30 * np.sin(a), 20 * np.cos(a)]
        moved = cv2.warpAffine(face, m, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        yield np.clip(moved * (0.8 + 0.3 * np.sin(3 * a)), 0, 255).astype(np.uint8)


def verify_preprocessing(classifier, face):
    import mediapipe as mp
    from app.mediapipe_inference import FaceMeshInference
    from app.yolo_inference import align_face
    static = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                                             min_detection_confidence=0.5)
    mesh = FaceMeshInference()
    same, diffs, ours_missed, ref_missed, n = 0, [], 0, 0, 0
    for frame in moving_frames(face):
        n += 1
        pad = frame.shape[0] // 4
        big = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        res = static.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
        *_, aligned, _ = mesh.process_frame(frame, draw_mesh=False)
        ours_missed += aligned is None
        ref_missed += not res.multi_face_landmarks
        if aligned is None or not res.multi_face_landmarks:
            continue
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * big.shape[1] - pad, p.y * big.shape[0] - pad] for p in lm])
        ref = align_face(frame, np.array([pts[468], pts[473], pts[[61, 291, 13, 14]].mean(0)]))
        a, b = classifier.process_face(aligned)[2], classifier.process_face(ref)[2]
        same += a.argmax() == b.argmax()
        diffs.append(float(np.abs(a - b).max()))
    used = len(diffs)
    # 逐张检测对旋转、放大后的人脸更容易漏检，这些帧没有参照，不参与比较
    check("程序漏检人脸的帧不多于交付说明的前处理", ours_missed <= ref_missed,
          f"程序 {ours_missed} 帧，交付说明 {ref_missed} 帧，共 {n} 帧")
    check("与交付说明的前处理相比，预测基本相同", used >= n * 0.8 and same >= used * 0.95,
          f"{same}/{used} 帧相同，概率差 中位数 {np.median(diffs):.3f}、最大 {max(diffs):.3f}")


def record_session(app, db, face):
    """真实 CameraThread + 假摄像头，返回 (课程记录 id, 逐帧预测)"""
    from PyQt5.QtTest import QTest
    import app.camera_thread as ct
    frames = list(moving_frames(face))
    predictions, times = [], []

    class FakeCapture:
        def __init__(self, index):
            self.i = 0

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.03)
            self.i += 1
            return True, frames[self.i % len(frames)].copy()

        def release(self):
            pass

    class Spy(ct.ExpressionClassifier):
        def process_face(self, face_img):
            t = time.perf_counter()
            result = super().process_face(face_img)
            times.append((time.perf_counter() - t) * 1000)
            predictions.append(result[0])
            return result

    real = ct.cv2.VideoCapture, ct.ExpressionClassifier
    ct.cv2.VideoCapture, ct.ExpressionClassifier = FakeCapture, Spy
    errors = []
    try:
        th = ct.CameraThread(db_path=db)
        th.error_signal.connect(lambda *a: errors.append(a))
        th.start()
        QTest.qWait(11000)
        th.stop()
    finally:
        ct.cv2.VideoCapture, ct.ExpressionClassifier = real
    check("记录期间没有模型错误提示", errors == [], str(errors))
    print(f"      本机每帧推理耗时中位数 {np.median(times):.1f} ms（{len(times)} 帧）")
    return th.session_id, predictions


def verify_report(app, db, states):
    from PyQt5 import sip
    from PyQt5.QtTest import QTest
    from app.attention_rules import COGNITIVE_STATE_LABELS_JA
    from app.view.report_interface import ReportInterface
    report = ReportInterface()
    report.resize(1200, 800)
    report.show()

    def js(code):
        box = []
        report.page.runJavaScript(code, box.append)
        for _ in range(100):
            if box:
                return box[0]
            QTest.qWait(20)
        return None

    for _ in range(200):
        if js("document.body && document.body.dataset.state") == "ready":
            break
        QTest.qWait(50)
    code = """(() => {
        const c = echarts.getInstanceByDom(document.querySelector("[_echarts_instance_]"));
        return JSON.stringify(c.getOption().series.map(s => [s.name, (s.data || []).length]));
    })()"""
    raw = js(code)
    drawn = {name for name, n in json.loads(raw or "[]") if n} & set(COGNITIVE_STATE_LABELS_JA.values())
    check("报告页色带显示记录中的认知状态", drawn == {COGNITIVE_STATE_LABELS_JA[s] for s in states}, f"{sorted(drawn)}")
    check("报告页没有 JS 错误", report.page.js_errors == [], str(report.page.js_errors[:2]))
    report.shutdown()
    sip.delete(report)


def main():
    from PyQt5.QtWidgets import QApplication
    from app import session_store
    from app.attention_rules import COGNITIVE_STATES
    from app.mediapipe_inference import FaceMeshInference
    from app.yolo_inference import ExpressionClassifier
    app = QApplication(sys.argv)
    face = test_face()
    classifier = ExpressionClassifier()
    check("真实权重加载成功", classifier.model is not None)
    if classifier.model is None:
        return 1
    *_, aligned, _ = FaceMeshInference().process_frame(face, draw_mesh=False)
    if DELIVERY.exists():
        verify_weights(classifier, aligned)
    else:
        print("SKIP  没有 Model_Final_result/，跳过与交付文件的核对")
    verify_preprocessing(classifier, face)

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "verify.db"
        session_store.DEFAULT_DB_PATH = db
        sid, predictions = record_session(app, db, face)
        conn = session_store.connect(db)
        rows = [r["cognitive_state"] for r in conn.execute(
            "SELECT cognitive_state FROM samples WHERE session_id = ? ORDER BY t", (sid,))]
        conn.close()
        states = {s for s in rows if s is not None}
        check("记录的认知状态都是 4 类之一", len(rows) >= 5 and states and states <= set(COGNITIVE_STATES),
              f"{len(rows)} 秒，{dict(Counter(rows))}")
        top = Counter(predictions).most_common(1)[0][0]
        check("最多的认知状态与逐帧预测一致", Counter(rows).most_common(1)[0][0] == top, f"逐帧 {dict(Counter(predictions))}")
        verify_report(app, db, states)

    print(f"\n{'全部通过' if not failures else '失败：' + '、'.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
