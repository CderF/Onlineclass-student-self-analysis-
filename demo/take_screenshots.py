"""
用演示数据（data/demo.db，先运行 demo/seed_demo.py）打开真实窗口，依次切到报告页的各个功能并截图，
保存到命令行指定的文件夹（不要放在仓库里）。截取屏幕上窗口所在的区域（QScreen.grabWindow），所以包含 macOS 的红黄绿按钮；
首次运行时 macOS 可能弹出屏幕录制的权限提示，需要用户自己允许。截图期间不要让其他窗口挡住演示窗口。

运行（仓库根目录）：
    python demo/take_screenshots.py <保存截图的文件夹>
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START_DIR = Path.cwd()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import PyQt5.QtWebEngineWidgets  # noqa: E402,F401  必须早于创建 QApplication
from PyQt5 import sip  # noqa: E402
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PyQt5.QtGui import QFont, QMouseEvent  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402
from qfluentwidgets import MessageBox, setFontFamilies  # noqa: E402

from app import mac_menu, session_store  # noqa: E402
from app.view.course_name_dialog import RenameCourseDialog  # noqa: E402

DEMO_DB = ROOT / "data" / "demo.db"
EXPORT_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "self_analysis_demo_export"
WINDOW_SIZE = (1280, 860)


def run_js(page, script, timeout=5.0):
    box = []
    page.runJavaScript(script, box.append)
    end = time.time() + timeout
    while not box and time.time() < end:
        QTest.qWait(10)
    return box[0] if box else None


def wait_js(page, condition, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if run_js(page, condition):
            return True
        QTest.qWait(50)
    raise RuntimeError(f"等待超时：{condition}")


def send_mouse(target, pt, kinds):
    p = QPoint(int(pt[0]), int(pt[1]))
    for kind, button, buttons in kinds:
        QApplication.sendEvent(target, QMouseEvent(kind, QPointF(p), QPointF(target.mapToGlobal(p)),
                                                   button, buttons, Qt.NoModifier))


def hover(target, pt):
    send_mouse(target, pt, [(QEvent.MouseMove, Qt.NoButton, Qt.NoButton)])


def click(target, pt):
    hover(target, pt)
    QTest.qWait(100)
    send_mouse(target, pt, [(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton),
                            (QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton)])


def bring_to_front(w):
    w.raise_()
    w.activateWindow()
    try:
        from AppKit import NSApplication
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    except ImportError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="用演示库截取报告页各功能的截图")
    parser.add_argument("out_dir", type=Path, help="保存截图的文件夹（不存在则创建）")
    shot_dir = START_DIR / parser.parse_args().out_dir.expanduser()
    if not DEMO_DB.exists():
        print(f"❌ 找不到 {DEMO_DB}，请先运行 python demo/seed_demo.py")
        return 1
    session_store.DEFAULT_DB_PATH = DEMO_DB
    shot_dir.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(exist_ok=True)

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    mac_menu.set_app_name()
    app = QApplication(sys.argv)
    mac_menu.install_translator(app)
    app.setFont(QFont("Hiragino Sans", 10))
    setFontFamilies(["Hiragino Sans", "Segoe UI"])

    import main as app_main
    instance = app_main.start_instance()
    if instance is None:
        print("❌ 演示库已被另一个程序实例打开，请先关闭它")
        return 1

    w = app_main.MainWindow()
    w.resize(*WINDOW_SIZE)
    w.show()
    bring_to_front(w)
    report = w.reportInterface
    page = report.page
    target = report.webView.focusProxy() or report.webView
    shots = []

    def shot(name, note):
        QTest.qWait(700)  # 等动画画完
        path = shot_dir / f"{name}.png"
        bring_to_front(w)
        QTest.qWait(100)
        g = w.frameGeometry()
        app.primaryScreen().grabWindow(0, g.x(), g.y(), g.width(), g.height()).save(str(path))
        shots.append((path.name, note))
        print(f"📸 {path.name}  {note}", flush=True)

    def point(selector, block="center"):
        return run_js(page, f"""(() => {{
            const el = document.querySelector({selector!r});
            el.scrollIntoView({{block: '{block}'}});
            const r = el.getBoundingClientRect();
            return [r.left + r.width / 2, r.top + r.height / 2];
        }})()""")

    def scroll_to(selector, block="start"):
        run_js(page, f"document.querySelector({selector!r}).scrollIntoView({{block: '{block}'}})")

    def tab(view):
        click(target, point(f"#tab-{view}"))
        run_js(page, "document.activeElement && document.activeElement.blur()")  # 截图里不留键盘焦点框

    def chart_point(minute, score):
        return run_js(page, f"""(() => {{
            const c = echarts.getInstanceByDom(document.getElementById('score-chart'));
            const r = document.getElementById('score-chart').getBoundingClientRect();
            const [x, y] = c.convertToPixel({{xAxisIndex: 0, yAxisIndex: 0}}, [{minute}, {score}]);
            return [r.left + x, r.top + y];
        }})()""")

    def select_session(sid):
        run_js(page, f"""(() => {{
            const s = document.getElementById('session-select');
            s.value = '{sid}';
            s.dispatchEvent(new Event('change'));
        }})()""")
        QTest.qWait(1000)

    def with_dialog(cls, name, note, trigger):
        """点击后弹出模态对话框：对话框显示时截图，然后取消（不改动数据）"""
        done = []

        def tick():
            for d in w.findChildren(cls):
                if d.isVisible() and not done:
                    done.append(d)
                    QTest.qWait(500)
                    shot(name, note)
                    d.reject()
            if not done:
                QTimer.singleShot(100, tick)

        QTimer.singleShot(100, tick)
        trigger()
        wait_js(page, "document.body.dataset.manage === 'idle'")
        if not done:
            raise RuntimeError(f"没有出现对话框：{name}")

    def session_count():
        conn = session_store.connect(DEMO_DB)
        n = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        conn.close()
        return n

    count_before = session_count()
    try:
        QTest.qWait(1500)  # 网页在后台加载
        w.switchTo(report)
        wait_js(page, "document.body && document.body.dataset.state === 'ready'")
        sessions = run_js(page, "[...document.querySelectorAll('#session-select option')].map(o => o.value)")
        main_id = sessions[0]

        # ---- 授業ごと
        shot("01_report_feedback", "授業ごと：概要 + フィードバック（総評・気になった時間帯・ヒント・前回との比較）")
        scroll_to("#chart-card")
        shot("02_session_chart", "授業中の推移：問題時段・エンゲージメント・疲労指数・認知状態・空間状態・アラート・一時停止")
        hover(target, chart_point(11.5, 60))
        shot("03_chart_tooltip", "グラフにカーソルを合わせると、その秒の詳細を表示")
        hover(target, (5, 5))
        scroll_to("#feedback-card")
        click(target, point("#feedback-segments li:nth-child(2) button"))
        QTest.qWait(800)
        shot("04_feedback_zoom", "「気になった時間帯」をクリックすると、その時間帯（前後 30 秒）に拡大")
        run_js(page, "echarts.getInstanceByDom(document.getElementById('score-chart'))"
                     ".dispatchAction({type: 'dataZoom', start: 0, end: 100})")
        interrupted = run_js(page, """[...document.querySelectorAll('#session-select option')]
            .filter(o => o.text.includes('中断')).map(o => o.value)[0]""")
        select_session(interrupted)
        scroll_to("header")
        shot("05_interrupted_session", "異常終了した記録も保存され、「中断」として表示")
        select_session(main_id)

        # ---- 全体の推移
        tab("summary")
        wait_js(page, "document.body.dataset.summary === 'ready'")
        shot("06_summary_chart", "全体の推移：授業ごとの平均エンゲージメント・受講時間・問題時段の割合（白抜きは中断）")
        scroll_to("#course-table")
        shot("07_summary_course_table", "授業名別の集計")
        run_js(page, """(() => {
            const s = document.getElementById('course-filter');
            s.value = [...s.options].find(o => o.text.includes('データサイエンス')).value;
            s.dispatchEvent(new Event('change'));
        })()""")
        scroll_to("header")
        shot("08_summary_filtered", "授業名で絞り込み")

        # ---- 記録の管理
        tab("manage")
        wait_js(page, "document.querySelectorAll('#record-table tbody tr').length > 0")
        shot("09_record_management", "記録の管理：一覧・名前を変更・削除・CSV 書き出し")
        row = f'#record-table tr[data-id="{main_id}"]'
        with_dialog(RenameCourseDialog, "10_rename_dialog", "授業名の変更（入力候補つき）",
                    lambda: click(target, point(f'{row} button[data-action="rename"]')))
        with_dialog(MessageBox, "11_delete_confirm", "削除の確認（元に戻せない旨を表示）",
                    lambda: click(target, point(f'{row} button[data-action="delete"]')))
        report.bridge.choose_export_dir = lambda start: str(EXPORT_DIR)
        click(target, point("#export-all"))
        wait_js(page, "document.body.dataset.manage === 'idle' && !document.getElementById('manage-message').hidden")
        scroll_to("header")
        shot("12_csv_export", "すべての記録を CSV で書き出し（数値のみ、画像は含まない）")
    finally:
        count_after = session_count()
        w.close()
        QTest.qWait(300)
        if not sip.isdeleted(w):
            sip.delete(w)
        instance.release()

    print(f"\n共 {len(shots)} 张，保存在 {shot_dir}")
    print(f"课程记录数：截图前 {count_before}，截图后 {count_after}（对话框都已取消，应相同）")
    print(f"CSV 导出到 {EXPORT_DIR}")
    return 0 if count_before == count_after else 1


if __name__ == "__main__":
    sys.exit(main())
