"""
用演示数据（data/demo.db）启动程序，与 python main.py 完全相同，只是数据库换成演示库。
可以自己操作、补拍截图；在报告页做的改名、删除会写进演示库，重新运行 seed_demo.py 即可恢复。

运行（仓库根目录）：
    python demo/run_demo.py
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import session_store  # noqa: E402

DEMO_DB = ROOT / "data" / "demo.db"

if __name__ == "__main__":
    if not DEMO_DB.exists():
        sys.exit(f"找不到 {DEMO_DB}，请先运行 python demo/seed_demo.py")
    session_store.DEFAULT_DB_PATH = DEMO_DB
    runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
