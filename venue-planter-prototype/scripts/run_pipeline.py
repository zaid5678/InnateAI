"""CLI: python scripts/run_pipeline.py [--target 3] [--max 30] [--areas "Exmouth Market" ...] [--showcase]"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import pipeline  # noqa: E402
from src.config import SHOWCASE_DIR  # noqa: E402
from src.discovery.osm import SEARCH_AREAS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=3, help="stop after this many visuals pass QA")
    ap.add_argument("--max", type=int, default=30, help="max prefiltered venues to spend imagery/vision calls on")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--areas", nargs="*", choices=list(SEARCH_AREAS), default=None)
    ap.add_argument("--seed", default="", help="changes which prefiltered venues are tried first")
    ap.add_argument("--showcase", action="store_true", help="copy the finished run to showcase/ (shown by default in the app)")
    a = ap.parse_args()
    run_dir = pipeline.run(a.areas, a.target, a.max, a.workers, a.seed)
    if a.showcase:
        if SHOWCASE_DIR.exists():
            shutil.rmtree(SHOWCASE_DIR)
        shutil.copytree(run_dir, SHOWCASE_DIR)
        print(f"Copied to {SHOWCASE_DIR}")


if __name__ == "__main__":
    main()
