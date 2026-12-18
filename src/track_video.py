# -*- coding: utf-8 -*-
"""
YOLOv8 废弃建筑检测 —— 视频跟踪脚本（ByteTrack）

用法（在仓库根目录执行）：
    python src/track_video.py --source path/to/video.mp4 --weights results/best.pt
    python src/track_video.py --source in.mp4 --weights results/best.pt --conf 0.18 --out out.mp4

说明：
  - 类别名直接从权重里读（results/best.pt 的 names 为 person/building/crack），
    不再手工覆盖 res.names，避免旧脚本里"边推理边改名"导致的错标。
  - 输出视频默认写到 runs/track/ 下。
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 视频跟踪")
    p.add_argument("--weights", default=str(REPO_ROOT / "results" / "best.pt"))
    p.add_argument("--source", required=True, help="输入视频路径")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="", help="可选：把结果视频另存到这个路径")
    return p.parse_args()


def main():
    a = parse_args()
    model = YOLO(a.weights)
    out_dir = REPO_ROOT / "runs" / "track"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = model.track(
        source=a.source,
        imgsz=a.imgsz,
        conf=a.conf,
        iou=a.iou,
        device=a.device,
        tracker="bytetrack.yaml",
        persist=True,
        save=True,
        project=str(out_dir),
        name="exp",
        exist_ok=True,
        verbose=False,
    )

    saved = None
    for r in results:
        if getattr(r, "save_dir", None) is not None:
            for f in Path(r.save_dir).glob("*.mp4"):
                saved = f
    if saved and a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(saved, a.out)
        print("saved ->", a.out)
    elif saved:
        print("saved ->", saved)


if __name__ == "__main__":
    main()
