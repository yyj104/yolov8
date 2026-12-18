# -*- coding: utf-8 -*-
"""
YOLOv8 废弃建筑检测 —— 单图 / 批量推理脚本

用法（在仓库根目录执行）：
    python src/predict.py --source path/to/img_or_dir --weights results/best.pt --conf 0.25
    python src/predict.py --source path/to/img.jpg --weights results/best.pt --show

输出默认保存在 runs/predict/ 下。
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 三类别推理")
    p.add_argument("--weights", default=str(REPO_ROOT / "results" / "best.pt"))
    p.add_argument("--source", required=True, help="图片、图片目录或视频路径")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", default="cpu")
    p.add_argument("--project", default=str(REPO_ROOT / "runs" / "predict"))
    p.add_argument("--name", default="exp")
    p.add_argument("--show", action="store_true", help="弹窗显示结果")
    return p.parse_args()


def main():
    a = parse_args()
    model = YOLO(a.weights)
    model.predict(
        source=a.source,
        imgsz=a.imgsz,
        conf=a.conf,
        iou=a.iou,
        device=a.device,
        save=True,
        show=a.show,
        project=a.project,
        name=a.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
