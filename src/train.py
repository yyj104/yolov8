# -*- coding: utf-8 -*-
"""
YOLOv8 废弃建筑检测 —— 训练脚本

用法（在仓库根目录执行）：
    python src/train.py --data configs/dataset.yaml --epochs 30 --batch 4

说明：
  1) 所有路径均相对仓库根目录，clone 下来即可运行，不含任何本机绝对路径。
  2) 数据集根目录由 configs/dataset.yaml 的 `path` 字段指定，换机器时只改这一处。
  3) 默认超参与 results/args.yaml 中记录的一致（epochs=30, batch=4, imgsz=640, seed=0）。
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_data_yaml(data_path: str) -> str:
    """把 dataset.yaml 里的相对 path 转成绝对路径，避免 ultralytics 去 ~/datasets 找数据。

    返回一个可直接传给 model.train(data=...) 的 yaml 路径（写在 runs/ 下，不入库）。
    """
    src = Path(data_path)
    if not src.is_absolute():
        src = (REPO_ROOT / src).resolve()
    cfg = yaml.safe_load(src.read_text(encoding="utf-8")) or {}

    root = Path(cfg.get("path", ".")).expanduser()
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    cfg["path"] = str(root)

    out_dir = REPO_ROOT / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "_resolved_dataset.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"[data] {src} -> path={root}")
    return str(out)


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 三类别（person/building/crack）训练")
    p.add_argument("--model", default="yolov8n.pt", help="预训练权重，默认 yolov8n.pt（会自动下载）")
    p.add_argument("--data", default=str(REPO_ROOT / "configs" / "dataset.yaml"), help="数据集 yaml")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=0, help="Windows 上建议 0，避免多进程报错")
    p.add_argument("--device", default="cpu", help="cpu 或 0（第一块 GPU）")
    p.add_argument("--project", default=str(REPO_ROOT / "runs"), help="输出目录")
    p.add_argument("--name", default="train")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = parse_args()
    data_yaml = resolve_data_yaml(a.data)
    model = YOLO(a.model)
    model.train(
        data=data_yaml,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        device=a.device,
        seed=a.seed,
        project=a.project,
        name=a.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
