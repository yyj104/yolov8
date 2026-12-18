# -*- coding: utf-8 -*-
"""
半自动标注脚本（规则版）

三条规则（与实验过程一致）：
  1) 人物：用 COCO 预训练的 yolo11n 检 person，命中则写 person 框，不再补别的类。
  2) 建筑：无人物时，用 Canny 边缘 + 形态学闭运算取最大连通域作为主体框。
  3) 裂缝：无人物且图像边缘密度高、色彩复杂度低时，写一个大范围裂缝框。

输出是 YOLO 格式的 txt（cls cx cy w h，均为归一化值），类别索引：
  0=person  1=building  2=crack

用法（在仓库根目录执行）：
    python src/auto_label.py --images path/to/images --labels path/to/labels --weights yolo11n.pt

注意：这是"预标注"，用作人工复核的起点，不保证框的紧致度；实验文档里已说明其局限
（建筑框偏大、裂缝框位置粗略），正式训练标签需人工校正。
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]


def edge_density(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (320, 320))
    edges = cv2.Canny(g, 80, 200)
    return float(edges.mean()) / 255.0


def color_complexity(img):
    small = cv2.resize(img, (100, 100))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 0].std() + hsv[:, :, 1].std()) / 255.0


def building_box(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 180)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    if n < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = int(np.argmax(areas)) + 1
    x = stats[idx, cv2.CC_STAT_LEFT]
    y = stats[idx, cv2.CC_STAT_TOP]
    ww = stats[idx, cv2.CC_STAT_WIDTH]
    hh = stats[idx, cv2.CC_STAT_HEIGHT]
    if ww * hh < 0.03 * w * h:
        return None
    px, py = int(ww * 0.05), int(hh * 0.05)
    return (max(0, x - px), max(0, y - py), min(w, x + ww + px), min(h, y + hh + py))


def to_yolo(cls, x1, y1, x2, y2, w, h):
    return (cls, ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h, (x2 - x1) / w, (y2 - y1) / h)


def parse_args():
    p = argparse.ArgumentParser(description="三类别半自动预标注")
    p.add_argument("--images", required=True, help="待标注图片目录")
    p.add_argument("--labels", required=True, help="输出 label 目录（自动创建）")
    p.add_argument("--weights", default="yolo11n.pt", help="COCO 预训练权重，用于检 person")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--overwrite", action="store_true", help="已有 txt 也重新生成")
    return p.parse_args()


def main():
    a = parse_args()
    img_dir = Path(a.images)
    lab_dir = Path(a.labels)
    lab_dir.mkdir(parents=True, exist_ok=True)

    exts = (".jpg", ".jpeg", ".png")
    todo = [f for f in sorted(os.listdir(img_dir)) if f.lower().endswith(exts)]
    if not a.overwrite:
        todo = [f for f in todo if not (lab_dir / (Path(f).stem + ".txt")).exists()]
    print(f"待标注: {len(todo)} 张")
    if not todo:
        return

    model = YOLO(a.weights)
    results = model.predict(
        source=[str(img_dir / f) for f in todo],
        imgsz=640, conf=a.conf, verbose=False, device="cpu",
    )

    cnt = {0: 0, 1: 0, 2: 0}
    for r, f in zip(results, todo):
        img = cv2.imread(str(img_dir / f))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = []
        person_found = False

        for b in r.boxes:
            if int(b.cls) == 0:  # COCO person
                x1, y1, x2, y2 = b.xyxy.tolist()[0]
                boxes.append(to_yolo(0, x1, y1, x2, y2, w, h))
                person_found = True

        if not person_found:
            ed = edge_density(img)
            cc = color_complexity(img)
            if ed > 0.06 and cc < 0.28:
                boxes.append((2, 0.5, 0.5, 0.9, 0.9))
            bb = building_box(img)
            if bb is not None:
                boxes.append(to_yolo(1, bb[0], bb[1], bb[2], bb[3], w, h))

        with open(lab_dir / (Path(f).stem + ".txt"), "w", encoding="utf-8") as fp:
            for c, cx, cy, bw, bh in boxes:
                fp.write(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                cnt[c] += 1

    print("写入框数:", cnt)
    print("label 目录:", lab_dir)


if __name__ == "__main__":
    main()
