# -*- coding: utf-8 -*-
"""
从视频按间隔抽帧，用于扩充数据集。

用法（在仓库根目录执行）：
    python src/extract_frames.py --video path/to/video.mp4 --out data/frames --every 20
    python src/extract_frames.py --video in.mp4 --out frames --start 0 --end 97 --every 10

参数：
    --every N   每 N 帧保存一张（原实验用 20）
    --start/--end  只处理这段时间（秒），默认整段
"""
import argparse
from pathlib import Path

import cv2


def parse_args():
    p = argparse.ArgumentParser(description="视频抽帧")
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="frames")
    p.add_argument("--every", type=int, default=20)
    p.add_argument("--start", type=float, default=0.0, help="起始秒")
    p.add_argument("--end", type=float, default=-1.0, help="结束秒，-1 表示到结尾")
    p.add_argument("--prefix", default="img")
    return p.parse_args()


def main():
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"打不开视频: {a.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_frame = total if a.end < 0 else int(a.end * fps)
    start_frame = int(a.start * fps)
    print(f"fps={fps:.2f} 总帧={total} 处理区间={start_frame}~{end_frame}")

    idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx > end_frame:
            break
        if idx >= start_frame and idx % a.every == 0:
            cv2.imwrite(str(out / f"{a.prefix}_{saved:04d}.jpg"), frame)
            saved += 1
        idx += 1
    cap.release()
    print(f"完成：保存 {saved} 张到 {out}")


if __name__ == "__main__":
    main()
