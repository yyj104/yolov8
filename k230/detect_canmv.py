# K230 检测脚本（独立运行版）— 输入 320x320，3 类：building / crack / person
# 兼容 Yahboom K230 GUI 固件与 CanMV K230 标准固件的多种 YOLO 封装

import time

from media.sensor import *
from media.display import *
from media.media import *

KMODEL_PATH = "/sdcard/res/best.kmodel"
LABELS = ["building", "crack", "person"]
CONF = 0.35
INPUT_SIZE = 320          # 与 best.onnx 输入一致
NMS = 0.45


def load_yolo():
    """尝试多种固件封装，返回 (对象, 说明)。"""
    errors = []
    # 1) CanMV 官方 libs.YOLO（K230 标准固件）
    try:
        from libs.YOLO import YOLOv8
        obj = YOLOv8(task_type="detect", mode="image",
                     kmodel_path=KMODEL_PATH, labels=LABELS,
                     conf_thresh=CONF, nms_thresh=NMS,
                     model_input_size=[INPUT_SIZE, INPUT_SIZE],
                     debug_mode=0)
        return obj, "libs.YOLO.YOLOv8"
    except Exception as e:
        errors.append("YOLOv8: %s" % e)

    # 2) 亚博 libs.YOLO.YOLO
    try:
        from libs.YOLO import YOLO
        obj = YOLO(task_type="detect", mode="image",
                   kmodel_path=KMODEL_PATH, labels=LABELS,
                   conf_thresh=CONF, nms_thresh=NMS, debug_mode=0)
        return obj, "libs.YOLO.YOLO"
    except Exception as e:
        errors.append("YOLO: %s" % e)

    # 3) 亚博 ybUtils.YOLO
    try:
        from ybUtils.YOLO import YOLO as YbYOLO
        obj = YbYOLO(KMODEL_PATH, LABELS, CONF)
        return obj, "ybUtils.YOLO"
    except Exception as e:
        errors.append("ybUtils: %s" % e)

    print("所有 YOLO 封装加载失败:")
    for e in errors:
        print("  ", e)
    return None, "none"


def main():
    yolo, kind = load_yolo()
    if yolo is None:
        print("找不到可用的 YOLO 封装，脚本退出。")
        return

    print("loaded via:", kind)

    sensor = Sensor()
    sensor.reset()
    sensor.set_framesize(width=640, height=480)
    sensor.set_pixformat(Sensor.RGB565)

    display = Display()
    display.init(Display.VIRT, width=640, height=480, to_ide=True)
    MediaManager.init()
    sensor.run()

    clock = time.clock()
    while True:
        clock.tick()
        img = sensor.snapshot()

        boxes = None
        for name in ("detect", "run", "inference", "predict"):
            if hasattr(yolo, name):
                try:
                    boxes = getattr(yolo, name)(img)
                    break
                except Exception as e:
                    print("call %s failed: %s" % (name, e))

        if boxes:
            for b in boxes:
                if isinstance(b, dict):
                    x, y, w, h = b.get("x", 0), b.get("y", 0), b.get("w", 0), b.get("h", 0)
                    cls = int(b.get("class_id", b.get("cls", 0)))
                    conf = b.get("conf", b.get("score", 0))
                elif isinstance(b, (list, tuple)) and len(b) >= 4:
                    x, y, w, h = b[0], b[1], b[2], b[3]
                    cls = int(b[4]) if len(b) > 4 else 0
                    conf = b[5] if len(b) > 5 else 0
                else:
                    rect = getattr(b, "rect", None)
                    if rect:
                        x, y, w, h = rect[0], rect[1], rect[2], rect[3]
                    else:
                        continue
                    cls = int(getattr(b, "classid", 0))
                    conf = getattr(b, "confidence", 0)

                # 过滤接近整屏的大框
                if w > img.width() * 0.92 and h > img.height() * 0.92:
                    continue

                label = LABELS[cls] if 0 <= cls < len(LABELS) else str(cls)
                img.draw_rectangle(int(x), int(y), int(w), int(h), color=(255, 0, 0), thickness=2)
                try:
                    img.draw_string_advanced(int(x) + 2, max(0, int(y) - 18), 16,
                                             "%s %.2f" % (label, conf), color=(255, 255, 0))
                except Exception:
                    img.draw_string(int(x) + 2, max(0, int(y) - 12), label, color=(255, 255, 0))

        display.show_image(img)
        print("fps:", clock.fps())

    sensor.stop()
    display.deinit()
    MediaManager.deinit()


if __name__ == "__main__":
    main()
