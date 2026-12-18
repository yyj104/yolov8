# YOLOv8 废弃建筑检测 + K230 端侧部署

面向无人机/巡检场景的三类别目标检测：**人物（person）· 废弃建筑（building）· 墙体裂缝（crack）**。
模型在 PC 端用 YOLOv8n 训练，导出后部署到 YAHBOOM K230 开发板做板端推理。

| 类别 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| person 人物 | 0.914 | 1.000 | **0.995** | 0.652 |
| building 废弃建筑 | 0.879 | 0.813 | **0.911** | 0.604 |
| crack 墙体裂缝 | 0.623 | 0.523 | **0.516** | 0.303 |
| **全部** | **0.806** | **0.778** | **0.807** | **0.519** |

> 验证集 39 张 / 61 个标注框，CPU（i7-1195G7），imgsz=640，单帧推理 82.75 ms（预处理 2.16 + 后处理 2.16）。
> 数字来自 `results/results.csv` 最佳轮（第 27 轮）与 `results/best.pt` 在验证集上的复测，两者一致。

![三类检测效果](results/三类检测效果.png)

![训练曲线](results/训练曲线.png)

---

## 1. 数据集

| 项 | 值 |
|---|---|
| 图像总数 | 415 张（训练 376 / 验证 39） |
| 标注文件 | 410 个（训练 371 / 验证 39） |
| 标注框总数 | 729（训练 112+301+255，验证 10+32+19） |
| 类别 | `0=person` `1=building` `2=crack` |
| 来源 | Pexels 公开素材，人物场景与建筑场景分别采集后统一标注 |
| 目录结构 | YOLO 标准 `images/{train,val}` + `labels/{train,val}` |

数据集原图体积较大，未随仓库提交，按下面的结构放置即可复现：

```
datasets/
├─ images/
│  ├─ train/   *.jpg
│  └─ val/     *.jpg
├─ labels/
│  ├─ train/   *.txt
│  └─ val/     *.txt
└─ dataset.yaml   (复制 configs/dataset.yaml)
```

标注由「自动预标注 + 人工校正」两段完成，预标注脚本见 `src/auto_label.py`；
早期自动框偏大的问题已在实验文档中记录，正式标签均已人工收紧。

## 2. 快速开始

```bash
git clone https://github.com/yyj104/yolov8.git
cd yolov8
pip install -r requirements.txt
```

**训练**（默认超参与实验记录一致：30 轮 / batch 4 / 640 / seed 0 / CPU）

```bash
python src/train.py --data configs/dataset.yaml --epochs 30 --batch 4
```

`src/train.py` 会自动把 `configs/dataset.yaml` 里的相对路径解析成绝对路径，
不需要手动改 yaml，也不会去 `~/datasets` 里乱找。

**单图/批量推理**

```bash
python src/predict.py --source path/to/img.jpg --weights results/best.pt --conf 0.25
```

**视频跟踪**（ByteTrack）

```bash
python src/track_video.py --source path/to/video.mp4 --weights results/best.pt --conf 0.25
```

**从视频抽帧扩充数据**

```bash
python src/extract_frames.py --video raw.mp4 --out datasets/images/raw --every 20
```

**复现验证集指标**

```bash
python -c "from ultralytics import YOLO; YOLO('results/best.pt').val(data='configs/dataset.yaml', split='val', imgsz=640, device='cpu')"
```

## 3. K230 端侧部署

板端提供两条互斥路线，**先看 [`configs/类别顺序对照表.md`](configs/类别顺序对照表.md)**，再按 [`k230/README-K230.md`](k230/README-K230.md) 操作：

| 路线 | 用到的文件 | 特点 |
|---|---|---|
| A. CanMV 独立脚本 | `k230/detect_canmv.py` + `k230/best_canmv.kmodel` | 不改固件、不动 GUI，SD 卡放 `res/` 后运行脚本 |
| B. 嘉楠在线平台部署 | `k230/deploy_det_video.py` + `k230/best_platform.kmodel` + `k230/deploy_config.json` | 脚本从 json 读模型参数，换模型只改配置 |

板端配置：输入 320×320，`conf=0.4`，`nms=0.5`，nncase 2.11.0，模型 7.21 MB（平台版）/ 11.99 MB（CanMV 版）。

## 4. 目录结构

```
yolov8_abandoned_k230/
├─ src/           训练 / 推理 / 跟踪 / 抽帧 / 预标注脚本
├─ configs/       数据集 yaml、类别顺序对照表
├─ results/       best.pt、30 轮原始日志、超参、曲线、混淆矩阵、验证样例
├─ k230/          板端脚本、两个 kmodel、部署配置、部署说明
├─ docs/          实验数据（Word）
├─ requirements.txt
└─ LICENSE (MIT)
```

## 5. 指标溯源（哪份文件对应哪个数字）

仓库里每张表都能追到原始文件，避免“文档与日志不一致”：

| 文档中的数字 | 原始文件 |
|---|---|
| 三类 P / R / mAP | `results/results.csv` 第 27 轮 + `results/best.pt` 复测 |
| 训练超参（30 轮 / batch 4 / lr0 0.01 / seed 0） | `results/args.yaml` |
| 训练耗时、逐轮 mAP 走势 | `results/results.csv`（末轮累计 5046.4 s ≈ 1.40 h） |
| 模型规模 3,133,193 参数 / 8.6 GFLOPs | ultralytics 模型摘要 |
| 板端输入尺寸、阈值、锚点 | `k230/deploy_config.json` |

## 6. 已知限制（如实说明）

1. **裂缝类偏弱**：mAP@0.5 0.516，样本仅 274 框，纹理类目标在 640 输入下细节损失明显；提升方向是切图训练或提高输入分辨率。
2. **板端未做端到端复现**：仓库提供板端脚本与已导出的 kmodel，但本机没有保留板端成功运行的录屏/截图，板上效果需重新上板确认；`detect_canmv.py` 内置了三套固件封装的兼容尝试，加载失败时会打印具体报错。
3. **类别顺序三套并存**：见 `configs/类别顺序对照表.md`，上板前必须核对，否则会出现“房子被标成 person”。
4. **数据集不随仓库分发**：只提供结构与统计，原图需自行准备。
5. **CPU 训练**：30 轮约 1.4 小时，未使用 GPU 加速。

## 7. 相关材料

- 实验数据（Word，与本文档同口径）：`docs/实验数据.docx`
- 仓库地址：https://github.com/yyj104/yolov8
- 在线展示页：整理中，发布后在此更新

> 申报书与工作流说明仍是早期 216 张数据集口径（含已弃用的旧标注），为保证仓库内数字一致，
> 未随本次提交，待按 415 张口径重做后再补入。
