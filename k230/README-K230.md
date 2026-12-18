# K230 板端部署说明

硬件：YAHBOOM K230 视觉模块（外壳标识 H-Motion2，固件为亚博 K230 GUI 2.0）
工具：CanMV IDE K230（`D:\canmmv\bin\canmvide.exe` 本机已装）；模型转换用 nncase 2.11.0

> 上板前请先读 [`../configs/类别顺序对照表.md`](../configs/类别顺序对照表.md)。
> 本文所有操作都不需要刷写固件、不修改现有 GUI 系统。

---

## 路线 A：CanMV 独立脚本（推荐，风险最小）

**用到的文件**

- `detect_canmv.py` —— 检测脚本（320×320 输入，`conf=0.35`，`nms=0.45`）
- `best_canmv.kmodel` —— 11.99 MB

**SD 卡目录结构**

```
SD 卡根目录/
└─ res/
   ├─ best.kmodel          ← 把 best_canmv.kmodel 改名成 best.kmodel 放这里
   └─ (可选) 其它资源
```

脚本里 `KMODEL_PATH = "/sdcard/res/best.kmodel"`，路径必须一致。

**运行**

1. 板子插卡上电，用 Type-C 连电脑，CanMV IDE 连接对应 COM 口；
2. 打开 `detect_canmv.py`，点运行；
3. 串口会先打印 `loaded via: xxx`，说明命中哪套固件封装：
   - `libs.YOLO.YOLOv8` → CanMV 标准固件
   - `libs.YOLO.YOLO` → 亚博封装
   - `ybUtils.YOLO` → 亚博旧封装
4. 若三种都失败，串口会打印三条具体异常，把这三行发出来即可定位是固件不支持还是脚本 API 不匹配。

**脚本设计的兼容点**（对应早期调试踩过的坑）

- 依次 try 三套封装，而不是硬依赖某一种；
- 输入固定 320×320，与 kmodel 的输入一致，避免 resize 造成的框偏移；
- 关闭 IDE 回传显示（`Display.VIRT` + `to_ide`）时性能更好，但排错阶段建议开着。

## 路线 B：嘉楠在线平台部署

**用到的文件**

- `deploy_det_video.py` —— 平台示例脚本（从 json 读取模型参数）
- `best_platform.kmodel` —— 7.21 MB，`model_type = AnchorBaseDet`
- `deploy_config.json` —— 类别、锚点、阈值、输入尺寸

**SD 卡目录结构**

```
SD 卡根目录/
└─ mp_deployment_source/
   ├─ deploy_config.json
   └─ best_AnchorBaseDet_can2_5_s_20261126164743.kmodel
```

脚本里 `root_path = "/sdcard/mp_deployment_source/mp_deployment_source/"`，
**实际使用时按你的目录层级改成一层**（脚本自带的是官方示例路径，多了一层嵌套）。

**配置关键值**

| 字段 | 值 |
|---|---|
| `img_size` / `inference_width,height` | 320 × 320 |
| `confidence_threshold` | 0.4 |
| `nms_threshold` | 0.5 |
| `categories` | `["building","person","crack"]` |
| `nncase_version` | 2.11.0 |
| `nms_option` | false |

**换模型只改一处**：`deploy_config.json` 里的 `kmodel_path`，脚本不用动。

---

## 两条路线的差别

| | 路线 A（CanMV） | 路线 B（平台） |
|---|---|---|
| 是否需要改固件 | 否 | 否 |
| 是否需要联网/账号 | 否 | 训练与导出时需要 |
| 换模型成本 | 换 kmodel 文件 | 换 kmodel + 改 json |
| 已知风险 | 三套封装 API 不一定都支持 | `root_path` 层级易写错 |
| 类别顺序 | `building, crack, person` | `building, person, crack` |

## 已知未验证项（请勿当成已成功）

- 本机保留了从 `detect.py` 到 `detect_v10.py` 的十次脚本迭代，但**没有留下板端成功运行的录屏或屏幕截图**。
- 因此本文只保证"文件齐全、路径说明准确、脚本对三种固件封装做了兼容兜底"，不保证在具体某块板子上一次点亮。
- 上板后若检测框位置整体偏移，优先检查：① 输入尺寸是否 320；② kmodel 是否与脚本配套（A 路配 `best_canmv.kmodel`，B 路配 `best_platform.kmodel`）；③ 类别数组顺序。

## 模型转换（如需重训后重新导出）

本机已有的离线链路，不依赖在线平台：

1. `best.pt` → ONNX（`yolo export model=best.pt format=onnx imgsz=320 opset=12`）
2. ONNX → kmodel（nncase 2.11.0，可用 `D:\en\nncase-studio-win\...\Nncase.Studio.exe` 图形界面，或 `nncase` Python 包脚本化）
3. 量化校准集用验证集 39 张即可，产出 kmodel 后放到 SD 卡对应目录。

注意：ONNX 导出后类别顺序就是训练时的 `0=person 1=building 2=crack`，而平台配置里写的是另一套顺序，
**这一层映射必须人工核对**，工具不会替你改。
