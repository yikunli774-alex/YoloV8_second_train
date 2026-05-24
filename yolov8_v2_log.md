# YoloV8 Second Training 项目日志

**项目名称：** YoloV8_second_training  
**数据集：** WildLiFe v1（Roboflow，19 类野生动物）  
**模型：** YOLOv8n  
**训练硬件：** vast.ai RTX 3090（迁移上云，原因见下）  
**推理硬件：** MacBook M3, 18GB Unified Memory  
**训练环境：** vast.ai Docker（PyTorch 镜像）

---

## 环境配置

参考 [YoloV8_self_tracking 日志](../YoloV8_self_tracking/wildlife_yolov8_log.md) 中的环境配置步骤。

---

## 数据集准备

### 数据集来源

- **来源：** [Roboflow Universe - WildLiFe v1](https://universe.roboflow.com/wildlife-3zkwg/wildlife-w1gv3/dataset/1)，License: CC BY 4.0
- **类别数：** 19 类
- **类别：** Chimpanzee, Elephant, Fox, Hippopotamous, Horse, Hyena, Kangaroo, Lepord, Lion, Panda, Sheep, Snow lepord, Tiger, Wolf, dog, donkey, peacock, pig, zebra

### 样本分布（验证集）

| 类别 | 样本数 | 备注 |
|---|---|---|
| Lion | 147 | 最多 |
| Sheep | 86 | |
| Kangaroo | 74 | |
| dog | 10 | 严重不足，性能极差 |
| peacock | 5 | 最少 |
| 其余各类 | ~28–46 | |

### data.yaml 配置

路径已配置为本项目目录，`nc=19`，类别名见上表。

---

## 训练平台迁移：本地 → vast.ai

### 问题：本地训练内存爆炸

**现象：** batch=16 时本地内存占用飙到 42GB（实际只有 18GB），系统大量使用 swap，训练速度极慢，每个 epoch 需要 20~50 秒。

**根本原因：** M3 的 CPU 和 GPU 共享统一内存，batch=16 时模型权重 + 激活值 + 梯度远超 18GB，溢出到硬盘 swap，触发大量低速 I/O（对应 CS 354 memory hierarchy：RAM 满 → 换到硬盘，速度差距极大）。

**解决：** 迁移到 vast.ai 云端 GPU，租用 RTX 3090（24GB 专用 VRAM，$0.181/hr）。

### vast.ai 使用流程

1. 注册并充值 $5（信用卡，按秒计费）
2. 选实例：RTX 3090，On-demand，Template 选 PyTorch (Vast)
3. 通过 Jupyter terminal 操作（未配置 SSH key）
4. 在远程实例里直接用 Roboflow API 拉数据集：
   ```bash
   pip install roboflow
   python3 << 'EOF'
   from roboflow import Roboflow
   rf = Roboflow(api_key="API_KEY")
   project = rf.workspace("wildlife-3zkwg").project("wildlife-w1gv3")
   version = project.version(1)
   dataset = version.download("yolov8")
   EOF
   ```
5. 训练完打包下载：
   ```bash
   tar -czf results.tar.gz runs/
   ```
6. 在 Jupyter 文件树下载 `results.tar.gz`
7. **训练完立即删除实例**（不只是停止），彻底停止计费

### 云端 vs 本地速度对比

| | 本地 M3 | vast.ai RTX 3090 |
|---|---|---|
| 每 epoch 耗时 | 20~50s | ~3~4s |
| 100 epoch 总时间 | >1小时（未跑完） | ~7分钟 |
| 内存限制 | 18GB 共享 | 24GB 专用 VRAM |
| 费用 | 电费 | ~$0.02/次训练 |

---

## 踩坑记录

### 坑 1：data.yaml 路径写错，训练静默失败

**现象：** 训练正常跑完，`weights/` 文件夹为空，没有 `best.pt`。

**原因：** 第一次训练时 data.yaml 路径写的是 `/workspace/wildlife-w1gv3-1/data.yaml`，但数据集实际在 `/workspace/WildLiFe-1/`，路径不对但 YOLOv8 没有明显报错。

**解决：** 用正确路径重新训练：
```python
model.train(data='/workspace/WildLiFe-1/data.yaml', ...)
```

**教训：** 训练前先 `find /workspace -name "data.yaml"` 确认路径。

### 坑 2：训练结果保存在数据集目录下而非 workspace 根目录

**现象：** `ls /workspace/runs/` 找不到结果，打包的 tar 是空的。

**原因：** 训练脚本是在 `/workspace/WildLiFe-1/` 目录下启动的，YOLOv8 默认把 `runs/` 保存在当前工作目录，所以结果在 `/workspace/WildLiFe-1/runs/`。

**解决：** 打包时指定正确路径：
```bash
cd /workspace/WildLiFe-1
tar -czf results.tar.gz runs/
```

---

## 模型训练

### 训练配置（train-2）

| 参数 | 值 |
|---|---|
| model | yolov8n.pt |
| epochs | 100 |
| batch | 16 |
| imgsz | 640 |
| optimizer | auto |
| lr0 | 0.01 |
| lrf | 0.01 |
| augment | mosaic=1.0, fliplr=0.5, hsv, randaugment |
| amp | true |
| close_mosaic | 最后 10 epoch 关闭 mosaic |

### 训练脚本

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="/workspace/WildLiFe-1/data.yaml",
    epochs=100,
    batch=16,
    imgsz=640,
)
```

### 训练结果

| 指标 | 数值 |
|---|---|
| mAP@0.5（全类均值） | **0.836** |
| mAP@0.5:0.95（全类均值） | **0.636** |
| 最佳 F1 | **0.78**（置信度阈值 0.409） |
| 最佳 mAP@0.5 所在 epoch | 97（0.842） |

### 各类 mAP@0.5

| 类别 | mAP@0.5 |
|---|---|
| zebra | 0.995 |
| donkey | 0.995 |
| Tiger | 0.974 |
| Horse | 0.973 |
| Elephant | 0.945 |
| Panda | 0.935 |
| Hyena | 0.920 |
| peacock | 0.900 |
| Lion | 0.899 |
| Wolf | 0.884 |
| Hippopotamous | 0.863 |
| Snow lepord | 0.862 |
| Kangaroo | 0.858 |
| Fox | 0.835 |
| Chimpanzee | 0.797 |
| pig | 0.764 |
| Sheep | 0.758 |
| Lepord | 0.618 |
| **dog** | **0.100** ← 样本严重不足 |

### 主要混淆问题

- **Leopard → Kangaroo**：44% 误判（最严重）
- **Chimpanzee**：正确率仅 67%
- **Snow leopard**：部分误判为 Sheep

---

## 推理测试

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train-2/weights/best.pt")
model.predict(source="test_pic_1.jpg", conf=0.5, iou=0.1, save=True, show=True)
```

- 置信度阈值 `conf=0.5`（略高于 F1 最优点 0.409，减少误检）
- `iou=0.1` 较低，适合目标不重叠的场景

预测结果保存在 `runs/detect/predict/`。

### 问题：多目标图片只框出一个

**现象：** 图片里有两只动物，但模型只输出一个框。

**原因一（NMS）：** 两个目标靠得太近，框的 IoU 超过阈值，NMS 把其中一个框当成重复检测删掉了。调低 `iou` 参数可缓解：
```python
model.predict(..., iou=0.1)
```

**原因二（数据集标注问题）：** 检查训练集发现部分图片有多只动物但只标了一个框，模型学到的就是"这种情况出一个框"。调参无法根本解决，需要补充正确标注的数据。

---

## 模型权重

| 文件 | 说明 |
|---|---|
| `runs/detect/train-2/weights/best.pt` | 验证集最佳权重（**推荐使用**） |
| `runs/detect/train-2/weights/last.pt` | 最后一个 epoch 的权重 |

---

## 改进建议

- **dog / peacock**：补充训练数据，当前样本数过少（10 / 5 张）
- **Leopard**：与 Kangaroo 混淆严重，考虑增加负样本或 hard example mining
- **数据集标注质量**：筛查多目标图片的漏标问题，在 Roboflow 上补充标注
- 可尝试 `yolov8s.pt`（small）替换 `yolov8n.pt` 以提升上限
- 下次使用 vast.ai 建议配置 SSH key，方便用 `scp` 传文件

---

## 注意事项

- `predict.py` 中的权重路径为 `runs/detect/train-2/weights/best.pt`
- **新增类别时**不能直接 fine-tune，需从官方预训练权重 `yolov8n.pt` 重新开始
- **合并数据集**时必须统一 class ID
- 推理置信度建议参考 F1 curve，最优点约为 0.41
- vast.ai 训练完务必**删除实例**（不只是 stop），否则存储费持续计费
