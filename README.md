# YoloV8 Second Training — Wildlife Detection

YOLOv8n 训练的野生动物检测模型，识别 19 类动物。

## 快速开始

```bash
conda activate yolo
python predict.py
```

结果保存在 `runs/detect/predict/`。

## 模型信息

| 项目 | 内容 |
|---|---|
| 基础模型 | YOLOv8n |
| 数据集 | WildLiFe v1（Roboflow） |
| 类别数 | 19 |
| mAP@0.5 | 0.836 |
| mAP@0.5:0.95 | 0.636 |
| 最佳权重 | `runs/detect/train-2/weights/best.pt` |

## 识别类别

Chimpanzee, Elephant, Fox, Hippopotamous, Horse, Hyena, Kangaroo, Lepord, Lion, Panda, Sheep, Snow lepord, Tiger, Wolf, dog, donkey, peacock, pig, zebra

## 文件结构

```
├── train.py                        # 训练脚本
├── predict.py                      # 推理脚本
├── validation.py                   # 验证脚本
├── data.yaml                       # 数据集配置
├── yolov8n.pt                      # 官方预训练权重
├── dataset/                        # 训练/验证/测试图片
├── runs/detect/train-2/            # 训练结果（指标图、权重）
└── yolov8_v2_log.md                # 详细训练日志
```

## 注意事项

- 新增类别需从 `yolov8n.pt` 重新训练，不可直接 fine-tune
- dog 和 peacock 样本极少，检测效果差，建议补充数据
