织物缺陷目标检测数据集

2.4k张高质量图像（.jpg格式，包含数据增强处理）
- **目标类别（共4类 | nc=4）：
- **Hole**：孔
- **Knot**：结
- **Line**：线条（或线纹）


---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d3458d464fc34f9587eb4700dc9995e1.png)

### 📊 数据集信息总表
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c312a0d6d7e444a6ada9441c13f1d7e4.png)


| 项目 | 描述 |
|------|------|
| **数据集名称** | 织物缺陷目标检测数据集（Fabric Defect Detection Dataset, 4-Class） |
| **任务类型** | 目标检测（Object Detection） |
| **图像总数** | **2,400 张**（高质量 .jpg 图像） |
| **数据预处理** | ✅ 已包含数据增强（如旋转、亮度调整、裁剪等） |
| **标注格式** | YOLO TXT 格式（每张图对应一个 `.txt` 文件，含归一化边界框） |
| **类别数量（nc）** | 4 |
| **应用场景** | 纺织工业自动化质检、智能验布系统、AI视觉缺陷筛查 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/61efe072e5d740419e8606d88be7a263.png)

### 🏷️ 缺陷类别定义

| 类别 ID | 英文名 | 中文名 | 典型特征 |
|--------|--------|--------|----------|
| 0 | Hole | 孔 | 织物上的穿孔、破洞或缺失区域 |
| 1 | Knot | 结 | 纱线打结、硬结或局部凸起 |
| 2 | Line | 线条（线纹） | 异常经/纬线、条痕、拉丝或连续性纹理异常 |
| 3 | Stain | 污渍 | 油渍、水渍、染色不均或其他外来污染痕迹 |

> ✅ 所有标注均已按 YOLO 格式归一化：  
> 每行格式为 `class_id center_x center_y width height`（值范围 [0, 1]）

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/542a795d14fb49999dc7f748ffa098df.png)


该数据集结构清晰、标注规范，可直接用于 **YOLOv5 / YOLOv8 / MMDetection** 等主流目标检测框架的训练与部署。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/feecc99297a74c42bb69686ba767fd6e.png)
以下文字及代码仅供参考

---

## 📁 一、推荐项目结构

```bash
fabric_defect_4class/
├── dataset.yaml                # 数据集配置文件
├── train.py                    # 主训练脚本
├── predict_demo.py             # 推理演示
├── export_model.py             # 模型导出脚本
└── data/
    ├── images/
    │   ├── train/              # 约 1920 张（80%）
    │   ├── val/                # 约 240 张（10%）
    │   └── test/               # 约 240 张（10%）
    └── labels/
        ├── train/              # 对应 .txt 标注（YOLO格式）
        ├── val/
        └── test/
```

> 💡 若尚未划分数据集，请先按 **8:1:1** 比例划分图像和标签。

---

## 📄 二、数据集配置文件 `dataset.yaml`

```yaml
# dataset.yaml
path: ./data
train: images/train
val: images/val
test: images/test

nc: 4
names: ['hole', 'knot', 'line', 'stain']
```

---

## 🚀 三、详细训练代码 `train.py`

```python
# train.py
from ultralytics import YOLO
import torch

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 选择基础模型（平衡速度与精度）
    model_name = "yolov8s.pt"       # 推荐：速度快，适合织物缺陷
    # 可选：yolov8n.pt（更快）、yolov8m.pt（更高精度）

    project_name = "fabric_defect_4class"

    # 加载预训练模型
    model = YOLO(model_name)

    # 开始训练
    results = model.train(
        data='dataset.yaml',
        epochs=100,                 # 织物缺陷较清晰，100 轮通常收敛
        imgsz=640,                  # 建议 640；若缺陷极小可试 1024
        batch=32,                   # 根据 GPU 显存调整（640 分辨率下 32G 显存可设 64）
        name=project_name,
        device=device,
        patience=25,                # 验证集 mAP 不升则早停
        save=True,
        plots=True,                 # 自动生成 PR 曲线、混淆矩阵、样本可视化
        exist_ok=False,
        workers=8,
        optimizer='AdamW',
        lr0=0.01,
        lrf=0.01,

        # 数据增强（提升对纹理、光照、尺度变化的鲁棒性）
        augment=True,
        hsv_h=0.02,                 # 色调扰动（应对污渍颜色变化）
        hsv_s=0.7,
        hsv_v=0.5,
        degrees=10.0,               # ±10° 旋转（模拟布料摆放角度）
        translate=0.1,
        scale=0.4,                  # 缩放增强
        flipud=0.0,                 # 不上下翻转（织物方向通常固定）
        fliplr=0.5,                 # 左右翻转安全
        mosaic=1.0,                 # Mosaic 增强（显著提升小缺陷如孔、结的检出率）
        mixup=0.1,
        copy_paste=0.2              # Copy-Paste 增强（对稀疏缺陷有效）
    )

    # 在测试集评估最终性能
    metrics = model.val(data='dataset.yaml', split='test')
    print("\n✅ 织物缺陷检测（4类）测试集结果:")
    print(f"  mAP@0.5:         {metrics.box.map50:.5f}")
    print(f"  mAP@0.5:0.95:    {metrics.box.map:.5f}")
    print(f"  Precision:       {metrics.box.mp:.5f}")
    print(f"  Recall:          {metrics.box.mr:.5f}")

if __name__ == '__main__':
    main()
```

运行命令：
```bash
python train.py
```

---

## 🔍 四、推理演示 `predict_demo.py`

```python
# predict_demo.py
from ultralytics import YOLO

model = YOLO('runs/detect/fabric_defect_4class/weights/best.pt')

results = model.predict(
    source='fabric_sample.jpg',
    conf=0.25,          # 降低阈值以提高召回（避免漏检小孔或细线）
    iou=0.45,
    save=True,
    show=True,
    line_width=2,
    font_size=12
)

# 打印检测结果
class_names = ['Hole', 'Knot', 'Line', 'Stain']

for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 处缺陷")
    for box in boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        print(f"  → {class_names[cls_id]} (置信度: {conf:.3f})")
```

---

## 📤 五、模型导出（用于工业部署）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/fabric_defect_4class/weights/best.pt')

# 导出为 ONNX（通用格式）
model.export(format='onnx', imgsz=640, simplify=True)

# 导出为 TensorRT（NVIDIA GPU / Jetson 边缘设备）
model.export(format='engine', imgsz=640, half=True, device=0)

# 导出为 OpenVINO（Intel CPU）
model.export(format='openvino', imgsz=640)
```

---

## ⚙️ 六、训练优化建议

| 挑战 | 解决方案 |
|------|----------|
| **小目标（如小孔、细线）** | 启用 `mosaic=1.0` + `copy_paste=0.2`，必要时使用 `imgsz=1024` |
| **类别不平衡** | 若某类样本极少（如 `knot`），可在划分数据时过采样，或增加其在训练中的权重（YOLOv8 自动处理部分不平衡） |
| **织物背景干扰** | 增强 HSV 和 仿射变换，提升模型对复杂纹理的鲁棒性 |
| **实时验布需求** | 使用 `yolov8n/s` + TensorRT，在 Jetson Orin 上可达 100+ FPS |

---


