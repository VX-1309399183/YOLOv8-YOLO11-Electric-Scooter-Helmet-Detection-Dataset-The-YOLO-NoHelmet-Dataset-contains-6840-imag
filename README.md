# yolo电动车佩戴头盔和未佩戴头盔数据集
有6840张 带标注（yolo格式）

```bash
类别为两种 0为未佩戴头盔，1为佩戴头盔
```

文章所有代码仅供参考！
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5e90b2ce22e0485b814a977c57b1c9fa.png)
yolo电动车佩戴头盔和未佩戴头盔数据集
有6840张 带标注（yolo格式）![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bf6b589fe7674c538bc7cc32da32c92a.png)


类别为两种 0为未佩戴头盔，1为佩戴头盔![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/591a59c793894e4890aed91857721458.png)
电动车佩戴头盔和未佩戴头盔数据集包含6840张图片，并且已经标注为YOLO格式。类别为两种：0表示未佩戴头盔，1表示佩戴头盔。我们可以使用这些数据来训练一个目标检测模型。，我们将使用YOLOv5架构来进行目标检测任务。

以下是详细的步骤和代码示例，帮助你开始使用这个数据集进行训练和评估。

### 项目结构

```
helmet_detection/
├── main.py
├── train.py
├── evaluate.py
├── infer.py
├── visualize.py
├── datasets/
│   ├── helmet_images/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   └── val/
│   │   ├── labels/
│   │   │   ├── train/
│   │   │   └── val/
│   │   ├── train.txt
│   │   └── val.txt
├── best_helmet_model.pt
├── requirements.txt
└── data.yaml
```

### 文件内容

#### requirements.txt
```plaintext
opencv-python==4.5.3.56
torch==1.9.0+cu111
matplotlib
numpy
pandas
albumentations
pyyaml
```

#### data.yaml
假设你的数据集自带 `data.yaml` 文件，其内容应类似于：
```yaml
train: ./datasets/helmet_images/images/train
val: ./datasets/helmet_images/images/val

nc: 2  # 假设有两个类别：未佩戴头盔和佩戴头盔
names: ['no_helmet', 'with_helmet']
```

### 数据准备

1. **确认数据集目录结构**:
    确保你的数据集已经按照以下结构组织好：
    ```
    datasets/
    └── helmet_images/
        ├── images/
        │   ├── train/
        │   └── val/
        ├── labels/
        │   ├── train/
        │   └── val/
        ├── train.txt
        └── val.txt
    ```

2. **检查 `data.yaml` 文件**:
    确认 `data.yaml` 文件中的路径和类别信息正确无误。

### 训练脚本

#### train.py
```python
import torch
from pathlib import Path
from models.experimental import attempt_load
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.datasets import LoadImages
from utils.torch_utils import select_device
from utils.plots import plot_one_box
import matplotlib.pyplot as plt
import cv2
import yaml

# 设置随机种子以保证可重复性
torch.manual_seed(42)

def train():
    # 定义参数
    weights = 'yolov5s.pt'  # 预训练权重文件
    cfg = 'models/yolov5s.yaml'  # 模型配置文件
    data_cfg = 'data.yaml'  # 数据集配置文件
    imgsz = 640  # 图像尺寸
    batch_size = 16  # 批量大小
    epochs = 50  # 训练轮数
    device = ''  # 设备选择（'' 表示自动选择）

    # 选择设备
    device = select_device(device)

    # 加载模型
    model = attempt_load(weights, map_location=device)
    model.nc = 2  # 类别数量
    model.hyp['cls'] *= 1.25  # 调整分类损失权重
    model.hyp['obj'] *= 1.25  # 调整目标损失权重

    # 训练模型
    !python train.py --img {imgsz} --batch {batch_size} --epochs {epochs} --data {data_cfg} --cfg {cfg} --weights {weights} --name helmet_detection --project runs/train

if __name__ == "__main__":
    train()
```

### 评估脚本

#### evaluate.py
```python
import torch
from pathlib import Path
from models.experimental import attempt_load
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.datasets import LoadImages
from utils.torch_utils import select_device
from utils.plots import plot_one_box
import matplotlib.pyplot as plt
import cv2
import yaml

def evaluate():
    # 定义参数
    weights = 'runs/train/helmet_detection/weights/best.pt'  # 最佳权重文件
    data_cfg = 'data.yaml'  # 数据集配置文件
    imgsz = 640  # 图像尺寸
    conf_thres = 0.25  # 置信度阈值
    iou_thres = 0.45  # NMS IoU 阈值
    device = ''  # 设备选择（'' 表示自动选择）

    # 选择设备
    device = select_device(device)

    # 加载模型
    model = attempt_load(weights, map_location=device)
    stride = int(model.stride.max())  # 模型步长
    imgsz = check_img_size(imgsz, s=stride)  # 检查图像尺寸

    # 评估模型
    !python val.py --data {data_cfg} --weights {weights} --img {imgsz} --conf-thres {conf_thres} --iou-thres {iou_thres}

if __name__ == "__main__":
    evaluate()
```

### 推理脚本

#### infer.py
```python
import torch
from pathlib import Path
from models.experimental import attempt_load
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.datasets import LoadImages
from utils.torch_utils import select_device
from utils.plots import plot_one_box
import matplotlib.pyplot as plt
import cv2
import yaml

def detect_and_visualize(image_path):
    # 定义参数
    weights = 'runs/train/helmet_detection/weights/best.pt'  # 最佳权重文件
    conf_thres = 0.25  # 置信度阈值
    iou_thres = 0.45  # NMS IoU 阈值
    imgsz = 640  # 图像尺寸
    device = ''  # 设备选择（'' 表示自动选择）

    # 选择设备
    device = select_device(device)

    # 加载模型
    model = attempt_load(weights, map_location=device)
    stride = int(model.stride.max())  # 模型步长
    imgsz = check_img_size(imgsz, s=stride)  # 检查图像尺寸

    # 加载数据集
    dataset = LoadImages(image_path, img_size=imgsz, stride=stride)

    for path, img, im0s, vid_cap in dataset:
        img = torch.from_numpy(img).to(device)
        img = img.float()  # uint8 to fp32
        img /= 255.0  # 0 - 255 to 0.0 - 1.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Inference
        pred = model(img, augment=False)[0]

        # Apply NMS
        pred = non_max_suppression(pred, conf_thres, iou_thres, classes=None, agnostic=False)

        # Process detections
        for i, det in enumerate(pred):  # detections per image
            p, s, im0, frame = path, '', im0s.copy(), getattr(dataset, 'frame', 0)

            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            if len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()  # detections per class
                    s += f"{n} {model.names[int(c)]}{'s' * (n > 1)}, "  # add to string

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    label = f'{model.names[int(cls)]} {conf:.2f}'
                    plot_one_box(xyxy, im0, label=label, color=(0, 255, 0), line_thickness=2)

            # Show the results
            plt.imshow(cv2.cvtColor(im0, cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.show()

if __name__ == "__main__":
    image_path = 'path/to/your/image.jpg'  # 替换为你的图像路径
    detect_and_visualize(image_path)
```

### 可视化脚本

#### visualize.py
```python
import torch
from pathlib import Path
from models.experimental import attempt_load
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.datasets import LoadImages
from utils.torch_utils import select_device
from utils.plots import plot_one_box
import matplotlib.pyplot as plt
import cv2
import yaml
import random

def visualize_dataset(dataset_path, num_samples=5):
    # 定义参数
    weights = 'runs/train/helmet_detection/weights/best.pt'  # 最佳权重文件
    conf_thres = 0.25  # 置信度阈值
    iou_thres = 0.45  # NMS IoU 阈值
    imgsz = 640  # 图像尺寸
    device = ''  # 设备选择（'' 表示自动选择）

    # 选择设备
    device = select_device(device)

    # 加载模型
    model = attempt_load(weights, map_location=device)
    stride = int(model.stride.max())  # 模型步长
    imgsz = check_img_size(imgsz, s=stride)  # 检查图像尺寸

    # 加载数据集
    with open(dataset_path, 'r') as f:
        lines = f.readlines()
    
    sample_paths = random.sample(lines, num_samples)
    
    for path in sample_paths:
        path = path.strip()
        dataset = LoadImages(path, img_size=imgsz, stride=stride)
        
        for path, img, im0s, vid_cap in dataset:
            img = torch.from_numpy(img).to(device)
            img = img.float()  # uint8 to fp32
            img /= 255.0  # 0 - 255 to 0.0 - 1.0
            if img.ndimension() == 3:
                img = img.unsqueeze(0)

            # Inference
            pred = model(img, augment=False)[0]

            # Apply NMS
            pred = non_max_suppression(pred, conf_thres, iou_thres, classes=None, agnostic=False)

            # Process detections
            for i, det in enumerate(pred):  # detections per image
                p, s, im0, frame = path, '', im0s.copy(), getattr(dataset, 'frame', 0)

                gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
                if len(det):
                    # Rescale boxes from img_size to im0 size
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                    # Print results
                    for c in det[:, -1].unique():
                        n = (det[:, -1] == c).sum()  # detections per class
                        s += f"{n} {model.names[int(c)]}{'s' * (n > 1)}, "  # add to string

                    # Write results
                    for *xyxy, conf, cls in reversed(det):
                        label = f'{model.names[int(cls)]} {conf:.2f}'
                        plot_one_box(xyxy, im0, label=label, color=(0, 255, 0), line_thickness=2)

                # Show the results
                plt.imshow(cv2.cvtColor(im0, cv2.COLOR_BGR2RGB))
                plt.axis('off')
                plt.show()

if __name__ == "__main__":
    dataset_path = 'datasets/helmet_images/val.txt'  # 替换为你的验证集路径
    visualize_dataset(dataset_path)
```

### 运行步骤总结

1. **克隆项目仓库（如果有的话）**:
    ```bash
    git clone https://github.com/yourusername/helmet_detection.git
    cd helmet_detection
    ```

2. **安装依赖项**:
    ```bash
    conda create --name helmet_det_env python=3.8
    conda activate helmet_det_env
    pip install -r requirements.txt
    ```

3. **下载YOLOv5代码**:
    如果你还没有YOLOv5的代码库，可以从GitHub上克隆下来：
    ```bash
    git clone https://github.com/ultralytics/yolov5.git
    cd yolov5
    pip install -r requirements.txt
    ```

4. **准备数据集**:
    - 确保你的数据集已经按照上述结构组织好。
    - 确认 `data.yaml` 文件中的路径和类别信息正确无误。

5. **训练模型**:
    ```bash
    python train.py
    ```

6. **评估模型**:
    ```bash
    python evaluate.py
    ```

7. **运行推理**:
    ```bash
    python infer.py
    ```

8. **可视化数据集**:
    ```bash
    python visualize.py
    ```

### 操作界面

- **选择图片进行检测**: 修改 `infer.py` 中的 `image_path` 变量指向你要检测的图片路径，然后运行 `python infer.py`。
- **批量检测**: 在 `visualize.py` 中设置 `dataset_path` 为你想要可视化的数据集路径，然后运行 `python visualize.py`。

### 详细解释

#### requirements.txt
列出项目所需的所有Python包及其版本。

#### data.yaml
配置数据集路径和类别信息，用于YOLOv5模型训练。

#### train.py
加载预训练的YOLOv5模型并使用自定义数据集进行训练。训练完成后打印训练结果。

#### evaluate.py
加载训练好的YOLOv5模型并对验证集进行评估，打印评估结果。

#### infer.py
对单张图像进行预测并可视化检测结果。

#### visualize.py
对数据集中的一些样本进行预测并可视化检测结果。

希望这些详细的信息和代码能够帮助你顺利实施和优化你的电动车佩戴头盔检测系统。
