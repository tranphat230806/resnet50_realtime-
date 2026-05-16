# ResNet50 Feature Visualization & Classification

<div align="center">

**Interactive Deep Learning Visualization Tool for Cat vs Dog Classification**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-green.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

[Features](#-features) • [Installation](#-installation) • [Quick Start](#-how-to-run) • [Architecture](#-model-architecture) • [Examples](#-example-usage)

</div>

---

## 🎯 Project Overview

**ResNet50 Feature Visualization** is an interactive web application that provides deep insights into how a ResNet50 neural network processes images through its 9 computational stages. The tool visualizes feature maps at each layer to help understand what the model learns at different abstraction levels.

### Key Highlights

- 🔍 **Real-time Feature Visualization**: See how features evolve through 9 stages of ResNet50
- 📊 **9-Stage Pipeline**: Conv 7×7 → MaxPool → 4 Stages → Global Avg Pool → FC Classification
- 🎨 **Interactive UI**: Beautiful gradient design with Vietnamese language support
- 🚀 **Instant Feedback**: Real-time prediction with confidence scores
- 📈 **2,048 Features**: Visualization of final feature vectors from GlobalAvgPool

---

## 📋 Features

### Core Functionality

✨ **Image Classification**
- Real-time cat vs dog classification
- Confidence score display
- Support for JPG and PNG formats

🧠 **Feature Extraction & Visualization**
- Capture intermediate feature maps using PyTorch forward hooks
- 7 visualization stages (Conv 7×7, MaxPool, Stage 1-4, GlobalAvgPool)
- Channel-wise feature maps with activation heatmaps
- 2,048-dimensional feature vectors with statistical visualization

🎨 **Interactive Dashboard**
- Responsive Streamlit interface
- Multi-stage pipeline overview
- Detailed layer information and feature statistics
- Professional gradient styling with smooth animations

📐 **Image Preprocessing**
- Automatic resize to 224×224 (ResNet50 standard input)
- ImageNet normalization (mean & std)
- RGB color space conversion

---

## 📁 Project Structure

```
.
├── README.md                          # Project documentation
├── app.py                             # Main Streamlit application
├── requirements.txt                   # Python dependencies
│
├── model/                             # Model components
│   ├── __init__.py
│   ├── resnet50_model.py             # Model loading & initialization
│   └── hooks.py                       # PyTorch forward hooks for feature capture
│
├── utils/                             # Utility functions
│   ├── __init__.py
│   ├── preprocess.py                 # Image preprocessing pipeline
│   └── visualize.py                  # Feature map visualization
│
└── weights/                           # Pre-trained model weights
    └── resnet50_catsdogs.pth         # ResNet50 fine-tuned for 2-class classification
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- ~1.5 GB disk space (for model weights)

### Step 1: Clone & Setup

```bash
# Clone the repository
git clone <repository-url>
cd code

# Create virtual environment (recommended)
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python -c "import torch; import streamlit; print('✓ All dependencies installed')"
```

---

## 📦 Requirements

Core dependencies:

```
torch>=2.0.0              # PyTorch deep learning framework
torchvision>=0.15.0       # Computer vision utilities (ResNet50, transforms)
streamlit>=1.28.0         # Web application framework
matplotlib>=3.5.0         # Feature visualization
Pillow>=9.0.0             # Image processing
```

<details>
<summary><b>View detailed requirements.txt</b></summary>

```
torch
torchvision
streamlit
matplotlib
Pillow
```

</details>

---

## 🚀 How to Run

### Quick Start

```bash
# Activate virtual environment first (if using one)
source .venv/bin/activate  # Linux/macOS
# or
.venv\Scripts\activate     # Windows

# Launch the Streamlit app
streamlit run app.py
```

The application will:
1. Load the pre-trained ResNet50 model
2. Register forward hooks on target layers
3. Start the web server (default: http://localhost:8501)
4. Open in your default browser

### Application Usage

1. **Upload Image**: Click the file uploader to select a cat or dog image (JPG/PNG)
2. **View Pipeline**: Scroll through 9 visualization stages
3. **Inspect Features**: See feature maps and activation statistics
4. **Check Results**: View final prediction and confidence score

---

## 🧠 Model Architecture

### ResNet50 Overview

**ResNet50** (Residual Network with 50 layers) is a deep convolutional neural network that uses skip connections to train very deep networks effectively.

#### Model Specifications

| Property | Value |
|----------|-------|
| **Depth** | 50 layers |
| **Input Size** | 224 × 224 × 3 (RGB) |
| **Output Classes** | 2 (Cat / Dog) |
| **Total Parameters** | ~25 Million |
| **Architecture Pattern** | Residual Blocks (Skip Connections) |
| **Pre-training** | ImageNet |

#### Network Stages

```
┌─────────────────────────────────────────────────────────┐
│  INPUT: 224×224×3 (RGB Image)                           │
├─────────────────────────────────────────────────────────┤
│  Conv 7×7 (stride=2) → 64 channels → 112×112           │
├─────────────────────────────────────────────────────────┤
│  MaxPool 3×3 (stride=2) → 64 channels → 56×56          │
├─────────────────────────────────────────────────────────┤
│  Stage 1 (3 blocks) → 64 channels → 56×56              │
├─────────────────────────────────────────────────────────┤
│  Stage 2 (4 blocks) → 128 channels → 28×28             │
├─────────────────────────────────────────────────────────┤
│  Stage 3 (6 blocks) → 256 channels → 14×14             │
├─────────────────────────────────────────────────────────┤
│  Stage 4 (3 blocks) → 512 channels → 7×7               │
├─────────────────────────────────────────────────────────┤
│  GlobalAvgPool → 2048-dim feature vector               │
├─────────────────────────────────────────────────────────┤
│  Fully Connected Layer → 2 logits                       │
├─────────────────────────────────────────────────────────┤
│  Softmax → [P(Cat), P(Dog)]                            │
└─────────────────────────────────────────────────────────┘
```

#### Key Architectural Features

- **Residual Connections**: Skip connections allow gradient flow and enable deeper networks
- **Bottleneck Blocks**: 1×1 → 3×3 → 1×1 convolutions reduce parameters
- **Stride Doubling**: Spatial dimensions halve between stages (56→28→14→7)
- **Channel Growth**: Feature channels increase deeper in network (64→128→256→512)

---

## 🎨 Visualization Pipeline

The application visualizes feature transformations through 9 key stages:

### Stage Descriptions

| # | Stage | Output Shape | Features Captured | Abstraction Level |
|---|-------|--------------|-------------------|-------------------|
| 1 | Input | (1, 3, 224, 224) | RGB channels | Raw pixel data |
| 2 | Conv 7×7 | (1, 64, 112, 112) | Edge & texture | Low-level |
| 3 | MaxPool | (1, 64, 56, 56) | Salient edges | Low-level |
| 4 | Stage 1 | (1, 64, 56, 56) | Basic shapes | Low-level |
| 5 | Stage 2 | (1, 128, 28, 28) | Part shapes & texture | Mid-level |
| 6 | Stage 3 | (1, 256, 14, 14) | Animal body parts | Mid-level |
| 7 | Stage 4 | (1, 512, 7, 7) | High-level features | High-level |
| 8 | GlobalAvgPool | (1, 2048, 1, 1) | Semantic summary | Semantic |
| 9 | FC Layer | (1, 2) | Class logits | Decision |

### Feature Abstraction Pyramid

```
Layer Depth → Feature Abstraction
    ↑
    │
 HIGH  │  [Stage 4]    512 filters → Gaze, Posture, Face Structure
    │  │  [Stage 3]    256 filters → Ears, Whiskers, Snout
    │  │  [Stage 2]    128 filters → Fur Texture, Markings
    │  │  [Stage 1]     64 filters → Shape Primitives
    │  │  [MaxPool]     64 filters → Edge Keypoints
    │  │  [Conv 7×7]    64 filters → Edges & Corners
 LOW   │  [Input]        3 filters → RGB Channels
    │
```

### Visualization Outputs

**For Intermediate Layers** (Conv, MaxPool, Stages 1-4):
- Grid of top channels with activation heatmaps
- Real-time activation magnitudes

**For GlobalAvgPool**:
- Feature activation histogram (top 64 of 2048)
- 2D heatmap of all 2048 features
- Statistical summary

---

## 💡 Example Usage

### Basic Workflow

```python
# 1. User uploads an image via Streamlit UI
# 2. Image is preprocessed (resize, normalize)
# 3. Model processes through all 9 stages
# 4. Forward hooks capture features at each stage
# 5. Features are visualized and displayed
# 6. Prediction with confidence is shown
```

### Expected Output

**Input**: Cat image (224×224×3)

**Processing Pipeline**:
```
📷 Original → 🔸 Conv7×7 → 🔸 MaxPool → 🟦 Stage1 → 🟦 Stage2 
→ 🟦 Stage3 → 🟦 Stage4 → 🔹 GlobalAvgPool → 🎯 FC → Prediction
```

**Output Example**:
```
┌─────────────────────────────────┐
│      Predicted: 🐱 Cat          │
│      Confidence: 94.7%          │
├─────────────────────────────────┤
│ Cat:  94.7% ████████████████   │
│ Dog:   5.3% █                  │
└─────────────────────────────────┘
```

### Sample Commands

```bash
# Run the visualization app
streamlit run app.py

# For production deployment
streamlit run app.py --logger.level=warning --client.showErrorDetails=false

# With custom port
streamlit run app.py --server.port 8502
```

---

## 🛠️ Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **ML Framework** | PyTorch | 2.0+ |
| **Computer Vision** | Torchvision | 0.15+ |
| **Web Framework** | Streamlit | 1.28+ |
| **Visualization** | Matplotlib | 3.5+ |
| **Image Processing** | Pillow (PIL) | 9.0+ |
| **Language** | Python | 3.8+ |

### Architecture Decision Rationale

- **PyTorch**: Dynamic computation graphs, excellent for research & visualization
- **Streamlit**: Rapid prototyping with minimal web dev overhead
- **Matplotlib**: Flexible feature map visualization with custom styling
- **Torchvision**: Standardized ResNet50 & image transformations

---

## 🔮 Future Improvements

### Feature Enhancements

- [ ] **Additional Models**: ViT, EfficientNet, DenseNet visualization
- [ ] **Multi-class Classification**: Extend beyond cat/dog (10+ animal classes)
- [ ] **Attention Mechanism Visualization**: CAM, Grad-CAM, Attention maps
- [ ] **Model Comparison**: Side-by-side feature comparisons between models
- [ ] **Export Features**: Save extracted features to CSV/JSON for analysis

### Performance & UX

- [ ] **Batch Processing**: Process multiple images simultaneously
- [ ] **Image Gallery**: Pre-loaded examples for quick demo
- [ ] **API Endpoint**: REST API for programmatic access
- [ ] **Model Quantization**: Faster inference on edge devices
- [ ] **Mobile Support**: Responsive design for mobile browsers

### Analysis & Insights

- [ ] **Feature Importance Ranking**: Identify most discriminative features
- [ ] **Saliency Maps**: Show which pixels affect predictions
- [ ] **Statistical Analysis**: Feature distribution analysis per class
- [ ] **Misclassification Analysis**: Debug wrong predictions
- [ ] **Similarity Search**: Find similar images in a database

### Data & Training

- [ ] **Fine-tuning UI**: Allow users to fine-tune model on custom data
- [ ] **Dataset Stats**: Show training data distribution
- [ ] **Model Versioning**: Track model iterations and performance
- [ ] **Custom Weight Upload**: Support user-trained model weights

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

### Citation

If you use this project in your research or work, please cite:

```bibtex
@software{resnet50_viz_2024,
  title = {ResNet50 Feature Visualization & Classification},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/resnet50-visualization}
}
```

---

## 📞 Support & Contact

For questions, issues, or suggestions:

- 📧 Open an [GitHub Issue](https://github.com/yourusername/issues)
- 💬 Contact: [your-email@example.com]
- 📚 Check existing documentation in `/docs`

---

## ⭐ Acknowledgments

- ResNet50 architecture by [He et al. (2015)](https://arxiv.org/abs/1512.03385)
- ImageNet pre-trained weights via Torchvision
- Inspired by PyTorch visualization tutorials

---

<div align="center">

**Made with ❤️ for the ML community**

If this project helps your research or learning, please star it! ⭐

</div>

---

# 🇻🇳 Tài Liệu Tiếng Việt

---

## 🎯 Tổng Quan Dự Án

**ResNet50 Feature Visualization** là ứng dụng web tương tác giúp bạn hiểu sâu sắc cách mạng neural ResNet50 xử lý ảnh qua 9 giai đoạn tính toán. Công cụ này trực quan hóa feature maps tại mỗi tầng để giúp bạn hiểu mô hình học điều gì ở các mức trừu tượng khác nhau.

### Điểm Nổi Bật

- 🔍 **Trực Quan Hóa Feature Realtime**: Xem đặc trưng phát triển qua 9 giai đoạn của ResNet50
- 📊 **Pipeline 9 Giai Đoạn**: Conv 7×7 → MaxPool → 4 Stages → Global Avg Pool → FC
- 🎨 **Giao Diện Tương Tác**: Thiết kế gradient đẹp mắt với hỗ trợ tiếng Việt
- 🚀 **Phản Hồi Tức Thì**: Dự đoán realtime với điểm tin cậy
- 📈 **2,048 Đặc Trưng**: Trực quan hóa vector đặc trưng cuối cùng

---

## 📋 Tính Năng

### Chức Năng Cốt Lõi

✨ **Phân Loại Ảnh**
- Phân loại realtime mèo vs chó
- Hiển thị điểm tin cậy
- Hỗ trợ định dạng JPG và PNG

🧠 **Trích Xuất & Trực Quan Hóa Đặc Trưng**
- Bắt feature maps trung gian bằng PyTorch forward hooks
- 7 giai đoạn trực quan hóa (Conv 7×7, MaxPool, Stage 1-4, GlobalAvgPool)
- Feature maps từng channel với bản đồ nhiệt kích hoạt
- Vector 2,048 chiều với trực quan hóa thống kê

🎨 **Dashboard Tương Tác**
- Giao diện Streamlit đáp ứng
- Tổng quan pipeline đa giai đoạn
- Thông tin chi tiết tầng và thống kê đặc trưng
- Thiết kế gradient chuyên nghiệp với hoạt ảnh mượt

📐 **Tiền Xử Lý Ảnh**
- Tự động thay đổi kích thước thành 224×224 (chuẩn ResNet50)
- Chuẩn hóa ImageNet (mean & std)
- Chuyển đổi không gian màu RGB

---

## 📁 Cấu Trúc Dự Án

```
.
├── README.md                          # Tài liệu dự án
├── app.py                             # Ứng dụng Streamlit chính
├── requirements.txt                   # Thư viện Python
│
├── model/                             # Thành phần mô hình
│   ├── __init__.py
│   ├── resnet50_model.py             # Tải & khởi tạo mô hình
│   └── hooks.py                       # PyTorch forward hooks
│
├── utils/                             # Hàm tiện ích
│   ├── __init__.py
│   ├── preprocess.py                 # Pipeline tiền xử lý ảnh
│   └── visualize.py                  # Trực quan hóa feature map
│
└── weights/                           # Trọng số mô hình pre-trained
    └── resnet50_catsdogs.pth         # ResNet50 fine-tune cho 2 lớp
```

---

## ⚙️ Cài Đặt

### Yêu Cầu Hệ Thống

- Python 3.8 trở lên
- pip hoặc conda package manager
- ~1.5 GB dung lượng đĩa (cho trọng số mô hình)

### Bước 1: Clone & Setup

```bash
# Clone repository
git clone <repository-url>
cd code

# Tạo virtual environment (khuyến nghị)
python -m venv .venv

# Kích hoạt virtual environment
# Trên Windows:
.venv\Scripts\activate
# Trên Linux/macOS:
source .venv/bin/activate
```

### Bước 2: Cài Đặt Thư Viện

```bash
pip install -r requirements.txt
```

### Bước 3: Kiểm Tra Cài Đặt

```bash
python -c "import torch; import streamlit; print('✓ Tất cả thư viện đã cài đặt')"
```

---

## 📦 Yêu Cầu Thư Viện

Thư viện cốt lõi:

```
torch>=2.0.0              # Framework deep learning PyTorch
torchvision>=0.15.0       # Tiện ích computer vision (ResNet50, transforms)
streamlit>=1.28.0         # Framework ứng dụng web
matplotlib>=3.5.0         # Trực quan hóa đặc trưng
Pillow>=9.0.0             # Xử lý ảnh
```

---

## 🚀 Cách Chạy

### Khởi Động Nhanh

```bash
# Kích hoạt virtual environment trước (nếu dùng)
source .venv/bin/activate  # Linux/macOS
# hoặc
.venv\Scripts\activate     # Windows

# Khởi chạy ứng dụng Streamlit
streamlit run app.py
```

Ứng dụng sẽ:
1. Tải mô hình ResNet50 pre-trained
2. Đăng ký forward hooks trên các tầng mục tiêu
3. Khởi động web server (mặc định: http://localhost:8501)
4. Mở trong trình duyệt mặc định

### Cách Sử Dụng Ứng Dụng

1. **Tải Ảnh**: Nhấp vào bộ tải tập tin để chọn ảnh mèo hoặc chó (JPG/PNG)
2. **Xem Pipeline**: Cuộn qua 9 giai đoạn trực quan hóa
3. **Kiểm Tra Đặc Trưng**: Xem feature maps và thống kê kích hoạt
4. **Kiểm Tra Kết Quả**: Xem dự đoán cuối cùng và điểm tin cậy

### Lệnh Mẫu

```bash
# Chạy ứng dụng trực quan hóa
streamlit run app.py

# Cho triển khai production
streamlit run app.py --logger.level=warning --client.showErrorDetails=false

# Với cổng tùy chỉnh
streamlit run app.py --server.port 8502
```

---

## 🧠 Kiến Trúc Mô Hình

### Tổng Quan ResNet50

**ResNet50** (Residual Network với 50 tầng) là mạng neural tích chập sâu sử dụng skip connections để huấn luyện các mạng rất sâu một cách hiệu quả.

#### Thông Số Kỹ Thuật

| Thuộc Tính | Giá Trị |
|-----------|---------|
| **Độ Sâu** | 50 tầng |
| **Kích Thước Đầu Vào** | 224 × 224 × 3 (RGB) |
| **Lớp Đầu Ra** | 2 (Mèo / Chó) |
| **Tổng Tham Số** | ~25 Triệu |
| **Mẫu Kiến Trúc** | Residual Blocks (Skip Connections) |
| **Pre-training** | ImageNet |

#### Các Giai Đoạn Mạng

```
┌─────────────────────────────────────────────────────────┐
│  ĐẦU VÀO: 224×224×3 (Ảnh RGB)                          │
├─────────────────────────────────────────────────────────┤
│  Conv 7×7 (stride=2) → 64 channels → 112×112           │
├─────────────────────────────────────────────────────────┤
│  MaxPool 3×3 (stride=2) → 64 channels → 56×56          │
├─────────────────────────────────────────────────────────┤
│  Stage 1 (3 blocks) → 64 channels → 56×56              │
├─────────────────────────────────────────────────────────┤
│  Stage 2 (4 blocks) → 128 channels → 28×28             │
├─────────────────────────────────────────────────────────┤
│  Stage 3 (6 blocks) → 256 channels → 14×14             │
├─────────────────────────────────────────────────────────┤
│  Stage 4 (3 blocks) → 512 channels → 7×7               │
├─────────────────────────────────────────────────────────┤
│  GlobalAvgPool → Vector đặc trưng 2048 chiều           │
├─────────────────────────────────────────────────────────┤
│  Fully Connected Layer → 2 logits                       │
├─────────────────────────────────────────────────────────┤
│  Softmax → [P(Mèo), P(Chó)]                            │
└─────────────────────────────────────────────────────────┘
```

#### Các Tính Năng Kiến Trúc Chính

- **Residual Connections**: Skip connections cho phép gradient flow và mạng sâu hơn
- **Bottleneck Blocks**: Phép tích chập 1×1 → 3×3 → 1×1 giảm tham số
- **Stride Doubling**: Kích thước không gian giảm đôi giữa các giai đoạn (56→28→14→7)
- **Channel Growth**: Channels tăng khi đi sâu vào mạng (64→128→256→512)

---

## 🎨 Pipeline Trực Quan Hóa

Ứng dụng trực quan hóa chuyển đổi đặc trưng qua 9 giai đoạn chính:

### Mô Tả Các Giai Đoạn

| # | Giai Đoạn | Kích Thước Đầu Ra | Đặc Trưng Bắt Được | Mức Trừu Tượng |
|---|----------|-------------------|-------------------|----------------|
| 1 | Đầu Vào | (1, 3, 224, 224) | Kênh RGB | Dữ liệu pixel thô |
| 2 | Conv 7×7 | (1, 64, 112, 112) | Cạnh & kết cấu | Cấp thấp |
| 3 | MaxPool | (1, 64, 56, 56) | Cạnh nổi bật | Cấp thấp |
| 4 | Stage 1 | (1, 64, 56, 56) | Hình dạng cơ bản | Cấp thấp |
| 5 | Stage 2 | (1, 128, 28, 28) | Hình dạng bộ phận & kết cấu | Cấp trung bình |
| 6 | Stage 3 | (1, 256, 14, 14) | Bộ phận động vật | Cấp trung bình |
| 7 | Stage 4 | (1, 512, 7, 7) | Đặc trưng cấp cao | Cấp cao |
| 8 | GlobalAvgPool | (1, 2048, 1, 1) | Tóm tắt ngữ nghĩa | Ngữ nghĩa |
| 9 | FC Layer | (1, 2) | Logits phân loại | Quyết định |

### Tháp Trừu Tượng Đặc Trưng

```
Độ Sâu Tầng → Trừu Tượng Đặc Trưng
    ↑
    │
 CAO  │  [Stage 4]    512 filters → Ánh mắt, Tư thế, Khuôn mặt
    │  │  [Stage 3]    256 filters → Tai, Râu, Mõm
    │  │  [Stage 2]    128 filters → Kết cấu lông, Dấu hiệu
    │  │  [Stage 1]     64 filters → Nguyên tố hình dạng
    │  │  [MaxPool]     64 filters → Điểm cạnh chính
    │  │  [Conv 7×7]    64 filters → Cạnh & Góc
 THẤP │  [Đầu Vào]      3 filters → Kênh RGB
    │
```

### Đầu Ra Trực Quan Hóa

**Cho Các Tầng Trung Gian** (Conv, MaxPool, Stages 1-4):
- Lưới các kênh hàng đầu với bản đồ nhiệt kích hoạt
- Độ lớn kích hoạt realtime

**Cho GlobalAvgPool**:
- Biểu đồ cột kích hoạt đặc trưng (64 của 2048 hàng đầu)
- Bản đồ nhiệt 2D tất cả 2048 đặc trưng
- Tóm tắt thống kê

---

## 💡 Ví Dụ Sử Dụng

### Quy Trình Cơ Bản

```python
# 1. Người dùng tải ảnh qua giao diện Streamlit
# 2. Ảnh được tiền xử lý (resize, chuẩn hóa)
# 3. Mô hình xử lý qua tất cả 9 giai đoạn
# 4. Forward hooks bắt đặc trưng tại mỗi giai đoạn
# 5. Đặc trưng được trực quan hóa và hiển thị
# 6. Dự đoán với điểm tin cậy được hiển thị
```

### Đầu Ra Mong Đợi

**Đầu Vào**: Ảnh mèo (224×224×3)

**Pipeline Xử Lý**:
```
📷 Original → 🔸 Conv7×7 → 🔸 MaxPool → 🟦 Stage1 → 🟦 Stage2 
→ 🟦 Stage3 → 🟦 Stage4 → 🔹 GlobalAvgPool → 🎯 FC → Dự đoán
```

**Ví Dụ Đầu Ra**:
```
┌─────────────────────────────────┐
│      Dự Đoán: 🐱 Mèo            │
│      Độ Tin Cậy: 94.7%          │
├─────────────────────────────────┤
│ Mèo:  94.7% ████████████████   │
│ Chó:   5.3% █                  │
└─────────────────────────────────┘
```

### Lệnh Mẫu

```bash
# Chạy ứng dụng trực quan hóa
streamlit run app.py

# Cho triển khai production
streamlit run app.py --logger.level=warning --client.showErrorDetails=false

# Với cổng tùy chỉnh
streamlit run app.py --server.port 8502
```

---

## 🛠️ Tech Stack

| Thành Phần | Công Nghệ | Phiên Bản |
|-----------|----------|---------|
| **Framework ML** | PyTorch | 2.0+ |
| **Computer Vision** | Torchvision | 0.15+ |
| **Framework Web** | Streamlit | 1.28+ |
| **Trực Quan Hóa** | Matplotlib | 3.5+ |
| **Xử Lý Ảnh** | Pillow (PIL) | 9.0+ |
| **Ngôn Ngữ** | Python | 3.8+ |

### Lý Do Chọn Công Nghệ

- **PyTorch**: Biểu đồ tính toán động, tuyệt vời cho nghiên cứu & trực quan hóa
- **Streamlit**: Tạo nguyên mẫu nhanh chóng với chi phí phát triển web tối thiểu
- **Matplotlib**: Trực quan hóa feature map linh hoạt với kiểu tùy chỉnh
- **Torchvision**: ResNet50 tiêu chuẩn & chuyển đổi ảnh

---

## 🔮 Cải Tiến Tương Lai

### Cải Tiến Tính Năng

- [ ] **Mô Hình Bổ Sung**: Trực quan hóa ViT, EfficientNet, DenseNet
- [ ] **Phân Loại Đa Lớp**: Mở rộng vượt quá mèo/chó (10+ lớp động vật)
- [ ] **Trực Quan Hóa Cơ Chế Attention**: CAM, Grad-CAM, Attention maps
- [ ] **So Sánh Mô Hình**: So sánh đặc trưng cạnh nhau giữa các mô hình
- [ ] **Xuất Đặc Trưng**: Lưu đặc trưng trích xuất thành CSV/JSON

### Hiệu Suất & UX

- [ ] **Xử Lý Hàng Loạt**: Xử lý nhiều ảnh đồng thời
- [ ] **Thư Viện Ảnh**: Các ví dụ được tải trước cho demo nhanh
- [ ] **API Endpoint**: API REST để truy cập theo chương trình
- [ ] **Lượng Tử Hóa Mô Hình**: Suy luận nhanh hơn trên thiết bị biên
- [ ] **Hỗ Trợ Di Động**: Thiết kế đáp ứng cho trình duyệt di động

### Phân Tích & Insights

- [ ] **Xếp Hạng Tầm Quan Trọng Đặc Trưng**: Xác định đặc trưng phân biệt nhất
- [ ] **Bản Đồ Salience**: Hiển thị pixel nào ảnh hưởng đến dự đoán
- [ ] **Phân Tích Thống Kê**: Phân tích phân bố đặc trưng trên mỗi lớp
- [ ] **Phân Tích Sai Phân Loại**: Debug dự đoán sai
- [ ] **Tìm Kiếm Tương Tự**: Tìm ảnh tương tự trong cơ sở dữ liệu

### Dữ Liệu & Huấn Luyện

- [ ] **Giao Diện Fine-tune**: Cho phép người dùng fine-tune mô hình trên dữ liệu tùy chỉnh
- [ ] **Thống Kê Tập Dữ Liệu**: Hiển thị phân bố dữ liệu huấn luyện
- [ ] **Phiên Bản Mô Hình**: Theo dõi lặp lại mô hình và hiệu suất
- [ ] **Tải Trọng Số Tùy Chỉnh**: Hỗ trợ trọng số mô hình được huấn luyện của người dùng

---

## 📄 Giấy Phép

Dự án này được cấp phép theo **MIT License** - xem tệp [LICENSE](LICENSE) để biết chi tiết.

### Trích Dẫn

Nếu bạn sử dụng dự án này trong nghiên cứu hoặc công việc, vui lòng trích dẫn:

```bibtex
@software{resnet50_viz_2024,
  title = {ResNet50 Feature Visualization & Classification},
  author = {Tên Của Bạn},
  year = {2024},
  url = {https://github.com/yourusername/resnet50-visualization}
}
```

---

## 📞 Hỗ Trợ & Liên Hệ

Nếu có câu hỏi, vấn đề hoặc đề xuất:

- 📧 Mở một [GitHub Issue](https://github.com/yourusername/issues)
- 💬 Liên Hệ: [your-email@example.com]
- 📚 Kiểm tra tài liệu hiện có trong `/docs`

---

## ⭐ Lời Cảm Ơn

- Kiến trúc ResNet50 của [He et al. (2015)](https://arxiv.org/abs/1512.03385)
- Trọng số pre-trained ImageNet thông qua Torchvision
- Được truyền cảm hứng bởi các hướng dẫn trực quan hóa PyTorch

---

<div align="center">

**Được tạo ra với ❤️ cho cộng đồng ML**

Nếu dự án này giúp ích cho nghiên cứu hoặc học tập của bạn, vui lòng star nó! ⭐

</div>
