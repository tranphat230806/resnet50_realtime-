import streamlit as st
import torch
from PIL import Image
import numpy as np

from model.resnet50_model import load_model
from model.hooks import register_hooks, features
from utils.preprocess import preprocess
from utils.visualize import plot_feature

# Page config
st.set_page_config(
    page_title="ResNet50 Visualization",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling - Premium Dark & Light Mix
st.markdown("""
<style>
    * {
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f5f7fa 0%, #e8ecf1 100%) !important;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: white !important;
    }
    
    [data-testid="stSidebar"] h3, 
    [data-testid="stSidebar"] strong {
        color: white !important;
    }
    
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        padding: 3.5rem 3rem;
        border-radius: 20px;
        margin-bottom: 3rem;
        box-shadow: 
            0 25px 70px rgba(102, 126, 234, 0.35),
            0 0 50px rgba(240, 147, 251, 0.15);
        position: relative;
        overflow: hidden;
    }
    
    .header-container::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: 
            radial-gradient(circle at 20% 50%, rgba(255,255,255,0.15) 0%, transparent 50%),
            radial-gradient(circle at 80% 80%, rgba(255,255,255,0.08) 0%, transparent 50%);
        pointer-events: none;
    }
    
    .header-container h1 {
        margin: 0;
        font-size: 3.2rem;
        font-weight: 900;
        text-shadow: 2px 2px 10px rgba(0,0,0,0.2);
        letter-spacing: -1.5px;
        position: relative;
        z-index: 2;
    }
    
    .header-container p {
        margin: 1rem 0 0 0;
        font-size: 1.15rem;
        opacity: 0.98;
        position: relative;
        z-index: 2;
        font-weight: 400;
        letter-spacing: 0.5px;
    }
    
    .stage-container {
        background: linear-gradient(135deg, #ffffff 0%, #f9fbff 100%);
        border-left: 7px solid #667eea;
        padding: 2.2rem;
        margin: 2rem 0;
        border-radius: 16px;
        box-shadow: 
            0 8px 30px rgba(102, 126, 234, 0.15),
            inset 0 1px 0 rgba(255,255,255,0.9);
        transition: all 0.4s cubic-bezier(0.25, 0.46, 0.45, 0.94);
        position: relative;
    }
    
    .stage-container:hover {
        box-shadow: 
            0 20px 50px rgba(102, 126, 234, 0.2),
            inset 0 1px 0 rgba(255,255,255,0.9);
        transform: translateX(6px) translateY(-3px);
        background: linear-gradient(135deg, #ffffff 0%, #f5f8ff 100%);
        border-left-color: #764ba2;
    }
    
    .stage-title {
        font-size: 1.45rem;
        font-weight: 900;
        color: #667eea;
        margin-bottom: 1rem;
        letter-spacing: -0.5px;
    }
    
    .stage-desc {
        font-size: 1rem;
        color: #555;
        margin: 0.7rem 0;
        line-height: 1.7;
        font-weight: 500;
    }
    
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        padding: 3.5rem 3rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 
            0 35px 90px rgba(102, 126, 234, 0.35),
            0 0 60px rgba(240, 147, 251, 0.15);
        margin: 3rem 0;
        position: relative;
        overflow: hidden;
    }
    
    .prediction-box::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: 
            radial-gradient(circle at 80% 20%, rgba(255,255,255,0.12) 0%, transparent 50%),
            radial-gradient(circle at 20% 80%, rgba(255,255,255,0.08) 0%, transparent 50%);
        pointer-events: none;
    }
    
    .prediction-class {
        font-size: 4rem;
        font-weight: 900;
        margin: 1.5rem 0 1rem;
        text-shadow: 3px 3px 15px rgba(0,0,0,0.3);
        position: relative;
        z-index: 1;
        letter-spacing: -2px;
    }
    
    .confidence-text {
        font-size: 1.35rem;
        opacity: 0.98;
        position: relative;
        z-index: 1;
        font-weight: 400;
        letter-spacing: 0.6px;
    }
    
    .prob-card {
        background: linear-gradient(135deg, #ffffff 0%, #f9fbff 100%);
        padding: 2rem;
        border-radius: 16px;
        margin: 1.2rem 0;
        box-shadow: 
            0 8px 25px rgba(102, 126, 234, 0.12),
            inset 0 1px 0 rgba(255,255,255,0.9);
        border-top: 5px solid #667eea;
        transition: all 0.3s ease;
    }
    
    .prob-card:hover {
        transform: translateY(-6px);
        box-shadow: 
            0 18px 45px rgba(102, 126, 234, 0.18),
            inset 0 1px 0 rgba(255,255,255,0.9);
        border-top-color: #764ba2;
    }
    
    .prob-label {
        font-weight: 900;
        color: #667eea;
        font-size: 1.25rem;
        margin-bottom: 1rem;
        letter-spacing: -0.5px;
    }
    
    .divider {
        margin: 3rem 0;
        height: 3px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.15);
        border-radius: 2px;
    }
    
    .info-box {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.12) 0%, rgba(240, 147, 251, 0.08) 100%);
        border-left: 6px solid #667eea;
        padding: 1.8rem;
        border-radius: 14px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.1);
        line-height: 1.8;
        color: #555;
    }
    
    .feature-shape {
        background: linear-gradient(135deg, #ffffff 0%, #f9fbff 100%);
        padding: 1.2rem;
        border-radius: 12px;
        font-family: 'Monaco', 'Courier New', monospace;
        color: #667eea;
        font-weight: 800;
        font-size: 0.95rem;
        border: 2px solid #667eea;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.15);
        text-align: center;
        letter-spacing: 1px;
    }
    
    /* File uploader */
    [data-testid="stFileUploadDropzone"] {
        border: 3px dashed #667eea !important;
        border-radius: 16px !important;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.08) 0%, rgba(240, 147, 251, 0.05) 100%) !important;
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploadDropzone"]:hover {
        border-color: #764ba2 !important;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(240, 147, 251, 0.1) 100%) !important;
    }
    
    /* Smooth scrolling */
    html {
        scroll-behavior: smooth;
    }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%) !important;
    }
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_resnet_model():
    model = load_model("weights/resnet50_catsdogs.pth", num_classes=2)
    register_hooks(model)
    return model

model = load_resnet_model()

# Header
st.markdown("""
<div class="header-container">
    <h1>🔥 Trực quan hóa ResNet50</h1>
    <p>Xem cách ResNet50 xử lý ảnh qua 9 giai đoạn</p>
</div>
""", unsafe_allow_html=True)

# Sidebar info
with st.sidebar:
    st.markdown("### 📊 Thông tin ResNet50")
    st.write("""
    - **Tầng**: 50 layers
    - **Đầu vào**: 224×224×3
    - **Lớp**: 2 (Mèo/Chó)
    - **Tham số**: ~25M
    - **Kiến trúc**: Residual Blocks
    """)
    
    st.markdown("### 🎯 Quy trình")
    st.write("""
    1. Ảnh đầu vào
    2. Conv 7×7 + MaxPool
    3. Stage 1 (×3)
    4. Stage 2 (×4)
    5. Stage 3 (×6)
    6. Stage 4 (×3)
    7. Global Avg Pool
    8. Phân loại
    """)
    
    st.markdown("### 💡 Mẹo")
    st.write("Upload ảnh mèo hoặc chó rõ ràng để kết quả tốt nhất!")

uploaded_file = st.file_uploader("📸 Tải ảnh (JPG/PNG)", type=["jpg", "png"], label_visibility="visible")

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    # Display input image with better styling
    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        st.markdown('<div style="text-align: center; margin: 1rem 0;"><h3 style="color: #667eea;">📷 Ảnh đầu vào</h3></div>', unsafe_allow_html=True)
        st.image(image, caption="224×224 RGB", use_column_width=True)

    features.clear()
    img_tensor = preprocess(image)
    
    # Model inference
    with torch.no_grad():
        output = model(img_tensor)
    
    probabilities = torch.softmax(output, dim=1)[0]
    pred_class = torch.argmax(probabilities).item()
    confidence = probabilities[pred_class].item()
    
    # Get number of features from GlobalAvgPool 
    if "GlobalAvgPool" in features:
        num_features = features["GlobalAvgPool"].shape[1]
    else:
        num_features = 2048
    
    class_names = ["🐱 Mèo", "🐕 Chó"]
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Pipeline Title
    st.markdown("""
    <div style="text-align: center; margin: 2rem 0;">
        <h2 style="color: #667eea;">🧠 Xử lý ResNet50</h2>
        <p style="font-size: 1.05rem; color: #666;">Ảnh → Conv 7×7 → MaxPool → 4 Stage → Avg Pool → FC → Kết quả</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Pipeline stages - with detailed feature descriptions
    stages = [
        ("Input", "📷 Ảnh gốc", "(1, 3, 224, 224)", None, 
         "**Đặc trưng**: RGB (Màu sắc, kết cấu)\n- 3 kênh R, G, B\n- Thông tin cơ bản"),
        
        ("Conv_7x7", "🔸 Conv 7×7", "64 → (1, 64, 112, 112)", "Conv_7x7", 
         "**Đặc trưng**: Cạnh & kết cấu\n- Cạnh ngang/dọc\n- Gradient màu\n- Mẫu đơn giản"),
        
        ("MaxPool", "🔸 MaxPool 3×3", "(1, 64, 56, 56)", "MaxPool", 
         "**Đặc trưng**: Điểm cạnh quan trọng\n- Giảm kích thước\n- Giữ đặc trưng chính\n- Xóa thừa không gian"),
        
        ("Stage_1", "🟦 Stage 1", "×3, 64ch → 56×56", "Stage_1", 
         "**Đặc trưng**: Nguyên tố cơ bản (64)\n- Tổ hợp cạnh\n- Hình dạng cơ bản\n- Góc & đường"),
        
        ("Stage_2", "🟦 Stage 2", "×4, 128ch → 28×28", "Stage_2", 
         "**Đặc trưng**: Trung cấp (128)\n- Kết cấu lông/tóc\n- Hình dạng tai\n- Đường nét mặt\n- Đặc điểm mắt"),
        
        ("Stage_3", "🟦 Stage 3", "×6, 256ch → 14×14", "Stage_3", 
         "**Đặc trưng**: Bộ phận (256)\n- Khuôn mặt\n- Cấu trúc cơ thể\n- Whiskers, mũi,miệng\n- Mẫu chân"),
        
        ("Stage_4", "🟦 Stage 4", "×3, 512ch → 7×7", "Stage_4", 
         "**Đặc trưng**: Cao cấp (512)\n- Gương mặt đầy đủ\n- Tư thế cơ thể\n- Kiến thức tổng thể\n- Phân biệt Mèo vs Chó"),
        
        ("GlobalAvgPool", "🔹 Global Avg Pool", "(1, 2048, 1, 1)", "GlobalAvgPool", 
         "**Đặc trưng**: Vector 2048 chiều\n- Trung bình toàn bộ 7×7\n- Gộp từ 2048 channels\n- 1 giá trị/channel\n- Đại diện TOÀN BỘ ảnh"),
        
        ("FC", "🎯 Fully Connected", "2048 → 2", None, 
         "**Phân loại**: Quyết định cuối\n- Trọng số: 2048 → 2\n- Xác suất [Mèo, Chó]\n- Softmax normalize\n- Kết quả Mèo hay Chó?"),
    ]
    
    for idx, (stage_name, description, details, feature_key, explanation) in enumerate(stages, 1):
        st.markdown(f"""
        <div class="stage-container">
            <div class="stage-title">{'█' * idx} Bước {idx}: {description}</div>
            <div class="stage-desc">📐 Output: <strong>{details}</strong></div>
            <div class="stage-desc">{explanation}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Display feature map
        if feature_key and feature_key in features:
            f = features[feature_key]
            col_viz, col_info = st.columns([3, 1])
            
            with col_viz:
                fig = plot_feature(f, stage_name)
                st.pyplot(fig, use_container_width=True)
            
            with col_info:
                st.markdown(f'<div class="feature-shape">Kích cỡ<br>{tuple(f.shape)}</div>', unsafe_allow_html=True)
                st.write(f"**Kênh**: {f.shape[1]}")
                st.write(f"**Không gian**: {f.shape[2]}×{f.shape[3]}")
        
        elif stage_name == "Input":
            col_msg, _ = st.columns([3, 1])
            with col_msg:
                st.markdown('<div class="info-box">✓ Sẵn sàng xử lý</div>', unsafe_allow_html=True)
        
        elif stage_name == "FC":
            st.markdown("")
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Final Predictions - Enhanced
    st.markdown("""
    <div style="text-align: center; margin: 3rem 0 2.5rem 0;">
        <h2 style="color: #667eea; font-size: 2.5rem; font-weight: 900;">🎯 Kết Quả Phân Loại</h2>
        <p style="color: #888; font-size: 1.05rem; margin-top: 0.5rem;">Mô hình đã hoàn thành phân tích toàn bộ 9 giai đoạn</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Main prediction box
    st.markdown(f"""
    <div class="prediction-box">
        <div style="font-size: 0.9rem; letter-spacing: 2px; text-transform: uppercase; opacity: 0.9;">Dự đoán của mô hình</div>
        <div class="prediction-class">{class_names[pred_class]}</div>
        <div class="confidence-text">📊 Độ tin cậy: <strong>{confidence*100:.1f}%</strong></div>
        <div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.3); font-size: 0.95rem; opacity: 0.9;">
            Phân tích qua tất cả {num_features} đặc trưng từ GlobalAvgPool
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Detailed probabilities with enhanced styling
    st.markdown("""
    <div style="text-align: center; margin: 2.5rem 0 1.5rem 0;">
        <h3 style="color: #667eea; font-size: 1.6rem;">📊 Chi Tiết Xác Suất</h3>
    </div>
    """, unsafe_allow_html=True)
    
    prob_col1, prob_gap, prob_col2 = st.columns([1, 0.05, 1])
    
    with prob_col1:
        st.markdown('<div style="text-align: center; margin-bottom: 0.5rem;"><strong style="color: #667eea; font-size: 1.1rem;">📈 Xác Suất từng lớp</strong></div>', unsafe_allow_html=True)
        for i, class_name in enumerate(class_names):
            prob = probabilities[i].item()
            bar_pct = int(prob * 100)
            emoji = "🐱" if i == 0 else "🐕"
            
            # Determine color based on prediction
            if i == pred_class:
                bar_color = "✅"
                bg_color = "#e8f0ff"
                border_color = "#667eea"
            else:
                bar_color = "❌"
                bg_color = "#fff5f5"
                border_color = "#ccc"
            
            st.markdown(f"""
            <div class="prob-card" style="background: linear-gradient(135deg, {bg_color} 0%, #f9f9ff 100%); border-color: {border_color};">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.8rem;">
                    <div class="prob-label">{emoji} {class_name.replace('🐱 ', '').replace('🐕 ', '')}</div>
                    <div style="font-size: 1.3rem; font-weight: 900; color: #667eea;">{prob*100:.1f}%</div>
                </div>
                <div style="width: 100%; height: 8px; background: #e0e0e0; border-radius: 10px; overflow: hidden;">
                    <div style="width: {prob*100}%; height: 100%; background: linear-gradient(90deg, #667eea, #764ba2); transition: width 1s ease;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    with prob_col2:
        st.markdown(f"""
        <div class="info-box" style="background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(240, 147, 251, 0.08) 100%); margin-top: 0;">
            <strong style="font-size: 1.15rem; color: #667eea;">🔍 Kết Luận Phân Loại</strong><br><br>
            <div style="margin-top: 1rem; line-height: 1.8;">
                <strong>Kết quả:</strong> {class_names[pred_class]}<br>
                <strong>Độ tin cậy:</strong> {confidence*100:.1f}%<br><br>
                <div style="padding-top: 1rem; border-top: 1px solid rgba(102, 126, 234, 0.3); margin-top: 1rem; font-size: 0.95rem; color: #555;">
                    Mô hình đã phân tích qua toàn bộ {num_features} đặc trưng từ lớp GlobalAvgPool.<br>
                    Dựa trên tất cả thông tin tổng hợp, kết luận con vật trong ảnh là <strong>{class_names[pred_class].replace('🐱 ', '').replace('🐕 ', '')}</strong> với độ tin cậy cao.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
