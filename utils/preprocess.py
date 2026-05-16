import torch
from torchvision import transforms

def preprocess(image):
    """Tiền xử lý ảnh: resize & chuẩn hóa"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)