import torch
import torchvision.models as models

def load_model(weight_path, num_classes=10):
    model = models.resnet50()

    # Sửa số class tại đây nếu cần
    model.fc = torch.nn.Linear(2048, num_classes)

    state_dict = torch.load(weight_path, map_location="cpu")

    model.load_state_dict(state_dict, strict=False)

    model.eval()
    return model