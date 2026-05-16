import torch

features = {}

def get_hook(name):
    def hook(model, input, output):
        features[name] = output.detach()
    return hook

def register_hooks(model):
    """Đăng ký hook cho từng tầng ResNet50"""
    model.conv1.register_forward_hook(get_hook("Conv_7x7"))
    model.maxpool.register_forward_hook(get_hook("MaxPool"))
    model.layer1.register_forward_hook(get_hook("Stage_1"))
    model.layer2.register_forward_hook(get_hook("Stage_2"))
    model.layer3.register_forward_hook(get_hook("Stage_3"))
    model.layer4.register_forward_hook(get_hook("Stage_4"))
    model.avgpool.register_forward_hook(get_hook("GlobalAvgPool"))