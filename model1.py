import torch.nn as nn

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2))

def build_model(cfg):
    c = cfg["base_ch"]
    return nn.Sequential(
        block(1, c), block(c, 2*c), block(2*c, 4*c),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(cfg["dropout"]),
        nn.Linear(4*c, 3))
