"""Inference architecture for the supplied mobilefacenet_prelu_128 checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(inputs, outputs, kernel=1, stride=1, padding=0, groups=1,
               activate=True):
    layers = [
        nn.Conv2d(inputs, outputs, kernel, stride, padding, groups=groups,
                  bias=False),
        nn.BatchNorm2d(outputs),
    ]
    if activate:
        layers.append(nn.PReLU(outputs))
    return nn.Sequential(*layers)


class Bottleneck(nn.Module):
    def __init__(self, inputs, outputs, expansion, stride):
        super().__init__()
        hidden = inputs * expansion
        self.residual = stride == 1 and inputs == outputs
        self.block = nn.Sequential(
            conv_block(inputs, hidden),
            conv_block(hidden, hidden, 3, stride, 1, hidden),
            conv_block(hidden, outputs, activate=False),
        )

    def forward(self, x):
        result = self.block(x)
        return x + result if self.residual else result


class MobileFaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_block(3, 64, 3, 2, 1),
            conv_block(64, 64, 3, 1, 1, 64),
        )
        # shortcut: strides follow standard MobileFaceNet; confirm with original class if available.
        stages = [(2, 64, 5, 2), (4, 128, 1, 2),
                  (2, 128, 6, 1), (4, 128, 1, 2), (2, 128, 2, 1)]
        blocks = []
        inputs = 64
        for expansion, outputs, count, stride in stages:
            for index in range(count):
                blocks.append(Bottleneck(inputs, outputs, expansion,
                                         stride if index == 0 else 1))
                inputs = outputs
        self.features = nn.Sequential(*blocks)
        self.output = nn.Sequential(
            conv_block(128, 512),
            conv_block(512, 512, 7, groups=512, activate=False),
            conv_block(512, 128, activate=False),
        )

    def forward(self, x):
        x = self.output(self.features(self.stem(x))).flatten(1)
        return F.normalize(x, dim=1)


def load_recognizer(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config.get("architecture") != "mobilefacenet_prelu_128":
        raise ValueError("Expected the supplied mobilefacenet_prelu_128 model.")
    if config.get("normalization") != "(RGB_pixel - 127.5) / 128":
        raise ValueError("Checkpoint uses an unexpected image normalization.")
    model = MobileFaceNet()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()
