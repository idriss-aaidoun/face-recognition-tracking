"""MobileFaceNet: aligned RGB faces (112x112) -> face embeddings.

Architecture based on:
Chen et al., MobileFaceNets (2018), arXiv:1804.07573.
Random initialization; no pretrained weights loaded automatically.
"""

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    """Convolution and BatchNorm, with PReLU omitted for linear projections."""
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, groups=1, linear=False):
        layers = [
            nn.Conv2d(
                in_channels, out_channels, kernel_size,
                stride, padding, groups=groups, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if not linear:
            layers.append(nn.PReLU(out_channels))
        super().__init__(*layers)


class Bottleneck(nn.Module):
    """Expand channels, apply depthwise convolution, then project; add a residual when shapes match."""
    def __init__(self, in_channels, out_channels, expansion, stride):
        super().__init__()
        hidden = in_channels * expansion
        self.use_residual = stride == 1 and in_channels == out_channels
        self.block = nn.Sequential(
            ConvBlock(in_channels, hidden, 1),
            ConvBlock(hidden, hidden, 3, stride, 1, groups=hidden),
            ConvBlock(hidden, out_channels, 1, linear=True),
        )

    def forward(self, x):
        """Apply the bottleneck and its optional identity residual."""
        output = self.block(x)
        return x + output if self.use_residual else output


class MobileFaceNet(nn.Module):
    """Map N x 3 x 112 x 112 normalized RGB tensors to unit-length embeddings.

    The default embedding dimension is 128. Alignment, resizing and pixel
    normalization belong to the data loader, not this network."""
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.stem = nn.Sequential(
            ConvBlock(3, 64, 3, stride=2, padding=1),
            ConvBlock(64, 64, 3, padding=1, groups=64),
        )

        stages = [
            # expansion, output channels, repetitions, first stride
            (2, 64, 5, 2),
            (4, 128, 1, 2),
            (2, 128, 6, 1),
            (4, 128, 1, 2),
            (2, 128, 2, 1),
        ]
        blocks = []
        channels = 64
        for expansion, out_channels, repetitions, stride in stages:
            for index in range(repetitions):
                blocks.append(Bottleneck(
                    channels, out_channels, expansion,
                    stride if index == 0 else 1,
                ))
                channels = out_channels
        self.features = nn.Sequential(*blocks)

        self.output = nn.Sequential(
            ConvBlock(128, 512, 1),
            ConvBlock(512, 512, 7, groups=512, linear=True),
            ConvBlock(512, embedding_dim, 1, linear=True),
        )

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        # Resize and align images in the data pipeline, before this call.
        """Return N x embedding_dim L2-normalized features from preprocessed faces."""
        x = self.stem(x)
        x = self.features(x)
        x = self.output(x).flatten(1)
        return F.normalize(x, p=2, dim=1)


def load_recognizer(path, device):
    """Load a trusted MobileFaceNet checkpoint and return an evaluation-mode model.

    The checkpoint must contain config and model fields. Architecture and pixel
    normalization must match this pipeline; state-dict loading is strict."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config.get("architecture") != "mobilefacenet_prelu_128":
        raise ValueError("Expected the supplied mobilefacenet_prelu_128 model.")
    if config.get("normalization") != "(RGB_pixel - 127.5) / 128":
        raise ValueError("Checkpoint uses an unexpected image normalization.")
    model = MobileFaceNet(embedding_dim=128)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


if __name__ == "__main__":
    model = MobileFaceNet().eval()
    with torch.no_grad():
        embeddings = model(torch.randn(2, 3, 112, 112))

    parameters = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {parameters:,}")
    print("Embedding shape:", tuple(embeddings.shape))
    print("Embedding norms:", embeddings.norm(dim=1))
