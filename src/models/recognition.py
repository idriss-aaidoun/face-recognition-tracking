"""Recognition backbones sharing the same normalized 128D output."""

from torch import nn
from torch.nn import functional as F

from src.models.mobilefacenet import MobileFaceNet


ARCHITECTURES = ("mobilefacenet_prelu_128", "resnet18_arcface_128")


class ResNet18Embedding(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.network = resnet18(weights=weights)
        self.network.fc = nn.Linear(self.network.fc.in_features, 128, bias=False)

    def forward(self, images):
        return F.normalize(self.network(images), p=2, dim=1)


def build_model(architecture="mobilefacenet_prelu_128", pretrained=False):
    if architecture == "mobilefacenet_prelu_128":
        if pretrained:
            raise ValueError("MobileFaceNet has no pretrained initialization here.")
        return MobileFaceNet(embedding_dim=128)
    if architecture == "resnet18_arcface_128":
        return ResNet18Embedding(pretrained=pretrained)
    raise ValueError(f"Unsupported architecture: {architecture}")
