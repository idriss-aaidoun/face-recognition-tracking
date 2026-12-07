"""ArcFace classification head with dynamically adjustable angular margin.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ArcFaceHead(nn.Module):
    """Normalized cosine classifier with an adjustable target-class angular margin.

    Inputs are embeddings and integer class labels. Output logits go to
    cross-entropy; margin=0 gives scaled normalized softmax. This head is
    discarded for embedding-based verification and gallery identification."""
    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 64.0,
        margin: float = 0.5,
    ):
        super().__init__()
        if embedding_dim < 1 or num_classes < 2 or scale <= 0:
            raise ValueError("Invalid ArcFace dimensions or scale.")

        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)
        self.set_margin(margin)

    def set_margin(self, margin: float) -> None:
        """Update the margin without modifying parameters or the state_dict.

        An explicit method is needed because ArcFace uses precomputed trig values.
        """
        margin = float(margin)
        if not math.isfinite(margin) or not (0.0 <= margin < math.pi / 2):
            raise ValueError("ArcFace margin must be between 0 and pi/2.")

        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.correction = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return scaled cosine logits with the margin applied only to labelled classes."""
        cosine = F.linear(
            F.normalize(embeddings.float(), dim=1),
            F.normalize(self.weight.float(), dim=1),
        ).clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        sine = torch.sqrt((1.0 - cosine.square()).clamp_min(1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.threshold, phi, cosine - self.correction)
        target_mask = F.one_hot(labels.long(), num_classes=self.weight.shape[0]).bool()
        return self.scale * torch.where(target_mask, phi, cosine)
