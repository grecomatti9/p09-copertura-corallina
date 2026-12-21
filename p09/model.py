"""LRASPP MobileNetV3 preaddestrata con testa binaria corallo / altro."""
import torch.nn as nn
from torchvision.models.segmentation import (LRASPP_MobileNet_V3_Large_Weights,
                                             lraspp_mobilenet_v3_large)


def build_model(num_classes=2, pretrained=True):
    """Pesi preaddestrati torchvision; le due teste 1x1 finali sono sostituite
    con teste a `num_classes` uscite; la testa applica gli stessi pesi a ogni posizione."""
    weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    m = lraspp_mobilenet_v3_large(weights=weights, weights_backbone=None)
    cls = m.classifier
    cls.low_classifier = nn.Conv2d(cls.low_classifier.in_channels, num_classes, 1)
    cls.high_classifier = nn.Conv2d(cls.high_classifier.in_channels, num_classes, 1)
    return m


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
