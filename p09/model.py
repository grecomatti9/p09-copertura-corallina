"""LRASPP MobileNetV3 preaddestrata con testa binaria corallo / altro."""
import torch.nn as nn
from torchvision.models.segmentation import (LRASPP_MobileNet_V3_Large_Weights,
                                             lraspp_mobilenet_v3_large)


def build_model(num_classes=2, pretrained=True, freeze_backbone=False):
    """Pesi preaddestrati torchvision; le due teste 1x1 finali sono sostituite
    con teste a `num_classes` uscite; la testa applica gli stessi pesi a ogni posizione."""
    weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    m = lraspp_mobilenet_v3_large(weights=weights, weights_backbone=None)
    cls = m.classifier
    cls.low_classifier = nn.Conv2d(cls.low_classifier.in_channels, num_classes, 1)
    cls.high_classifier = nn.Conv2d(cls.high_classifier.in_channels, num_classes, 1)
    if freeze_backbone:
        for p in m.backbone.parameters():
            p.requires_grad = False
    return m


def set_train_mode(model, freeze_backbone=False):
    """model.train(), ma con backbone congelato le BatchNorm del backbone restano
    in eval: altrimenti le statistiche cambierebbero anche senza gradienti."""
    model.train()
    if freeze_backbone:
        model.backbone.eval()
    return model


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
