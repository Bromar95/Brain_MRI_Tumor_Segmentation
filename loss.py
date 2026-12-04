"""Loss functions for binary segmentation. Predictions are probabilities (after sigmoid)."""
import torch.nn as nn


class DiceLoss(nn.Module):
    """1 minus the Dice coefficient over the whole batch. smooth avoids dividing by 0."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, y_pred, y_true):
        assert y_pred.size() == y_true.size()
        y_pred = y_pred[:, 0].reshape(-1)
        y_true = y_true[:, 0].reshape(-1)
        intersection = (y_pred * y_true).sum()
        dsc = (2.0 * intersection + self.smooth) / (y_pred.sum() + y_true.sum() + self.smooth)
        return 1.0 - dsc


class DiceBCELoss(nn.Module):
    """Dice loss plus binary cross-entropy."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.dice = DiceLoss(smooth)
        self.bce = nn.BCELoss()

    def forward(self, y_pred, y_true):
        return self.dice(y_pred, y_true) + self.bce(y_pred, y_true)