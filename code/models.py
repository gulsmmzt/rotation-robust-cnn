import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Small CNN for 32x32 grayscale images.

    With angle_head=True a second output predicts (cos kθ, sin kθ) in addition
    to the class (multi-task learning). k is the rotational symmetry order of
    the true class, so angles that are equivalent under symmetry share the same
    target and the task is well defined.
    """

    def __init__(self, n_classes=8, angle_head=False):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.features = nn.Sequential(
            block(1, 24), block(24, 24), nn.MaxPool2d(2),     # 16x16
            block(24, 48), block(48, 48), nn.MaxPool2d(2),    # 8x8
            block(48, 96), nn.MaxPool2d(2),                   # 4x4
            nn.Flatten(), nn.Linear(96 * 16, 128), nn.ReLU(inplace=True), nn.Dropout(0.2),
        )
        self.cls = nn.Linear(128, n_classes)
        self.angle = nn.Linear(128, 2) if angle_head else None

    def forward(self, x):
        h = self.features(x)
        out = self.cls(h)
        if self.angle is not None:
            return out, self.angle(h)
        return out
