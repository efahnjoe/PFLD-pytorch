"""
PFLD (Practical Facial Landmark Detector) model implementation.

Original author: zhaozhichao
Updated: 2026/3/12
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def conv_bn(inp, oup, kernel, stride, padding=1):
    """Conv-BN-ReLU block."""
    return nn.Sequential(
        nn.Conv2d(inp, oup, kernel, stride, padding, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU(inplace=True),
    )


class InvertedResidual(nn.Module):
    """Inverted residual block with optional skip connection."""

    def __init__(self, inp, oup, stride, use_res_connect, expand_ratio=6):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        self.use_res_connect = use_res_connect

        self.conv = nn.Sequential(
            # Pointwise expansion
            nn.Conv2d(inp, inp * expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU(inplace=True),
            # Depthwise convolution
            nn.Conv2d(
                inp * expand_ratio,
                inp * expand_ratio,
                3,
                stride,
                1,
                groups=inp * expand_ratio,
                bias=False,
            ),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU(inplace=True),
            # Pointwise projection
            nn.Conv2d(inp * expand_ratio, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class PFLDInference(nn.Module):
    """
    PFLD backbone for facial landmark detection.

    Uses MobileNetV2-style inverted residuals for efficiency.
    Outputs 196 landmarks (98 points × 2 coordinates) normalized to [0, 1].
    """

    def __init__(self):
        super(PFLDInference, self).__init__()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        # Stage 3: Downsample + residual blocks
        self.conv3_1 = InvertedResidual(64, 64, 2, False, 2)
        self.block3_2 = InvertedResidual(64, 64, 1, True, 2)
        self.block3_3 = InvertedResidual(64, 64, 1, True, 2)
        self.block3_4 = InvertedResidual(64, 64, 1, True, 2)
        self.block3_5 = InvertedResidual(64, 64, 1, True, 2)

        # Stage 4: Downsample
        self.conv4_1 = InvertedResidual(64, 128, 2, False, 2)

        # Stage 5: Residual blocks with higher expansion ratio
        self.conv5_1 = InvertedResidual(128, 128, 1, False, 4)
        self.block5_2 = InvertedResidual(128, 128, 1, True, 4)
        self.block5_3 = InvertedResidual(128, 128, 1, True, 4)
        self.block5_4 = InvertedResidual(128, 128, 1, True, 4)
        self.block5_5 = InvertedResidual(128, 128, 1, True, 4)
        self.block5_6 = InvertedResidual(128, 128, 1, True, 4)

        # Stage 6: Channel reduction
        self.conv6_1 = InvertedResidual(128, 16, 1, False, 2)

        # Multi-scale feature fusion
        self.conv7 = conv_bn(16, 32, 3, 2)
        self.conv8 = nn.Conv2d(32, 128, 7, 1, 0)
        self.bn8 = nn.BatchNorm2d(128)

        self.dropout = nn.Dropout(p=0.2)
        self.fc = nn.Linear(176, 196)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))

        x = self.conv3_1(x)
        x = self.block3_2(x)
        x = self.block3_3(x)
        x = self.block3_4(x)
        out1 = self.block3_5(x)  # Auxiliary net input (64 channels)

        x = self.conv4_1(out1)
        x = self.conv5_1(x)
        x = self.block5_2(x)
        x = self.block5_3(x)
        x = self.block5_4(x)
        x = self.block5_5(x)
        x = self.block5_6(x)
        x = self.conv6_1(x)

        # Multi-scale feature fusion with adaptive pooling (supports any input size)
        # Branch 1: 16 channels
        x1 = F.adaptive_avg_pool2d(x, 1)
        x1 = x1.view(x1.size(0), -1)

        # Branch 2: 32 channels
        x = self.conv7(x)
        x2 = F.adaptive_avg_pool2d(x, 1)
        x2 = x2.view(x2.size(0), -1)

        # Branch 3: 128 channels
        x3 = self.conv8(x)
        x3 = self.bn8(x3)
        x3 = self.relu(x3)
        x3 = F.adaptive_avg_pool2d(x3, 1)
        x3 = x3.view(x3.size(0), -1)

        # Concatenate multi-scale features: [B, 16+32+128] = [B, 176]
        multi_scale = torch.cat([x1, x2, x3], 1)
        landmarks = torch.sigmoid(
            self.fc(self.dropout(multi_scale))
        )  # Output normalized to [0, 1]

        return out1, landmarks


class AuxiliaryNet(nn.Module):
    """
    Auxiliary network for Euler angle estimation.

    Takes intermediate features from PFLDInference and predicts 3 Euler angles.
    """

    def __init__(self):
        super(AuxiliaryNet, self).__init__()
        self.conv1 = conv_bn(64, 128, 3, 2)
        self.conv2 = conv_bn(128, 128, 3, 1)
        self.conv3 = conv_bn(128, 32, 3, 2)
        self.conv4 = conv_bn(32, 128, 7, 1)
        self.max_pool1 = nn.MaxPool2d(3)
        self.fc1 = nn.Linear(128, 32)
        self.fc2 = nn.Linear(32, 3)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.max_pool1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    # Test both resolutions
    for size in [112, 192]:
        input_tensor = torch.randn(1, 3, size, size)
        model = PFLDInference()
        aux = AuxiliaryNet()
        feat, lm = model(input_tensor)
        angle = aux(feat)
        print(f"Input: {size}x{size} -> Landmarks: {lm.shape}, Angle: {angle.shape}")
