import torch
import torch.nn as nn
from typing import List, Optional


class ResBlock(nn.Module):
    """
    Residual Block:
    Conv3x3 -> BatchNorm -> ReLU -> Conv3x3 -> BatchNorm
    + Shortcut (1x1 Conv + BN if in_channels != out_channels) -> ReLU
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + residual)
        return out


class ResUNet(nn.Module):
    """
    4-level ResU-Net matching U-Net topology [32, 64, 128, 256] + 512 bottleneck.
    Includes optional spatial Dropout2d in bottleneck to regularize long-epoch training.
    """

    def __init__(
        self,
        in_channels: int = 14,
        out_channels: int = 1,
        features: Optional[List[int]] = None,
        bottleneck_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.enc1 = ResBlock(in_channels, features[0])
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = ResBlock(features[0], features[1])
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = ResBlock(features[1], features[2])
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4 = ResBlock(features[2], features[3])
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = ResBlock(features[3], bottleneck_dim)
        self.drop = nn.Dropout2d(p=dropout) if dropout and dropout > 0.0 else nn.Identity()

        self.up4 = nn.ConvTranspose2d(bottleneck_dim, features[3], kernel_size=2, stride=2)
        self.dec4 = ResBlock(features[3] * 2, features[3])

        self.up3 = nn.ConvTranspose2d(features[3], features[2], kernel_size=2, stride=2)
        self.dec3 = ResBlock(features[2] * 2, features[2])

        self.up2 = nn.ConvTranspose2d(features[2], features[1], kernel_size=2, stride=2)
        self.dec2 = ResBlock(features[1] * 2, features[1])

        self.up1 = nn.ConvTranspose2d(features[1], features[0], kernel_size=2, stride=2)
        self.dec1 = ResBlock(features[0] * 2, features[0])

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.drop(self.bottleneck(self.pool4(e4)))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.head(d1)
