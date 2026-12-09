"""
Transfer Learning Segmentation Models for Landslide4Sense:
1. SMP (segmentation_models_pytorch):
   - Supports Unet, UnetPlusPlus, DeepLabV3Plus, FPN, MAnet with pretrained encoders
     such as `mit_b2` (SegFormer Mix Transformer), `resnet50`, `resnet34`, `efficientnet-b4`.
   - Automatically adapts pretrained encoder stem to arbitrary `in_channels` (11, 12, 14, 17).
2. TorchGeo SSL4EO-S12 ResNet50-UNet:
   - Loads Microsoft TorchGeo Sentinel-2 multispectral self-supervised pretrained weights
     (`ResNet50_Weights.SENTINEL2_ALL_MOCO` / `SENTINEL2_ALL_DINO` / `SENTINEL2_SI_MS_SATLAS`).
   - Performs wavelength-exact channel alignment when mapping 13-band Sentinel-2 pretrained
     conv1 weights to Landslide4Sense (12 optical bands + Slope + DEM + optional NDVI/NDWI/BSI).
   - Pairs the multi-scale ResNet50 encoder with a clean U-Net decoder outputting exact (H, W) logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


def build_smp_model(
    arch: str = "Segformer",
    encoder_name: str = "mit_b2",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 14,
    out_channels: int = 1,
    decoder_dropout: float = 0.1,
) -> nn.Module:
    """Instantiates an SMP segmentation model (`decoder_dropout` is kept for API symmetry;
    SMP Segformer uses its built-in default decoder configuration for checkpoint stability)."""
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "segmentation-models-pytorch is required for SMP models. "
            "Install with: pip install segmentation-models-pytorch"
        ) from exc

    kwargs = {
        "arch": arch,
        "encoder_name": encoder_name,
        "encoder_weights": encoder_weights,
        "in_channels": in_channels,
        "classes": out_channels,
    }
    model = smp.create_model(**kwargs)

    # Attach helper metadata for differential learning rate in trainer
    model.in_channels = in_channels
    model.out_channels = out_channels
    model.is_transfer_learning = True
    return model


class DecoderStage(nn.Module):
    """Upsample + concatenate skip feature + DoubleConv(3x3, BN, ReLU)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x)


def _adapt_sentinel2_conv1(
    old_weight: torch.Tensor,
    target_in_channels: int,
    band_mode: str = "all14",
) -> torch.Tensor:
    """
    Maps 13-band Sentinel-2 SSL4EO-S12 conv1 weights (shape [64, 13, 7, 7]):
      SSL4EO S2-13 order: [0:B1, 1:B2, 2:B3, 3:B4, 4:B5, 5:B6, 6:B7, 7:B8, 8:B8A, 9:B9, 10:B10, 11:B11, 12:B12]
    to Landslide4Sense channel layouts:
      - all14 / spectral17: optical 0..11 = [B1,B2,B3,B4,B5,B6,B7,B8,B9,B10,B11,B12] -> SSL4EO indices [0..7, 9..12]
      - core11 / core_spectral14: optical 0..8 = [B2,B3,B4,B5,B6,B7,B8,B11,B12] -> SSL4EO indices [1..7, 11, 12]
      - Extra topographic/index channels (Slope, DEM, NDVI, NDWI, BSI): initialized with mean conv1 filter
        scaled so total activation variance stays balanced at epoch 0.
    """
    out_ch, src_ch, kh, kw = old_weight.shape
    new_weight = torch.zeros((out_ch, target_in_channels, kh, kw), dtype=old_weight.dtype)

    if src_ch == 13:
        if band_mode in ("all14", "optical12", "spectral17"):
            s2_map = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
        elif band_mode in ("core11", "core_spectral14"):
            s2_map = [1, 2, 3, 4, 5, 6, 7, 11, 12]
        else:
            s2_map = list(range(min(src_ch, target_in_channels)))

        n_copy = min(len(s2_map), target_in_channels)
        for dst_i in range(n_copy):
            new_weight[:, dst_i, :, :] = old_weight[:, s2_map[dst_i], :, :]

        # Fill remaining channels (Slope, DEM, NDVI, NDWI, BSI) using channel-mean filter
        if target_in_channels > n_copy:
            mean_filter = old_weight.mean(dim=1, keepdim=True)
            for dst_i in range(n_copy, target_in_channels):
                new_weight[:, dst_i : dst_i + 1, :, :] = mean_filter

        # Preserve activation variance scale across input channels
        scale = float(src_ch) / float(target_in_channels)
        new_weight = new_weight * scale
    else:
        # Generic adaptation (e.g., 9-band Satlas or 3-band ImageNet)
        mean_filter = old_weight.mean(dim=1, keepdim=True)
        n_copy = min(src_ch, target_in_channels)
        new_weight[:, :n_copy, :, :] = old_weight[:, :n_copy, :, :]
        if target_in_channels > n_copy:
            new_weight[:, n_copy:, :, :] = mean_filter.repeat(1, target_in_channels - n_copy, 1, 1)
        new_weight = new_weight * (float(src_ch) / float(target_in_channels))

    return new_weight


class TorchGeoSSL4EOUNet(nn.Module):
    """
    Domain-Specific Geospatial Transfer Learning Segmentation Network.
    Encoder: ResNet-50 initialized with TorchGeo Sentinel-2 multispectral weights
             (SSL4EO-S12 MoCo/DINO or SatlasPretrain).
    Decoder: 5-stage U-Net Decoder recovering full (H, W) spatial resolution.
    """

    def __init__(
        self,
        in_channels: int = 14,
        out_channels: int = 1,
        band_mode: str = "all14",
        weights_name: str = "SENTINEL2_ALL_MOCO",
        pretrained: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("timm is required for TorchGeoSSL4EOUNet. Install with: pip install timm") from exc

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.band_mode = band_mode
        self.weights_name = weights_name
        self.is_transfer_learning = True

        # Build ResNet-50 multi-scale feature extractor (strides 2, 4, 8, 16, 32 -> channels 64, 256, 512, 1024, 2048)
        self.encoder = timm.create_model(
            "resnet50",
            pretrained=False,
            in_chans=in_channels,
            features_only=True,
        )

        if pretrained:
            self._load_torchgeo_weights(weights_name=weights_name, in_channels=in_channels, band_mode=band_mode)

        enc_channels: List[int] = self.encoder.feature_info.channels()  # [64, 256, 512, 1024, 2048]
        self.drop = nn.Dropout2d(p=dropout) if dropout and dropout > 0.0 else nn.Identity()

        self.dec4 = DecoderStage(enc_channels[4], enc_channels[3], 256)  # 4x4 -> 8x8
        self.dec3 = DecoderStage(256, enc_channels[2], 128)              # 8x8 -> 16x16
        self.dec2 = DecoderStage(128, enc_channels[1], 64)               # 16x16 -> 32x32
        self.dec1 = DecoderStage(64, enc_channels[0], 32)                # 32x32 -> 64x64
        self.dec0 = DecoderStage(32, 0, 32)                              # 64x64 -> 128x128

        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def _load_torchgeo_weights(self, weights_name: str, in_channels: int, band_mode: str):
        try:
            from torchgeo.models import ResNet50_Weights
        except ImportError as exc:
            raise ImportError(
                "torchgeo is required when pretrained=True for TorchGeoSSL4EOUNet. "
                "Install with: pip install torchgeo"
            ) from exc

        if not hasattr(ResNet50_Weights, weights_name):
            available = [a for a in dir(ResNet50_Weights) if a.startswith("SENTINEL2")]
            raise ValueError(f"Unknown TorchGeo weight '{weights_name}'. Available Sentinel-2: {available}")

        weight_enum = getattr(ResNet50_Weights, weights_name)
        print(f"[*] Loading TorchGeo pretrained weights: ResNet50_Weights.{weights_name} ...")
        state_dict = weight_enum.get_state_dict(progress=True)

        # Clean potential classification head keys and adapt conv1 for target channels
        cleaned_sd = {}
        for k, v in state_dict.items():
            if k.startswith("fc."):
                continue
            if k == "conv1.weight" and v.shape[1] != in_channels:
                v = _adapt_sentinel2_conv1(v, target_in_channels=in_channels, band_mode=band_mode)
            cleaned_sd[k] = v

        missing, unexpected = self.encoder.load_state_dict(cleaned_sd, strict=False)
        print(
            f"[*] TorchGeo Sentinel-2 weights loaded (adapted to {in_channels} ch). "
            f"Missing keys: {len(missing)}, Unexpected: {len(unexpected)}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        feats = self.encoder(x)  # [f0(64,H/2), f1(256,H/4), f2(512,H/8), f3(1024,H/16), f4(2048,H/32)]

        b = self.drop(feats[4])
        d4 = self.dec4(b, feats[3])
        d3 = self.dec3(d4, feats[2])
        d2 = self.dec2(d3, feats[1])
        d1 = self.dec1(d2, feats[0])
        d0 = self.dec0(d1, None)

        if d0.shape[-2:] != input_size:
            d0 = F.interpolate(d0, size=input_size, mode="bilinear", align_corners=False)

        return self.head(d0)
