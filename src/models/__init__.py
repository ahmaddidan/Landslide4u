"""
Landslide Detection Model Factory (4 Model Families):
1. `unet`                   : Standard 4-level U-Net (from scratch)
2. `resunet`                : 4-level ResU-Net with Residual Blocks (from scratch)
3. `smp_segformer_mitb2` / `smp_unetpp_resnet34` / `smp_unet_resnet50` / `smp`:
                              Transfer Learning via segmentation_models_pytorch
4. `torchgeo_ssl4eo_unet`   : Geospatial Transfer Learning via Microsoft TorchGeo Sentinel-2 SSL4EO-S12
"""

import torch.nn as nn
from .unet import UNet
from .resunet import ResUNet
from .transfer import build_smp_model, TorchGeoSSL4EOUNet


def get_model(name: str, in_channels: int = 14, out_channels: int = 1, **kwargs) -> nn.Module:
    key = name.lower()

    if key == "unet":
        return UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            features=kwargs.get("features", [32, 64, 128, 256]),
            bottleneck_dim=kwargs.get("bottleneck_dim", 512),
            dropout=kwargs.get("dropout", 0.1),
        )

    if key == "resunet":
        return ResUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            features=kwargs.get("features", [32, 64, 128, 256]),
            bottleneck_dim=kwargs.get("bottleneck_dim", 512),
            dropout=kwargs.get("dropout", 0.1),
        )

    if key in ("smp", "smp_segformer_mitb2", "smp_unetpp_resnet34", "smp_unet_resnet50", "smp_deeplabv3plus"):
        default_arch = "Segformer"
        default_enc = "mit_b2"
        if key == "smp_unetpp_resnet34":
            default_arch, default_enc = "UnetPlusPlus", "resnet34"
        elif key == "smp_unet_resnet50":
            default_arch, default_enc = "Unet", "resnet50"
        elif key == "smp_deeplabv3plus":
            default_arch, default_enc = "DeepLabV3Plus", "resnet50"

        return build_smp_model(
            arch=kwargs.get("arch", default_arch),
            encoder_name=kwargs.get("encoder_name", default_enc),
            encoder_weights=kwargs.get("encoder_weights", "imagenet"),
            in_channels=in_channels,
            out_channels=out_channels,
            decoder_dropout=kwargs.get("dropout", 0.1),
        )

    if key in ("torchgeo_ssl4eo_unet", "torchgeo"):
        return TorchGeoSSL4EOUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            band_mode=kwargs.get("band_mode", "all14"),
            weights_name=kwargs.get("weights_name", "SENTINEL2_ALL_MOCO"),
            pretrained=kwargs.get("pretrained", True),
            dropout=kwargs.get("dropout", 0.1),
        )

    raise ValueError(
        f"Unknown model name: '{name}'. Supported: "
        "['unet', 'resunet', 'smp', 'smp_segformer_mitb2', 'smp_unetpp_resnet34', 'smp_unet_resnet50', 'torchgeo_ssl4eo_unet']"
    )


__all__ = ["UNet", "ResUNet", "TorchGeoSSL4EOUNet", "build_smp_model", "get_model"]
