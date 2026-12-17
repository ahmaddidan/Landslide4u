"""
Production Training Engine for Landslide4Sense Semantic Segmentation.

Key features:
- Supports all 4 model families: UNet, ResUNet, SMP (UnetPlusPlus/Unet + MiT-B2/ResNet),
  and TorchGeo (Sentinel-2 SSL4EO-S12 ResNet50-UNet).
- Supports all band modes (`all14`, `optical12`, `core11`, `spectral17`, `core_spectral14`)
  with leak-free TrainData standardization + optional percentile outlier clipping.
- No early stopping by default (`patience: null`) so long-epoch training (60-100 epochs,
  ~14k-24k iterations) completes fully while always preserving `best_model.pt`.
- Crash-resilient Auto-Resume from `latest_checkpoint.pt` (restores model, optimizer,
  scheduler, AMP scaler, epoch, best_f1, and full history) for Google Colab + Drive.
- Differential learning rates (`encoder_lr_mult`) for Transfer Learning encoders.
- Permanent per-epoch saving of `history.csv`, `latest_checkpoint.pt`, and self-contained `best_model.pt`.
"""

import logging
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import json
import yaml
import random
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional

from src.models import get_model
from src.dataset import LandslideDataset, load_or_compute_stats, get_num_channels_for_mode
from src.losses import build_loss
from src.metrics import GlobalMetricsAccumulator


def _atomic_torch_save(payload: Dict[str, Any], target_path: str):
    """
    Crash-safe atomic checkpoint write (write to .tmp then os.replace) so a sudden
    Google Colab disconnect mid-write never corrupts Drive checkpoints.
    """
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    tmp_path = f"{target_path}.tmp"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as rm_err:
                logging.getLogger(__name__).debug("Failed cleaning temp checkpoint %s: %s", tmp_path, rm_err)
        raise


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _make_worker_init_fn(base_seed: int):
    def _init_fn(worker_id: int):
        worker_seed = (base_seed + worker_id) % (2 ** 32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return _init_fn


def build_scheduler(optimizer: torch.optim.Optimizer, sched_cfg: dict, epochs: int):
    sched_type = sched_cfg.get("type", "cosine").lower()
    min_lr = float(sched_cfg.get("min_lr", 1e-6))
    warmup_epochs = int(sched_cfg.get("warmup_epochs", 0) or 0)

    if sched_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5, min_lr=min_lr
        ), sched_type

    if sched_type == "cosine_warm_restarts":
        main_sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=int(sched_cfg.get("T_0", 20)),
            T_mult=int(sched_cfg.get("T_mult", 2)),
            eta_min=min_lr,
        )
    else:
        cosine_epochs = max(1, epochs - warmup_epochs) if (warmup_epochs > 0 and epochs > warmup_epochs) else max(1, epochs)
        main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_epochs, eta_min=min_lr
        )

    if warmup_epochs > 0 and epochs > warmup_epochs:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        combined = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, main_sched], milestones=[warmup_epochs]
        )
        print(f"[*] LR Schedule: Linear Warmup ({warmup_epochs} ep) -> {sched_type} ({epochs - warmup_epochs} ep)")
        return combined, sched_type

    return main_sched, sched_type


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, encoder_lr_mult: float = 1.0):
    """
    Creates AdamW optimizer with optional differential learning rate for pretrained encoders
    (e.g., encoder runs at `0.2 * lr`, decoder/head runs at `1.0 * lr`).
    """
    if encoder_lr_mult < 1.0 and hasattr(model, "encoder"):
        encoder_params = list(model.encoder.parameters())
        encoder_ids = {id(p) for p in encoder_params}
        decoder_params = [p for p in model.parameters() if id(p) not in encoder_ids and p.requires_grad]
        encoder_params = [p for p in encoder_params if p.requires_grad]
        param_groups = [
            {"params": encoder_params, "lr": lr * encoder_lr_mult, "name": "encoder"},
            {"params": decoder_params, "lr": lr, "name": "decoder"},
        ]
        print(f"[*] Differential LR active: encoder={lr * encoder_lr_mult:.6f}, decoder={lr:.6f}")
        return torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool = False,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for imgs, masks in dataloader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(imgs)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches)


def validate_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    use_amp: bool = False,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    accumulator = GlobalMetricsAccumulator(threshold=threshold)

    with torch.no_grad():
        for imgs, masks in dataloader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(imgs)
                    loss = criterion(logits, masks)
            else:
                logits = model(imgs)
                loss = criterion(logits, masks)

            total_loss += float(loss.item())
            num_batches += 1
            accumulator.update(logits.float(), masks, is_logits=True)

    results = accumulator.compute()
    results["loss"] = total_loss / max(1, num_batches)
    return results


def train(
    config_path: str,
    override_seed: Optional[int] = None,
    override_data_dir: Optional[str] = None,
    override_output_dir: Optional[str] = None,
    override_epochs: Optional[int] = None,
    smoke_train: bool = False,
    auto_resume: bool = True,
    resume_path: Optional[str] = None,
    disable_pretrained_download: bool = False,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = override_seed if override_seed is not None else int(config.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_name = config.get("experiment_name", "experiment")

    # Output directory layout (supports pointing directly to Google Drive in Colab)
    base_out = override_output_dir or config.get("paths", {}).get("output_dir", "outputs")
    exp_dir = os.path.join(base_out, f"{exp_name}_s{seed}")
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(base_out, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(base_out, "logs"), exist_ok=True)

    # Dataset configuration
    ds_cfg = config.get("dataset", {})
    data_dir = override_data_dir or ds_cfg.get("data_dir", "data")
    train_split = ds_cfg.get("train_split", "TrainData")
    valid_split = ds_cfg.get("valid_split", "ValidData")
    band_mode = ds_cfg.get("band_mode", "all14")
    if "channels" in ds_cfg and "band_mode" not in ds_cfg and ds_cfg["channels"] == 12:
        band_mode = "optical12"
    in_channels = get_num_channels_for_mode(band_mode)
    use_outlier_clip = bool(ds_cfg.get("use_outlier_clip", True))
    clip_pct = tuple(ds_cfg.get("clip_percentiles", [0.5, 99.5])) if use_outlier_clip else None
    num_workers = int(ds_cfg.get("num_workers", 2 if device.type == "cuda" else 0))

    stats_file = os.path.join(base_out, f"channel_stats_{band_mode}.json")
    stats_dict = load_or_compute_stats(
        data_dir=data_dir,
        train_split=train_split,
        band_mode=band_mode,
        stats_file=stats_file,
        clip_percentiles=clip_pct,
    )

    train_ds = LandslideDataset(
        data_dir=data_dir,
        split=train_split,
        band_mode=band_mode,
        is_train=True,
        stats_dict=stats_dict,
        use_outlier_clip=use_outlier_clip,
    )
    valid_ds = LandslideDataset(
        data_dir=data_dir,
        split=valid_split,
        band_mode=band_mode,
        is_train=False,
        stats_dict=stats_dict,
        use_outlier_clip=use_outlier_clip,
    )

    tr_cfg = config.get("training", {})
    batch_size = int(tr_cfg.get("batch_size", 16))
    epochs = 2 if smoke_train else int(override_epochs or tr_cfg.get("epochs", 80))
    lr = float(tr_cfg.get("lr", 5e-4))
    encoder_lr_mult = float(tr_cfg.get("encoder_lr_mult", 1.0))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-4))
    threshold = float(tr_cfg.get("threshold", 0.5))
    patience = tr_cfg.get("patience", None)  # None => Early stopping disabled
    grad_clip = float(tr_cfg.get("grad_clip", 1.0))

    steps_per_epoch = max(1, (len(train_ds) + batch_size - 1) // batch_size)
    total_iterations = steps_per_epoch * epochs

    print("=" * 72)
    print(f"[*] Experiment : {exp_name} (seed={seed}) | Device: {device}")
    print(f"[*] Band Mode  : {band_mode} ({in_channels} ch) | Outlier Clip: {use_outlier_clip}")
    print(f"[*] Data       : Train={len(train_ds)} | Valid={len(valid_ds)} | Batch={batch_size}")
    print(f"[*] Schedule   : Epochs={epochs} (~{total_iterations:,} iterations) | Patience={patience}")
    print(f"[*] Output Dir : {exp_dir}")
    print("=" * 72)

    pin_mem = (device.type == "cuda")
    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        worker_init_fn=_make_worker_init_fn(seed) if num_workers > 0 else None,
        generator=dl_gen,
    )
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)

    # Model instantiation
    model_cfg = dict(config.get("model", {}))
    model_kwargs = {
        k: v for k, v in model_cfg.items() if k not in ("name", "in_channels", "out_channels")
    }
    model_kwargs["band_mode"] = band_mode
    if disable_pretrained_download:
        model_kwargs["pretrained"] = False
        model_kwargs["encoder_weights"] = None

    model = get_model(
        name=model_cfg.get("name", "resunet"),
        in_channels=in_channels,
        out_channels=int(model_cfg.get("out_channels", 1)),
        **model_kwargs,
    ).to(device)

    # Store resolved dataset/model channels inside config for self-contained checkpoint
    config.setdefault("dataset", {})["band_mode"] = band_mode
    config["dataset"]["channels"] = in_channels
    config.setdefault("model", {})["in_channels"] = in_channels

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[*] Model '{model_cfg.get('name')}' ready | Trainable params: {num_params:,}")

    # Loss, Optimizer, Scheduler, AMP
    criterion = build_loss(tr_cfg.get("loss", {}))
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay, encoder_lr_mult=encoder_lr_mult)

    sched_cfg = tr_cfg.get("scheduler", {})
    scheduler, sched_type = build_scheduler(optimizer, sched_cfg, epochs=epochs)

    use_amp = bool(tr_cfg.get("amp", True)) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_chkpt_path = os.path.join(exp_dir, "best_model.pt")
    latest_chkpt_path = os.path.join(exp_dir, "latest_checkpoint.pt")
    legacy_chkpt_path = os.path.join(base_out, "checkpoints", f"{exp_name}_s{seed}_best.pt")
    csv_log_path = os.path.join(exp_dir, "history.csv")

    start_epoch = 1
    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history = []

    # Auto-resume from latest_checkpoint.pt if available
    target_resume = resume_path or (latest_chkpt_path if auto_resume and os.path.exists(latest_chkpt_path) else None)
    if target_resume and os.path.exists(target_resume):
        print(f"[*] Resuming training state from: {target_resume}")
        chkpt = torch.load(target_resume, map_location=device, weights_only=False)
        model.load_state_dict(chkpt["model_state_dict"])
        start_epoch = int(chkpt.get("epoch", 0)) + 1
        best_f1 = float(chkpt.get("best_f1", -1.0))
        best_epoch = int(chkpt.get("best_epoch", 0))
        history = list(chkpt.get("history", []))
        if "optimizer_state_dict" in chkpt:
            optimizer.load_state_dict(chkpt["optimizer_state_dict"])
        if "scheduler_state_dict" in chkpt and chkpt["scheduler_state_dict"] is not None:
            try:
                scheduler.load_state_dict(chkpt["scheduler_state_dict"])
                warmup_ep = int(sched_cfg.get("warmup_epochs", 0) or 0)
                if hasattr(scheduler, "_schedulers"):
                    for sub_s in scheduler._schedulers:
                        if hasattr(sub_s, "T_max"):
                            sub_s.T_max = max(1, epochs - warmup_ep) if epochs > warmup_ep else max(1, epochs)
                elif hasattr(scheduler, "T_max"):
                    scheduler.T_max = epochs
            except Exception as exc:
                import warnings
                print(
                    f"[Warning] Could not restore scheduler state ({exc}); "
                    f"rebuilding clean {sched_type} schedule aligned to epoch {start_epoch}/{epochs} (no warmup spike)."
                )
                for pg in optimizer.param_groups:
                    base_lr = lr * encoder_lr_mult if pg.get("name") == "encoder" else lr
                    pg["lr"] = base_lr
                    pg["initial_lr"] = base_lr
                min_lr = float(sched_cfg.get("min_lr", 1e-6))
                if sched_type == "plateau":
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode="max", factor=0.5, patience=5, min_lr=min_lr
                    )
                else:
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(1, epochs), eta_min=min_lr
                    )
                    completed_epochs = min(max(0, start_epoch - 1), epochs)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        for _ in range(completed_epochs):
                            scheduler.step()
        if "scaler_state_dict" in chkpt and use_amp:
            scaler.load_state_dict(chkpt["scaler_state_dict"])
        print(f"[*] Resumed at Epoch {start_epoch}/{epochs} | Previous Best Val F1: {best_f1:.4f} (ep {best_epoch})")

    if start_epoch > epochs:
        print(f"[*] Experiment already completed ({epochs}/{epochs} epochs). Returning best checkpoint.")
        return {
            "experiment": exp_name,
            "model_name": model_cfg.get("name"),
            "band_mode": band_mode,
            "in_channels": in_channels,
            "seed": seed,
            "epochs_completed": len(history) or epochs,
            "exp_dir": exp_dir,
            "best_checkpoint": best_chkpt_path,
            "best_f1": best_f1,
            "best_val_f1": best_f1,
            "best_epoch": best_epoch,
            "history_csv": csv_log_path,
        }

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            grad_clip=grad_clip,
        )

        val_metrics = validate_one_epoch(
            model=model,
            dataloader=valid_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
            use_amp=use_amp,
        )

        current_lr = optimizer.param_groups[-1]["lr"]
        if sched_type == "plateau":
            scheduler.step(val_metrics["f1"])
        else:
            scheduler.step()

        elapsed = time.time() - t0
        val_f1 = val_metrics["f1"]
        val_iou = val_metrics["iou"]
        val_loss = val_metrics["loss"]
        val_prec = val_metrics["precision"]
        val_rec = val_metrics["recall"]

        epoch_record = {
            "epoch": epoch,
            "iteration": epoch * steps_per_epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_f1": val_f1,
            "val_iou": val_iou,
            "val_precision": val_prec,
            "val_recall": val_rec,
            "lr": current_lr,
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(epoch_record)
        pd.DataFrame(history).to_csv(csv_log_path, index=False)

        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] (iter {epoch * steps_per_epoch:,}, {elapsed:.1f}s) | "
            f"TrLoss: {train_loss:.4f} | VaLoss: {val_loss:.4f} | "
            f"F1: {val_f1:.4f} | IoU: {val_iou:.4f} | "
            f"P: {val_prec:.4f} | R: {val_rec:.4f} | LR: {current_lr:.6f}"
        )

        # Update best checkpoint whenever Val F1 improves
        improved = val_f1 > best_f1
        if improved:
            best_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            best_payload = {
                "epoch": epoch,
                "best_epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "best_f1": best_f1,
                "metrics": val_metrics,
                "config": config,
                "channel_stats": stats_dict,
                "seed": seed,
                "optimal_threshold": threshold,
            }
            _atomic_torch_save(best_payload, best_chkpt_path)
            _atomic_torch_save(best_payload, legacy_chkpt_path)
            print(f"  -> [SAVED BEST] Val F1: {best_f1:.4f} -> {best_chkpt_path}")
        else:
            patience_counter += 1

        # Always save crash-resilient latest checkpoint every epoch (atomic write)
        _atomic_torch_save(
            {
                "epoch": epoch,
                "best_epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                "best_f1": best_f1,
                "metrics": val_metrics,
                "history": history,
                "config": config,
                "channel_stats": stats_dict,
                "seed": seed,
            },
            latest_chkpt_path,
        )

        # Optional early stopping only if explicitly requested in config
        if patience is not None and patience_counter >= int(patience):
            print(f"[*] Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    summary = {
        "experiment": exp_name,
        "model_name": model_cfg.get("name"),
        "band_mode": band_mode,
        "in_channels": in_channels,
        "seed": seed,
        "epochs_completed": len(history),
        "total_iterations": len(history) * steps_per_epoch,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "best_checkpoint": best_chkpt_path,
        "exp_dir": exp_dir,
        "history_csv": csv_log_path,
    }
    with open(os.path.join(exp_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[*] Training completed. Best Val F1: {best_f1:.4f} (Epoch {best_epoch}). Saved to {exp_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train Landslide4Sense Segmentation Model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--data-dir", type=str, default=None, help="Override dataset root directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Override persistent output directory (e.g. Google Drive)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--smoke-train", action="store_true", help="Run fast 2-epoch smoke test")
    parser.add_argument("--no-auto-resume", action="store_true", help="Start fresh instead of resuming latest_checkpoint.pt")
    parser.add_argument("--resume", type=str, default=None, help="Explicit checkpoint path to resume from")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable downloading pretrained weights (offline test)")
    args = parser.parse_args()

    train(
        config_path=args.config,
        override_seed=args.seed,
        override_data_dir=args.data_dir,
        override_output_dir=args.output_dir,
        override_epochs=args.epochs,
        smoke_train=args.smoke_train,
        auto_resume=not args.no_auto_resume,
        resume_path=args.resume,
        disable_pretrained_download=args.no_pretrained,
    )


if __name__ == "__main__":
    main()
