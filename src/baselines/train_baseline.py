#!/usr/bin/env python3
"""
Shared training & validation script for SubMamba baselines (starting with Graph WaveNet).
Reuses SubwayDelayDataset, GPUBatchLoader/PrefetchBatchLoader, masked loss, and per-bin MAE
so results are strictly comparable to SubMamba (train.py).

Usage (from src/):
    python baselines/train_baseline.py --model graph_wavenet --name gwnet_d16_f16 \
        --tensors_dir tensors_out --delta_t 16 --delta_t_f 16 --n_epochs 50
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Allow running from src/ or src/baselines/
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baselines.graph_wavenet import GraphWaveNet, build_supports
from baselines.gru import GRUBaseline
from baselines.stgcn import STGCN, build_cheb_polynomials
from dataset.dataset import GPUBatchLoader, PrefetchBatchLoader, SubwayDelayDataset


def str2bool(v):
    if isinstance(v, bool):
        return v
    val = str(v).strip().lower()
    if val in ("yes", "true", "t", "y", "1"):
        return True
    if val in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_per_bin_mae(mae_per_bin, bin_min):
    return " | ".join(
        f"+{(t + 1) * bin_min}m: {mae:.2f}s" for t, mae in enumerate(mae_per_bin)
    )


def compute_masked_loss(pred, target, mask, loss_type="mse"):
    denom = mask.sum().clamp_min(1.0)
    if loss_type == "mae":
        return ((pred - target).abs() * mask).sum() / denom
    return (((pred - target) ** 2) * mask).sum() / denom


def compute_val_baselines(train_loader, val_loader, delta_t_f):
    """Exact masked MSE, RMSE, MAE, and per-bin MAE on validation targets."""
    train_sum = None
    train_cnt = None
    for data_i in train_loader:
        y = data_i["y_target"].double().cpu()
        m = data_i["y_mask"].double().cpu()
        if train_sum is None:
            train_sum = torch.zeros(y.shape[1], dtype=torch.float64)
            train_cnt = torch.zeros(y.shape[1], dtype=torch.float64)
        train_sum += (y * m).sum(dim=(0, 2))
        train_cnt += m.sum(dim=(0, 2))

    if train_sum is not None:
        global_mean = float(train_sum.sum().item() / max(1.0, train_cnt.sum().item()))
        node_mean = torch.where(
            train_cnt > 0, train_sum / train_cnt.clamp_min(1.0), torch.tensor(global_mean)
        ).double()
    else:
        node_mean = torch.zeros(1, dtype=torch.float64)

    stats = {
        "zero": {"se": 0.0, "ae": 0.0, "ae_bin": np.zeros(delta_t_f, dtype=np.float64)},
        "persistence": {"se": 0.0, "ae": 0.0, "ae_bin": np.zeros(delta_t_f, dtype=np.float64)},
        "node_mean": {"se": 0.0, "ae": 0.0, "ae_bin": np.zeros(delta_t_f, dtype=np.float64)},
    }
    total_obs = 0.0
    total_obs_bin = np.zeros(delta_t_f, dtype=np.float64)

    for data_i in val_loader:
        target = data_i["y_target"].double().cpu()
        mask = data_i["y_mask"].double().cpu()
        last_delay = data_i["x_dynamic"][:, -1, :, 2].double().cpu()

        preds = {
            "zero": torch.zeros_like(target),
            "persistence": last_delay.unsqueeze(-1).expand_as(target),
            "node_mean": node_mean.view(1, -1, 1).expand_as(target),
        }

        for name, pred in preds.items():
            diff = (pred - target) * mask
            abs_diff = diff.abs()
            stats[name]["se"] += (diff ** 2).sum().item()
            stats[name]["ae"] += abs_diff.sum().item()
            stats[name]["ae_bin"] += abs_diff.sum(dim=(0, 1)).numpy()

        total_obs += mask.sum().item()
        total_obs_bin += mask.sum(dim=(0, 1)).numpy()

    denom = max(1.0, total_obs)
    denom_bin = np.maximum(1.0, total_obs_bin)
    results = {}
    for name, s in stats.items():
        mse = s["se"] / denom
        results[name] = {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(s["ae"] / denom),
            "mae_per_bin": (s["ae_bin"] / denom_bin).tolist(),
        }
    return results


def print_baselines(baselines, bin_min):
    for name, m in baselines.items():
        print(
            f'Baseline [{name:<12}] MSE: {m["mse"]:.2f} | RMSE: {m["rmse"]:.2f}s | MAE: {m["mae"]:.2f}s'
        )
        print(f'  per-bin MAE          : {format_per_bin_mae(m["mae_per_bin"], bin_min)}')


def make_loader(dataset, batch_size, shuffle, seed, device, gpu_preload):
    if device.type == "cuda" and gpu_preload:
        dataset.to(device)
        return GPUBatchLoader(dataset, batch_size=batch_size, shuffle=shuffle, seed=seed)
    return PrefetchBatchLoader(dataset, batch_size=batch_size, shuffle=shuffle, seed=seed, device=device)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="graph_wavenet", choices=["graph_wavenet", "stgcn", "gru"])
    ap.add_argument("--name", type=str, default="gwnet_baseline")
    ap.add_argument("--dir_log", type=str, default="./log")
    ap.add_argument("--tensors_dir", type=str, default="./tensors_out")

    ap.add_argument("--delta_t", type=int, default=16)
    ap.add_argument("--delta_t_f", type=int, default=16)
    ap.add_argument("--in_dynamic", type=int, default=5)
    ap.add_argument("--in_sched", type=int, default=3)

    # Shared / graph options
    ap.add_argument(
        "--graph_mode",
        type=str,
        default=None,
        choices=["identity", "fwd", "fwd_bwd", "fwd_bwd_transfer", "track_sym", "adj_sym"],
        help="defaults to 'fwd_bwd_transfer' for graph_wavenet and 'track_sym' for stgcn",
    )
    ap.add_argument("--use_sched", type=str2bool, default=True)
    ap.add_argument("--dropout", type=float, default=0.3)

    # Graph WaveNet options
    ap.add_argument("--add_adaptive", type=str2bool, default=True)
    ap.add_argument("--adp_emb_dim", type=int, default=10)
    ap.add_argument("--residual_channels", type=int, default=32)
    ap.add_argument("--dilation_channels", type=int, default=32)
    ap.add_argument("--skip_channels", type=int, default=64)
    ap.add_argument("--end_channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--kernel_size", type=int, default=2)
    ap.add_argument("--gcn_order", type=int, default=2)

    # STGCN options
    ap.add_argument("--stgcn_channels", type=int, default=64)
    ap.add_argument("--stgcn_spatial_channels", type=int, default=16)
    ap.add_argument("--cheb_k", type=int, default=3)
    ap.add_argument("--stgcn_kernel_size", type=int, default=3)
    ap.add_argument("--stgcn_blocks", type=int, default=2)

    # GRU options
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--num_layers", type=int, default=2)

    # Training options
    ap.add_argument("--loss", type=str, default="mse", choices=["mse", "mae"])
    ap.add_argument("--batch_size_train", type=int, default=16)
    ap.add_argument("--batch_size_val", type=int, default=16)
    ap.add_argument("--train_stride", type=int, default=1,
                    help="subsampling stride for training windows (e.g. 4 cuts overlapping windows 4x; val is untouched)")
    ap.add_argument("--n_epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_min", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-6)
    ap.add_argument("--max_norm", type=float, default=10.0)
    ap.add_argument("--gpu_id", type=str, default="0")
    ap.add_argument("--gpu_preload", type=str2bool, default=False)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=str, default=None,
                    help="path to last_checkpoint.pth to resume training from (or 'auto' to load <exp_dir>/last_checkpoint.pth)")
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    exp_dir = Path(args.dir_log) / args.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(exp_dir))

    with open(exp_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() and args.gpu_id != "-1" else "cpu")

    print("loading training and validation datasets ...")
    train_dataset = SubwayDelayDataset(
        tensors_dir=args.tensors_dir,
        split="train",
        delta_t=args.delta_t,
        delta_t_f=args.delta_t_f,
    )
    if args.train_stride > 1:
        train_dataset.starts = train_dataset.starts[::args.train_stride].contiguous()
    val_dataset = SubwayDelayDataset(
        tensors_dir=args.tensors_dir,
        split="val",
        delta_t=args.delta_t,
        delta_t_f=args.delta_t_f,
    )

    train_loader = make_loader(
        train_dataset, args.batch_size_train, True, args.seed, device, args.gpu_preload
    )
    val_loader = make_loader(
        val_dataset, args.batch_size_val, False, args.seed, device, args.gpu_preload
    )

    num_nodes = train_dataset.n_points
    in_static = int(train_dataset.store.x_static.shape[1])
    bin_min = 1440 // int(val_dataset.store.splits_info["bins_per_day"])

    print(f"# nodes: {num_nodes} | in_static: {in_static} | bin_min: {bin_min}m")
    print(f"# training samples: {len(train_dataset)} | validation samples: {len(val_dataset)}")

    print("\ncomputing masked validation baselines ...")
    val_baselines = compute_val_baselines(train_loader, val_loader, args.delta_t_f)
    print_baselines(val_baselines, bin_min)

    graph_path = Path(args.tensors_dir) / "graph.npz"
    if args.model == "graph_wavenet":
        g_mode = args.graph_mode or "fwd_bwd_transfer"
        supports = build_supports(graph_path, mode=g_mode, device=device)
        print(
            f"\nbuilding graph_wavenet (graph_mode={g_mode}, "
            f"n_static_supports={len(supports)}, add_adaptive={args.add_adaptive}, use_sched={args.use_sched}) ..."
        )
        model = GraphWaveNet(
            num_nodes=num_nodes,
            in_dynamic=args.in_dynamic,
            in_static=in_static,
            in_sched=args.in_sched,
            delta_t_f=args.delta_t_f,
            supports=supports,
            add_adaptive=args.add_adaptive,
            adp_emb_dim=args.adp_emb_dim,
            use_sched=args.use_sched,
            residual_channels=args.residual_channels,
            dilation_channels=args.dilation_channels,
            skip_channels=args.skip_channels,
            end_channels=args.end_channels,
            kernel_size=args.kernel_size,
            blocks=args.blocks,
            layers=args.layers,
            gcn_order=args.gcn_order,
            dropout=args.dropout,
        ).to(device)
        extra_info = f"receptive_field: {model.receptive_field} | "
    elif args.model == "stgcn":
        g_mode = args.graph_mode or "track_sym"
        cheb_polys = build_cheb_polynomials(graph_path, mode=g_mode, k=args.cheb_k, device=device)
        print(
            f"\nbuilding stgcn (graph_mode={g_mode}, cheb_k={args.cheb_k}, "
            f"channels={args.stgcn_channels}, spatial={args.stgcn_spatial_channels}, use_sched={args.use_sched}) ..."
        )
        model = STGCN(
            in_dynamic=args.in_dynamic,
            in_static=in_static,
            in_sched=args.in_sched,
            delta_t_f=args.delta_t_f,
            cheb_polys=cheb_polys,
            cheb_k=args.cheb_k,
            hidden_channels=args.stgcn_channels,
            spatial_channels=args.stgcn_spatial_channels,
            kernel_size=args.stgcn_kernel_size,
            num_blocks=args.stgcn_blocks,
            dropout=args.dropout,
            use_sched=args.use_sched,
        ).to(device)
        extra_info = f"min_time_len: {model.min_time_len} | "
    elif args.model == "gru":
        print(
            f"\nbuilding gru (hidden_dim={args.hidden_dim}, num_layers={args.num_layers}, "
            f"dropout={args.dropout}, use_sched={args.use_sched}) ..."
        )
        model = GRUBaseline(
            in_dynamic=args.in_dynamic,
            in_static=in_static,
            in_sched=args.in_sched,
            delta_t_f=args.delta_t_f,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            use_sched=args.use_sched,
        ).to(device)
        extra_info = ""
    else:
        raise ValueError(f"Unknown model: {args.model}")

    n_params = count_parameters(model)
    print(f"{extra_info}trainable parameters: {n_params:,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epochs, eta_min=args.lr_min
    )

    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    start_epoch = 0
    best_val_mse = float("inf")
    history = []

    resume_path = None
    if args.resume is not None:
        resume_path = (exp_dir / "last_checkpoint.pth") if args.resume == "auto" else Path(args.resume)
    if resume_path is not None and resume_path.exists():
        print(f"resuming from {resume_path} ...")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"])
        best_val_mse = float(ckpt.get("best_val_mse", ckpt.get("val_mse", float("inf"))))
        metrics_path = exp_dir / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path, "r") as f:
                saved = json.load(f)
            history = saved.get("history", [])[:start_epoch]
        print(f"  resumed at epoch {start_epoch + 1}/{args.n_epochs} (best_val_mse={best_val_mse:.2f})")
    elif resume_path is not None:
        print(f"WARNING: resume checkpoint {resume_path} not found; starting from epoch 1.")

    for epoch in range(start_epoch, args.n_epochs):
        t_start = time.time()
        print(f"################# Epoch ({epoch + 1}/{args.n_epochs}) #################")

        # --- Train ---
        model.train()
        se_tr, ae_tr, obs_tr = 0.0, 0.0, 0.0
        pbar_tr = tqdm(train_loader, total=len(train_loader), smoothing=0.9)
        for data_i in pbar_tr:
            optimizer.zero_grad(set_to_none=True)
            x_dyn = data_i["x_dynamic"].to(device, non_blocking=True)
            x_stat = data_i["x_static"].to(device, non_blocking=True)
            x_sch = data_i["x_sched"].to(device, non_blocking=True)
            target = data_i["y_target"].to(device, non_blocking=True)
            mask = data_i["y_mask"].to(device, non_blocking=True)

            with autocast(device_type=device.type, dtype=amp_dtype):
                pred = model(x_dyn, x_stat, x_sch)
                loss = torch.nan_to_num(compute_masked_loss(pred, target, mask, args.loss))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)
            scaler.step(optimizer)
            scaler.update()

            m_d = mask.detach().double()
            diff = torch.nan_to_num(pred.detach().double() - target.double()) * m_d
            n_obs = m_d.sum().item()
            se_tr += (diff ** 2).sum().item()
            ae_tr += diff.abs().sum().item()
            obs_tr += n_obs
            pbar_tr.set_description(
                f"train {args.loss} {loss.item():.2f} | MAE {diff.abs().sum().item() / max(1.0, n_obs):.2f}s"
            )

        scheduler.step()
        tr_mse = se_tr / max(1.0, obs_tr)
        tr_mae = ae_tr / max(1.0, obs_tr)
        train_time_s = time.time() - t_start
        print(
            f"Training   masked MSE: {tr_mse:.2f} | RMSE: {np.sqrt(tr_mse):.2f}s | MAE: {tr_mae:.2f}s "
            f"({train_time_s:.1f}s)"
        )

        # --- Validate ---
        model.eval()
        se_val, ae_val, obs_val = 0.0, 0.0, 0.0
        ae_val_bin = np.zeros(args.delta_t_f, dtype=np.float64)
        obs_val_bin = np.zeros(args.delta_t_f, dtype=np.float64)

        with torch.no_grad():
            pbar_val = tqdm(val_loader, total=len(val_loader), smoothing=0.9)
            for data_i in pbar_val:
                x_dyn = data_i["x_dynamic"].to(device, non_blocking=True)
                x_stat = data_i["x_static"].to(device, non_blocking=True)
                x_sch = data_i["x_sched"].to(device, non_blocking=True)
                target = data_i["y_target"].to(device, non_blocking=True)
                mask = data_i["y_mask"].to(device, non_blocking=True)

                with autocast(device_type=device.type, dtype=amp_dtype):
                    pred = model(x_dyn, x_stat, x_sch)

                m_d = mask.double()
                diff = torch.nan_to_num(pred.double() - target.double()) * m_d
                abs_diff = diff.abs()
                n_obs = m_d.sum().item()
                se_val += (diff ** 2).sum().item()
                ae_val += abs_diff.sum().item()
                obs_val += n_obs
                ae_val_bin += abs_diff.sum(dim=(0, 1)).cpu().numpy()
                obs_val_bin += m_d.sum(dim=(0, 1)).cpu().numpy()
                pbar_val.set_description(
                    f"val MAE {abs_diff.sum().item() / max(1.0, n_obs):.2f}s"
                )

        val_mse = se_val / max(1.0, obs_val)
        val_mae = ae_val / max(1.0, obs_val)
        val_mae_per_bin = (ae_val_bin / np.maximum(1.0, obs_val_bin)).tolist()

        print(
            f"Validation masked MSE: {val_mse:.2f} | RMSE: {np.sqrt(val_mse):.2f}s | MAE: {val_mae:.2f}s"
        )
        print(f"  per-bin MAE          : {format_per_bin_mae(val_mae_per_bin, bin_min)}")
        print_baselines(val_baselines, bin_min)

        writer.add_scalars("Loss/MSE", {"train": tr_mse, "val": val_mse}, epoch + 1)
        writer.add_scalars("Error/MAE", {"train": tr_mae, "val": val_mae}, epoch + 1)
        writer.add_scalars(
            "Error/MAE_by_horizon",
            {f"+{(t + 1) * bin_min}m": mae for t, mae in enumerate(val_mae_per_bin)},
            epoch + 1,
        )
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch + 1)

        rec = {
            "epoch": epoch + 1,
            "train_time_s": train_time_s,
            "train_mse": tr_mse,
            "train_mae": tr_mae,
            "val_mse": val_mse,
            "val_rmse": float(np.sqrt(val_mse)),
            "val_mae": val_mae,
            "val_mae_per_bin": val_mae_per_bin,
        }
        history.append(rec)

        ckpt = {
            **rec,
            "params": n_params,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_mse": min(best_val_mse, val_mse),
            "val_baselines": val_baselines,
            "args": vars(args),
        }
        torch.save(ckpt, exp_dir / "last_checkpoint.pth")

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(ckpt, exp_dir / "best_model.pth")
            print(
                f"--> Saved new best model (val MSE: {best_val_mse:.2f} | "
                f"RMSE: {np.sqrt(best_val_mse):.2f}s | MAE: {val_mae:.2f}s)"
            )

        with open(exp_dir / "metrics.json", "w") as f:
            json.dump({"params": n_params, "baselines": val_baselines, "history": history}, f, indent=2)

        print("")

    writer.close()


if __name__ == "__main__":
    main()
