# ------------------------------------------------------------------
"""
Main script for training and validating SubMamba (Adapted from RiverMamba)
Uses live-train encoder inputs, GTFS static schedule decoder conditioning,
and masked MSE loss evaluated strictly on scheduled arrival nodes.

"""
# ------------------------------------------------------------------

import hashlib
import json
import os

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# SubMamba Modules
import config as config_file
from dataset.dataset import GPUBatchLoader, PrefetchBatchLoader, SubwayDelayDataset
from model.Mamba2_decoder import Mamba2 as DecoderMamba2
from model.Mamba2_encoder import Mamba2 as EncoderMamba2
from model.MLP_head import MLP as RegressionHead

np.set_printoptions(suppress=True)
torch.set_printoptions(sci_mode=False)
np.seterr(divide='ignore', invalid='ignore')

# Free speedups for any op that falls back to fp32 matmul / conv
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True


class Model(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = EncoderMamba2(
            in_dynamic=config.in_dynamic,
            in_static=config.in_static,
            embed_dynamic=config.en_embed_dim[0],
            embed_dim=config.en_embed_dim,
            depths=config.en_depths,
            grouping_size=config.en_grouping_size,
            d_state=config.en_d_state,
            d_conv=config.en_d_conv,
            expand=config.en_expand,
            ngroups=[config.en_ngroups] * len(config.en_embed_dim),
            headdim=[config.en_headdim] * len(config.en_embed_dim),
            chunk_size=[config.en_chunk_size] * len(config.en_embed_dim),
        )
        self.decoder = DecoderMamba2(
            in_features=config.en_embed_dim[-1],
            in_static=config.in_static,
            in_sched=config.in_sched,
            delta_t_f=config.delta_t_f,
            embed_dim=config.de_embed_dim,
            depths=config.de_depths,
            grouping_size=config.de_grouping_size,
            d_state=config.de_d_state,
            d_conv=config.de_d_conv,
            expand=config.de_expand,
            ngroups=[config.de_ngroups],
            headdim=[config.de_headdim],
            chunk_size=[config.de_chunk_size],
        )
        self.head = RegressionHead(
            embed_dim=config.de_embed_dim[-1],
            embed_dim_all=config.de_embed_dim[-1] * config.delta_t_f,
            hidden_dim=config.head_hidden_dim,
            out_dim=config.delta_t_f
        )

    def forward(self, x_dynamic, x_static, x_sched, graph_order, y_target=None, y_mask=None):
        # 1. Encode live train state: [B, T, P, K]
        enc_out = self.encoder(x_dynamic, x_static, graph_order)

        # 2. Slice last timestep to match DecoderMamba2's expected [B, 1, P, K] input
        enc_last = enc_out[:, -1:, :, :]

        # 3. Decode conditioned on future GTFS scheduled arrivals
        x_future = self.decoder(enc_last, x_static, graph_order, x_sched=x_sched)

        # 4. Predict lead time sequence; do loss math in fp32 (bf16/fp16 safe)
        pred = self.head(enc_last, x_future).squeeze(1).float()  # [B, P, delta_t_f]

        loss = None
        if y_target is not None:
            sq_err = (pred - y_target.float()) ** 2
            if y_mask is not None:
                m = y_mask.float()
                loss = (sq_err * m).sum() / m.sum().clamp_min(1.0)
            else:
                loss = sq_err.mean()

        return pred, loss


class DummyLogger:
    def info(self, msg):
        print(msg)


def log_string(logger, msg):
    logger.info(msg)


def get_optimizer(model, config, device):
    kwargs = dict(lr=config.lr, weight_decay=config.weight_decay)
    if device.type == 'cuda':
        try:
            return torch.optim.Adam(model.parameters(), fused=True, **kwargs)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.Adam(model.parameters(), **kwargs)


def get_learning_scheduler(optimizer, config):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.n_epochs, eta_min=config.lr_min)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(state, filepath):
    # write to temp then rename so a crash mid-save can't corrupt the checkpoint
    tmp = filepath + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, filepath)


def make_loader(dataset, batch_size, shuffle, n_workers, pin_memory):
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
        num_workers=n_workers,
    )
    if n_workers > 0:
        kwargs['persistent_workers'] = True
        kwargs['prefetch_factor'] = 4
    return torch.utils.data.DataLoader(dataset, **kwargs)


# ------------------------------------------------------------------
# Baselines (cached: they only depend on the data, not on the model)
# ------------------------------------------------------------------

def compute_val_baselines(train_dataloader, val_dataloader):
    """
    Exact masked MSE, RMSE, and MAE on validation scheduled-arrival cells (y_mask == 1)
    for three baselines:
      1. zero        : predicts 0.0 everywhere
      2. persistence : repeats the last active train delay at each node (x_dynamic[:, -1, :, 2])
      3. node_mean   : predicts each node's masked mean delay from train
    """
    train_sum = None
    train_cnt = None
    for data_i in train_dataloader:
        y = data_i['y_target'].cpu().double()
        m = data_i['y_mask'].cpu().double()
        if train_sum is None:
            train_sum = torch.zeros(y.shape[1], dtype=torch.float64)
            train_cnt = torch.zeros(y.shape[1], dtype=torch.float64)
        train_sum += (y * m).sum(dim=(0, 2))
        train_cnt += m.sum(dim=(0, 2))

    if train_sum is not None:
        global_mean = float(train_sum.sum().item() / max(1.0, train_cnt.sum().item()))
        node_mean = torch.where(
            train_cnt > 0, train_sum / train_cnt.clamp_min(1.0), torch.tensor(global_mean, dtype=torch.float64)
        )
    else:
        node_mean = torch.zeros(1, dtype=torch.float64)

    stats = {n: {'se': 0.0, 'ae': 0.0} for n in ('zero', 'persistence', 'node_mean')}
    total_obs = 0.0

    for data_i in val_dataloader:
        target = data_i['y_target'].cpu().double()
        mask = data_i['y_mask'].cpu().double()
        last_delay = data_i['x_dynamic'][:, -1, :, 2].cpu().double()

        preds = {
            'zero': torch.zeros_like(target),
            'persistence': last_delay.unsqueeze(-1).expand_as(target),
            'node_mean': node_mean.view(1, -1, 1).expand_as(target),
        }
        for name, pred in preds.items():
            diff = (pred - target) * mask
            stats[name]['se'] += (diff ** 2).sum().item()
            stats[name]['ae'] += diff.abs().sum().item()
        total_obs += mask.sum().item()

    denom = max(1.0, total_obs)
    results = {}
    for name, s in stats.items():
        mse = s['se'] / denom
        results[name] = {'mse': mse, 'rmse': float(np.sqrt(mse)), 'mae': float(s['ae'] / denom)}
    return results


def get_val_baselines(config, train_dataset, val_dataset, train_dataloader, val_dataloader, exp_dir, logger):
    key_src = json.dumps({
        'tensors_dir': str(config.tensors_dir),
        'delta_t': config.delta_t,
        'delta_t_f': config.delta_t_f,
        'n_points': config.n_points,
        'n_train': len(train_dataset),
        'n_val': len(val_dataset),
    }, sort_keys=True)
    key = hashlib.md5(key_src.encode()).hexdigest()
    cache_path = os.path.join(exp_dir, 'val_baselines_cache.json')

    if os.path.exists(cache_path):
        try:
            with open(cache_path) as f:
                cached = json.load(f)
            if cached.get('key') == key:
                log_string(logger, "(loaded cached baselines)")
                return cached['baselines']
        except (OSError, ValueError):
            pass

    baselines = compute_val_baselines(train_dataloader, val_dataloader)
    with open(cache_path, 'w') as f:
        json.dump({'key': key, 'baselines': baselines}, f)
    return baselines


def print_baselines(logger, baselines):
    for name, m in baselines.items():
        log_string(
            logger,
            f'Baseline [{name:<12}] MSE: {m["mse"]:.2f} | RMSE: {m["rmse"]:.2f}s | MAE: {m["mae"]:.2f}s'
        )


# ------------------------------------------------------------------
# One epoch (train or val)
# ------------------------------------------------------------------

def run_epoch(model, loader, device, amp_dtype, scaler=None, optimizer=None, max_norm=None,
              desc='', log_every=50):
    """
    Runs one pass over `loader`. If `optimizer` is given, trains; otherwise evaluates.
    All metric accumulation stays on the device in fp32/fp64-free form; the host
    only syncs every `log_every` steps and once at the end.
    Returns (masked_mse, masked_mae, n_nonfinite_steps).
    """
    training = optimizer is not None
    model.train(training)
    use_amp = amp_dtype != torch.float32

    se = torch.zeros((), device=device, dtype=torch.float32)
    ae = torch.zeros((), device=device, dtype=torch.float32)
    obs = torch.zeros((), device=device, dtype=torch.float32)
    nonfinite = torch.zeros((), device=device, dtype=torch.float32)

    pbar = tqdm(enumerate(loader), total=len(loader), smoothing=0.9, mininterval=1.0, postfix=f"  {desc}")

    grad_ctx = torch.enable_grad() if training else torch.inference_mode()
    with grad_ctx:
        for i, data_i in pbar:
            x_dyn = data_i['x_dynamic'].to(device, non_blocking=True)
            x_sta = data_i['x_static'].to(device, non_blocking=True)
            x_sch = data_i['x_sched'].to(device, non_blocking=True)
            g_ord = data_i['graph_vertex_order'].to(device, non_blocking=True).long()
            target = data_i['y_target'].to(device, non_blocking=True)
            mask = data_i['y_mask'].to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred, loss = model(x_dyn, x_sta, x_sch, g_ord, target, mask)

            # track (rather than silently hide) non-finite losses, without a host sync
            nonfinite += (~torch.isfinite(loss)).float()
            loss = torch.nan_to_num(loss)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                scaler.step(optimizer)
                scaler.update()

            # metrics, all on device
            m = mask.float()
            diff = torch.nan_to_num(pred.detach().float() - target.float()) * m
            se += diff.square().sum()
            ae += diff.abs().sum()
            obs += m.sum()

            if (i + 1) % log_every == 0:
                # single sync every `log_every` steps
                run_mse = (se / obs.clamp_min(1.0)).item()
                run_mae = (ae / obs.clamp_min(1.0)).item()
                pbar.set_description(f'{desc} MSE {run_mse:.2f} | MAE {run_mae:.2f}s')

    denom = obs.clamp_min(1.0)
    mse = (se / denom).item()
    mae = (ae / denom).item()
    return mse, mae, int(nonfinite.item())


def train():
    config = config_file.read_arguments(train=True, print=False, save=True)
    logger = DummyLogger()

    exp_dir = os.path.join(config.dir_log, config.name)
    os.makedirs(exp_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=exp_dir)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # Optional knobs (fall back to defaults if not in config)
    # your config already defines --val_every_n_epochs (the original script just ignored it)
    val_every = max(1, int(getattr(config, 'val_every_n_epochs', 1)))
    compile_head = bool(getattr(config, 'compile_head', False))
    log_every = int(getattr(config, 'log_every', 50))
    gpu_resident = bool(getattr(config, 'gpu_resident', False))
    device = torch.device('cuda' if torch.cuda.is_available() and config.gpu_id != "-1" else 'cpu')

    # Dataloaders
    log_string(logger, "loading training and validation datasets ...")
    train_dataset = SubwayDelayDataset(
        tensors_dir=config.tensors_dir,
        split='train',
        delta_t=config.delta_t,
        delta_t_f=config.delta_t_f,
        n_points=config.n_points,
        graph_order=config.graph_vertex_order
    )
    val_dataset = SubwayDelayDataset(
        tensors_dir=config.tensors_dir,
        split='val',
        delta_t=config.delta_t,
        delta_t_f=config.delta_t_f,
        n_points=config.n_points,
        graph_order=config.graph_vertex_order
    )

    fits_on_gpu = False
    if gpu_resident and device.type == 'cuda':
        need = train_dataset.nbytes()
        free = torch.cuda.mem_get_info(device)[0]
        fits_on_gpu = need < 0.7 * free  # leave room for the model, activations and optimizer state
        log_string(logger, f"dataset needs {need / 1e9:.2f} GB, {free / 1e9:.2f} GB GPU memory free")
        if not fits_on_gpu:
            log_string(logger, "does not fit on the GPU -> using the CPU batched loader instead")

    use_batched_loader = bool(getattr(config, 'batched_loader', False)) or (gpu_resident and not fits_on_gpu)

    if fits_on_gpu:
        # Whole dataset lives on the GPU; batches are built by indexing (no workers, no H2D copies)
        train_dataset.to(device)
        val_dataset.to(device)
        train_dataloader = GPUBatchLoader(train_dataset, config.batch_size_train, shuffle=True, seed=config.seed)
        val_dataloader = GPUBatchLoader(val_dataset, config.batch_size_val, shuffle=False)
    elif use_batched_loader and device.type == 'cuda':
        # Data stays in RAM; vectorised batch building in a background thread, async copy to the GPU
        train_dataloader = PrefetchBatchLoader(
            train_dataset, config.batch_size_train, shuffle=True, seed=config.seed, device=device
        )
        val_dataloader = PrefetchBatchLoader(val_dataset, config.batch_size_val, shuffle=False, device=device)
    else:
        train_dataloader = make_loader(
            train_dataset, config.batch_size_train, True, config.n_workers_train, config.pin_memory
        )
        val_dataloader = make_loader(
            val_dataset, config.batch_size_val, False, config.n_workers_val, config.pin_memory
        )

    log_string(logger, f"# nodes (station, route, dir): {config.n_points} | static features: {config.in_static}")
    log_string(logger, f"# training samples  : {len(train_dataset)} "
                       f"(dropped {train_dataset.n_windows_empty} windows with no scheduled-arrival targets)")
    log_string(logger, f"# validation samples: {len(val_dataset)} "
                       f"(dropped {val_dataset.n_windows_empty} windows with no scheduled-arrival targets)")

    # Masked validation baselines (cached on disk after first run)
    log_string(logger, "\ncomputing masked validation baselines ...")
    val_baselines = get_val_baselines(
        config, train_dataset, val_dataset, train_dataloader, val_dataloader, exp_dir, logger
    )
    print_baselines(logger, val_baselines)

    # Model setup
    log_string(logger, "\nloading the model ...")
    model = Model(config).to(device)

    if compile_head:
        # Mamba Triton kernels often don't compile cleanly; the head is safe.
        model.head = torch.compile(model.head)

    log_string(logger, "model parameters ...")
    log_string(logger, f"all parameters: {count_parameters(model)}\n")

    optimizer = get_optimizer(model, config, device)
    lr_scheduler = get_learning_scheduler(optimizer, config)

    use_bf16 = device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == 'cuda' else torch.float32)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and amp_dtype == torch.float16))
    max_norm = config.max_norm

    best_loss_val = float('inf')
    mean_loss_val, mean_mae_val = float('nan'), float('nan')

    log_string(logger, 'training on NYC Subway GTFS dataset ...\n')

    for epoch in range(config.n_epochs):
        log_string(logger, f'################# Epoch ({epoch + 1}/{config.n_epochs}) #################')

        # --- Training ---
        mean_loss_train, mean_mae_train, nf_train = run_epoch(
            model, train_dataloader, device, amp_dtype,
            scaler=scaler, optimizer=optimizer, max_norm=max_norm,
            desc='train', log_every=log_every,
        )
        lr_scheduler.step()
        log_string(
            logger,
            f'Training   masked MSE: {mean_loss_train:.2f} | RMSE: {np.sqrt(mean_loss_train):.2f}s | MAE: {mean_mae_train:.2f}s'
        )
        if nf_train:
            log_string(logger, f'WARNING: {nf_train} non-finite training loss step(s) this epoch')

        writer.add_scalars("Loss/MSE", {'train': mean_loss_train}, epoch + 1)
        writer.add_scalars("Error/MAE", {'train': mean_mae_train}, epoch + 1)
        writer.add_scalar("LR", optimizer.param_groups[0]['lr'], epoch + 1)

        # --- Validation (every `val_every` epochs, and always on the last one) ---
        do_val = ((epoch + 1) % val_every == 0) or (epoch + 1 == config.n_epochs)
        if do_val:
            mean_loss_val, mean_mae_val, nf_val = run_epoch(
                model, val_dataloader, device, amp_dtype, desc='val', log_every=log_every,
            )
            log_string(
                logger,
                f'Validation masked MSE: {mean_loss_val:.2f} | RMSE: {np.sqrt(mean_loss_val):.2f}s | MAE: {mean_mae_val:.2f}s'
            )
            if nf_val:
                log_string(logger, f'WARNING: {nf_val} non-finite validation loss step(s) this epoch')
            print_baselines(logger, val_baselines)

            writer.add_scalars("Loss/MSE", {'val': mean_loss_val}, epoch + 1)
            writer.add_scalars("Error/MAE", {'val': mean_mae_val}, epoch + 1)

        # --- Save Checkpoints ---
        if do_val and mean_loss_val < best_loss_val:
            best_loss_val = mean_loss_val
            is_best = True
        else:
            is_best = False

        checkpoint_state = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': lr_scheduler.state_dict(),
            'train_loss': mean_loss_train,
            'train_mae': mean_mae_train,
            'val_loss': mean_loss_val,
            'val_mae': mean_mae_val,
            'best_val_loss': best_loss_val,
            'val_baselines': val_baselines,
        }

        save_checkpoint(checkpoint_state, os.path.join(exp_dir, 'last_checkpoint.pth'))

        if is_best:
            save_checkpoint(checkpoint_state, os.path.join(exp_dir, 'best_model.pth'))
            log_string(
                logger,
                f'--> Saved new best model (val MSE: {best_loss_val:.2f} | RMSE: {np.sqrt(best_loss_val):.2f}s | MAE: {mean_mae_val:.2f}s)'
            )

        log_string(logger, '')

    writer.close()


if __name__ == '__main__':
    train()