# ------------------------------------------------------------------
"""
Main script for training and validating SubMamba (Adapted from RiverMamba)
Uses live-train encoder inputs, GTFS static schedule decoder conditioning,
and masked MSE loss evaluated strictly on scheduled arrival nodes.

"""
# ------------------------------------------------------------------

import csv
import hashlib
import json
import os
import time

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
            delta_t=config.delta_t,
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


def append_csv(path, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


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
    Exact masked MSE, RMSE, MAE, and per-timebin MAE on validation scheduled-arrival cells (y_mask == 1)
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

    stats = {n: {'se': 0.0, 'ae': 0.0, 'ae_bin': 0.0} for n in ('zero', 'persistence', 'node_mean')}
    total_obs = 0.0
    total_obs_bin = 0.0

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
            stats[name]['ae_bin'] = stats[name]['ae_bin'] + diff.abs().sum(dim=(0, 1))
        total_obs += mask.sum().item()
        total_obs_bin = total_obs_bin + mask.sum(dim=(0, 1))

    denom = max(1.0, total_obs)
    results = {}
    for name, s in stats.items():
        mse = s['se'] / denom
        results[name] = {
            'mse': mse, 'rmse': float(np.sqrt(mse)), 'mae': float(s['ae'] / denom),
            'mae_per_bin': (s['ae_bin'] / total_obs_bin.clamp_min(1.0)).tolist(),
        }
    return results


def get_val_baselines(config, train_dataset, val_dataset, train_dataloader, val_dataloader, exp_dir, logger,
                      cache_name='val_baselines_cache.json'):
    key_src = json.dumps({
        'tensors_dir': str(config.tensors_dir),
        'delta_t': config.delta_t,
        'delta_t_f': config.delta_t_f,
        'n_points': config.n_points,
        'n_train': len(train_dataset),
        'n_val': len(val_dataset),
        'metrics': 'mae_per_bin',
    }, sort_keys=True)
    key = hashlib.md5(key_src.encode()).hexdigest()
    cache_path = os.path.join(exp_dir, cache_name)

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


def format_per_bin_mae(mae_per_bin, bin_min):
    return " | ".join(
        f"+{(t + 1) * bin_min}m: {mae:.2f}s" for t, mae in enumerate(mae_per_bin)
    )


def print_baselines(logger, baselines, bin_min=None):
    for name, m in baselines.items():
        log_string(
            logger,
            f'Baseline [{name:<12}] MSE: {m["mse"]:.2f} | RMSE: {m["rmse"]:.2f}s | MAE: {m["mae"]:.2f}s'
        )
        if bin_min is not None:
            log_string(logger, f'  per-bin MAE          : {format_per_bin_mae(m["mae_per_bin"], bin_min)}')


# ------------------------------------------------------------------
# One epoch (train or val)
# ------------------------------------------------------------------

def run_epoch(model, loader, device, amp_dtype, scaler=None, optimizer=None, max_norm=None,
              desc='', log_every=50, record=None):
    """
    Runs one pass over `loader`. If `optimizer` is given, trains; otherwise evaluates.
    All metric accumulation stays on the device in fp32/fp64-free form; the host
    only syncs every `log_every` steps and once at the end.
    Returns (masked_mse, masked_mae, n_nonfinite_steps).
    If a dict is passed as `record`, it is filled with the MSE / MAE per forecast step
    ('horizon_mse', 'horizon_mae') and, when training, 'step_loss' and 'step_grad_norm'.
    """
    training = optimizer is not None
    model.train(training)
    use_amp = amp_dtype != torch.float32

    se = torch.zeros((), device=device, dtype=torch.float32)
    ae = torch.zeros((), device=device, dtype=torch.float32)
    obs = torch.zeros((), device=device, dtype=torch.float32)
    nonfinite = torch.zeros((), device=device, dtype=torch.float32)

    horizon = 0.0  # [3, delta_t_f] = squared error, absolute error, observations
    step_loss, step_grad_norm = [], []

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
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                scaler.step(optimizer)
                scaler.update()

            # metrics, all on device
            m = mask.float()
            diff = torch.nan_to_num(pred.detach().float() - target.float()) * m
            se += diff.square().sum()
            ae += diff.abs().sum()
            obs += m.sum()
            if record is not None:
                horizon = horizon + torch.stack([
                    diff.square().sum((0, 1)), diff.abs().sum((0, 1)), m.sum((0, 1))
                ]).double()
                if training:  # tensors are kept on the device and synced once at the end
                    step_loss.append(loss.detach())
                    step_grad_norm.append(grad_norm.detach())

            if (i + 1) % log_every == 0:
                # single sync every `log_every` steps
                run_mse = (se / obs.clamp_min(1.0)).item()
                run_mae = (ae / obs.clamp_min(1.0)).item()
                pbar.set_description(f'{desc} MSE {run_mse:.2f} | MAE {run_mae:.2f}s')

    if record is not None:
        h = horizon.cpu()
        record['horizon_mse'] = (h[0] / h[2].clamp_min(1.0)).tolist()
        record['horizon_mae'] = (h[1] / h[2].clamp_min(1.0)).tolist()
        if training:
            record['step_loss'] = torch.stack(step_loss).float().cpu().tolist()
            record['step_grad_norm'] = torch.stack(step_grad_norm).float().cpu().tolist()

    denom = obs.clamp_min(1.0)
    mse = (se / denom).item()
    mae = (ae / denom).item()
    return mse, mae, int(nonfinite.item())


def build_dataset(config, split, days=None):
    return SubwayDelayDataset(
        tensors_dir=config.tensors_dir,
        split=split,
        delta_t=config.delta_t,
        delta_t_f=config.delta_t_f,
        n_points=config.n_points,
        graph_order=config.graph_vertex_order,
        days=days
    )


def build_train_loader(config, train_dataset, device, logger, samples_per_epoch=None):
    """
    Picks the fastest loader the hardware allows. Returns (make, train_dataloader), where
    make(dataset, batch_size) builds an evaluation loader of the same kind.
    """
    gpu_resident = bool(getattr(config, 'gpu_resident', False))
    fits_on_gpu = False
    if gpu_resident and device.type == 'cuda':
        need = train_dataset.nbytes()
        free = torch.cuda.mem_get_info(device)[0]
        on_gpu = train_dataset.starts.device.type == 'cuda'  # already moved by an earlier loader
        fits_on_gpu = on_gpu or need < 0.7 * free  # leave room for the model, activations and optimizer state
        log_string(logger, f"dataset needs {need / 1e9:.2f} GB, {free / 1e9:.2f} GB GPU memory free")
        if not fits_on_gpu:
            log_string(logger, "does not fit on the GPU -> using the CPU batched loader instead")

    use_batched_loader = bool(getattr(config, 'batched_loader', False)) or (gpu_resident and not fits_on_gpu)

    if fits_on_gpu:
        # Whole dataset lives on the GPU; batches are built by indexing (no workers, no H2D copies)
        def make(ds, batch_size, **kw):
            return GPUBatchLoader(ds.to(device), batch_size, **kw)
    elif use_batched_loader and device.type == 'cuda':
        # Data stays in RAM; vectorised batch building in a background thread, async copy to the GPU
        def make(ds, batch_size, **kw):
            return PrefetchBatchLoader(ds, batch_size, device=device, **kw)
    else:
        if samples_per_epoch is not None:
            raise ValueError("samples_per_epoch needs a GPU and --gpu_resident True")

        def make(ds, batch_size, shuffle=False, seed=0, n_samples=None):
            workers = config.n_workers_train if shuffle else config.n_workers_val
            return make_loader(ds, batch_size, shuffle, workers, config.pin_memory)

    train_dataloader = make(
        train_dataset, config.batch_size_train, shuffle=True, seed=config.seed, n_samples=samples_per_epoch
    )
    return make, train_dataloader


def train(config=None, train_days=None, samples_per_epoch=None, baseline_dir=None, evaluate_test=False):
    """
    Trains SubMamba and returns the metrics of the best validation epoch.
    config     : parsed config; read from the command line if None
    train_days : optional day indices (as in splits.json) to restrict the training split to
    samples_per_epoch : optional number of random training windows per epoch (redrawn every epoch)
    baseline_dir : where to cache the baselines (default: the run folder); share it between runs
    evaluate_test : also evaluate the best checkpoint on the test split
    Besides TensorBoard, the run folder gets epochs.csv (one row per epoch) and steps.csv (one per step).
    """
    if config is None:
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
    device = torch.device('cuda' if torch.cuda.is_available() and config.gpu_id != "-1" else 'cpu')

    # Dataloaders
    log_string(logger, "loading training and validation datasets ...")
    train_dataset = build_dataset(config, 'train', train_days)
    val_dataset = build_dataset(config, 'val')

    make_eval_loader, train_dataloader = build_train_loader(config, train_dataset, device, logger, samples_per_epoch)
    val_dataloader = make_eval_loader(val_dataset, config.batch_size_val)

    log_string(logger, f"# nodes (station, route, dir): {config.n_points} | static features: {config.in_static}")
    log_string(logger, f"# training samples  : {len(train_dataset)} "
                       f"(dropped {train_dataset.n_windows_empty} windows with no scheduled-arrival targets)")
    log_string(logger, f"# validation samples: {len(val_dataset)} "
                       f"(dropped {val_dataset.n_windows_empty} windows with no scheduled-arrival targets)")

    bin_min = 1440 // val_dataset.bins_per_day

    # Masked validation baselines (cached on disk after first run)
    log_string(logger, "\ncomputing masked validation baselines ...")
    baseline_dir = baseline_dir or exp_dir
    full_train_loader = train_dataloader if samples_per_epoch is None else make_eval_loader(
        train_dataset, config.batch_size_val)
    val_baselines = get_val_baselines(
        config, train_dataset, val_dataset, full_train_loader, val_dataloader, baseline_dir, logger
    )
    print_baselines(logger, val_baselines, bin_min=bin_min)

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

    start_epoch = 0
    best_loss_val = float('inf')
    best = {'val_mse': float('nan'), 'val_rmse': float('nan'), 'val_mae': float('nan'), 'best_epoch': None}
    mean_loss_val, mean_mae_val = float('nan'), float('nan')
    mae_val_per_bin = [float('nan')] * config.delta_t_f

    resume_arg = getattr(config, 'training_checkpoint', None)
    if resume_arg is not None:
        resume_path = os.path.join(exp_dir, 'last_checkpoint.pth') if resume_arg == 'auto' else resume_arg
        if os.path.exists(resume_path):
            log_string(logger, f'resuming training from {resume_path} ...')
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            lr_scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            start_epoch = int(ckpt['epoch'])
            best_loss_val = float(ckpt.get('best_val_loss', ckpt.get('val_loss', float('inf'))))
            mean_loss_val = float(ckpt.get('val_loss', float('nan')))
            mean_mae_val = float(ckpt.get('val_mae', float('nan')))
            mae_val_per_bin = ckpt.get('val_mae_per_bin', [float('nan')] * config.delta_t_f)
            best_ckpt_path = os.path.join(exp_dir, 'best_model.pth')
            if os.path.exists(best_ckpt_path):
                bckpt = torch.load(best_ckpt_path, map_location='cpu', weights_only=False)
                b_mse = float(bckpt.get('val_loss', best_loss_val))
                best = {
                    'val_mse': b_mse,
                    'val_rmse': float(np.sqrt(b_mse)) if np.isfinite(b_mse) else float('nan'),
                    'val_mae': float(bckpt.get('val_mae', float('nan'))),
                    'best_epoch': bckpt.get('epoch'),
                }
            log_string(logger, f'  resumed at epoch {start_epoch + 1}/{config.n_epochs} (best_val_loss={best_loss_val:.2f})')
        else:
            log_string(logger, f'WARNING: training_checkpoint {resume_path} not found; starting from epoch 1.')

    epochs_path = os.path.join(exp_dir, 'epochs.csv')
    steps_path = os.path.join(exp_dir, 'steps.csv')
    global_step = start_epoch * len(train_dataloader)

    log_string(logger, 'training on NYC Subway GTFS dataset ...\n')

    for epoch in range(start_epoch, config.n_epochs):
        log_string(logger, f'################# Epoch ({epoch + 1}/{config.n_epochs}) #################')

        # --- Training ---
        lr = optimizer.param_groups[0]['lr']
        rec_train, rec_val = {}, {}
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        t_start = time.time()
        mean_loss_train, mean_mae_train, nf_train = run_epoch(
            model, train_dataloader, device, amp_dtype,
            scaler=scaler, optimizer=optimizer, max_norm=max_norm,
            desc='train', log_every=log_every, record=rec_train,
        )
        train_sec = time.time() - t_start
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
        val_sec = float('nan')
        if do_val:
            t_start = time.time()
            mean_loss_val, mean_mae_val, nf_val = run_epoch(
                model, val_dataloader, device, amp_dtype, desc='val', log_every=log_every, record=rec_val,
            )
            val_sec = time.time() - t_start
            mae_val_per_bin = rec_val['horizon_mae']
            log_string(
                logger,
                f'Validation masked MSE: {mean_loss_val:.2f} | RMSE: {np.sqrt(mean_loss_val):.2f}s | MAE: {mean_mae_val:.2f}s'
            )
            if nf_val:
                log_string(logger, f'WARNING: {nf_val} non-finite validation loss step(s) this epoch')
            log_string(logger, f"  per-bin MAE          : {format_per_bin_mae(rec_val['horizon_mae'], bin_min)}")
            print_baselines(logger, val_baselines, bin_min=bin_min)

            writer.add_scalars("Loss/MSE", {'val': mean_loss_val}, epoch + 1)
            writer.add_scalars("Error/MAE", {'val': mean_mae_val}, epoch + 1)
            writer.add_scalars(
                "Error/MAE_by_horizon",
                {f'+{(t + 1) * bin_min}m': mae for t, mae in enumerate(rec_val['horizon_mae'])},
                epoch + 1,
            )

        # --- Per-step and per-epoch logs ---
        steps = [
            {'epoch': epoch + 1, 'step': global_step + i + 1, 'lr': lr, 'loss_mse': l, 'grad_norm': g}
            for i, (l, g) in enumerate(zip(rec_train['step_loss'], rec_train['step_grad_norm']))
        ]
        global_step += len(steps)
        append_csv(steps_path, steps)
        for row in steps[::10]:
            writer.add_scalar("Step/loss_mse", row['loss_mse'], row['step'])
            writer.add_scalar("Step/grad_norm", row['grad_norm'], row['step'])

        grad_norms = np.asarray(rec_train['step_grad_norm'])
        nan = float('nan')
        epoch_row = {
            'epoch': epoch + 1, 'lr': lr,
            'train_mse': mean_loss_train, 'train_rmse': float(np.sqrt(mean_loss_train)), 'train_mae': mean_mae_train,
            'val_mse': mean_loss_val if do_val else nan,
            'val_rmse': float(np.sqrt(mean_loss_val)) if do_val else nan,
            'val_mae': mean_mae_val if do_val else nan,
            'grad_norm_mean': float(grad_norms.mean()), 'grad_norm_sd': float(grad_norms.std()),
            'grad_norm_max': float(grad_norms.max()), 'nonfinite_steps': nf_train,
            'train_sec': train_sec, 'val_sec': val_sec,
            'gpu_mem_gb': torch.cuda.max_memory_allocated(device) / 1e9 if device.type == 'cuda' else nan,
        }
        for h in range(config.delta_t_f):
            epoch_row[f'val_rmse_h{h + 1}'] = float(np.sqrt(rec_val['horizon_mse'][h])) if do_val else nan
            epoch_row[f'val_mae_h{h + 1}'] = rec_val['horizon_mae'][h] if do_val else nan
        append_csv(epochs_path, [epoch_row])
        writer.add_scalar("Grad/norm_mean", epoch_row['grad_norm_mean'], epoch + 1)
        writer.add_scalar("Time/train_sec", train_sec, epoch + 1)

        # --- Save Checkpoints ---
        if do_val and mean_loss_val < best_loss_val:
            best_loss_val = mean_loss_val
            best = {'val_mse': mean_loss_val, 'val_rmse': float(np.sqrt(mean_loss_val)),
                    'val_mae': mean_mae_val, 'best_epoch': epoch + 1}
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
            'val_mae_per_bin': mae_val_per_bin,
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

    if evaluate_test and best['best_epoch'] is not None:
        # Only the best validation checkpoint is scored on the test split
        test_dataset = build_dataset(config, 'test')
        test_dataloader = make_eval_loader(test_dataset, config.batch_size_val)
        checkpoint = torch.load(os.path.join(exp_dir, 'best_model.pth'), map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        rec_test = {}
        test_mse, test_mae, _ = run_epoch(
            model, test_dataloader, device, amp_dtype, desc='test', log_every=log_every, record=rec_test)
        best.update(test_mse=test_mse, test_rmse=float(np.sqrt(test_mse)), test_mae=test_mae)
        for h in range(config.delta_t_f):
            best[f'test_rmse_h{h + 1}'] = float(np.sqrt(rec_test['horizon_mse'][h]))
            best[f'test_mae_h{h + 1}'] = rec_test['horizon_mae'][h]
        log_string(logger, f"Test (best epoch {best['best_epoch']}) RMSE: {best['test_rmse']:.2f}s | MAE: {test_mae:.2f}s")
        log_string(logger, f"  per-bin MAE          : {format_per_bin_mae(rec_test['horizon_mae'], bin_min)}")
        log_string(logger, "test baselines:")
        print_baselines(logger, get_val_baselines(
            config, train_dataset, test_dataset, full_train_loader, test_dataloader, baseline_dir, logger,
            cache_name='test_baselines_cache.json'), bin_min=bin_min)

    writer.close()
    return best


def measure_speed(config, train_days=None, n_steps=40, n_warmup=10):
    """Seconds per training window and per evaluation window on this machine."""
    device = torch.device('cuda')
    train_dataset = build_dataset(config, 'train', train_days)
    timings = []
    model = Model(config).to(device)
    optimizer = get_optimizer(model, config, device)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=amp_dtype == torch.float16)
    for opt, batch_size in ((optimizer, config.batch_size_train), (None, config.batch_size_val)):
        for steps in (n_warmup, n_steps):  # the first pass only warms up
            _, loader = build_train_loader(config, train_dataset, device, DummyLogger(), steps * batch_size)
            start = time.time()
            run_epoch(model, loader, device, amp_dtype, scaler=scaler, optimizer=opt, max_norm=config.max_norm,
                      desc='speed test', record={})
            elapsed = time.time() - start
        timings.append(elapsed / loader.n_samples)
    return tuple(timings)


if __name__ == '__main__':
    train()