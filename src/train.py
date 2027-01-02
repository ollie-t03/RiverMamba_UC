# ------------------------------------------------------------------
"""
Main script for training and validating SubMamba (Adapted from RiverMamba)
Uses live-train encoder inputs, GTFS static schedule decoder conditioning,
and masked MSE loss evaluated strictly on scheduled arrival nodes.
"""
# ------------------------------------------------------------------

import os

import numpy as np
import torch
from torch import autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# SubMamba Modules
import config as config_file
from dataset.dataset import SubwayDelayDataset
from model.Mamba2_decoder import Mamba2 as DecoderMamba2
from model.Mamba2_encoder import Mamba2 as EncoderMamba2
from model.MLP_head import MLP as RegressionHead

np.set_printoptions(suppress=True)
torch.set_printoptions(sci_mode=False)
np.seterr(divide='ignore', invalid='ignore')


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

        # 3. Decode conditioned on future GTFS scheduled arrivals: list of delta_t_f tensors [B, 1, P, K]
        x_future = self.decoder(enc_last, x_static, graph_order, x_sched=x_sched)

        # 4. Predict lead time sequence
        pred = self.head(enc_last, x_future)  # [B, 1, P, delta_t_f]
        pred = pred.squeeze(1)                # [B, P, delta_t_f]

        loss = None
        if y_target is not None:
            sq_err = (pred - y_target) ** 2
            if y_mask is not None:
                denom = y_mask.sum().clamp_min(1.0)
                loss = (sq_err * y_mask).sum() / denom
            else:
                loss = sq_err.mean()

        return pred, loss


class DummyLogger:
    def info(self, msg):
        print(msg)


def log_string(logger, msg):
    logger.info(msg)


def get_optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)


def get_learning_scheduler(optimizer, config):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.n_epochs, eta_min=config.lr_min)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(state, filepath):
    torch.save(state, filepath)


def compute_val_baselines(train_dataloader, val_dataloader, delta_t_f):
    """
    Computes exact masked MSE, RMSE, MAE, and per-timebin MAE on validation
    scheduled-arrival cells (y_mask == 1) for three baselines:
      1. zero        : predicts 0.0 everywhere
      2. persistence : repeats the last active train delay at each node (x_dynamic[:, -1, :, 2])
      3. node_mean   : predicts each (station, route, dir) node's masked mean delay from train
    """
    train_sum = None
    train_cnt = None
    for data_i in train_dataloader:
        y = data_i['y_target'].double()  # [B, P, delta_t_f]
        m = data_i['y_mask'].double()    # [B, P, delta_t_f]
        if train_sum is None:
            train_sum = torch.zeros(y.shape[1], dtype=torch.float64)
            train_cnt = torch.zeros(y.shape[1], dtype=torch.float64)
        train_sum += (y * m).sum(dim=(0, 2))
        train_cnt += m.sum(dim=(0, 2))

    if train_sum is not None:
        global_mean = float(train_sum.sum().item() / max(1.0, train_cnt.sum().item()))
        node_mean = torch.where(train_cnt > 0, train_sum / train_cnt.clamp_min(1.0), torch.tensor(global_mean)).float()
    else:
        node_mean = torch.zeros(1)

    stats = {
        'zero': {'se': 0.0, 'ae': 0.0, 'ae_bin': np.zeros(delta_t_f, dtype=np.float64)},
        'persistence': {'se': 0.0, 'ae': 0.0, 'ae_bin': np.zeros(delta_t_f, dtype=np.float64)},
        'node_mean': {'se': 0.0, 'ae': 0.0, 'ae_bin': np.zeros(delta_t_f, dtype=np.float64)},
    }
    total_obs = 0.0
    total_obs_bin = np.zeros(delta_t_f, dtype=np.float64)

    for data_i in val_dataloader:
        target = data_i['y_target'].double()                     # [B, P, delta_t_f]
        mask = data_i['y_mask'].double()                         # [B, P, delta_t_f]
        last_delay = data_i['x_dynamic'][:, -1, :, 2].double()   # [B, P] (active_delay channel)

        preds = {
            'zero': torch.zeros_like(target),
            'persistence': last_delay.unsqueeze(-1).expand_as(target),
            'node_mean': node_mean.double().view(1, -1, 1).expand_as(target),
        }

        for name, pred in preds.items():
            diff = (pred - target) * mask
            abs_diff = diff.abs()
            stats[name]['se'] += (diff ** 2).sum().item()
            stats[name]['ae'] += abs_diff.sum().item()
            stats[name]['ae_bin'] += abs_diff.sum(dim=(0, 1)).numpy()

        total_obs += mask.sum().item()
        total_obs_bin += mask.sum(dim=(0, 1)).numpy()

    denom = max(1.0, total_obs)
    denom_bin = np.maximum(1.0, total_obs_bin)
    results = {}
    for name, s in stats.items():
        mse = s['se'] / denom
        results[name] = {
            'mse': mse,
            'rmse': float(np.sqrt(mse)),
            'mae': float(s['ae'] / denom),
            'mae_per_bin': (s['ae_bin'] / denom_bin).tolist(),
        }
    return results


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
        if bin_min is not None and 'mae_per_bin' in m:
            log_string(
                logger,
                f'  per-bin MAE          : {format_per_bin_mae(m["mae_per_bin"], bin_min)}'
            )


def train():
    config = config_file.read_arguments(train=True, print=False, save=True)
    logger = DummyLogger()

    exp_dir = os.path.join(config.dir_log, config.name)
    os.makedirs(exp_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=exp_dir)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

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

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.batch_size_train,
        shuffle=True,
        pin_memory=config.pin_memory,
        num_workers=config.n_workers_train
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.batch_size_val,
        shuffle=False,
        pin_memory=config.pin_memory,
        num_workers=config.n_workers_val
    )

    log_string(logger, f"# nodes (station, route, dir): {config.n_points} | static features: {config.in_static}")
    log_string(logger, f"# training samples  : {len(train_dataset)}")
    log_string(logger, f"# validation samples: {len(val_dataset)}")

    bin_min = 1440 // val_dataset.bins_per_day

    # Compute masked validation baselines before starting training
    log_string(logger, "\ncomputing masked validation baselines ...")
    val_baselines = compute_val_baselines(train_dataloader, val_dataloader, config.delta_t_f)
    print_baselines(logger, val_baselines, bin_min=bin_min)

    # Model setup
    log_string(logger, "\nloading the model ...")
    device = torch.device('cuda' if torch.cuda.is_available() and config.gpu_id != "-1" else 'cpu')
    model = Model(config).to(device)

    log_string(logger, "model parameters ...")
    log_string(logger, f"all parameters: {count_parameters(model)}\n")

    optimizer = get_optimizer(model, config)
    lr_scheduler = get_learning_scheduler(optimizer, config)

    use_bf16 = device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == 'cuda' else torch.float32)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and amp_dtype == torch.float16))
    max_norm = config.max_norm

    start_epoch = 0
    best_loss_val = float('inf')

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
            log_string(logger, f'  resumed at epoch {start_epoch + 1}/{config.n_epochs} (best_val_loss={best_loss_val:.2f})')
        else:
            log_string(logger, f'WARNING: training_checkpoint {resume_path} not found; starting from epoch 1.')

    log_string(logger, 'training on NYC Subway GTFS dataset ...\n')

    for epoch in range(start_epoch, config.n_epochs):
        log_string(logger, f'################# Epoch ({epoch + 1}/{config.n_epochs}) #################')

        # --- Training ---
        model.train()
        se_train = 0.0
        ae_train = 0.0
        obs_train = 0.0

        pbar_train = tqdm(enumerate(train_dataloader), total=len(train_dataloader), smoothing=0.9, postfix="  training")
        for i, data_i in pbar_train:
            optimizer.zero_grad(set_to_none=True)
            target = data_i['y_target'].to(device)
            mask = data_i['y_mask'].to(device)

            with autocast(device_type=device.type, dtype=amp_dtype):
                pred, loss = model(
                    data_i['x_dynamic'].to(device),
                    data_i['x_static'].to(device),
                    data_i['x_sched'].to(device),
                    data_i['graph_vertex_order'].to(device).long(),
                    target,
                    mask,
                )
                loss = torch.nan_to_num(loss)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()

            m_d = mask.detach().double()
            diff = torch.nan_to_num(pred.detach().double() - target.double()) * m_d
            n_obs = m_d.sum().item()
            se_train += (diff ** 2).sum().item()
            ae_train += diff.abs().sum().item()
            obs_train += n_obs
            batch_mae = diff.abs().sum().item() / max(1.0, n_obs)
            pbar_train.set_description(f'train loss {loss.item():.2f} | MAE {batch_mae:.2f}s', refresh=True)

        lr_scheduler.step()
        denom_train = max(1.0, obs_train)
        mean_loss_train = se_train / denom_train
        mean_mae_train = ae_train / denom_train
        log_string(
            logger,
            f'Training   masked MSE: {mean_loss_train:.2f} | RMSE: {np.sqrt(mean_loss_train):.2f}s | MAE: {mean_mae_train:.2f}s'
        )

        # --- Validation ---
        model.eval()
        se_val = 0.0
        ae_val = 0.0
        obs_val = 0.0
        ae_val_bin = np.zeros(config.delta_t_f, dtype=np.float64)
        obs_val_bin = np.zeros(config.delta_t_f, dtype=np.float64)

        with torch.no_grad():
            pbar_val = tqdm(enumerate(val_dataloader), total=len(val_dataloader), smoothing=0.9, postfix="  validation")
            for i, data_i in pbar_val:
                target = data_i['y_target'].to(device)
                mask = data_i['y_mask'].to(device)

                with autocast(device_type=device.type, dtype=amp_dtype):
                    pred, loss = model(
                        data_i['x_dynamic'].to(device),
                        data_i['x_static'].to(device),
                        data_i['x_sched'].to(device),
                        data_i['graph_vertex_order'].to(device).long(),
                        target,
                        mask,
                    )
                    loss = torch.nan_to_num(loss)

                m_d = mask.double()
                diff = torch.nan_to_num(pred.double() - target.double()) * m_d
                abs_diff = diff.abs()
                n_obs = m_d.sum().item()
                se_val += (diff ** 2).sum().item()
                ae_val += abs_diff.sum().item()
                obs_val += n_obs
                ae_val_bin += abs_diff.sum(dim=(0, 1)).cpu().numpy()
                obs_val_bin += m_d.sum(dim=(0, 1)).cpu().numpy()

                batch_mae = abs_diff.sum().item() / max(1.0, n_obs)
                pbar_val.set_description(f'val loss {loss.item():.2f} | MAE {batch_mae:.2f}s', refresh=True)

        denom_val = max(1.0, obs_val)
        mean_loss_val = se_val / denom_val
        mean_mae_val = ae_val / denom_val
        mae_val_per_bin = (ae_val_bin / np.maximum(1.0, obs_val_bin)).tolist()
        log_string(
            logger,
            f'Validation masked MSE: {mean_loss_val:.2f} | RMSE: {np.sqrt(mean_loss_val):.2f}s | MAE: {mean_mae_val:.2f}s'
        )
        log_string(
            logger,
            f'  per-bin MAE          : {format_per_bin_mae(mae_val_per_bin, bin_min)}'
        )
        print_baselines(logger, val_baselines, bin_min=bin_min)

        writer.add_scalars("Loss/MSE", {'train': mean_loss_train, 'val': mean_loss_val}, epoch + 1)
        writer.add_scalars("Error/MAE", {'train': mean_mae_train, 'val': mean_mae_val}, epoch + 1)
        writer.add_scalars(
            "Error/MAE_by_horizon",
            {f'+{(t + 1) * bin_min}m': mae for t, mae in enumerate(mae_val_per_bin)},
            epoch + 1,
        )
        writer.add_scalar("LR", optimizer.param_groups[0]['lr'], epoch + 1)

        # --- Save Checkpoints ---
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
            'best_val_loss': min(best_loss_val, mean_loss_val),
            'val_baselines': val_baselines,
        }

        save_checkpoint(checkpoint_state, os.path.join(exp_dir, 'last_checkpoint.pth'))

        if mean_loss_val < best_loss_val:
            best_loss_val = mean_loss_val
            save_checkpoint(checkpoint_state, os.path.join(exp_dir, 'best_model.pth'))
            log_string(
                logger,
                f'--> Saved new best model (val MSE: {best_loss_val:.2f} | RMSE: {np.sqrt(best_loss_val):.2f}s | MAE: {mean_mae_val:.2f}s)'
            )

        log_string(logger, '')

    writer.close()


if __name__ == '__main__':
    train()
