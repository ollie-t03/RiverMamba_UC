# ------------------------------------------------------------------
"""
Main config file for SubMamba (Adapted from RiverMamba)
"""
# ------------------------------------------------------------------

import argparse
import datetime
import os
import pickle
from click import parser
import numpy as np

from serialization.serialization import SERIALIZATION_METHODS


def str2bool(v):
    if isinstance(v, bool):
        return v
    val = str(v).strip().lower()
    if val in ('yes', 'true', 't', 'y', '1'):
        return True
    if val in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")


def add_all_arguments(parser):
    # --- general options --- #
    parser.add_argument('--name', type=str, default='submamba', help='name of the experiment')
    parser.add_argument('--dir_log', type=str, default='./log', help='log folder')

    parser.add_argument('--encoder', type=str, default='Mamba', help='name of the encoder model')
    parser.add_argument('--decoder', type=str, default='Mamba', help='name of the decoder model')
    parser.add_argument('--head', type=str, default='MLP', help='name of the regression head model')

    # --- input dimensions --- #
    parser.add_argument('--in_dynamic', type=int, default=5,
                        help='number of dynamic input channels (active_mask, min_since_arr, active_delay, sin_tod, cos_tod)')
    parser.add_argument('--in_static', type=int, default=None,
                        help='number of static node features (auto-detected from tensors.npz if None)')
    parser.add_argument('--in_sched', type=int, default=3,
                        help='number of decoder schedule channels (sched_arrival_mask, sin_tod, cos_tod)')

    # --- encoder --- #
    parser.add_argument('--en_embed_dim', type=int, nargs='+', default=[192, 192, 192],
                        help='embedding dimensions in the encoder model')
    parser.add_argument('--en_depths', type=int, nargs='+', default=[2, 2, 2],
                        help='number of blocks inside each encoder layer')
    parser.add_argument('--en_grouping_size', type=int, default=None,
                        help='grouping size for encoder (auto-set to [(delta_t, N), (delta_t//2, N), (1, N)] if None)')
    parser.add_argument('--en_mlp_ratio', type=float, default=1.0, help='ratio of mlp hidden dim to embedding dim')
    parser.add_argument('--en_drop_rate', type=float, default=0.0, help='dropout rate')
    parser.add_argument('--en_drop_path_rate', type=float, default=0.0, help='stochastic depth rate')
    parser.add_argument('--en_embed_norm', type=str2bool, default=True,
                        help='if True, add normalization after point embedding')
    parser.add_argument('--en_use_checkpoint', type=str2bool, default=False,
                        help='whether to use gradient checkpointing to save memory')
    parser.add_argument('--en_use_reentrant', type=str2bool, default=True,
                        help='whether to use reentrant for checkpoint')
    parser.add_argument('--en_curve_order', type=str, default='spatial_first',
                        help='order of the curve [temporal, spatial, spatial_first, temporal_first]')

    # encoder Mamba2 (d_state must be a multiple of 4 when ngroups=1 and embed_dim=192 for Triton causal_conv1d)
    parser.add_argument('--en_d_state', type=int, nargs='+', default=[4, 4, 4], help='SSM state expansion factor')
    parser.add_argument('--en_d_conv', type=int, nargs='+', default=[3, 3, 3], help='local convolution width')
    parser.add_argument('--en_expand', type=int, nargs='+', default=[1, 1, 1], help='d_inner expansion factor')
    parser.add_argument('--en_dt_min', type=float, default=0.001, help='SSM dt_min')
    parser.add_argument('--en_dt_max', type=float, default=0.1, help='SSM dt_max')
    parser.add_argument('--en_dt_rank', type=str, default='auto', help='SSM dt_rank')
    parser.add_argument('--en_dt_init', type=str, default='random', help='SSM dt_init')
    parser.add_argument('--en_dt_scale', type=float, default=1.0, help='SSM dt_scale')
    parser.add_argument('--en_dt_init_floor', type=float, default=1e-4, help='SSM dt_init_floor')
    parser.add_argument('--en_conv_bias', type=str2bool, default=True,
                        help='whether to use bias in the convolution of SSM')
    parser.add_argument('--en_proj_bias', type=str2bool, default=False,
                        help='whether to use bias in the projection of SSM')
    parser.add_argument('--en_is_divide_out', type=str2bool, default=True,
                        help='whether to divide bidirectional SSM by 2 before the output')
    parser.add_argument('--en_is_out_norm', type=str2bool, default=False,
                        help='whether to use normalization at the end of SSM')
    parser.add_argument('--en_bi_ssm', type=str2bool, default=True, help='whether to use bidirectional SSM')
    parser.add_argument('--en_ngroups', type=int, default=1, help='number of groups in each encoder layer')
    parser.add_argument('--en_headdim', type=int, default=24, help='head dimension in each encoder layer (nheads=dim/headdim should be a multiple of 8 for causal_conv1d)')
    parser.add_argument('--en_chunk_size', type=int, default=256, help='chunk size')

    # --- decoder --- #
    parser.add_argument('--de_embed_dim', type=int, nargs='+', default=[192],
                        help='embedding dimensions in the decoder model')
    parser.add_argument('--de_depths', type=int, nargs='+', default=[1],
                        help='number of blocks inside each decoder layer')
    parser.add_argument('--de_grouping_size', type=int, default=None,
                        help='grouping size for decoder (auto-set to [(1, N)] if None)')
    parser.add_argument('--de_mlp_ratio', type=float, default=1.0, help='ratio of mlp hidden dim to embedding dim')
    parser.add_argument('--de_drop_rate', type=float, default=0.0, help='dropout rate')
    parser.add_argument('--de_drop_path_rate', type=float, default=0.0, help='stochastic depth rate')
    parser.add_argument('--de_embed_norm', type=str2bool, default=True,
                        help='if True, add normalization after point embedding')
    parser.add_argument('--de_use_checkpoint', type=str2bool, default=False,
                        help='whether to use gradient checkpointing to save memory')
    parser.add_argument('--de_use_reentrant', type=str2bool, default=True,
                        help='whether to use reentrant for checkpoint')
    parser.add_argument('--de_curve_order', type=str, default='spatial',
                        help='order of the curve [temporal, spatial, spatial_first, temporal_first]')

    # decoder Mamba2
    parser.add_argument('--de_d_state', type=int, nargs='+', default=[4], help='SSM state expansion factor')
    parser.add_argument('--de_d_conv', type=int, nargs='+', default=[3], help='local convolution width')
    parser.add_argument('--de_expand', type=int, nargs='+', default=[1], help='d_inner expansion factor')
    parser.add_argument('--de_dt_min', type=float, default=0.01, help='SSM dt_min')
    parser.add_argument('--de_dt_max', type=float, default=0.1, help='SSM dt_max')
    parser.add_argument('--de_dt_rank', type=str, default='auto', help='SSM dt_rank')
    parser.add_argument('--de_dt_init', type=str, default='random', help='SSM dt_init')
    parser.add_argument('--de_dt_scale', type=float, default=1.0, help='SSM dt_scale')
    parser.add_argument('--de_dt_init_floor', type=float, default=1e-4, help='SSM dt_init_floor')
    parser.add_argument('--de_conv_bias', type=str2bool, default=True,
                        help='whether to use bias in the convolution of SSM')
    parser.add_argument('--de_proj_bias', type=str2bool, default=False,
                        help='whether to use bias in the projection of SSM')
    parser.add_argument('--de_is_divide_out', type=str2bool, default=True,
                        help='whether to divide bidirectional SSM by 2 before the output')
    parser.add_argument('--de_is_out_norm', type=str2bool, default=False,
                        help='whether to use normalization at the end of SSM')
    parser.add_argument('--de_bi_ssm', type=str2bool, default=True, help='whether to use bidirectional SSM')
    parser.add_argument('--de_ngroups', type=int, default=1, help='number of groups in each decoder layer')
    parser.add_argument('--de_headdim', type=int, default=24, help='head dimension in each decoder layer (nheads=dim/headdim should be a multiple of 8 for causal_conv1d)')
    parser.add_argument('--de_chunk_size', type=int, default=256, help='chunk size')

    # --- regression head --- #
    parser.add_argument('--head_hidden_dim', type=int, default=64, help='hidden dimension for the regression head')
    parser.add_argument('--head_out_dim', type=int, default=None,
                        help='output dimension for the regression head (auto-set to delta_t_f if None)')
    parser.add_argument('--head_drop_rate', type=float, default=0.0, help='head dropout rate')
    parser.add_argument('--head_use_checkpoint', type=str2bool, default=False,
                        help='whether to use checkpointing to save memory')
    parser.add_argument('--head_use_reentrant', type=str2bool, default=True,
                        help='whether to use reentrant for checkpoint')

    parser.add_argument('--pretrained_model', type=str, default=None,
                        help='path to pretrained model checkpoint')
    parser.add_argument('--training_checkpoint', type=str, default=None,
                        help='path to training checkpoint to resume training')

    # --- dataset & graph serialization --- #
    parser.add_argument('--tensors_dir', type=str, default='./tensors_out',
                        help='directory containing tensors.npz, graph.npz, and splits.json')
    parser.add_argument('--delta_t', type=int, default=16,
                        help='number of historical time bins for input context')
    parser.add_argument('--delta_t_f', type=int, default=16,
                        help='number of future time bins to forecast')
    parser.add_argument('--n_points', type=int, default=None,
                        help='number of subway stations (auto-detected from tensors.npz if None)')
    parser.add_argument('--graph_vertex_order', type=str, default='route_chain',
                        choices=list(SERIALIZATION_METHODS),
                        help='graph serialization traversal order')
    parser.add_argument('--nan_fill', type=float, default=0.0, help='value used to fill NaNs')
    parser.add_argument('--is_norm', type=str2bool, default=False, help='whether to normalize delay values')

    # --- training parameters --- #
    parser.add_argument('--gpu_id', type=str, default='0', help='gpu id (use -1 for CPU)')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--n_workers_train', type=int, default=0, help='number of workers for training dataloader')
    parser.add_argument('--n_workers_val', type=int, default=0, help='number of workers for validation dataloader')
    parser.add_argument('--pin_memory', type=str2bool, default=True,
                        help='pin host memory for faster GPU transfers')

    parser.add_argument('--batch_size_train', type=int, default=16, help='batch size for training')
    parser.add_argument('--batch_size_val', type=int, default=16, help='batch size for validation')

    parser.add_argument('--n_epochs', type=int, default=100, help='number of epochs for training')
    parser.add_argument('--val_every_n_epochs', type=int, default=1, help='validate every n epochs')
    parser.add_argument('--optimizer', type=str, default='Adam', help='optimizer for training')
    parser.add_argument('--lr', type=float, default=1e-3, help='initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-6, help='weight decay')
    parser.add_argument('--beta', type=float, default=0.9, help='beta1 momentum term for Adam/AdamW')
    parser.add_argument('--max_norm', type=float, default=10.0, help='maximum norm for gradient clipping')

    parser.add_argument('--lr_scheduler', type=str, default='cosine', help='learning rate scheduler')
    parser.add_argument('--lr_warmup', type=float, default=1e-6, help='learning rate for warmup')
    parser.add_argument('--lr_warmup_epochs', type=int, default=0, help='number of epochs for warmup')
    parser.add_argument('--lr_min', type=float, default=1e-5, help='minimum learning rate')
    parser.add_argument('--lr_decay_step', type=int, default=20, help='learning rate step decay')
    parser.add_argument('--lr_decay_rate', type=float, default=0.9, help='learning rate decay')
    parser.add_argument('--gpu_resident', type=str2bool, default=False,
                    help='keep the dataset on the GPU and skip DataLoader workers')
    parser.add_argument('--compile_head', type=str2bool, default=False,
                    help='torch.compile the regression head')
    parser.add_argument('--log_every', type=int, default=50,
                    help='steps between progress-bar syncs')

    parser.add_argument('--resume', type=str, default=None,
                    help="path to last_checkpoint.pth to resume training from (or 'auto' to load <exp_dir>/last_checkpoint.pth)")

    return parser


def read_arguments(train=True, print=True, save=True, argv=None):
    # argv: list of command line arguments to parse instead of sys.argv
    parser = argparse.ArgumentParser()
    parser = add_all_arguments(parser)
    parser.add_argument('--phase', type=str, default='train')
    config = parser.parse_args(argv)
    config.phase = 'train' if train else 'test'

    # Auto-detect node count N and static feature dim from tensors.npz if not explicitly overridden
    npz_path = os.path.join(config.tensors_dir, 'tensors.npz')
    if os.path.exists(npz_path):
        with np.load(npz_path, allow_pickle=True) as npz:
            if config.n_points is None:
                nodes_arr = npz['nodes'] if 'nodes' in npz else npz['stations']
                config.n_points = int(len(nodes_arr))
            if config.in_static is None:
                config.in_static = int(npz['x_static'].shape[1]) if 'x_static' in npz else 8
    else:
        if config.n_points is None:
            config.n_points = 472
        if config.in_static is None:
            config.in_static = 8

    # Pad spatial grouping_size to a multiple of 8 for causal_conv1d channel-last stride alignment
    pad_n = ((config.n_points + 7) // 8) * 8

    if config.en_grouping_size is None:
        config.en_grouping_size = [
            (config.delta_t, pad_n),
            (max(1, config.delta_t // 2), pad_n),
            (1, pad_n),
        ]

    if config.de_grouping_size is None:
        config.de_grouping_size = [(1, pad_n)]

    if config.head_out_dim is None:
        config.head_out_dim = config.delta_t_f

    if print:
        print_options(config, parser)
    if save:
        save_options(config, parser)
    return config


def _format_options(config, parser):
    lines = ['----------------- Options ---------------       -------------------\n']
    for k, v in sorted(vars(config).items()):
        default = parser.get_default(k)
        comment = f'\t[default: {default}]'
        lines.append(f'{str(k):>25}: {str(v):<25}{comment}')
    lines.append('\n----------------- End -------------------      -------------------')
    return '\n'.join(lines) + '\n'


def save_options(config, parser):
    if config.name is None or len(config.name) == 0:
        config.name = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))

    dir_log = os.path.join(config.dir_log, config.name)
    os.makedirs(dir_log, exist_ok=True)

    with open(os.path.join(dir_log, 'config.txt'), 'wt') as f:
        f.write(_format_options(config, parser))

    with open(os.path.join(dir_log, 'config.pkl'), 'wb') as f:
        pickle.dump(config, f)


def print_options(config, parser):
    print(_format_options(config, parser))


if __name__ == '__main__':
    config = read_arguments(train=True, print=True, save=False)