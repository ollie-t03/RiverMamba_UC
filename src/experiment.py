# ------------------------------------------------------------------
"""
Experiment runner for SubMamba.

Usage:
    python src/experiment.py serializations
    python src/experiment.py serializations --methods dfs bfs --n_epochs 5 --batch_size_train 8
    python src/experiment.py serializations --seeds 42 43 44 --max_hours 10

"serializations" trains one model per graph serialization in serialization/serialization.py
on the first 3 months of data and ranks them by validation MSE. Within a seed, every run uses the
same training days, windows and (full) validation split; only the serialization differs. The best
checkpoint of every run is also scored on the test split.

--max_hours measures the training speed on this machine and sets the number of random training
windows per epoch so that all runs fit in the budget.

Arguments not listed by --help are passed on to config.py.
"""
# ------------------------------------------------------------------

import argparse
import datetime
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import torch

import config as config_file
from dataset.dataset import SubwayDelayDataset
from serialization.serialization import SERIALIZATION_METHODS
from experiment_report import write_report
from train_faster import build_dataset, measure_speed, train

SRC_DIR = Path(__file__).resolve().parent

# Experiment defaults that differ from config.py; can be overridden on the command line.
# Paths are anchored to src/ so the script works from any working directory.
DEFAULT_ARGS = [
    '--n_epochs', '3',
    '--gpu_resident', 'True',
    '--tensors_dir', str(SRC_DIR / 'tensors_out'),
    '--dir_log', str(SRC_DIR / 'log'),
]


def select_train_days(tensors_dir, months):
    """Training-split days that fall in the first `months` calendar months of the dataset."""
    with open(Path(tensors_dir) / 'splits.json') as f:
        splits = json.load(f)
    t0 = pd.Timestamp(splits['t0_naive_local_epoch'], unit='s')
    day_index = splits['day_index_from_t0']

    start = t0 + pd.Timedelta(days=min(d for days in day_index.values() for d in days))
    end = start + pd.DateOffset(months=months)
    days = [d for d in day_index['train'] if start <= t0 + pd.Timedelta(days=d) < end]
    if not days:
        raise ValueError(f"No training days between {start.date()} and {end.date()}")
    print(f"Training on {len(days)} training-split days from {start.date()} up to {end.date()} (exclusive)")
    return days


def ensure_ilp_order(tensors_dir):
    """The ilp_route serialization reads a precomputed ordering; solve it once if it is missing."""
    out = Path(tensors_dir) / 'ilp_route_order.json'
    if out.exists():
        return
    print(f"{out} not found, solving the ILP route ordering ...")
    solver = SRC_DIR / 'serialization' / 'solve_route_ilp.py'
    subprocess.run(
        [sys.executable, str(solver), '--graph', str(Path(tensors_dir) / 'graph.npz'), '--out', str(out)],
        check=True,
    )


def fit_samples_to_budget(config, train_days, n_runs, seconds):
    """Training windows per epoch such that `n_runs` runs fit in `seconds` (with a 20% margin)."""
    train_sec, eval_sec = measure_speed(config, train_days)
    n_train = len(build_dataset(config, 'train', train_days))
    n_val, n_test = len(build_dataset(config, 'val')), len(build_dataset(config, 'test'))
    free_memory()

    overhead = 90  # loading, baselines, checkpoints
    per_run = 0.8 * seconds / n_runs - overhead - eval_sec * (config.n_epochs * n_val + n_test)
    samples = min(n_train, int(per_run / (config.n_epochs * train_sec)))
    print(f"Speed: {train_sec * 1000:.1f} ms per training window, {eval_sec * 1000:.1f} ms per evaluation window")
    if samples < min(n_train, 50 * config.batch_size_train):
        raise ValueError(
            f"{seconds / 3600:.1f} h is too short for {n_runs} runs of {config.n_epochs} epochs on this machine. "
            f"Use fewer --methods, --seeds or --n_epochs.")
    minutes = (overhead + eval_sec * (config.n_epochs * n_val + n_test) + config.n_epochs * samples * train_sec) / 60
    print(f"Budget {seconds / 3600:.1f} h for {n_runs} runs -> {samples} of {n_train} training windows per epoch, "
          f"about {minutes:.0f} min per run")
    return samples


def free_memory():
    # The dataset cache is keyed by serialization, so free it before loading the next one
    SubwayDelayDataset.clear_cache()
    gc.collect()
    torch.cuda.empty_cache()


def run_serializations(args, config_args):
    t_begin = time.time()
    base = config_file.read_arguments(print=False, save=False, argv=DEFAULT_ARGS + config_args)
    seeds = args.seeds or [base.seed]
    train_days = select_train_days(base.tensors_dir, args.months)
    if 'ilp_route' in args.methods:
        ensure_ilp_order(base.tensors_dir)

    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    exp_dir = os.path.join(base.dir_log, f'serializations_{stamp}')
    os.makedirs(exp_dir)

    # Seeds are the outer loop, so an interrupted sweep still has complete comparisons per seed
    runs = [(seed, method) for seed in seeds for method in args.methods]
    samples = args.samples_per_epoch
    if args.max_hours is not None and samples is None:
        samples = fit_samples_to_budget(base, train_days, len(runs), args.max_hours * 3600)
    with open(os.path.join(exp_dir, 'experiment.json'), 'w') as f:
        json.dump({'argv': sys.argv, 'seeds': seeds, 'methods': args.methods, 'n_epochs': base.n_epochs,
                   'samples_per_epoch': samples, 'train_days': train_days, 'max_hours': args.max_hours}, f, indent=1)

    results = []
    for i, (seed, method) in enumerate(runs):
        if args.max_hours is not None and results:
            longest = max(r['minutes'] for r in results) * 60
            if time.time() - t_begin + longest > args.max_hours * 3600:
                print(f"\nTime budget used up: skipping the last {len(runs) - i} of {len(runs)} runs")
                break
        print(f"\n=== [{i + 1}/{len(runs)}] serialization: {method} | seed: {seed} ===")
        config = config_file.read_arguments(
            print=False, save=True,
            argv=DEFAULT_ARGS + config_args + [
                '--dir_log', exp_dir, '--name', f'{method}_seed{seed}',
                '--graph_vertex_order', method, '--seed', str(seed)],
        )
        start = time.time()
        result = {'serialization': method, 'seed': seed, 'error': ''}
        try:
            result.update(train(config, train_days=train_days, samples_per_epoch=samples,
                                baseline_dir=exp_dir, evaluate_test=True))
        except Exception as e:  # keep the results of the other runs
            traceback.print_exc()
            result['error'] = f'{type(e).__name__}: {e}'
        result['minutes'] = round((time.time() - start) / 60, 2)
        results.append(result)
        free_memory()

        # Rewritten after every run, so an interrupted sweep keeps its finished results
        pd.DataFrame(results).to_csv(os.path.join(exp_dir, 'results.csv'), index=False)
        try:
            summary = write_report(exp_dir)
        except Exception:  # a plotting problem must not stop the training
            traceback.print_exc()
            summary = None

    if summary is not None:
        print(f"\n=== Serializations ranked by best validation MSE (mean and sd over seeds) ===\n"
              f"{summary.to_string(index=False, float_format='%.2f')}")
    print(f"\nSaved to {exp_dir}")
    return len(results) == len(runs) and all(not r['error'] for r in results)


EXPERIMENTS = {'serializations': run_serializations}


def main():
    ap = argparse.ArgumentParser(
        description='Run a SubMamba experiment. Unlisted arguments are passed on to config.py.', allow_abbrev=False
    )
    ap.add_argument('experiment', choices=sorted(EXPERIMENTS))
    ap.add_argument('--months', type=int, default=3, help='calendar months of data to train on [default: 3]')
    ap.add_argument('--methods', nargs='+', choices=SERIALIZATION_METHODS, default=list(SERIALIZATION_METHODS),
                    help='serializations to test [default: all]')
    ap.add_argument('--seeds', type=int, nargs='+', help='random seeds [default: the --seed of config.py]')
    ap.add_argument('--max_hours', type=float,
                    help='time budget; sets the training windows per epoch from the measured speed')
    ap.add_argument('--samples_per_epoch', type=int,
                    help='random training windows per epoch, redrawn every epoch [default: all]')
    args, config_args = ap.parse_known_args()
    sys.exit(0 if EXPERIMENTS[args.experiment](args, config_args) else 1)


if __name__ == '__main__':
    main()
