import math
import torch
import config as config_file
import train as train_mod


def sobol_stage1(n_trials=6, lr_bounds=(1e-4, 3e-3), seed=42):
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    points = engine.draw(n_trials).tolist()

    schedules = ["cosine", "step", "exponential"]
    results = []

    log_low, log_high = math.log10(lr_bounds[0]), math.log10(lr_bounds[1])

    for idx, (u_lr, u_sched) in enumerate(points):
        lr = 10.0 ** (log_low + u_lr * (log_high - log_low))
        sched_name = schedules[min(int(u_sched * len(schedules)), len(schedules) - 1)]

        cfg = config_file.read_arguments(train=True, print=False, save=True)
        cfg.name = f"stage1_s{idx}_{sched_name}_lr{lr:.2e}"
        cfg.lr = lr
        cfg.lr_min = lr * 0.05
        cfg.lr_scheduler_type = sched_name  # Wire this into get_learning_scheduler

        best_val_mse = run_with_config(cfg)
        results.append({
            "stage": 1,
            "name": cfg.name,
            "lr": lr,
            "lr_min": cfg.lr_min,
            "scheduler": sched_name,
            "best_val_mse": best_val_mse,
        })

    results.sort(key=lambda r: r["best_val_mse"])
    return results


def refine_stage2(stage1_ranked, n_trials=3, lr_bounds=(1e-4, 3e-3)):
    best = stage1_ranked[0]
    best_lr = best["lr"]
    best_sched = best["scheduler"]

    candidates = [
        (max(lr_bounds[0], best_lr * 0.65), best_sched),
        (min(lr_bounds[1], best_lr * 1.50), best_sched),
        (best_lr, "cosine" if best_sched != "cosine" else "step"),
    ][:n_trials]

    refined = []
    for idx, (lr, sched_name) in enumerate(candidates):
        cfg = config_file.read_arguments(train=True, print=False, save=True)
        cfg.name = f"stage2_r{idx}_{sched_name}_lr{lr:.2e}"
        cfg.lr = lr
        cfg.lr_min = lr * 0.05
        cfg.lr_scheduler_type = sched_name

        best_val_mse = run_with_config(cfg)
        refined.append({
            "stage": 2,
            "name": cfg.name,
            "lr": lr,
            "lr_min": cfg.lr_min,
            "scheduler": sched_name,
            "best_val_mse": best_val_mse,
        })

    all_runs = sorted(stage1_ranked + refined, key=lambda r: r["best_val_mse"])
    return all_runs


def run_with_config(cfg):
    # Replace config_file.read_arguments inside train() or refactor train(config)
    # to accept `config` directly and return `best_loss_val`.
    raise NotImplementedError("Refactor train(config=None) to accept `cfg` and return `best_loss_val`.")