#!/usr/bin/env python3
"""
Turn the per-day parquet files from preprocess.py into route-directed node tensors:
- Nodes are (station, route_id, direction_id) tuples ("station|route_id|direction_id").
- tensors.npz:
    * active_mask     (T, N) bool     live train currently has this node as last visited station
    * sec_since_arr   (T, N) float32  seconds since that train arrived at this node
    * active_delay    (T, N) float32  delay (s) of that train when it arrived at this node
    * delay           (T, N) float32  target arrival delay (s), binned by sched_arr_sec
    * mask            (T, N) bool     target observation mask (matched scheduled arrivals)
    * count           (T, N) int32    matched scheduled arrival count per bin
    * sched_mask      (T, N) bool     GTFS static scheduled arrival mask (known in advance)
    * x_static        (N, 8) float32  standardized static node features for LOAN
    * static_feature_names (8,) str
    * nodes, node_station, node_route, node_direction, t0, bin_min
- graph.npz:
    * adj             (N, N) uint8    undirected track + same-station + transfer coupling graph
    * directed_adj    (N, N) uint8    directed within-route consecutive-stop graph
    * edge_counts, edge_index, nodes, node_station, node_route, node_direction, route_pos
- events.parquet      filtered stop events with split / bin / sched_bin / node columns
- splits.json         which days went to train / val / test
- baseline_results.csv, baseline_by_route.csv   the three trivial baselines

Usage:
    python build_tensors.py --proc-dir processed --out tensors_out --seed 42
"""
import argparse
import glob
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BREAKS = [180, 900]  # <3 min minor, 3-15 min moderate, >=15 min major
READ_COLS = [
    "trip_uid",
    "route_id",
    "direction_id",
    "station",
    "track",
    "stop_idx",
    "event_sec",
    "sched_arr_sec",
    "delay_s",
    "stop_matched",
    "secondary_record",
]
STATIC_FEATURE_NAMES = np.array([
    "normal_travel_time_min",
    "lat",
    "lon",
    "dlat_next",
    "dlon_next",
    "num_tracks",
    "station_route_count",
    "route_pos",
    "is_terminal",
    "sched_headway_min",
])


# ------------------------------------------------------------------ helpers
def make_node_key(station, route_id, direction_id):
    return f"{station}|{route_id}|{direction_id}"


def read_filtered_day(path, trip_lo, trip_hi, stop_lo, stop_hi):
    """Read required columns for one day and apply stop/trip filters."""
    d = pd.read_parquet(path, columns=READ_COLS)
    m = d[d["stop_matched"] & ~d["secondary_record"]].copy()
    n_matched = len(m)
    if n_matched == 0:
        return m.iloc[0:0], 0, 0

    for c in ("delay_s", "event_sec", "sched_arr_sec"):
        m[c] = m[c].astype("float64")
    m["stop_idx"] = pd.to_numeric(m["stop_idx"], errors="coerce").fillna(0).astype(np.int32)

    valid_ts = m["event_sec"].notna() & m["sched_arr_sec"].notna() & m["delay_s"].notna()
    m = m.loc[valid_ts].copy()
    if len(m) == 0:
        return m.iloc[0:0], n_matched, 0

    med = m.groupby("trip_uid")["delay_s"].transform("median")
    keep = med.between(trip_lo, trip_hi) & m["delay_s"].between(stop_lo, stop_hi)
    m = m.loc[
        keep,
        ["trip_uid", "route_id", "direction_id", "station", "track", "stop_idx", "event_sec", "sched_arr_sec", "delay_s"],
    ].copy()

    for c in ("trip_uid", "route_id", "direction_id", "station"):
        m[c] = m[c].astype(str)
    m["track"] = m["track"].fillna("").astype(str)
    m["node_key"] = m["station"] + "|" + m["route_id"] + "|" + m["direction_id"]
    return m, n_matched, len(m)


def hms_to_sec(s):
    p = s.astype("string").str.strip().str.split(":", expand=True)
    return (
        pd.to_numeric(p[0], errors="coerce") * 3600.0
        + pd.to_numeric(p[1], errors="coerce") * 60.0
        + pd.to_numeric(p[2], errors="coerce")
    )


def active_services(cal, cald, d):
    ymd = int(d.strftime("%Y%m%d"))
    active = set()
    if cal is not None:
        wd = d.strftime("%A").lower()
        m = (
            (cal["start_date"].astype(int) <= ymd)
            & (cal["end_date"].astype(int) >= ymd)
            & (cal[wd].astype(int) == 1)
        )
        active |= set(cal.loc[m, "service_id"])
    if cald is not None:
        x = cald[cald["date"].astype(int) == ymd]
        active |= set(x.loc[x["exception_type"].astype(int) == 1, "service_id"])
        active -= set(x.loc[x["exception_type"].astype(int) == 2, "service_id"])
    return active


def load_gtfs_metadata(gtfs_dir):
    """Load station coordinates (lat, lon) and transfer station pairs from latest GTFS zip."""
    coords = {}
    transfers = set()
    if gtfs_dir is None or not Path(gtfs_dir).exists():
        return coords, list(transfers)

    zips = sorted(Path(gtfs_dir).glob("*.zip"))
    if not zips:
        print(f"WARNING: no GTFS .zip archives found in {gtfs_dir}; skipping GTFS coords/transfers.")
        return coords, list(transfers)

    with zipfile.ZipFile(zips[-1]) as z:
        files = {Path(n).name: n for n in z.namelist()}

        if "stops.txt" in files:
            with z.open(files["stops.txt"]) as f:
                stops = pd.read_csv(f, dtype={"stop_id": str})
            stops["stop_lat"] = pd.to_numeric(stops.get("stop_lat"), errors="coerce")
            stops["stop_lon"] = pd.to_numeric(stops.get("stop_lon"), errors="coerce")
            for sid, lat, lon in zip(stops["stop_id"].dropna(), stops["stop_lat"], stops["stop_lon"]):
                if np.isnan(lat) or np.isnan(lon):
                    continue
                st = re.sub(r"[NS]$", "", sid.strip())
                if st not in coords:
                    coords[st] = (float(lat), float(lon))

        if "transfers.txt" in files:
            with z.open(files["transfers.txt"]) as f:
                tr = pd.read_csv(f, dtype=str)
            if "from_stop_id" in tr.columns and "to_stop_id" in tr.columns:
                for u_raw, v_raw in zip(tr["from_stop_id"].dropna(), tr["to_stop_id"].dropna()):
                    u_st = re.sub(r"[NS]$", "", u_raw.strip())
                    v_st = re.sub(r"[NS]$", "", v_raw.strip())
                    if u_st != v_st:
                        transfers.add((u_st, v_st))
                        transfers.add((v_st, u_st))

    return coords, list(transfers)


def build_gtfs_schedule_mask(gtfs_dir, days, abs_day0, t0, bin_sec, T, nidx):
    """
    Build static GTFS scheduled arrival mask (T, N) for all active days.
    Returns (sched_mask, ok_flag).
    """
    N = len(nidx)
    sched_mask = np.zeros((T, N), dtype=bool)
    if gtfs_dir is None or not Path(gtfs_dir).exists():
        return sched_mask, False

    gtfs_path = Path(gtfs_dir)
    zips = sorted(gtfs_path.glob("*.zip"))
    if not zips:
        return sched_mask, False

    ver_map = {}
    ver_file = gtfs_path / "version_for_day.json"
    if ver_file.exists():
        with open(ver_file, "r") as f:
            ver_map = json.load(f)

    # Group days by GTFS zip filename so we only parse each zip once
    epoch = datetime(1970, 1, 1)
    by_zip = defaultdict(list)
    for d_off in days:
        dt = epoch + timedelta(days=int(abs_day0 + d_off))
        day_str = dt.strftime("%Y-%m-%d")
        zname = ver_map.get(day_str, zips[-1].name)
        zpath = gtfs_path / zname
        if not zpath.exists():
            zpath = zips[-1]
        by_zip[zpath].append((d_off, dt))

    total_hits = 0
    for zpath, day_list in by_zip.items():
        with zipfile.ZipFile(zpath) as z:
            files = {Path(n).name: n for n in z.namelist()}
            if "trips.txt" not in files or "stop_times.txt" not in files:
                continue
            with z.open(files["trips.txt"]) as f:
                trips = pd.read_csv(f, usecols=["trip_id", "service_id", "route_id", "direction_id"], dtype=str)
            with z.open(files["stop_times.txt"]) as f:
                st = pd.read_csv(
                    f,
                    usecols=["trip_id", "stop_id", "arrival_time", "departure_time"],
                    dtype=str,
                )
            cal = None
            cald = None
            if "calendar.txt" in files:
                with z.open(files["calendar.txt"]) as f:
                    cal = pd.read_csv(f, dtype={"service_id": str})
            if "calendar_dates.txt" in files:
                with z.open(files["calendar_dates.txt"]) as f:
                    cald = pd.read_csv(f, dtype={"service_id": str})

        st["arr_sec_tod"] = hms_to_sec(st["arrival_time"]).fillna(hms_to_sec(st["departure_time"]))
        st = st.dropna(subset=["arr_sec_tod"])
        st["station"] = st["stop_id"].str.strip().str.replace(r"[NS]$", "", regex=True)

        merged = st[["trip_id", "station", "arr_sec_tod"]].merge(
            trips[["trip_id", "service_id", "route_id", "direction_id"]],
            on="trip_id",
            how="inner",
        )
        merged["node_key"] = merged["station"] + "|" + merged["route_id"] + "|" + merged["direction_id"]
        merged["node"] = merged["node_key"].map(nidx)
        merged = merged.dropna(subset=["node"])
        merged["node"] = merged["node"].astype(np.int32)

        # Pre-group by service_id once per zip so day loops do O(1) dict lookups
        svc_arrays = {}
        for svc_id, grp in merged.groupby("service_id", sort=False):
            svc_arrays[svc_id] = (
                grp["arr_sec_tod"].to_numpy(dtype=np.float64),
                grp["node"].to_numpy(dtype=np.int32),
            )
        del merged

        print(f"  GTFS {zpath.name}: {len(svc_arrays)} services, {len(day_list)} days ...")
        for d_off, dt in day_list:
            # Check service day d_off (and d_off - 1 for after-midnight 24:xx trips)
            for shift in (0, -1):
                svc_dt = dt + timedelta(days=shift)
                svcs = active_services(cal, cald, svc_dt)
                if not svcs:
                    continue
                svc_midnight = float((abs_day0 + d_off + shift) * 86400)
                for svc_id in svcs:
                    pair = svc_arrays.get(svc_id)
                    if pair is None:
                        continue
                    arr_tod, nodes_s = pair
                    bins = ((svc_midnight + arr_tod - t0) // bin_sec).astype(np.int64)
                    valid = (bins >= 0) & (bins < T)
                    if np.any(valid):
                        sched_mask[bins[valid], nodes_s[valid]] = True
                        total_hits += int(valid.sum())

    return sched_mask, total_hits > 0


def populate_live_train_state(
    df_day, t0, bin_sec, T, max_dwell_sec,
    active_mask, sec_since_arr, active_delay, active_arr_sec,
):
    """
    At snapshot time t_snap = t0 + (b + 1) * bin_sec (end of bin b),
    a node v=(station, route, dir) is active iff a physical train has v as its
    last visited station (event_sec[i] <= t_snap < next_event_sec[i]).
    Terminal stops stay active only for the bin containing their arrival.
    If 2+ trains of the same (route, dir) occupy the same segment, keep the most recent arrival.
    """
    s = df_day.sort_values(["trip_uid", "event_sec"], kind="stable")
    if len(s) == 0:
        return

    trips = s["trip_uid"].to_numpy()
    nodes = s["node"].to_numpy(dtype=np.int32)
    ev = s["event_sec"].to_numpy(dtype=np.float64)
    dl = s["delay_s"].to_numpy(dtype=np.float32)

    same_next = np.zeros(len(s), dtype=bool)
    same_next[:-1] = trips[:-1] == trips[1:]

    next_ev = np.empty_like(ev)
    next_ev[:-1] = np.where(same_next[:-1], ev[1:], ev[:-1] + bin_sec)
    next_ev[-1] = ev[-1] + bin_sec

    # Cap segment dwell duration so missing RT gaps don't leave ghost trains
    next_ev = np.minimum(next_ev, ev + max_dwell_sec)
    next_ev = np.maximum(next_ev, ev + 1e-3)

    # Bin b has snapshot time t_snap(b) = t0 + (b + 1) * bin_sec.
    # Condition: ev <= t0 + (b + 1) * bin_sec < next_ev
    # => ceil((ev - t0)/bin_sec) - 1 <= b < ceil((next_ev - t0)/bin_sec) - 1
    b_start = np.floor((ev - t0) / bin_sec).astype(np.int64)
    b_end_excl = np.ceil((next_ev - t0) / bin_sec).astype(np.int64) - 1
    # Ensure at least the arrival bin itself is marked active (e.g. fast <1-bin hops & terminals)
    b_end_incl = np.maximum(b_start, b_end_excl - 1)

    b_start_c = np.clip(b_start, 0, T - 1)
    b_end_c = np.clip(b_end_incl, 0, T - 1)
    valid = (b_start < T) & (b_end_incl >= 0) & (b_end_c >= b_start_c)
    if not np.any(valid):
        return

    b_start_c = b_start_c[valid]
    b_end_c = b_end_c[valid]
    nodes_v = nodes[valid]
    ev_v = ev[valid]
    dl_v = dl[valid]

    lengths = (b_end_c - b_start_c + 1).astype(np.int64)
    total_writes = int(lengths.sum())
    if total_writes == 0:
        return

    # Expand intervals into flat (bin, node, arr_sec, delay) arrays
    rep_idx = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
    cum = np.cumsum(lengths)
    offsets = np.arange(total_writes, dtype=np.int64) - np.repeat(cum - lengths, lengths)

    bins_flat = b_start_c[rep_idx] + offsets
    nodes_flat = nodes_v[rep_idx]
    ev_flat = ev_v[rep_idx]
    dl_flat = dl_v[rep_idx]

    # Sort ascending by ev_flat so later arrivals overwrite earlier ones if two trains bunch on same segment
    order = np.argsort(ev_flat, kind="mergesort")
    bins_flat = bins_flat[order]
    nodes_flat = nodes_flat[order]
    ev_flat = ev_flat[order]
    dl_flat = dl_flat[order]

    # Only overwrite existing cells if this arrival is newer (across day file boundaries)
    cur_arr = active_arr_sec[bins_flat, nodes_flat]
    newer = ev_flat >= cur_arr
    if not np.any(newer):
        return

    bf = bins_flat[newer]
    nf = nodes_flat[newer]
    ef = ev_flat[newer]
    df_vals = dl_flat[newer]

    t_snap = t0 + (bf + 1) * bin_sec
    elapsed = np.clip(t_snap - ef, 0.0, max_dwell_sec).astype(np.float32)

    active_mask[bf, nf] = True
    active_arr_sec[bf, nf] = ef
    sec_since_arr[bf, nf] = elapsed
    active_delay[bf, nf] = df_vals


def last_observed_index(mask):
    T = mask.shape[0]
    idx = np.where(mask, np.arange(T, dtype=np.int32)[:, None], -1).astype(np.int32)
    return np.maximum.accumulate(idx, axis=0)


def persistence(df, last, delay, t0, bin_sec, horizon_min, lookback_min):
    b0 = ((df["sched_arr_sec"].to_numpy() - horizon_min * 60 - t0) // bin_sec).astype(int) - 1
    node = df["node"].to_numpy()
    li = last[np.clip(b0, 0, last.shape[0] - 1), node]
    age_min = (b0 - li) * bin_sec / 60
    ok = (b0 >= 0) & (li >= 0) & (age_min <= lookback_min)
    pred = np.where(ok, delay[np.clip(li, 0, None), node], 0.0)
    return pred, ok


# ------------------------------------------------------- streaming metrics
def new_accum():
    return {
        "n": 0,
        "se": 0.0,
        "ae": 0.0,
        "tp": np.zeros(3, dtype=np.int64),
        "fp": np.zeros(3, dtype=np.int64),
        "fn": np.zeros(3, dtype=np.int64),
    }


def update_accum(acc, y, p):
    if len(y) == 0:
        return
    err = p - y
    acc["n"] += len(y)
    acc["se"] += float(np.sum(err ** 2))
    acc["ae"] += float(np.sum(np.abs(err)))
    yc, pc = np.digitize(y, BREAKS), np.digitize(p, BREAKS)
    for c in (0, 1, 2):
        acc["tp"][c] += int(((yc == c) & (pc == c)).sum())
        acc["fp"][c] += int(((yc != c) & (pc == c)).sum())
        acc["fn"][c] += int(((yc == c) & (pc != c)).sum())


def finalize_accum(acc):
    n = acc["n"]
    if n == 0:
        return {"n": 0}
    f1 = []
    for c in (0, 1, 2):
        tp, fp, fn = acc["tp"][c], acc["fp"][c], acc["fn"][c]
        f1.append(0.0 if tp == 0 else float(2 * tp / (2 * tp + fp + fn)))
    return {
        "n": n,
        "rmse": float(np.sqrt(acc["se"] / n)),
        "mae": float(acc["ae"] / n),
        "f1_minor": f1[0],
        "f1_moderate": f1[1],
        "f1_major": f1[2],
        "f1_macro": float(np.mean(f1)),
    }


def standardize_columns(mat):
    """Zero-mean, unit-std per column (safe for constant columns)."""
    out = mat.astype(np.float64).copy()
    mean = np.nanmean(out, axis=0)
    std = np.nanstd(out, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    out = np.where(np.isfinite(out), out, mean)
    return ((out - mean) / std).astype(np.float32)


def compute_laplacian_pe(adj, k=8):
    """
    Compute top-k smallest non-trivial eigenvectors of the symmetric normalized
    graph Laplacian L = I - D^{-1/2} A D^{-1/2} as graph positional encodings.
    Uses a deterministic sign convention (largest-magnitude entry is positive).
    """
    N = adj.shape[0]
    if k <= 0 or N <= 2:
        return np.zeros((N, 0), dtype=np.float32)

    from scipy.sparse import csr_matrix, diags, eye
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import eigsh

    A = csr_matrix(adj.astype(np.float64))
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt_deg = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    D_inv_sqrt = diags(inv_sqrt_deg)
    L = eye(N, format="csr") - D_inv_sqrt @ A @ D_inv_sqrt

    n_comp, _ = connected_components(A, directed=False)
    n_eigs = min(N - 1, k + n_comp)
    vals, vecs = eigsh(L, k=n_eigs, which="SM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]

    # Skip the trivial zero eigenvalues (one per connected component)
    non_trivial = vecs[:, n_comp:n_comp + k]
    if non_trivial.shape[1] < k:
        pad = np.zeros((N, k - non_trivial.shape[1]), dtype=np.float64)
        non_trivial = np.hstack([non_trivial, pad])

    # Deterministic sign flip: make max-abs entry positive in each eigenvector
    for j in range(non_trivial.shape[1]):
        col = non_trivial[:, j]
        max_idx = int(np.argmax(np.abs(col)))
        if col[max_idx] < 0:
            non_trivial[:, j] = -col

    return standardize_columns(non_trivial)


def _scan_day_pass1(args):
    f, trip_lo, trip_hi, stop_lo, stop_hi = args
    m, nm, nk = read_filtered_day(f, trip_lo, trip_hi, stop_lo, stop_hi)
    if nk == 0:
        return nm, nk, {}, {}
    vc = m["node_key"].value_counts()
    nc = {k: int(c) for k, c in vc.items()}
    abs_days = (m["event_sec"].to_numpy() // 86400).astype(np.int64)
    uniq_d, cnt_d = np.unique(abs_days, return_counts=True)
    dc = {int(d_val): int(c_val) for d_val, c_val in zip(uniq_d.tolist(), cnt_d.tolist())}
    return nm, nk, nc, dc


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc-dir", default="processed")
    ap.add_argument("--out", default="tensors_out")
    ap.add_argument("--gtfs-dir", default="gtfs_archive",
                    help="path to static GTFS archive dir (coords, transfers, scheduled arrivals)")
    ap.add_argument("--bin-min", type=int, default=1)
    ap.add_argument("--hist-bin-min", type=int, default=30, help="time-of-day slot for the historical baseline")
    ap.add_argument("--horizon-min", type=float, default=10)
    ap.add_argument("--lookback-min", type=float, default=30)
    ap.add_argument("--max-dwell-sec", type=float, default=3600.0,
                    help="cap on seconds_since_arrival before clearing a stalled/missing train")
    ap.add_argument("--trip-lo", type=float, default=-600)
    ap.add_argument("--trip-hi", type=float, default=3600)
    ap.add_argument("--stop-lo", type=float, default=-1800)
    ap.add_argument("--stop-hi", type=float, default=7200)
    ap.add_argument("--min-node-events", type=int, default=10,
                    help="minimum observations for a (station, route_id, direction_id) node to be kept")
    ap.add_argument("--min-edge-trips", type=int, default=10,
                    help="minimum training-split trip transitions between two nodes to keep a directed track edge")
    ap.add_argument("--lap-pe-dim", type=int, default=8,
                    help="number of graph Laplacian eigenvector positional encodings in x_static")
    ap.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)),
                    help="number of worker processes for Pass 1 scanning")
    ap.add_argument("--compress", action="store_true",
                    help="gzip-compress tensors.npz (slower write/load, smaller disk usage)")
    ap.add_argument("--seed", type=int, default=42, help="random seed for day-level train/val/test split")
    a = ap.parse_args()
    assert 1440 % a.bin_min == 0, "--bin-min must divide 1440"

    files = sorted(glob.glob(f"{a.proc_dir}/delays_*.parquet"))
    if not files:
        raise SystemExit(f"No delays_*.parquet in {a.proc_dir}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bin_sec, bpd = a.bin_min * 60, 1440 // a.bin_min

    # ---------------- PASS 1: scan per-day counts and (station, route, dir) nodes ----------------
    day_counts = Counter()
    node_counts = Counter()
    total_matched = 0
    total_kept = 0

    pass1_tasks = [(f, a.trip_lo, a.trip_hi, a.stop_lo, a.stop_hi) for f in files]
    if a.workers > 1 and len(pass1_tasks) > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            results = list(ex.map(_scan_day_pass1, pass1_tasks))
    else:
        results = [_scan_day_pass1(t) for t in pass1_tasks]

    for nm, nk, nc, dc in results:
        total_matched += nm
        total_kept += nk
        node_counts.update(nc)
        day_counts.update(dc)

    if total_matched == 0:
        raise SystemExit("No matched stop events found.")
    print(f"{total_matched} matched stops, keeping {total_kept / total_matched:.2%} after filters")

    abs_day0 = min(day_counts.keys())
    t0 = float(abs_day0 * 86400)
    per_day = pd.Series({d - abs_day0: c for d, c in day_counts.items()}).sort_index()

    good = per_day[per_day >= 0.2 * per_day.median()].index
    dropped = sorted(set(per_day.index) - set(good))
    if dropped:
        print("dropping sparse days (index from first day):", dropped)
    days = sorted(int(d) for d in good)
    if len(days) < 3:
        raise SystemExit("Need at least 3 full days for a train/val/test split.")

    n_val = max(1, round(0.1 * len(days)))
    n_test = n_val
    n_train = len(days) - n_val - n_test
    names = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test

    rng = np.random.default_rng(a.seed)
    shuffled_days = rng.permutation(days).tolist()
    day2split = dict(zip(shuffled_days, names))
    split_days = {s: sorted(int(d) for d, n in day2split.items() if n == s) for s in ("train", "val", "test")}
    print("day splits:", split_days)

    kept_nodes = sorted(k for k, c in node_counts.items() if c >= a.min_node_events)
    if not kept_nodes:
        kept_nodes = sorted(node_counts.keys())
    nodes = np.array(kept_nodes)
    nidx = {k: i for i, k in enumerate(nodes)}
    parts = [k.split("|") for k in kept_nodes]
    node_station = np.array([p[0] for p in parts])
    node_route = np.array([p[1] for p in parts])
    node_direction = np.array([p[2] for p in parts])

    n_days = int(max(days)) + 1
    T, N = n_days * bpd, len(nodes)
    print(
        f"nodes: {N} (station, route_id, direction_id) tuples "
        f"(dropped {len(node_counts) - N} rare nodes with <{a.min_node_events} events)"
    )

    # ---------------- PASS 2: build live-train encoder tensors + scheduled target tensors + graph + static stats ----------------
    active_mask = np.zeros((T, N), dtype=bool)
    sec_since_arr = np.zeros((T, N), dtype=np.float32)
    active_delay = np.zeros((T, N), dtype=np.float32)
    active_arr_sec = np.full((T, N), -np.inf, dtype=np.float64)

    delay_sum = np.zeros((T, N), dtype=np.float64)
    count = np.zeros((T, N), dtype=np.int32)
    edge_counts = np.zeros((N, N), dtype=np.int32)

    # Training-only accumulators for static features & historical baseline
    travel_times_by_node = defaultdict(list)
    route_pos_by_node = defaultdict(list)
    terminal_hits = np.zeros(N, dtype=np.int64)
    total_tr_visits = np.zeros(N, dtype=np.int64)
    station_tracks = defaultdict(set)
    station_routes = defaultdict(set)
    sched_times_by_node = defaultdict(list)

    hist_sum_1, hist_cnt_1 = Counter(), Counter()
    hist_sum_2, hist_cnt_2 = Counter(), Counter()
    train_total_sum = 0.0
    train_total_cnt = 0

    events_path = out / "events.parquet"
    writer = None

    for f in files:
        m, _, nk = read_filtered_day(f, a.trip_lo, a.trip_hi, a.stop_lo, a.stop_hi)
        if nk == 0:
            continue
        m["didx"] = ((m["event_sec"] - t0) // 86400).astype(int)
        m = m[m["didx"].isin(day2split) & m["node_key"].isin(nidx)].copy()
        if len(m) == 0:
            continue

        m["split"] = m["didx"].map(day2split)
        m["node"] = m["node_key"].map(nidx).astype(np.int32)
        m["bin"] = ((m["event_sec"] - t0) // bin_sec).astype(np.int64)
        m["sched_bin"] = ((m["sched_arr_sec"] - t0) // bin_sec).astype(np.int64)

        # 1) Encoder live-train state (based on ACTUAL event_sec)
        populate_live_train_state(
            m, t0, bin_sec, T, a.max_dwell_sec,
            active_mask, sec_since_arr, active_delay, active_arr_sec,
        )

        # 2) Target arrival delay tensor (binned by SCHEDULED sched_arr_sec)
        sb = m["sched_bin"].to_numpy()
        valid_sb = (sb >= 0) & (sb < T)
        if np.any(valid_sb):
            sb_v = sb[valid_sb]
            n_v = m["node"].to_numpy()[valid_sb]
            y_v = m["delay_s"].to_numpy()[valid_sb]
            np.add.at(delay_sum, (sb_v, n_v), y_v)
            np.add.at(count, (sb_v, n_v), 1)

        # 3) Training-split graph edges, static features, and historical baseline
        tr = m[m["split"] == "train"].sort_values(["trip_uid", "event_sec"], kind="stable")
        if len(tr) > 0:
            tr_trips = tr["trip_uid"].to_numpy()
            tr_nodes = tr["node"].to_numpy()
            tr_sched = tr["sched_arr_sec"].to_numpy()
            tr_sidx = tr["stop_idx"].to_numpy()

            # Consecutive stops of the same trip
            same_trip = (tr_trips[:-1] == tr_trips[1:]) & (tr_nodes[:-1] != tr_nodes[1:])
            u_e = tr_nodes[:-1][same_trip]
            v_e = tr_nodes[1:][same_trip]
            np.add.at(edge_counts, (u_e, v_e), 1)

            # Scheduled travel time to next stop
            dt_sched = tr_sched[1:][same_trip] - tr_sched[:-1][same_trip]
            good_dt = (dt_sched > 0) & (dt_sched <= 3600)
            for nd, dtv in zip(u_e[good_dt].tolist(), dt_sched[good_dt].tolist()):
                travel_times_by_node[nd].append(dtv)

            # Terminal & normalized route position per trip
            is_first = np.ones(len(tr), dtype=bool)
            is_first[1:] = tr_trips[1:] != tr_trips[:-1]
            is_last = np.ones(len(tr), dtype=bool)
            is_last[:-1] = tr_trips[:-1] != tr_trips[1:]
            is_term = is_first | is_last

            np.add.at(total_tr_visits, tr_nodes, 1)
            np.add.at(terminal_hits, tr_nodes[is_term], 1)

            trip_max_idx = tr.groupby("trip_uid")["stop_idx"].transform("max").to_numpy().astype(np.float64)
            norm_pos = np.where(trip_max_idx > 0, tr_sidx / np.maximum(trip_max_idx, 1.0), 0.0)
            for nd, pval in zip(tr_nodes.tolist(), norm_pos.tolist()):
                route_pos_by_node[nd].append(pval)

            # Physical tracks & routes per station
            for st_val, trk_val, rt_val in zip(tr["station"], tr["track"], tr["route_id"]):
                if trk_val:
                    station_tracks[st_val].add(trk_val)
                station_routes[st_val].add(rt_val)

            # Scheduled times per node for headway estimation (per day)
            for nd, sc in zip(tr_nodes.tolist(), tr_sched.tolist()):
                sched_times_by_node[nd].append(sc)

            # Historical baseline stats (per node, time-of-day slot, weekend)
            tr_y = tr["delay_s"].to_numpy()
            slot = ((tr_sched % 86400) // (a.hist_bin_min * 60)).astype(int)
            wk = (((tr_sched // 86400).astype(int) + 3) % 7) >= 5
            df_tr_stats = pd.DataFrame({
                "node": tr_nodes,
                "slot": slot,
                "wk": wk,
                "delay_s": tr_y,
            })
            g1 = df_tr_stats.groupby(["node", "slot", "wk"])["delay_s"].agg(["sum", "count"])
            for k, row in g1.iterrows():
                hist_sum_1[k] += float(row["sum"])
                hist_cnt_1[k] += int(row["count"])

            g2 = df_tr_stats.groupby(["slot", "wk"])["delay_s"].agg(["sum", "count"])
            for k, row in g2.iterrows():
                hist_sum_2[k] += float(row["sum"])
                hist_cnt_2[k] += int(row["count"])

            train_total_sum += float(tr_y.sum())
            train_total_cnt += len(tr_y)

        # Stream filtered events to disk
        out_cols = [
            "trip_uid", "route_id", "direction_id", "station", "node_key",
            "node", "split", "bin", "sched_bin", "event_sec", "sched_arr_sec", "delay_s",
        ]
        table = pa.Table.from_pandas(m[out_cols], preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(events_path, table.schema, compression="snappy")
        writer.write_table(table)

    if writer is not None:
        writer.close()

    del active_arr_sec

    # ---------------- Finalize GTFS metadata, static features & graph ----------------
    coords, transfer_station_pairs = load_gtfs_metadata(a.gtfs_dir)

    # Also ensure station_routes includes all kept nodes (even if only seen in val/test)
    station_to_nodes = defaultdict(list)
    for idx_n, (st_val, rt_val) in enumerate(zip(node_station, node_route)):
        station_to_nodes[st_val].append(idx_n)
        station_routes[st_val].add(rt_val)

    # Finalize graph first so next-hop vectors & Laplacian PEs can use directed_adj and adj
    directed_adj = (edge_counts >= a.min_edge_trips).astype(np.uint8)
    adj = np.maximum(directed_adj, directed_adj.T)

    n_same_station_edges = 0
    for st_nodes in station_to_nodes.values():
        if len(st_nodes) > 1:
            for a_i in range(len(st_nodes)):
                for b_i in range(a_i + 1, len(st_nodes)):
                    u, v = st_nodes[a_i], st_nodes[b_i]
                    if adj[u, v] == 0:
                        adj[u, v] = 1
                        adj[v, u] = 1
                        n_same_station_edges += 1

    n_transfer_edges = 0
    for u_st, v_st in transfer_station_pairs:
        u_list = station_to_nodes.get(u_st)
        v_list = station_to_nodes.get(v_st)
        if not u_list or not v_list:
            continue
        for u in u_list:
            for v in v_list:
                if u != v and adj[u, v] == 0:
                    adj[u, v] = 1
                    adj[v, u] = 1
                    n_transfer_edges += 1

    np.fill_diagonal(adj, 0)
    np.fill_diagonal(directed_adj, 0)

    # Build static feature matrix:
    #   10 continuous features (standardized)
    # +  1 direction_id (0/1)
    # +  R route 1-hot columns (0/1)
    # +  K Laplacian eigenvector positional encodings (standardized)
    raw_cont = np.zeros((N, len(STATIC_FEATURE_NAMES)), dtype=np.float64)
    raw_route_pos = np.zeros(N, dtype=np.float32)

    all_lats = [v[0] for v in coords.values()]
    all_lons = [v[1] for v in coords.values()]
    med_lat = float(np.median(all_lats)) if all_lats else 40.7128
    med_lon = float(np.median(all_lons)) if all_lons else -74.0060

    node_lats = np.array([coords.get(st, (med_lat, med_lon))[0] for st in node_station], dtype=np.float64)
    node_lons = np.array([coords.get(st, (med_lat, med_lon))[1] for st in node_station], dtype=np.float64)

    for i in range(N):
        st_val = node_station[i]
        # 0: normal_travel_time_min
        tt = travel_times_by_node.get(i)
        raw_cont[i, 0] = float(np.median(tt)) / 60.0 if tt else 0.0
        # 1, 2: lat, lon
        raw_cont[i, 1] = node_lats[i]
        raw_cont[i, 2] = node_lons[i]
        # 3, 4: dlat_next, dlon_next (vector to primary next stop along this route)
        out_cnts = edge_counts[i]
        nxt = int(np.argmax(out_cnts))
        if out_cnts[nxt] >= a.min_edge_trips and nxt != i:
            raw_cont[i, 3] = node_lats[nxt] - node_lats[i]
            raw_cont[i, 4] = node_lons[nxt] - node_lons[i]
        # 5: num_tracks
        raw_cont[i, 5] = float(max(1, len(station_tracks.get(st_val, ()))))
        # 6: station_route_count
        raw_cont[i, 6] = float(max(1, len(station_routes.get(st_val, ()))))
        # 7: route_pos
        rp = route_pos_by_node.get(i)
        rpos = float(np.median(rp)) if rp else 0.5
        raw_cont[i, 7] = rpos
        raw_route_pos[i] = rpos
        # 8: is_terminal
        raw_cont[i, 8] = 1.0 if (total_tr_visits[i] > 0 and terminal_hits[i] / total_tr_visits[i] >= 0.5) else 0.0
        # 9: sched_headway_min
        stimes = sched_times_by_node.get(i)
        if stimes and len(stimes) >= 2:
            arr_s = np.sort(np.asarray(stimes, dtype=np.float64))
            diffs = np.diff(arr_s)
            diffs = diffs[(diffs > 30.0) & (diffs <= 3600.0)]
            raw_cont[i, 9] = float(np.median(diffs)) / 60.0 if len(diffs) > 0 else 10.0
        else:
            raw_cont[i, 9] = 10.0

    cont_static = standardize_columns(raw_cont)

    # Direction binary indicator (0/1)
    dir_feat = (node_direction == "1").astype(np.float32)[:, None]

    # Route 1-hot encoding over sorted unique routes
    unique_routes = sorted(set(node_route.tolist()))
    ridx = {r: j for j, r in enumerate(unique_routes)}
    route_onehot = np.zeros((N, len(unique_routes)), dtype=np.float32)
    for i, r in enumerate(node_route):
        route_onehot[i, ridx[r]] = 1.0

    # Top-k normalized graph Laplacian positional encodings
    lap_pe = compute_laplacian_pe(adj, k=a.lap_pe_dim)

    x_static = np.concatenate([cont_static, dir_feat, route_onehot, lap_pe], axis=1).astype(np.float32)
    static_feature_names = np.array(
        list(STATIC_FEATURE_NAMES)
        + ["direction_id"]
        + [f"route_{r}" for r in unique_routes]
        + [f"lap_pe_{j}" for j in range(lap_pe.shape[1])]
    )
    print(
        f"x_static: {x_static.shape} "
        f"({len(STATIC_FEATURE_NAMES)} cont + 1 dir + {len(unique_routes)} route 1-hot + {lap_pe.shape[1]} lap PE)"
    )
    edge_index = np.vstack(np.nonzero(adj)).astype(np.int64)
    n_undirected_edges = edge_index.shape[1] // 2
    isolated = int((adj.sum(axis=1) == 0).sum())
    print(
        f"graph: {N} nodes, {int(directed_adj.sum())} directed track edges, "
        f"{n_undirected_edges} undirected edges "
        f"(+{n_same_station_edges} same-station, +{n_transfer_edges} transfer), "
        f"{isolated} isolated nodes"
    )
    np.savez_compressed(
        out / "graph.npz",
        adj=adj,
        directed_adj=directed_adj,
        edge_counts=edge_counts,
        edge_index=edge_index,
        nodes=nodes,
        stations=nodes,
        node_station=node_station,
        node_route=node_route,
        node_direction=node_direction,
        route_pos=raw_route_pos,
    )

    # Finalize target delay & GTFS scheduled arrival mask
    mask = count > 0
    delay = np.where(mask, delay_sum / np.maximum(count, 1), 0.0).astype(np.float32)
    del delay_sum

    gtfs_sched_mask, gtfs_ok = build_gtfs_schedule_mask(
        a.gtfs_dir, days, abs_day0, t0, bin_sec, T, nidx
    )
    if gtfs_ok:
        sched_mask = gtfs_sched_mask | mask
        print(
            f"GTFS static schedule loaded: {sched_mask.mean():.2%} of (time, node) cells scheduled "
            f"(matched target coverage: {mask.mean():.2%})"
        )
    else:
        sched_mask = mask.copy()
        print("WARNING: GTFS static schedule unavailable; falling back to observed scheduled arrival mask.")

    print(
        f"tensors {delay.shape} (time x nodes): "
        f"live train active {active_mask.mean():.2%}, "
        f"scheduled arrivals {sched_mask.mean():.2%}, "
        f"matched targets {mask.mean():.2%}"
    )
    save_fn = np.savez_compressed if a.compress else np.savez
    print(f"saving {out / 'tensors.npz'} (compress={a.compress}) ...")
    save_fn(
        out / "tensors.npz",
        active_mask=active_mask,
        sec_since_arr=sec_since_arr,
        active_delay=active_delay,
        delay=delay,
        mask=mask,
        count=count,
        sched_mask=sched_mask,
        x_static=x_static,
        static_feature_names=static_feature_names,
        nodes=nodes,
        stations=nodes,
        node_station=node_station,
        node_route=node_route,
        node_direction=node_direction,
        t0=t0,
        bin_min=a.bin_min,
    )
    with open(out / "splits.json", "w") as f:
        json.dump(
            {
                "day_index_from_t0": split_days,
                "t0_naive_local_epoch": float(t0),
                "bins_per_day": bpd,
                "seed": a.seed,
                "node_type": "station_route_direction",
                "num_nodes": N,
            },
            f,
            indent=1,
        )

    # ---------------- PASS 3: batched baseline evaluation ----------------
    last = last_observed_index(mask)
    p1_map = {k: hist_sum_1[k] / hist_cnt_1[k] for k in hist_sum_1}
    p2_map = {k: hist_sum_2[k] / hist_cnt_2[k] for k in hist_sum_2}
    global_train_mean = train_total_sum / max(1, train_total_cnt)

    accums = {
        (name, split, sub): new_accum()
        for name in ("zero", "persistence", "historical")
        for split in ("val", "test")
        for sub in ("all", "daytime_4-24h", "overnight_0-4h")
    }
    route_accums = {}
    split_counts = {"val": 0, "test": 0}
    pers_ok_counts = {"val": 0, "test": 0}

    pf = pq.ParquetFile(events_path)
    for batch in pf.iter_batches(
        batch_size=500_000,
        columns=["split", "route_id", "node", "sched_arr_sec", "delay_s"],
    ):
        dfb = batch.to_pandas()
        for split in ("val", "test"):
            df = dfb[dfb["split"] == split].reset_index(drop=True)
            if len(df) == 0:
                continue
            y = df["delay_s"].to_numpy()
            pers, ok = persistence(df, last, delay, t0, bin_sec, a.horizon_min, a.lookback_min)

            sec = df["sched_arr_sec"].to_numpy()
            slot = ((sec % 86400) // (a.hist_bin_min * 60)).astype(int)
            wk = (((sec // 86400).astype(int) + 3) % 7) >= 5
            nd_arr = df["node"].to_numpy()
            hist = np.array(
                [
                    p1_map.get((int(n), int(sl), bool(w)), p2_map.get((int(sl), bool(w)), global_train_mean))
                    for n, sl, w in zip(nd_arr, slot, wk)
                ],
                dtype=np.float64,
            )

            preds = {"zero": np.zeros(len(df)), "persistence": pers, "historical": hist}
            split_counts[split] += len(df)
            pers_ok_counts[split] += int(ok.sum())

            hour = ((sec % 86400) // 3600).astype(int)
            subsets = {
                "all": np.ones(len(df), bool),
                "daytime_4-24h": hour >= 4,
                "overnight_0-4h": hour < 4,
            }

            for name, p in preds.items():
                for sub, sel in subsets.items():
                    update_accum(accums[(name, split, sub)], y[sel], p[sel])
                if split == "test":
                    for route, idx in df.groupby("route_id").indices.items():
                        key = (name, route)
                        if key not in route_accums:
                            route_accums[key] = new_accum()
                        update_accum(route_accums[key], y[idx], p[idx])

    for split in ("val", "test"):
        ok_rate = pers_ok_counts[split] / max(1, split_counts[split])
        print(f"{split}: {split_counts[split]} events, persistence has an observation for {ok_rate:.1%}")

    rows = [
        {"baseline": name, "split": split, "subset": sub, **finalize_accum(accums[(name, split, sub)])}
        for split in ("val", "test")
        for name in ("zero", "persistence", "historical")
        for sub in ("all", "daytime_4-24h", "overnight_0-4h")
    ]
    route_rows = [
        {"baseline": name, "route": route, **finalize_accum(st)}
        for (name, route), st in sorted(route_accums.items())
        if st["n"] >= 100
    ]

    res = pd.DataFrame(rows)
    res.to_csv(out / "baseline_results.csv", index=False)
    pd.DataFrame(route_rows).to_csv(out / "baseline_by_route.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(f"\nWrote files to {out}/")


if __name__ == "__main__":
    main()
