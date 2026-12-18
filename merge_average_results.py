import argparse
import os
import pickle
from typing import Dict, List, Any

import numpy as np


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def ensure_same_keys(dicts: List[Dict[str, Any]], name: str):
    base = set(dicts[0].keys())
    for i, d in enumerate(dicts[1:], start=1):
        ks = set(d.keys())
        if ks != base:
            missing = base - ks
            extra = ks - base
            raise ValueError(f"{name} keys mismatch at idx={i}, missing={missing}, extra={extra}")


def weighted_merge_mean_std(means: List[np.ndarray], stds: List[np.ndarray], weights: List[int]):
    w = np.array(weights, dtype=float)
    w_sum = np.sum(w)
    if w_sum <= 0:
        raise ValueError("sum(weights) must be > 0")

    # E[X]
    merged_mean = np.zeros_like(means[0], dtype=float)
    for m, wi in zip(means, w):
        merged_mean += (wi / w_sum) * m

    # E[X^2] = Var + Mean^2
    ex2 = np.zeros_like(means[0], dtype=float)
    for m, s, wi in zip(means, stds, w):
        ex2_i = np.square(s) + np.square(m)
        ex2 += (wi / w_sum) * ex2_i

    var = np.maximum(ex2 - np.square(merged_mean), 0.0)
    merged_std = np.sqrt(var)
    return merged_mean, merged_std


def merge_average_results(files: List[str]) -> Dict[str, Any]:
    loaded = [load_pickle(p) for p in files]

    counts = [int(d.get("num_episodes", 0)) for d in loaded]
    if any(c <= 0 for c in counts):
        raise ValueError(f"Invalid num_episodes found: {counts}")

    avg_dicts = [d["average"] for d in loaded]
    std_dicts = [d["std"] for d in loaded]
    ensure_same_keys(avg_dicts, "average")
    ensure_same_keys(std_dicts, "std")

    merged_average = {}
    merged_std = {}

    for k in avg_dicts[0].keys():
        means = [np.array(d[k], dtype=float) for d in avg_dicts]
        stds = [np.array(d[k], dtype=float) for d in std_dicts]
        m, s = weighted_merge_mean_std(means, stds, counts)
        merged_average[k] = m
        merged_std[k] = s

    # final stability ratio merge
    fs_means = [float(d.get("final_stability_ratio", {}).get("mean", np.nan)) for d in loaded]
    fs_stds = [float(d.get("final_stability_ratio", {}).get("std", np.nan)) for d in loaded]
    fs_values = []
    for d in loaded:
        vals = d.get("final_stability_ratio", {}).get("values", [])
        if isinstance(vals, list):
            fs_values.extend(vals)

    fs_mean_arr, fs_std_arr = weighted_merge_mean_std(
        [np.array([m], dtype=float) for m in fs_means],
        [np.array([s], dtype=float) for s in fs_stds],
        counts,
    )

    # runtime stats (weighted mean + global min/max)
    rt_means = [float(d.get("runtime_stats", {}).get("mean", np.nan)) for d in loaded]
    rt_mins = [float(d.get("runtime_stats", {}).get("min", np.nan)) for d in loaded]
    rt_maxs = [float(d.get("runtime_stats", {}).get("max", np.nan)) for d in loaded]
    rt_mean = float(np.average(np.array(rt_means), weights=np.array(counts)))
    rt_min = float(np.nanmin(rt_mins))
    rt_max = float(np.nanmax(rt_maxs))

    # runtime std merge from per-run mean/std
    rt_stds = [float(d.get("runtime_stats", {}).get("std", np.nan)) for d in loaded]
    rm, rs = weighted_merge_mean_std(
        [np.array([m], dtype=float) for m in rt_means],
        [np.array([s], dtype=float) for s in rt_stds],
        counts,
    )

    # concat histories where possible
    all_cost_his = []
    all_test_cost_his = []
    for d in loaded:
        c = d.get("all_cost_his", [])
        t = d.get("all_test_cost_his", [])
        if isinstance(c, list):
            all_cost_his.extend(c)
        if isinstance(t, list):
            all_test_cost_his.extend(t)

    training_interval = loaded[0].get("training_interval", None)
    experiment_duration = float(np.nansum([d.get("experiment_duration", 0.0) for d in loaded]))

    merged = {
        "average": merged_average,
        "std": merged_std,
        "num_episodes": int(np.sum(counts)),
        "runtime_stats": {
            "mean": rt_mean,
            "min": rt_min,
            "max": rt_max,
            "std": float(rs[0]),
        },
        "final_stability_ratio": {
            "mean": float(fs_mean_arr[0]),
            "std": float(fs_std_arr[0]),
            "values": fs_values,
        },
        "all_cost_his": all_cost_his,
        "all_test_cost_his": all_test_cost_his,
        "training_interval": training_interval,
        "experiment_duration": experiment_duration,
    }
    return merged


def discover_inputs_from_root(root: str, take_latest: int, require_episodes: int | None = None):
    if not os.path.isdir(root):
        raise FileNotFoundError(root)

    candidates = []
    for d in os.listdir(root):
        full = os.path.join(root, d)
        if not (d.startswith("results_") and os.path.isdir(full)):
            continue
        avg_path = os.path.join(full, "average_results.pickle")
        if not os.path.exists(avg_path):
            continue
        cfg_path = os.path.join(full, "experiment_config.pickle")
        if require_episodes is not None and os.path.exists(cfg_path):
            try:
                cfg = load_pickle(cfg_path)
                if int(cfg.get("num_episodes", -1)) != int(require_episodes):
                    continue
            except Exception:
                continue
        candidates.append((os.path.getmtime(full), avg_path))

    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = [p for _, p in candidates[:take_latest]]
    if len(chosen) == 0:
        raise ValueError("No valid average_results.pickle found under root")
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Merge multiple average_results.pickle into one weighted result.")
    parser.add_argument("--inputs", nargs="+", default=None, help="Paths to average_results.pickle files")
    parser.add_argument("--root", default=None, help="Root directory containing results_* folders")
    parser.add_argument("--take-latest", type=int, default=0, help="Take latest N results_* from --root")
    parser.add_argument("--require-episodes", type=int, default=None, help="Filter discovered runs by num_episodes in experiment_config")
    parser.add_argument("--output", required=True, help="Output pickle path")
    args = parser.parse_args()

    inputs = args.inputs
    if (inputs is None or len(inputs) == 0) and args.root and args.take_latest > 0:
        inputs = discover_inputs_from_root(args.root, args.take_latest, args.require_episodes)

    if inputs is None or len(inputs) == 0:
        raise ValueError("Provide either --inputs ... OR (--root + --take-latest)")

    for p in inputs:
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    merged = merge_average_results(inputs)
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "wb") as f:
        pickle.dump(merged, f)

    print("Merged files:")
    for p in inputs:
        d = load_pickle(p)
        print(f"  - {p} (num_episodes={d.get('num_episodes', 'NA')})")
    print(f"Output: {args.output}")
    print(f"Merged num_episodes={merged['num_episodes']}")


if __name__ == "__main__":
    main()
