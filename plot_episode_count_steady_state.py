import argparse
import json
import os
import pickle
import re
import shutil
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


warnings.filterwarnings("ignore", message="numpy.core.numeric is deprecated")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="numpy")


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "generated_convergence_speed_data" / "study_20260313_episode_count_steady_state"
DEFAULT_RUN_MAP_JSON = ROOT / "generated_convergence_speed_data" / "plot_all_algorithms_avg_bank" / "merged_avg100" / "run_map_avg100_with_sac.json"
DEFAULT_TAIL_WINDOW = 1000
SMALL_SIZE = 24
MEDIUM_SIZE = 30
BIGGER_SIZE = 30
AXIS_LABEL_SIZE = 32
LEGEND_SIZE = 20
TITLE_SIZE = 24
LINE_WIDTH = 2.5
MARKER_SIZE = 0
COMBO_MARKER_SIZE = 7.0
GRID_ALPHA = 0.3
FIG_SIZE = (10, 6)
EXCLUDED_SINGLE_RUN_PICKLES = {
    "experiment_config.pickle",
    "memory.pickle",
    "server.pickle",
    "vehicles.pickle",
}
SCHEME_STYLES = {
    "LyDRL": {"color": "black", "linestyle": "-"},
    "PPO": {"color": "crimson", "linestyle": "--"},
    "SAC": {"color": "teal", "linestyle": "-."},
    "DDPG": {"color": "darkorchid", "linestyle": ":"},
}
COMBO_STYLES = {
    "na16_lr1e3": {"label": r"$I=16,\ \eta=10^{-3}$", "marker": "o"},
    "na16_lr3e4": {"label": r"$I=16,\ \eta=3\times10^{-4}$", "marker": "s"},
    "na64_lr1e3": {"label": r"$I=64,\ \eta=10^{-3}$", "marker": "^"},
    "na64_lr3e4": {"label": r"$I=64,\ \eta=3\times10^{-4}$", "marker": "D"},
}
TARGET_COMBO_KEY = "na64_lr1e3"
DEFAULT_ALGORITHM_ORDER = ("LyDRL", "PPO", "SAC", "DDPG")
DEFAULT_COMBO_ORDER = (TARGET_COMBO_KEY,)
METRIC_SPECS = {
    "system_cost": {
        "summary_key": "steady_system_cost",
        "plot_stem": "episode_count_steady_system_cost",
        "y_label": r"System Cost $\bar{J}$",
        "aliases": [("system_cost", 1.0), ("System_cost", 1.0)],
    },
    "physical_queue": {
        "summary_key": "steady_physical_queue_kbits",
        "plot_stem": "episode_count_steady_physical_queue",
        "y_label": "Physical Queue (kbits)",
        "aliases": [
            ("Qlen_users (Mb)", 1e3),
            ("Qlen_users", 1e3),
            ("Qlen_vehicles (Mb)", 1e3),
            ("Qlen_vehicles", 1e-3),
            ("Qlen_uav (Mb)", 1e3),
            ("Qlen_uav", 1e3),
            ("Qlen_Edge (Mb)", 1e3),
            ("Qlen_Edge", 1e-3),
        ],
    },
    "vehicle_vq": {
        "summary_key": "steady_vehicle_vq_kbits",
        "plot_stem": "episode_count_steady_vehicle_vq",
        "y_label": "Vehicle VQ (kbits)",
        "aliases": [("VQlen_local (Mb)", 1e3), ("VQlen_local", 1e-3)],
    },
    "edge_server_vq": {
        "summary_key": "steady_edge_server_vq_kbits",
        "plot_stem": "episode_count_steady_edge_server_vq",
        "y_label": "Edge VQ (kbits)",
        "aliases": [("VQlen_remote (Mb)", 1e3), ("VQlen_remote", 1e-3)],
    },
    "power": {
        "summary_key": "steady_power_mw",
        "plot_stem": "episode_count_steady_power",
        "y_label": "System Power (mW)",
        "aliases": [("Energy_sys (mW)", 1.0), ("Energy_sys", 1e3)],
    },
    "backlog": {
        "summary_key": "steady_backlog_kbits",
        "plot_stem": "episode_count_steady_backlog",
        "y_label": "System Backlog (kbits)",
        "derived": "backlog",
    },
}


def configure_font_settings():
    from matplotlib import font_manager as fm

    plt.rcdefaults()

    for path in (
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\Times New Roman.ttf",
        r"/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    ):
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                break
            except Exception:
                pass

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": MEDIUM_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": AXIS_LABEL_SIZE,
        "xtick.labelsize": SMALL_SIZE,
        "ytick.labelsize": SMALL_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "figure.titlesize": BIGGER_SIZE,
        "lines.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "mathtext.fontset": "stix",
        "text.usetex": False,
        "mathtext.default": "regular",
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.labelcolor": "black",
    })


def ordered_series_items(series_results):
    def order_key(item):
        label = item[0]
        scheme = infer_scheme_name(label)
        combo_key = infer_combo_key(label)
        scheme_idx = DEFAULT_ALGORITHM_ORDER.index(scheme) if scheme in DEFAULT_ALGORITHM_ORDER else len(DEFAULT_ALGORITHM_ORDER)
        combo_idx = DEFAULT_COMBO_ORDER.index(combo_key) if combo_key in DEFAULT_COMBO_ORDER else len(DEFAULT_COMBO_ORDER)
        return (scheme_idx, combo_idx, label)

    return sorted(series_results.items(), key=order_key)


def clear_output_dir(output_dir):
    if not output_dir.exists():
        return
    for child in output_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def infer_scheme_name(text):
    normalized = text.lower()
    if "lydrl" in normalized or "learning" in normalized:
        return "LyDRL"
    if "ppo" in normalized:
        return "PPO"
    if "sac" in normalized:
        return "SAC"
    if "ddpg" in normalized:
        return "DDPG"
    return None


def infer_combo_key(text):
    normalized_raw = text.lower()
    normalized = normalized_raw.replace("-", "")
    for combo_key in COMBO_STYLES:
        if combo_key in normalized:
            return combo_key
    if "i=16" in normalized and "10^{-3}" in normalized_raw:
        return "na16_lr1e3"
    if "i=16" in normalized and ("3×10^{-4}" in normalized_raw or "3x10^{-4}" in normalized_raw or "3\\times10^{-4}" in normalized_raw):
        return "na16_lr3e4"
    if "i=64" in normalized and "10^{-3}" in normalized_raw:
        return "na64_lr1e3"
    if "i=64" in normalized and ("3×10^{-4}" in normalized_raw or "3x10^{-4}" in normalized_raw or "3\\times10^{-4}" in normalized_raw):
        return "na64_lr3e4"
    return None


def resolve_series_style(label, index):
    scheme = infer_scheme_name(label)
    scheme_style = SCHEME_STYLES.get(scheme, {"color": f"C{index % 10}", "linestyle": "-"})
    return {
        "color": scheme_style["color"],
        "linestyle": scheme_style["linestyle"],
    }


def filter_series_items_for_target_combo(series_items):
    filtered_items = []
    for label, sources in series_items:
        label_match = infer_combo_key(label) == TARGET_COMBO_KEY
        source_match = any(TARGET_COMBO_KEY in str(path).lower().replace("-", "") for path in sources)
        if label_match or source_match:
            filtered_items.append((label, sources))
    if not filtered_items:
        raise FileNotFoundError(f"No series matched target combo {TARGET_COMBO_KEY}")
    return filtered_items


def weighted_merge_mean_std(means, stds, weights):
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        raise ValueError("sum(weights) must be > 0")

    merged_mean = np.zeros_like(means[0], dtype=float)
    ex2 = np.zeros_like(means[0], dtype=float)
    for mean_values, std_values, weight in zip(means, stds, w):
        merged_mean += (weight / w_sum) * mean_values
        ex2 += (weight / w_sum) * (np.square(std_values) + np.square(mean_values))

    merged_var = np.maximum(ex2 - np.square(merged_mean), 0.0)
    return merged_mean, np.sqrt(merged_var)


def parse_series_arg(value):
    if "=" not in value:
        raise ValueError(f"Invalid --series value: {value}")
    label, raw_paths = value.split("=", 1)
    label = label.strip()
    paths = [Path(part.strip()) for part in raw_paths.split(";") if part.strip()]
    if not label:
        raise ValueError(f"Empty label in --series value: {value}")
    if not paths:
        raise ValueError(f"No paths provided in --series value: {value}")
    return label, paths


def normalize_run_mapping(run_mapping):
    normalized = {}
    for algorithm, combo_map in run_mapping.items():
        normalized[algorithm] = {}
        for combo_key, candidates in combo_map.items():
            normalized[algorithm][combo_key] = [Path(candidate) for candidate in candidates]
    return normalized


def load_run_mapping(path):
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return normalize_run_mapping(payload)


def default_wrapped_dir_from_average_result(path):
    return path.parent.parent / "_wrapped_inputs" / path.parent.name


def build_default_series_args(run_map_json):
    run_mapping = load_run_mapping(run_map_json)
    default_series = []
    for algorithm in DEFAULT_ALGORITHM_ORDER:
        if algorithm not in run_mapping:
            continue
        for combo_key in DEFAULT_COMBO_ORDER:
            candidate_paths = run_mapping[algorithm].get(combo_key, [])
            if not candidate_paths:
                continue
            wrapped_dir = default_wrapped_dir_from_average_result(candidate_paths[0])
            if not wrapped_dir.exists():
                continue
            label = f"{algorithm} {COMBO_STYLES[combo_key]['label']}"
            default_series.append((label, [wrapped_dir]))
    if not default_series:
        raise FileNotFoundError(f"No default wrapped-input series found via {run_map_json}")
    return default_series


def resolve_atomic_files(source):
    if not source.exists():
        raise FileNotFoundError(source)

    if source.is_file():
        return [source]

    direct_average = source / "average_results.pickle"
    if direct_average.exists():
        return [direct_average]

    average_candidates = sorted(source.glob("results_*/average_results.pickle"))
    if average_candidates:
        return average_candidates

    single_run_candidates = sorted(
        path
        for path in source.glob("*.pickle")
        if path.name not in EXCLUDED_SINGLE_RUN_PICKLES
    )
    if single_run_candidates:
        return single_run_candidates

    raise FileNotFoundError(f"No supported result file found under {source}")


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def collapse_entity_axis(values):
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        return array.reshape(1)
    if array.ndim == 1:
        return array.reshape(-1)
    return np.sum(array, axis=0).reshape(-1)


def zeros_like_series(reference):
    return np.zeros_like(np.asarray(reference, dtype=float).reshape(-1), dtype=float)


def extract_first_matching_series(container, aliases, *, default_zeros_for=None, required=True):
    for key, scale in aliases:
        if key in container:
            values = collapse_entity_axis(container[key]) * float(scale)
            return np.asarray(values, dtype=float).reshape(-1)
    if default_zeros_for is not None:
        return zeros_like_series(default_zeros_for)
    if required:
        keys_text = ", ".join(key for key, _ in aliases)
        raise KeyError(f"Missing required key: one of {keys_text}")
    return None


def build_metric_series(average_or_raw, std_or_none=None):
    metrics = {}
    std_metrics = {}

    for metric_name, spec in METRIC_SPECS.items():
        if spec.get("derived"):
            continue
        mean_values = extract_first_matching_series(average_or_raw, spec["aliases"])
        std_values = extract_first_matching_series(
            std_or_none or {},
            spec["aliases"],
            default_zeros_for=mean_values,
            required=False,
        )
        metrics[metric_name] = mean_values
        std_metrics[metric_name] = std_values

    q_aliases = [
        ("Qlen_users (Mb)", 1e3),
        ("Qlen_users", 1e3),
        ("Qlen_vehicles (Mb)", 1e3),
        ("Qlen_vehicles", 1e-3),
    ]
    arrival_aliases = [
        ("Arrival_rates (Mb)", 1e3),
        ("arrival_rates (Mb)", 1e3),
        ("Arrival_rates", 1e-3),
        ("arrival_rates", 1e-3),
    ]
    service_aliases = [
        ("Service_rates (Mb)", 1e3),
        ("service_rates (Mb)", 1e3),
        ("Service_rates", 1e-3),
        ("service_rates", 1e-3),
    ]

    q_mean = extract_first_matching_series(average_or_raw, q_aliases)
    arrival_mean = extract_first_matching_series(average_or_raw, arrival_aliases, required=False)
    service_mean = extract_first_matching_series(average_or_raw, service_aliases, required=False)
    if arrival_mean is not None and service_mean is not None:
        backlog_mean = np.maximum(q_mean - service_mean + arrival_mean, 0.0)
    else:
        backlog_mean = q_mean

    q_std = extract_first_matching_series(std_or_none or {}, q_aliases, default_zeros_for=q_mean, required=False)
    arrival_std = extract_first_matching_series(std_or_none or {}, arrival_aliases, default_zeros_for=q_mean, required=False)
    service_std = extract_first_matching_series(std_or_none or {}, service_aliases, default_zeros_for=q_mean, required=False)
    if arrival_std is not None and service_std is not None:
        backlog_std = np.sqrt(np.square(q_std) + np.square(service_std) + np.square(arrival_std))
    else:
        backlog_std = q_std

    metrics["backlog"] = np.asarray(backlog_mean, dtype=float).reshape(-1)
    std_metrics["backlog"] = np.asarray(backlog_std, dtype=float).reshape(-1)
    return metrics, std_metrics


def load_atomic_result(path):
    data = load_pickle(path)

    if isinstance(data, dict) and "average" in data and "std" in data:
        average = data.get("average", {})
        std = data.get("std", {})
        metrics, std_metrics = build_metric_series(average, std)
        mean_values = metrics["system_cost"]
        num_episodes = int(data.get("num_episodes", 1))
        source_format = "average_results" if path.name == "average_results.pickle" else "wrapped_average_results"
        stability_mean = data.get("final_stability_ratio", {}).get("mean")
    elif "System_cost" in data or "system_cost" in data:
        metrics, std_metrics = build_metric_series(data, None)
        mean_values = metrics["system_cost"]
        num_episodes = 1
        source_format = "single_run_pickle"
        stability_values = data.get("Stability_ratio", data.get("system_stability_ratio", []))
        stability_values = np.asarray(stability_values, dtype=float).reshape(-1)
        stability_mean = float(np.mean(stability_values[-100:])) if stability_values.size > 0 else None
    else:
        raise KeyError(f"No supported system-cost field found in {path}")

    if mean_values.size == 0:
        raise ValueError(f"Empty system_cost array in {path}")

    timestamp = path.stat().st_mtime
    return {
        "path": path,
        "num_episodes": num_episodes,
        "source_format": source_format,
        "metrics_mean": metrics,
        "metrics_std": std_metrics,
        "final_stability_ratio_mean": stability_mean,
        "mtime": timestamp,
    }


def collect_series_entries(sources):
    entries = []
    for source in sources:
        for atomic_file in resolve_atomic_files(source):
            entries.append(load_atomic_result(atomic_file))

    entries.sort(key=lambda item: build_entry_sort_key(item["path"]))
    return entries


def build_entry_sort_key(path):
    name = path.name
    wrapped_seed_match = re.search(r"wrapped_seed_(\d+)", name)
    if wrapped_seed_match:
        return (0, int(wrapped_seed_match.group(1)), name)
    seed_match = re.search(r"seed_(\d+)", name)
    if seed_match:
        return (1, int(seed_match.group(1)), name)
    results_match = re.search(r"results_(\d+)", str(path.parent))
    if results_match:
        return (2, int(results_match.group(1)), name)
    return (3, name)


def summarize_single_episode_entry(entry, episode_index, tail_window):
    metrics = {}
    metric_names = sorted(entry["metrics_mean"].keys())
    min_length = min(len(entry["metrics_mean"][metric_name]) for metric_name in metric_names)
    effective_tail_window = min(int(tail_window), min_length)

    for metric_name in metric_names:
        mean_values = entry["metrics_mean"][metric_name][:min_length]
        std_values = entry["metrics_std"][metric_name][:min_length]
        tail_mean_values = mean_values[-effective_tail_window:]
        tail_std_values = std_values[-effective_tail_window:]
        steady_std = float(np.std(tail_mean_values, ddof=1)) if effective_tail_window > 1 else 0.0
        steady_standard_error = steady_std / np.sqrt(effective_tail_window) if effective_tail_window > 0 else 0.0
        metrics[metric_name] = {
            "steady_mean": float(np.mean(tail_mean_values)),
            "std_over_time": float(np.std(tail_mean_values)),
            "steady_standard_error": float(steady_standard_error),
            "slotwise_episode_std_mean": float(np.mean(tail_std_values)),
            "final_value": float(mean_values[-1]),
        }

    return {
        "episode_index": int(episode_index),
        "num_episodes": int(entry["num_episodes"]),
        "path": str(entry["path"]),
        "source_format": entry["source_format"],
        "tail_window": int(effective_tail_window),
        "num_slots": int(min_length),
        "metrics": metrics,
    }


def build_legend_handles(series_results):
    algorithm_handles = []

    for algorithm in DEFAULT_ALGORITHM_ORDER:
        if any(infer_scheme_name(label) == algorithm for label in series_results):
            style = SCHEME_STYLES[algorithm]
            algorithm_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=LINE_WIDTH,
                    label=algorithm,
                )
            )

    return algorithm_handles


def plot_metric_series(series_results, output_dir, metric_name):
    metric_spec = METRIC_SPECS[metric_name]
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    algorithm_handles = build_legend_handles(series_results)

    for idx, (label, payload) in enumerate(ordered_series_items(series_results)):
        per_episode = payload["per_episode"]
        if not per_episode:
            continue

        filtered_items = [item for item in per_episode if metric_name in item["metrics"]]
        if not filtered_items:
            continue
        x_values = [item["episode_index"] for item in filtered_items]
        y_values = np.asarray([item["metrics"][metric_name]["steady_mean"] for item in filtered_items], dtype=float)
        ci_values = np.asarray([item["metrics"][metric_name].get("steady_standard_error", 0.0) for item in filtered_items], dtype=float)
        style = resolve_series_style(label, idx)

        ax.fill_between(
            x_values,
            y_values - ci_values,
            y_values + ci_values,
            color=style["color"],
            alpha=0.15,
            linewidth=0,
        )
        ax.plot(
            x_values,
            y_values,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=LINE_WIDTH,
        )

    ax.set_xlabel("Episode", color="black")
    ax.set_ylabel(metric_spec["y_label"], color="black")
    ax.grid(True, alpha=GRID_ALPHA)
    if algorithm_handles:
        ax.legend(handles=algorithm_handles, loc="best", frameon=True)
    fig.tight_layout()

    png_path = output_dir / f"{metric_spec['plot_stem']}.png"
    pdf_path = output_dir / f"{metric_spec['plot_stem']}.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def plot_metric_cumulative_average_series(series_results, output_dir, metric_name):
    metric_spec = METRIC_SPECS[metric_name]
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    algorithm_handles = build_legend_handles(series_results)

    for idx, (label, payload) in enumerate(ordered_series_items(series_results)):
        per_episode = payload["per_episode"]
        if not per_episode:
            continue

        filtered_items = [item for item in per_episode if metric_name in item["metrics"]]
        if not filtered_items:
            continue
        x_values = [item["episode_index"] for item in filtered_items]
        steady_values = np.asarray(
            [item["metrics"][metric_name]["steady_mean"] for item in filtered_items],
            dtype=float,
        )
        ci_values = np.asarray(
            [item["metrics"][metric_name].get("steady_standard_error", 0.0) for item in filtered_items],
            dtype=float,
        )
        cumulative_average_values = np.cumsum(steady_values) / np.arange(1, len(steady_values) + 1, dtype=float)
        cumulative_lower_values = np.cumsum(steady_values - ci_values) / np.arange(1, len(steady_values) + 1, dtype=float)
        cumulative_upper_values = np.cumsum(steady_values + ci_values) / np.arange(1, len(steady_values) + 1, dtype=float)
        style = resolve_series_style(label, idx)

        ax.fill_between(
            x_values,
            cumulative_lower_values,
            cumulative_upper_values,
            color=style["color"],
            alpha=0.15,
            linewidth=0,
        )
        ax.plot(
            x_values,
            cumulative_average_values,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=LINE_WIDTH,
        )

    ax.set_xlabel("Episode", color="black")
    ax.set_ylabel(f"{metric_spec['y_label']}", color="black")
    ax.grid(True, alpha=GRID_ALPHA)
    if algorithm_handles:
        ax.legend(handles=algorithm_handles, loc="best", frameon=True)
    fig.tight_layout()

    png_path = output_dir / f"{metric_spec['plot_stem']}_cumulative_average.png"
    pdf_path = output_dir / f"{metric_spec['plot_stem']}_cumulative_average.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser(
        description="Analyze steady-state system cost as a function of averaged episode count.",
    )
    parser.add_argument(
        "--series",
        action="append",
        help=(
            "Series definition in the form LABEL=PATH or LABEL=PATH1;PATH2. "
            "Each path may be a config directory, average_results.pickle, or a raw single-run pickle."
        ),
    )
    parser.add_argument(
        "--run-map-json",
        type=Path,
        default=DEFAULT_RUN_MAP_JSON,
        help="Run-map used to auto-discover default series when --series is omitted.",
    )
    parser.add_argument(
        "--tail-window",
        type=int,
        default=DEFAULT_TAIL_WINDOW,
        help="Tail length used to define the steady-state metric.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for plots and summary.json.",
    )
    args = parser.parse_args()

    configure_font_settings()
    output_dir = Path(args.output_dir)
    clear_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "tail_window": int(args.tail_window),
        "interpretation": (
            "Each point is a raw atomic episode result. For each episode, the script takes the steady-state tail mean "
            "of that episode's metric curve and plots it directly against the episode index. Shaded regions show the standard error band "
            "of the tail-window mean, and only the na64_lr1e3 hyperparameter combination is included."
        ),
        "metrics": {
            metric_name: {
                "plot_stem": spec["plot_stem"],
                "y_label": spec["y_label"],
                "summary_key": spec["summary_key"],
            }
            for metric_name, spec in METRIC_SPECS.items()
        },
        "series": {},
    }
    series_results = {}

    series_items = [parse_series_arg(series_arg) for series_arg in args.series] if args.series else build_default_series_args(args.run_map_json)
    series_items = filter_series_items_for_target_combo(series_items)
    entries_by_label = {}

    for label, sources in series_items:
        entries_by_label[label] = collect_series_entries(sources)

    for label, sources in series_items:
        entries = entries_by_label[label]
        per_episode = []
        for episode_index, entry in enumerate(entries, start=1):
            if int(entry["num_episodes"]) != 1:
                raise ValueError(
                    f"Raw per-episode plotting requires single-episode atomic results, but got num_episodes={entry['num_episodes']} from {entry['path']}"
                )
            per_episode.append(summarize_single_episode_entry(entry, episode_index, args.tail_window))

        series_results[label] = {
            "per_episode": per_episode,
        }
        summary["series"][label] = {
            "sources": [str(path) for path in sources],
            "num_raw_episodes": len(per_episode),
            "atomic_results": [
                {
                    "path": str(entry["path"]),
                    "num_episodes": int(entry["num_episodes"]),
                    "source_format": entry["source_format"],
                    "num_slots": int(len(entry["metrics_mean"]["system_cost"])),
                    "available_metrics": sorted(entry["metrics_mean"].keys()),
                }
                for entry in entries
            ],
            "per_episode": per_episode,
        }

    plot_outputs = {}
    for metric_name in METRIC_SPECS:
        png_path, pdf_path = plot_metric_series(series_results, output_dir, metric_name)
        cumulative_png_path, cumulative_pdf_path = plot_metric_cumulative_average_series(series_results, output_dir, metric_name)
        plot_outputs[metric_name] = {
            "png": str(png_path),
            "pdf": str(pdf_path),
            "cumulative_average_png": str(cumulative_png_path),
            "cumulative_average_pdf": str(cumulative_pdf_path),
        }

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps({
        "plots": plot_outputs,
        "summary": str(summary_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
