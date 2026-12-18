import argparse
import os
import json
import pickle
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
DEFAULT_STRICT_RUN_MAP_JSON = ROOT / "generated_convergence_speed_data" / "plot_all_algorithms_avg_bank" / "merged_avg100" / "run_map_avg100_with_sac.json"
DEFAULT_STRICT_OUTPUT_DIR = ROOT / "generated_convergence_speed_data" / "study_20260313_all_algorithms_lr_action_combinations_log_avg100_with_sac"
WINDOW_SIZE = 30
DEFAULT_TRAINING_INTERVAL = 5
STEADY_STATE_TAIL_SLOTS = 1000
DEFAULT_MIN_NUM_EPISODES = 100
VEHICLE_QUEUE_THRESHOLD_KBITS = 15.0
EDGE_QUEUE_THRESHOLD_KBITS = 3.0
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
LEGACY_OUTPUT_FILENAMES = (
    "10DRL_VQlen_local_Mb_moving_avg.png",
    "10DRL_VQlen_local_Mb_moving_avg.pdf",
    "10DRL_VQlen_local_Mb_moving_avg_summary.json",
)

ALGORITHM_STYLES = {
    "LyDRL": {
        "color": "black",
        "linewidth": LINE_WIDTH,
        "aux_linestyle": "-",
    },
    "PPO": {
        "color": "crimson",
        "linewidth": LINE_WIDTH,
        "aux_linestyle": "--",
    },
    "SAC": {
        "color": "teal",
        "linewidth": LINE_WIDTH,
        "aux_linestyle": "-.",
    },
    "DDPG": {
        "color": "darkorchid",
        "linewidth": LINE_WIDTH,
        "aux_linestyle": ":",
    },
}

COMBO_STYLES = {
    "na16_lr1e3": {
        "label": r"$I=16,\ \eta=10^{-3}$",
        "linestyle": "-",
        "marker": "o",
        "marker_stride": 50,
    },
    "na16_lr3e4": {
        "label": r"$I=16,\ \eta=3\times10^{-4}$",
        "linestyle": "--",
        "marker": "s",
        "marker_stride": 50,
    },
    "na64_lr1e3": {
        "label": r"$I=64,\ \eta=10^{-3}$",
        "linestyle": "-.",
        "marker": "^",
        "marker_stride": 50,
    },
    "na64_lr3e4": {
        "label": r"$I=64,\ \eta=3\times10^{-4}$",
        "linestyle": ":",
        "marker": "D",
        "marker_stride": 50,
    },
}

ALGORITHM_MARKER_OFFSETS = {
    "LyDRL": 0,
    "PPO": 15,
    "SAC": 15,
    "DDPG": 15,
}

PLOT_ORDER = ("na16_lr1e3", "na16_lr3e4", "na64_lr1e3", "na64_lr3e4")
DEFAULT_ALGORITHM_ORDER = ("LyDRL", "PPO", "SAC", "DDPG")
AUXILIARY_PLOT_COMBO_KEY = "na64_lr1e3"
LEGEND_ORDER = ("LyDRL", "PPO", "SAC", "DDPG")


def resolve_algorithm_order(run_mapping):
    present = set(run_mapping.keys())
    ordered = [algorithm for algorithm in DEFAULT_ALGORITHM_ORDER if algorithm in present]
    unknown = sorted(present.difference(ALGORITHM_STYLES.keys()))
    if unknown:
        raise KeyError(f"Missing plot styles for algorithms: {unknown}")
    remaining = [algorithm for algorithm in run_mapping.keys() if algorithm not in ordered]
    return tuple(ordered + remaining)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot all algorithms under lr/action combinations on a log-time-slot axis."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_STRICT_OUTPUT_DIR,
        help="Directory to write PNG/PDF/summary outputs.",
    )
    parser.add_argument(
        "--run-map-json",
        type=Path,
        default=DEFAULT_STRICT_RUN_MAP_JSON,
        help="Optional JSON mapping of algorithm/combo to result directories or pickle files.",
    )
    parser.add_argument(
        "--require-average-results",
        action="store_true",
        default=True,
        help="Reject raw single-run pickles and only accept average_results.pickle inputs.",
    )
    parser.add_argument(
        "--min-num-episodes",
        type=int,
        default=DEFAULT_MIN_NUM_EPISODES,
        help="Minimum num_episodes required when loading average_results.pickle.",
    )
    parser.add_argument(
        "--steady-state-tail-slots",
        type=int,
        default=STEADY_STATE_TAIL_SLOTS,
        help="Use the last N time slots to estimate steady-state queue metrics for episode-count plots.",
    )
    return parser.parse_args()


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
        "text.usetex": False,
        "mathtext.fontset": "stix",
        "mathtext.default": "regular",
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.labelcolor": "black",
    })


def save_png_and_pdf(fig, png_path, **savefig_kwargs):
    pdf_path = png_path.with_suffix(".pdf")
    for path in (png_path, pdf_path):
        if path.exists():
            path.unlink()
    fig.savefig(png_path, **savefig_kwargs)
    fig.savefig(pdf_path, **savefig_kwargs)
    return pdf_path


def clear_output_dir(output_dir):
    if not output_dir.exists():
        return
    for child in output_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def ordered_algorithm_names(algorithm_order):
    known = [name for name in LEGEND_ORDER if name in algorithm_order]
    extras = [name for name in algorithm_order if name not in known]
    return tuple(known + extras)


def moving_average(values, window_size):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        return values
    window_size = max(1, min(int(window_size), values.size))
    out = np.empty_like(values)
    cumsum = np.cumsum(values)
    for idx in range(values.size):
        start = max(0, idx - window_size + 1)
        total = cumsum[idx] - (cumsum[start - 1] if start > 0 else 0.0)
        out[idx] = total / (idx - start + 1)
    return out


def tail_mean(values, tail_size):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot compute tail mean of an empty array")
    tail_size = max(1, min(int(tail_size), values.size))
    return float(values[-tail_size:].mean())


def cumulative_mean_variance(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot compute cumulative statistics of an empty array")
    counts = np.arange(1, values.size + 1, dtype=float)
    cumsum = np.cumsum(values)
    cumsum_sq = np.cumsum(np.square(values))
    mean = cumsum / counts
    variance = np.maximum(cumsum_sq / counts - np.square(mean), 0.0)
    return mean, variance


def variance_band_bounds(mean_values, variance_values, sample_counts):
    mean_values = np.asarray(mean_values, dtype=float).reshape(-1)
    variance_values = np.asarray(variance_values, dtype=float).reshape(-1)
    sample_counts = np.asarray(sample_counts, dtype=float).reshape(-1)
    std_error_values = np.sqrt(np.maximum(variance_values, 0.0) / np.maximum(sample_counts, 1.0))
    lower = np.maximum(mean_values - std_error_values, 0.0)
    upper = mean_values + std_error_values
    return lower, upper


def collapse_entity_axis(values):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return values.reshape(-1)
    if values.ndim >= 2:
        return np.mean(values, axis=0).reshape(-1)
    return values.reshape(-1)


def build_markevery(num_points, algorithm, combo_key):
    if num_points <= 0:
        return 1
    stride = int(COMBO_STYLES[combo_key].get("marker_stride", 80))
    stride = max(1, min(stride, max(1, num_points // 2)))
    offset = int(ALGORITHM_MARKER_OFFSETS.get(algorithm, 0)) % stride
    return (offset, stride)


def build_log_tick_values(max_time_slot):
    if max_time_slot < 1:
        return np.array([1], dtype=int)
    max_power = int(np.floor(np.log10(max_time_slot)))
    return np.array([10 ** power for power in range(max_power + 1)], dtype=int)


def configure_time_slot_log_ticks(ax, max_time_slot):
    ax.set_xscale("log")


def resolve_result_path(candidate):
    if candidate.is_file():
        return candidate

    direct_average_result = candidate / "average_results.pickle"
    if direct_average_result.exists():
        return direct_average_result

    average_candidates = sorted(candidate.glob("results_*/average_results.pickle"))
    if average_candidates:
        return average_candidates[-1]

    raise FileNotFoundError(f"No average_results.pickle found under {candidate}")


def load_average_result_payload(result_path):
    with result_path.open("rb") as handle:
        return pickle.load(handle)


def load_system_cost(result_path, min_num_episodes=1):
    with result_path.open("rb") as handle:
        data = pickle.load(handle)

    if result_path.name != "average_results.pickle":
        raise ValueError(f"Strict plotting requires average_results.pickle inputs: {result_path}")

    num_episodes = int(data.get("num_episodes") or 0)
    if num_episodes < int(min_num_episodes):
        raise ValueError(
            f"average_results num_episodes={num_episodes} < required {int(min_num_episodes)}: {result_path}"
        )
    histories = [np.asarray(h, dtype=float).reshape(-1) for h in data.get("all_cost_his", []) if len(h) > 0]
    if histories:
        min_length = min(len(history) for history in histories)
        values = np.mean(
            np.vstack([history[:min_length] for history in histories]),
            axis=0,
        )
    else:
        values = np.asarray(data["average"]["system_cost"], dtype=float).reshape(-1)
    return {
        "values": values,
        "source_format": "average_results",
        "num_episodes": num_episodes,
        "training_interval": int(data.get("training_interval", DEFAULT_TRAINING_INTERVAL)),
        "num_training_steps": len(values),
    }


def load_curve(candidate_paths, min_num_episodes=1):
    last_error = None
    for candidate in candidate_paths:
        try:
            result_path = resolve_result_path(candidate)
            loaded = load_system_cost(
                result_path,
                min_num_episodes=min_num_episodes,
            )
            loaded["path"] = result_path
            loaded["ma"] = moving_average(loaded["values"], WINDOW_SIZE)
            loaded["steps"] = np.arange(loaded["ma"].size, dtype=int)
            loaded["time_slots"] = np.arange(1, loaded["ma"].size + 1, dtype=int)
            loaded["slot_cost"] = loaded["ma"]
            return loaded
        except (FileNotFoundError, RuntimeError, KeyError, ValueError) as exc:
            last_error = exc
    raise last_error if last_error is not None else FileNotFoundError("No candidate paths provided")


def resolve_wrapped_input_paths(result_path):
    wrapped_dir = result_path.parent.parent / "_wrapped_inputs" / result_path.parent.name
    if not wrapped_dir.exists():
        raise FileNotFoundError(f"Wrapped per-episode inputs not found: {wrapped_dir}")
    wrapped_paths = sorted(wrapped_dir.glob("wrapped_seed_*.pickle"))
    if not wrapped_paths:
        raise FileNotFoundError(f"No wrapped per-episode pickles found under {wrapped_dir}")
    return wrapped_paths


def cleanup_legacy_outputs(output_dir):
    for filename in LEGACY_OUTPUT_FILENAMES:
        legacy_path = output_dir / filename
        if legacy_path.exists():
            legacy_path.unlink()
    for filename in (
        "stable_queue_vs_episodes.png",
        "stable_queue_vs_episodes.pdf",
        "stable_queue_vs_episodes_summary.json",
        "stable_queue_vs_episodes_cumulative.png",
        "stable_queue_vs_episodes_cumulative.pdf",
        "stable_queue_vs_episodes_cumulative_summary.json",
        "stable_virtual_queue_vs_episodes.png",
        "stable_virtual_queue_vs_episodes.pdf",
        "stable_virtual_queue_vs_episodes_summary.json",
        "stable_virtual_queue_vs_episodes_cumulative.png",
        "stable_virtual_queue_vs_episodes_cumulative.pdf",
        "stable_virtual_queue_vs_episodes_cumulative_summary.json",
        "average_virtual_queue_vs_time_slot.png",
        "average_virtual_queue_vs_time_slot.pdf",
        "average_virtual_queue_vs_time_slot_summary.json",
        "summary.json",
        "queue_vs_time_slot.png",
        "queue_vs_time_slot.pdf",
        "physical_queue_vs_time_slot.png",
        "physical_queue_vs_time_slot.pdf",
        "virtual_queue_vs_time_slot.png",
        "virtual_queue_vs_time_slot.pdf",
        "vehicle_vq_vs_time_slot.png",
        "vehicle_vq_vs_time_slot.pdf",
        "edge_server_vq_vs_time_slot.png",
        "edge_server_vq_vs_time_slot.pdf",
        "power_vs_time_slot.png",
        "power_vs_time_slot.pdf",
        "backlog_vs_time_slot.png",
        "backlog_vs_time_slot.pdf",
    ):
        path = output_dir / filename
        if path.exists():
            path.unlink()


def build_episode_queue_curve(result_path, tail_size):
    wrapped_paths = resolve_wrapped_input_paths(result_path)
    vehicle_tail_means = []
    edge_tail_means = []

    for wrapped_path in wrapped_paths:
        payload = load_average_result_payload(wrapped_path)
        vehicle_queue = collapse_entity_axis(payload["average"]["Qlen_users (Mb)"])
        edge_queue = collapse_entity_axis(payload["average"]["Qlen_uav (Mb)"])
        vehicle_tail_means.append(tail_mean(vehicle_queue, tail_size))
        edge_tail_means.append(tail_mean(edge_queue, tail_size))

    episodes = np.arange(1, len(wrapped_paths) + 1, dtype=int)
    vehicle_tail_means = np.asarray(vehicle_tail_means, dtype=float)
    edge_tail_means = np.asarray(edge_tail_means, dtype=float)
    cumulative_vehicle, cumulative_vehicle_variance = cumulative_mean_variance(vehicle_tail_means)
    cumulative_edge, cumulative_edge_variance = cumulative_mean_variance(edge_tail_means)
    cumulative_vehicle_kbits = cumulative_vehicle * 1e3
    cumulative_edge_kbits = cumulative_edge * 1e3
    cumulative_vehicle_variance_kbits2 = cumulative_vehicle_variance * 1e6
    cumulative_edge_variance_kbits2 = cumulative_edge_variance * 1e6
    vehicle_lower_kbits, vehicle_upper_kbits = variance_band_bounds(
        cumulative_vehicle_kbits,
        cumulative_vehicle_variance_kbits2,
        episodes,
    )
    edge_lower_kbits, edge_upper_kbits = variance_band_bounds(
        cumulative_edge_kbits,
        cumulative_edge_variance_kbits2,
        episodes,
    )

    return {
        "episodes": episodes,
        "vehicle_queue_kbits": cumulative_vehicle_kbits,
        "edge_queue_kbits": cumulative_edge_kbits,
        "vehicle_queue_variance_kbits2": cumulative_vehicle_variance_kbits2,
        "edge_queue_variance_kbits2": cumulative_edge_variance_kbits2,
        "vehicle_queue_lower_kbits": vehicle_lower_kbits,
        "vehicle_queue_upper_kbits": vehicle_upper_kbits,
        "edge_queue_lower_kbits": edge_lower_kbits,
        "edge_queue_upper_kbits": edge_upper_kbits,
        "final_vehicle_queue_kbits": float(cumulative_vehicle_kbits[-1]),
        "final_edge_queue_kbits": float(cumulative_edge_kbits[-1]),
        "final_vehicle_queue_variance_kbits2": float(cumulative_vehicle_variance_kbits2[-1]),
        "final_edge_queue_variance_kbits2": float(cumulative_edge_variance_kbits2[-1]),
    }


def build_episode_virtual_queue_curve(result_path, tail_size):
    wrapped_paths = resolve_wrapped_input_paths(result_path)
    local_tail_means = []
    remote_tail_means = []

    for wrapped_path in wrapped_paths:
        payload = load_average_result_payload(wrapped_path)
        local_vq = collapse_entity_axis(payload["average"]["VQlen_local (Mb)"])
        remote_vq = collapse_entity_axis(payload["average"]["VQlen_remote (Mb)"])
        local_tail_means.append(tail_mean(local_vq, tail_size))
        remote_tail_means.append(tail_mean(remote_vq, tail_size))

    episodes = np.arange(1, len(wrapped_paths) + 1, dtype=int)
    local_tail_means = np.asarray(local_tail_means, dtype=float)
    remote_tail_means = np.asarray(remote_tail_means, dtype=float)
    cumulative_local, cumulative_local_variance = cumulative_mean_variance(local_tail_means)
    cumulative_remote, cumulative_remote_variance = cumulative_mean_variance(remote_tail_means)
    cumulative_local_kbits = cumulative_local * 1e3
    cumulative_remote_kbits = cumulative_remote * 1e3
    cumulative_local_variance_kbits2 = cumulative_local_variance * 1e6
    cumulative_remote_variance_kbits2 = cumulative_remote_variance * 1e6
    local_lower_kbits, local_upper_kbits = variance_band_bounds(
        cumulative_local_kbits,
        cumulative_local_variance_kbits2,
        episodes,
    )
    remote_lower_kbits, remote_upper_kbits = variance_band_bounds(
        cumulative_remote_kbits,
        cumulative_remote_variance_kbits2,
        episodes,
    )

    return {
        "episodes": episodes,
        "local_vq_kbits": cumulative_local_kbits,
        "remote_vq_kbits": cumulative_remote_kbits,
        "local_vq_variance_kbits2": cumulative_local_variance_kbits2,
        "remote_vq_variance_kbits2": cumulative_remote_variance_kbits2,
        "local_vq_lower_kbits": local_lower_kbits,
        "local_vq_upper_kbits": local_upper_kbits,
        "remote_vq_lower_kbits": remote_lower_kbits,
        "remote_vq_upper_kbits": remote_upper_kbits,
        "final_local_vq_kbits": float(cumulative_local_kbits[-1]),
        "final_remote_vq_kbits": float(cumulative_remote_kbits[-1]),
        "final_local_vq_variance_kbits2": float(cumulative_local_variance_kbits2[-1]),
        "final_remote_vq_variance_kbits2": float(cumulative_remote_variance_kbits2[-1]),
    }


def load_average_virtual_queue_curve(result_path):
    payload = load_average_result_payload(result_path)
    training_interval = int(payload.get("training_interval", DEFAULT_TRAINING_INTERVAL))
    local_vq = collapse_entity_axis(payload["average"]["VQlen_local (Mb)"]) * 1e3
    remote_vq = collapse_entity_axis(payload["average"]["VQlen_remote (Mb)"]) * 1e3
    local_vq_ma = moving_average(local_vq, WINDOW_SIZE)
    remote_vq_ma = moving_average(remote_vq, WINDOW_SIZE)
    time_slots = np.arange(1, local_vq.size + 1, dtype=int)
    return {
        "time_slots": time_slots,
        "training_interval": training_interval,
        "local_vq_kbits": local_vq_ma,
        "remote_vq_kbits": remote_vq_ma,
    }


def load_average_metric_curve(result_path, metric_keys, scale=1.0):
    payload = load_average_result_payload(result_path)
    combined = None
    for metric_key in metric_keys:
        values = collapse_entity_axis(payload["average"][metric_key])
        combined = values if combined is None else combined + values
    combined = np.asarray(combined, dtype=float).reshape(-1) * float(scale)
    time_slots = np.arange(1, combined.size + 1, dtype=int)
    return {
        "time_slots": time_slots,
        "values": moving_average(combined, WINDOW_SIZE),
    }


def load_average_backlog_curve(result_path):
    payload = load_average_result_payload(result_path)
    average = payload["average"]

    q = np.asarray(average["Qlen_users (Mb)"], dtype=float)
    if q.ndim == 2 and q.shape[0] > 1:
        q_sum_kbits = np.sum(q, axis=0) * 1e3
    else:
        q_sum_kbits = q.reshape(-1) * 1e3

    arrival = average.get("Arrival_rates (Mb)")
    service = average.get("Service_rates (Mb)")
    if arrival is not None and service is not None:
        arrival = np.asarray(arrival, dtype=float)
        service = np.asarray(service, dtype=float)
        a_sum_kbits = np.sum(arrival, axis=0) * 1e3
        s_sum_kbits = np.sum(service, axis=0) * 1e3
        backlog_kbits = np.maximum(q_sum_kbits - s_sum_kbits + a_sum_kbits, 0.0)
    else:
        backlog_kbits = q_sum_kbits

    time_slots = np.arange(1, backlog_kbits.size + 1, dtype=int)
    return {
        "time_slots": time_slots,
        "values": moving_average(backlog_kbits, WINDOW_SIZE),
    }


def plot_single_combo_metric(loaded, output_dir, algorithm_order, combo_key, metric_keys, scale, y_label, output_stem):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    max_time_slot = 0

    for algorithm in ordered_algorithm_names(algorithm_order):
        item = loaded[algorithm][combo_key]
        metric_curve = load_average_metric_curve(item["path"], metric_keys=metric_keys, scale=scale)
        algo_style = ALGORITHM_STYLES[algorithm]
        max_time_slot = max(max_time_slot, int(metric_curve["time_slots"][-1]))
        ax.plot(
            metric_curve["time_slots"],
            metric_curve["values"],
            color=algo_style["color"],
            linestyle=algo_style["aux_linestyle"],
            linewidth=algo_style["linewidth"],
            alpha=0.95,
            label=algorithm,
        )

    configure_time_slot_log_ticks(ax, max_time_slot)
    ax.set_xlabel("Time Slot", color="black")
    ax.set_ylabel(y_label, color="black")
    ax.grid(True, alpha=GRID_ALPHA)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()

    png_path = output_dir / f"{output_stem}.png"
    pdf_path = save_png_and_pdf(fig, png_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "png": str(png_path),
        "pdf": str(pdf_path),
    }


def plot_physical_queue_vs_time_slot(loaded, output_dir, algorithm_order):
    return plot_single_combo_metric(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
        combo_key=AUXILIARY_PLOT_COMBO_KEY,
        metric_keys=("Qlen_users (Mb)", "Qlen_uav (Mb)"),
        scale=1e3,
        y_label="Vehicle Queue (kbits)",
        output_stem="vehicle_queue_vs_time_slot",
    )


def plot_vehicle_vq_vs_time_slot(loaded, output_dir, algorithm_order):
    return plot_single_combo_metric(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
        combo_key=AUXILIARY_PLOT_COMBO_KEY,
        metric_keys=("VQlen_local (Mb)",),
        scale=1e3,
        y_label="Vehicle VQ (kbits)",
        output_stem="vehicle_vq_vs_time_slot",
    )


def plot_edge_server_vq_vs_time_slot(loaded, output_dir, algorithm_order):
    return plot_single_combo_metric(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
        combo_key=AUXILIARY_PLOT_COMBO_KEY,
        metric_keys=("VQlen_remote (Mb)",),
        scale=1e3,
        y_label="Edge VQ (kbits)",
        output_stem="edge_server_vq_vs_time_slot",
    )


def plot_power_vs_time_slot(loaded, output_dir, algorithm_order):
    return plot_single_combo_metric(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
        combo_key=AUXILIARY_PLOT_COMBO_KEY,
        metric_keys=("Energy_sys (mW)",),
        scale=1.0,
        y_label="System Power (mW)",
        output_stem="power_vs_time_slot",
    )


def plot_backlog_vs_time_slot(loaded, output_dir, algorithm_order):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    max_time_slot = 0

    for algorithm in ordered_algorithm_names(algorithm_order):
        item = loaded[algorithm][AUXILIARY_PLOT_COMBO_KEY]
        metric_curve = load_average_backlog_curve(item["path"])
        algo_style = ALGORITHM_STYLES[algorithm]
        max_time_slot = max(max_time_slot, int(metric_curve["time_slots"][-1]))
        ax.plot(
            metric_curve["time_slots"],
            metric_curve["values"],
            color=algo_style["color"],
            linestyle=algo_style["aux_linestyle"],
            linewidth=algo_style["linewidth"],
            alpha=0.95,
            label=algorithm,
        )

    configure_time_slot_log_ticks(ax, max_time_slot)
    ax.set_xlabel("Time Slot", color="black")
    ax.set_ylabel("System Backlog (kbits)", color="black")
    ax.grid(True, alpha=GRID_ALPHA)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()

    png_path = output_dir / "backlog_vs_time_slot.png"
    pdf_path = save_png_and_pdf(fig, png_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "png": str(png_path),
        "pdf": str(pdf_path),
    }


def main():
    args = parse_args()
    output_dir = args.output_dir
    clear_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_legacy_outputs(output_dir)
    configure_font_settings()
    run_mapping = load_run_mapping(args.run_map_json)
    algorithm_order = resolve_algorithm_order(run_mapping)

    loaded = {}
    missing = {}
    for algorithm in algorithm_order:
        loaded[algorithm] = {}
        missing[algorithm] = {}
        for combo_key in PLOT_ORDER:
            try:
                loaded[algorithm][combo_key] = load_curve(
                    run_mapping[algorithm][combo_key],
                    min_num_episodes=args.min_num_episodes,
                )
            except (FileNotFoundError, RuntimeError, KeyError, ValueError) as exc:
                missing[algorithm][combo_key] = str(exc)

    if any(missing[algorithm] for algorithm in algorithm_order):
        raise FileNotFoundError(json.dumps(missing, ensure_ascii=False, indent=2))

    max_slots = max(
        int(loaded[algorithm][combo_key]["time_slots"][-1])
        for algorithm in algorithm_order
        for combo_key in PLOT_ORDER
    )
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    algorithm_handles = []
    combo_handles = []

    for algorithm in ordered_algorithm_names(algorithm_order):
        algorithm_handles.append(
            Line2D(
                [0],
                [0],
                color=ALGORITHM_STYLES[algorithm]["color"],
                linewidth=ALGORITHM_STYLES[algorithm]["linewidth"],
                linestyle=ALGORITHM_STYLES[algorithm]["aux_linestyle"],
                label=algorithm,
            )
        )
        for combo_key in PLOT_ORDER:
            item = loaded[algorithm][combo_key]
            algo_style = ALGORITHM_STYLES[algorithm]
            combo_style = COMBO_STYLES[combo_key]
            ax.plot(
                item["time_slots"],
                item["slot_cost"],
                color=algo_style["color"],
                linestyle=algo_style["aux_linestyle"],
                linewidth=algo_style["linewidth"],
                marker=combo_style["marker"],
                markersize=COMBO_MARKER_SIZE,
                markevery=build_markevery(len(item["steps"]), algorithm, combo_key),
                alpha=0.95,
            )

    for combo_key in PLOT_ORDER:
        combo_style = COMBO_STYLES[combo_key]
        combo_handles.append(
            Line2D(
                [0],
                [0],
                color="#444444",
                linewidth=LINE_WIDTH,
                linestyle="None",
                marker=combo_style["marker"],
                markersize=COMBO_MARKER_SIZE,
                label=combo_style["label"],
            )
        )

    configure_time_slot_log_ticks(ax, max_slots)
    ax.set_xlabel("Time Slot", color="black")
    ax.set_ylabel(r"System Cost $\bar{J}$", color="black")
    ax.grid(True, alpha=GRID_ALPHA)
    legend_algorithms = ax.legend(
        handles=algorithm_handles,
        loc="lower left",
        frameon=True,
    )
    ax.add_artist(legend_algorithms)
    ax.legend(
        handles=combo_handles,
        loc="upper left",
        frameon=True,
    )
    fig.tight_layout()

    png_path = output_dir / "all_algorithms_lr_action_combinations_log.png"
    pdf_path = save_png_and_pdf(fig, png_path, bbox_inches="tight")
    plt.close(fig)

    physical_queue_plot_outputs = plot_physical_queue_vs_time_slot(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
    )
    vehicle_vq_plot_outputs = plot_vehicle_vq_vs_time_slot(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
    )
    edge_server_vq_plot_outputs = plot_edge_server_vq_vs_time_slot(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
    )
    power_plot_outputs = plot_power_vs_time_slot(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
    )
    backlog_plot_outputs = plot_backlog_vs_time_slot(
        loaded=loaded,
        output_dir=output_dir,
        algorithm_order=algorithm_order,
    )

    print(json.dumps({
        "png": str(png_path),
        "pdf": str(pdf_path),
        "physical_queue_png": physical_queue_plot_outputs["png"],
        "physical_queue_pdf": physical_queue_plot_outputs["pdf"],
        "vehicle_vq_png": vehicle_vq_plot_outputs["png"],
        "vehicle_vq_pdf": vehicle_vq_plot_outputs["pdf"],
        "edge_server_vq_png": edge_server_vq_plot_outputs["png"],
        "edge_server_vq_pdf": edge_server_vq_plot_outputs["pdf"],
        "power_png": power_plot_outputs["png"],
        "power_pdf": power_plot_outputs["pdf"],
        "backlog_png": backlog_plot_outputs["png"],
        "backlog_pdf": backlog_plot_outputs["pdf"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
