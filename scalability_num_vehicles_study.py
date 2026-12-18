import argparse
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_STUDY_ROOT = ROOT / "generated_convergence_speed_data" / "study_20260315_scalability_num_vehicles"
PREFERRED_VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"
DEFAULT_K_VALUES = (4, 6, 8, 10, 12)
DEFAULT_LYDRL_VQ_K_VALUES = (4, 8, 12)
DEFAULT_MODES = ("learning", "ppo", "sac", "ddpg")
DEFAULT_TAIL_WINDOW = 2000
SMALL_SIZE = 24
MEDIUM_SIZE = 30
BIGGER_SIZE = 30
AXIS_LABEL_SIZE = 32
LEGEND_SIZE = 20
TITLE_SIZE = 24
DEFAULT_IMPORTED_RUNS = {
    (
        "learning",
        8,
    ): {
        "average_results": ROOT / "generated_convergence_speed_data" / "plot_all_algorithms_avg_bank" / "merged_avg100" / "learning, V=1.0e+09, Amean=1.0 Mbps (poisson), csi=0.00, er=0.00, act=64, lr=1e-03" / "average_results.pickle",
        "tag": "merged_avg100_na64_lr1e3",
        "selection_mode": "learning",
        "amean_mbps": 1.0,
        "num_slots": 5000,
        "n_actions": 64,
        "learning_rate": 1e-3,
        "error_level": 0.0,
        "csi_var": 0.0,
        "num_vehicles": 8,
        "num_episodes": 100,
        "provenance_note": "Historical merged avg100 LyDRL result under the default 8-vehicle setting.",
    },
}
FIG_SIZE = (10.0, 6.0)
LINE_WIDTH = 2.5
MARKER_SIZE = 8.0
GRID_ALPHA = 0.3
LYDRL_VQ_LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]

MODE_SPECS = {
    "learning": {"label": "LyDRL", "color": "black", "linestyle": "-", "marker": "o"},
    "ppo": {"label": "PPO", "color": "crimson", "linestyle": "--", "marker": "s"},
    "sac": {"label": "SAC", "color": "teal", "linestyle": "-.", "marker": "v"},
    "ddpg": {"label": "DDPG", "color": "darkorchid", "linestyle": ":", "marker": "^"},
}

METRIC_SPECS = {
    "steady_system_cost": {
        "y_label": r"System Cost $\bar{J}$",
        "file_stem": "scalability_num_vehicles_system_cost",
    },
    "steady_vehicle_queue_kbits": {
        "y_label": "Vehicle Queue (kbits)",
        "file_stem": "scalability_num_vehicles_vehicle_queue_length",
    },
    "steady_vehicle_vq_kbits": {
        "y_label": "Vehicle VQ (kbits)",
        "file_stem": "scalability_num_vehicles_vehicle_vq_queue",
    },
    "steady_power_mw": {
        "y_label": "System Power (mW)",
        "file_stem": "scalability_num_vehicles_system_power",
    },
}


def resolve_python_executable():
    if PREFERRED_VENV_PYTHON.exists():
        return str(PREFERRED_VENV_PYTHON)
    raise FileNotFoundError(f"Python executable not found: {PREFERRED_VENV_PYTHON}")


def configure_font_settings():
    plt.rcdefaults()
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
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "mathtext.fontset": "stix",
        "lines.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "text.usetex": False,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.labelcolor": "black",
        "mathtext.default": "regular",
    })


def save_png_and_pdf(figure, png_path):
    pdf_path = png_path.with_suffix(".pdf")
    for path in (png_path, pdf_path):
        if path.exists():
            path.unlink()
    figure.savefig(png_path, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run and plot a real scalability study over num-vehicles K={4,6,8,10,12}."
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run the scalability study.")
    run_parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY_ROOT)
    run_parser.add_argument("--modes", nargs="+", default=list(DEFAULT_MODES), choices=sorted(MODE_SPECS.keys()))
    run_parser.add_argument("--k-values", nargs="+", type=int, default=list(DEFAULT_K_VALUES))
    run_parser.add_argument("--num-episodes", type=int, default=100)
    run_parser.add_argument("--seed-base", type=int, default=42)
    run_parser.add_argument("--seed-offset-per-k", type=int, default=100000)
    run_parser.add_argument("--amean-mbps", type=float, default=1.0)
    run_parser.add_argument("--num-slots", type=int, default=5000)
    run_parser.add_argument("--n-actions", type=int, default=64)
    run_parser.add_argument("--learning-rate", type=float, default=1e-3)
    run_parser.add_argument("--training-interval", type=int, default=5)
    run_parser.add_argument("--batch-size", type=int, default=64)
    run_parser.add_argument("--error-level", type=float, default=0.0)
    run_parser.add_argument("--csi-var", type=float, default=None)
    run_parser.add_argument("--progress-log-interval-slots", type=int, default=100)
    run_parser.add_argument("--disable-backhaul-delay", action="store_true")
    run_parser.add_argument("--skip-existing", action="store_true")
    run_parser.add_argument("--no-auto-import-existing", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true")

    plot_parser = subparsers.add_parser("plot", help="Plot the scalability study from saved average_results.")
    plot_parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY_ROOT)
    plot_parser.add_argument("--tail-window", type=int, default=DEFAULT_TAIL_WINDOW)
    plot_parser.add_argument("--modes", nargs="+", default=list(DEFAULT_MODES), choices=sorted(MODE_SPECS.keys()))
    plot_parser.add_argument("--k-values", nargs="+", type=int, default=list(DEFAULT_K_VALUES))

    lydrl_vq_parser = subparsers.add_parser(
        "plot-lydrl-vq-timeslots",
        help="Plot LyDRL vehicle VQ versus time slots on a log-x axis.",
    )
    lydrl_vq_parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY_ROOT)
    lydrl_vq_parser.add_argument("--k-values", nargs="+", type=int, default=list(DEFAULT_LYDRL_VQ_K_VALUES))
    lydrl_vq_parser.add_argument("--moving-window", type=int, default=1000)
    lydrl_vq_parser.add_argument("--required-num-episodes", type=int, default=10)
    lydrl_vq_parser.add_argument("--strict-required-num-episodes", action="store_true")

    lydrl_queue_parser = subparsers.add_parser(
        "plot-lydrl-queue-timeslots",
        help="Plot LyDRL vehicle queue length versus time slots on a log-x axis.",
    )
    lydrl_queue_parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY_ROOT)
    lydrl_queue_parser.add_argument("--k-values", nargs="+", type=int, default=list(DEFAULT_K_VALUES))
    lydrl_queue_parser.add_argument("--moving-window", type=int, default=1000)
    lydrl_queue_parser.add_argument("--required-num-episodes", type=int, default=10)
    lydrl_queue_parser.add_argument("--strict-required-num-episodes", action="store_true")

    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        argv = ["plot"]
    return parser.parse_args(argv)


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def dump_pickle(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def tail_mean(values, tail_window):
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError("Cannot compute tail mean for an empty array")
    tail_window = max(1, min(int(tail_window), array.size))
    return float(array[-tail_window:].mean())


def moving_average(values, window_size):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        return values
    window_size = max(1, min(int(window_size), values.size))
    cumsum = np.cumsum(values, dtype=float)
    out = np.empty_like(values, dtype=float)
    for idx in range(values.size):
        start = max(0, idx - window_size + 1)
        total = cumsum[idx] - (cumsum[start - 1] if start > 0 else 0.0)
        out[idx] = total / (idx - start + 1)
    return out


def mean_over_entities_tail(array, tail_window, scale=1.0):
    values = np.asarray(array, dtype=float)
    if values.ndim == 2:
        values = values.mean(axis=0)
    return tail_mean(values * scale, tail_window)


def first_available_array(mapping, candidates, mapping_name):
    for key, scale in candidates:
        if key in mapping:
            return np.asarray(mapping[key], dtype=float) * float(scale), key
    available_keys = ", ".join(sorted(mapping.keys()))
    requested_keys = ", ".join(key for key, _ in candidates)
    raise KeyError(f"Missing {mapping_name}. Tried [{requested_keys}]. Available keys: [{available_keys}]")


def find_average_result_dirs(case_root):
    if not case_root.exists():
        return []
    result_dirs = []
    for average_path in sorted(case_root.rglob("average_results.pickle")):
        if average_path.parent.joinpath("experiment_config.pickle").exists():
            result_dirs.append(average_path.parent)
    return result_dirs


def latest_average_result_dir(case_root):
    result_dirs = find_average_result_dirs(case_root)
    if not result_dirs:
        return None
    merged_dirs = [path for path in result_dirs if "merged" in path.name.lower()]
    candidate_dirs = merged_dirs if merged_dirs else result_dirs
    return max(candidate_dirs, key=lambda path: path.stat().st_mtime)


def build_case_root(study_root, mode, k_value):
    return Path(study_root) / "raw_runs" / f"K_{int(k_value):02d}" / mode


def build_imported_result_dir(case_root, tag):
    return Path(case_root) / f"imported_{tag}"


def maybe_import_existing_result(args, item):
    source_spec = DEFAULT_IMPORTED_RUNS.get((item["mode"], item["num_vehicles"]))
    if args.no_auto_import_existing or source_spec is None:
        return None

    source_average_results = Path(source_spec["average_results"])
    if not source_average_results.exists():
        return None

    imported_dir = build_imported_result_dir(item["case_root"], source_spec["tag"])
    imported_average_results = imported_dir / "average_results.pickle"
    imported_config = imported_dir / "experiment_config.pickle"
    imported_metadata = imported_dir / "import_metadata.json"
    if imported_average_results.exists() and imported_config.exists():
        return imported_dir

    if args.dry_run:
        print(json.dumps({
            "action": "auto_import_existing",
            "mode": item["mode"],
            "num_vehicles": item["num_vehicles"],
            "source": str(source_average_results),
            "target": str(imported_dir),
        }, ensure_ascii=False))
        return imported_dir

    imported_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_average_results, imported_average_results)

    inferred_config = {
        "selection_mode": source_spec["selection_mode"],
        "num_vehicles": int(source_spec["num_vehicles"]),
        "num_episodes": int(source_spec["num_episodes"]),
        "task": {
            "Amean": float(source_spec["amean_mbps"]),
        },
        "training": {
            "n_actions": int(source_spec["n_actions"]),
            "learning_rate": float(source_spec["learning_rate"]),
        },
        "system": {
            "error_level": float(source_spec["error_level"]),
        },
        "paths": {
            "results_dir": str(imported_dir),
        },
        "timestamp": "imported_existing",
        "imported_existing": True,
        "imported_from": str(source_average_results),
        "import_note": source_spec["provenance_note"],
    }
    dump_pickle(imported_config, inferred_config)
    write_json(imported_metadata, {
        "mode": item["mode"],
        "num_vehicles": item["num_vehicles"],
        "source_average_results": str(source_average_results),
        "target_dir": str(imported_dir),
        "assumptions": {
            "num_vehicles": int(source_spec["num_vehicles"]),
            "amean_mbps": float(source_spec["amean_mbps"]),
            "num_slots": int(source_spec["num_slots"]),
            "n_actions": int(source_spec["n_actions"]),
            "learning_rate": float(source_spec["learning_rate"]),
            "error_level": float(source_spec["error_level"]),
            "csi_var": float(source_spec["csi_var"]),
            "num_episodes": int(source_spec["num_episodes"]),
        },
        "note": source_spec["provenance_note"],
    })
    return imported_dir


def build_run_command(args, mode, k_value):
    case_root = build_case_root(args.study_root, mode, k_value)
    seed = int(args.seed_base + int(k_value) * int(args.seed_offset_per_k))
    command = [
        resolve_python_executable(),
        str(ROOT / "main.py"),
        "--mode",
        mode,
        "--seed",
        str(seed),
        "--num-vehicles",
        str(int(k_value)),
        "--num-episodes",
        str(int(args.num_episodes)),
        "--amean-mbps",
        str(float(args.amean_mbps)),
        "--num-slots",
        str(int(args.num_slots)),
        "--n-actions",
        str(int(args.n_actions)),
        "--learning-rate",
        str(float(args.learning_rate)),
        "--training-interval",
        str(int(args.training_interval)),
        "--batch-size",
        str(int(args.batch_size)),
        "--error-level",
        str(float(args.error_level)),
        "--output-root",
        str(case_root),
        "--skip-plots",
        "--no-early-stop",
    ]
    if args.progress_log_interval_slots is not None and int(args.progress_log_interval_slots) > 0:
        command.extend(["--progress-log-interval-slots", str(int(args.progress_log_interval_slots))])
    else:
        command.append("--quiet")
    if args.disable_backhaul_delay:
        command.append("--disable-backhaul-delay")
    if args.csi_var is not None:
        command.extend(["--csi-var", str(float(args.csi_var))])
    return case_root, seed, command


def run_command(command):
    print("RUN", json.dumps(command, ensure_ascii=False))
    completed = subprocess.run(command, cwd=str(ROOT), check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def build_run_plan(args):
    plan = []
    for k_value in args.k_values:
        for mode in args.modes:
            case_root, seed, command = build_run_command(args, mode, k_value)
            plan.append({
                "mode": mode,
                "label": MODE_SPECS[mode]["label"],
                "num_vehicles": int(k_value),
                "seed": int(seed),
                "case_root": str(case_root),
                "command": command,
            })
    return plan


def run_study(args):
    args.study_root.mkdir(parents=True, exist_ok=True)
    plan = build_run_plan(args)
    write_json(args.study_root / "run_plan.json", {
        "study_root": str(args.study_root),
        "design": {
            "k_values": [int(value) for value in args.k_values],
            "modes": list(args.modes),
            "num_episodes": int(args.num_episodes),
            "amean_mbps": float(args.amean_mbps),
            "num_slots": int(args.num_slots),
            "n_actions": int(args.n_actions),
            "learning_rate": float(args.learning_rate),
            "training_interval": int(args.training_interval),
            "batch_size": int(args.batch_size),
            "error_level": float(args.error_level),
            "csi_var": None if args.csi_var is None else float(args.csi_var),
            "disable_backhaul_delay": bool(args.disable_backhaul_delay),
            "seed_base": int(args.seed_base),
            "seed_offset_per_k": int(args.seed_offset_per_k),
            "seed_collision_note": (
                "Different K values use disjoint seed blocks because cached task/vehicle files are keyed by seed. "
                "This avoids cross-K environment reuse and makes the scalability study physically valid."
            ),
        },
        "runs": plan,
    })

    executed = []
    imported = []
    skipped = []
    for item in plan:
        case_root = Path(item["case_root"])
        latest_result = latest_average_result_dir(case_root)
        if latest_result is None:
            imported_result = maybe_import_existing_result(args, item)
            if imported_result is not None:
                latest_result = imported_result
                imported.append({
                    "mode": item["mode"],
                    "num_vehicles": item["num_vehicles"],
                    "result_dir": str(imported_result),
                })
        if args.skip_existing and latest_result is not None:
            skipped.append({
                "mode": item["mode"],
                "num_vehicles": item["num_vehicles"],
                "existing_result": str(latest_result),
            })
            print(json.dumps(skipped[-1], ensure_ascii=False))
            continue
        if args.dry_run:
            print(json.dumps(item, ensure_ascii=False))
            continue
        run_command(item["command"])
        latest_result = latest_average_result_dir(case_root)
        executed.append({
            "mode": item["mode"],
            "num_vehicles": item["num_vehicles"],
            "result_dir": None if latest_result is None else str(latest_result),
        })

    write_json(args.study_root / "run_status.json", {
        "executed": executed,
        "imported": imported,
        "skipped": skipped,
        "dry_run": bool(args.dry_run),
    })

    print(json.dumps({
        "study_root": str(args.study_root),
        "run_plan": str(args.study_root / "run_plan.json"),
        "run_status": str(args.study_root / "run_status.json"),
    }, ensure_ascii=False, indent=2))


def extract_metrics(average_payload, config_payload, tail_window):
    average = average_payload["average"]
    system_cost_mean, _ = first_available_array(
        average,
        [("system_cost", 1.0), ("System_cost", 1.0)],
        "average system cost",
    )
    vehicle_queue_mean, _ = first_available_array(
        average,
        [("Qlen_vehicles", 1e-3), ("Qlen_vehicles (Mb)", 1e3), ("Qlen_users", 1e-3), ("Qlen_users (Mb)", 1e3)],
        "average vehicle queue length",
    )
    vehicle_vq_mean, _ = first_available_array(
        average,
        [("VQlen_local", 1e-3), ("VQlen_local (Mb)", 1e3)],
        "average vehicle virtual queue",
    )
    power_mean, _ = first_available_array(
        average,
        [("Energy_sys", 1e3), ("Energy_sys (mW)", 1.0)],
        "average system power",
    )
    return {
        "steady_system_cost": {
            "mean": tail_mean(system_cost_mean, tail_window),
        },
        "steady_vehicle_queue_kbits": {
            "mean": mean_over_entities_tail(vehicle_queue_mean, tail_window),
        },
        "steady_vehicle_vq_kbits": {
            "mean": mean_over_entities_tail(vehicle_vq_mean, tail_window),
        },
        "steady_power_mw": {
            "mean": tail_mean(power_mean, tail_window),
        },
        "num_episodes": int(average_payload["num_episodes"]),
        "num_vehicles": int(config_payload["num_vehicles"]),
    }


def discover_results(study_root, requested_modes, requested_k_values, tail_window):
    requested_k_values = {int(value) for value in requested_k_values}
    results_by_mode = {mode: {} for mode in requested_modes}
    discovered_runs = []

    for mode in requested_modes:
        for k_value in sorted(requested_k_values):
            case_root = build_case_root(study_root, mode, k_value)
            result_dir = latest_average_result_dir(case_root)
            if result_dir is None:
                continue
            average_payload = load_pickle(result_dir / "average_results.pickle")
            config_payload = load_pickle(result_dir / "experiment_config.pickle")
            actual_k = int(config_payload.get("num_vehicles", -1))
            if actual_k != int(k_value):
                raise ValueError(
                    f"Discovered result under {result_dir} but experiment_config num_vehicles={actual_k} does not match expected K={k_value}"
                )
            metrics = extract_metrics(average_payload, config_payload, tail_window)
            results_by_mode[mode][int(k_value)] = {
                "result_dir": str(result_dir),
                "metrics": metrics,
                "selection_mode": config_payload.get("selection_mode", mode),
                "timestamp": config_payload.get("timestamp"),
            }
            discovered_runs.append({
                "mode": mode,
                "label": MODE_SPECS[mode]["label"],
                "num_vehicles": int(k_value),
                "result_dir": str(result_dir),
                "num_episodes": metrics["num_episodes"],
            })

    return results_by_mode, discovered_runs


def plot_metric_grid(results_by_mode, output_dir):
    configure_font_settings()
    output_paths = {}
    metric_names = list(METRIC_SPECS.keys())

    for metric_name in metric_names:
        figure, ax = plt.subplots(figsize=FIG_SIZE)
        spec = METRIC_SPECS[metric_name]
        for mode in results_by_mode:
            points = sorted(results_by_mode[mode].items())
            if not points:
                continue
            x_values = [item[0] for item in points]
            y_values = [item[1]["metrics"][metric_name]["mean"] for item in points]
            style = MODE_SPECS[mode]
            ax.plot(
                x_values,
                y_values,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=LINE_WIDTH,
                label=style["label"],
            )
        ax.set_xlabel("Number of Vehicles K")
        ax.set_ylabel(spec["y_label"])
        ax.grid(True, alpha=GRID_ALPHA)
        ax.set_xticks(sorted({k for mode_runs in results_by_mode.values() for k in mode_runs.keys()}))
        ax.legend(loc="best", frameon=True)

        figure.tight_layout()
        png_path = output_dir / f"{spec['file_stem']}.png"
        saved_png, saved_pdf = save_png_and_pdf(figure, png_path)
        plt.close(figure)
        output_paths[metric_name] = {
            "png": str(saved_png),
            "pdf": str(saved_pdf),
        }
    return output_paths


def plot_study(args):
    plot_dir = args.study_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    legacy_outputs = [
        plot_dir / "summary.json",
        plot_dir / "scalability_num_vehicles_core_metrics.png",
        plot_dir / "scalability_num_vehicles_core_metrics.pdf",
    ]
    for path in legacy_outputs:
        if path.exists():
            path.unlink()

    results_by_mode, discovered_runs = discover_results(
        study_root=args.study_root,
        requested_modes=args.modes,
        requested_k_values=args.k_values,
        tail_window=args.tail_window,
    )
    if not any(results_by_mode[mode] for mode in results_by_mode):
        raise FileNotFoundError(f"No average_results.pickle discovered under {args.study_root}")

    discovered_runs = sorted(discovered_runs, key=lambda item: (item["mode"], item["num_vehicles"]))
    plot_outputs = plot_metric_grid(results_by_mode, plot_dir)
    print(json.dumps({
        "plot_dir": str(plot_dir),
        "plots": plot_outputs,
        "discovered_runs": discovered_runs,
    }, ensure_ascii=False, indent=2))


def plot_lydrl_metric_timeslots(args, metric_candidates, mapping_name, y_label, output_name):
    configure_font_settings()
    plot_dir = args.study_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    figure, ax = plt.subplots(figsize=FIG_SIZE)
    used_series = []
    skipped_series = []

    for index, k_value in enumerate(sorted({int(value) for value in args.k_values})):
        case_root = build_case_root(args.study_root, "learning", k_value)
        result_dir = latest_average_result_dir(case_root)
        if result_dir is None:
            skipped_series.append({
                "num_vehicles": int(k_value),
                "reason": "missing_average_results",
            })
            continue

        average_payload = load_pickle(result_dir / "average_results.pickle")
        num_episodes = int(average_payload.get("num_episodes", -1))
        episode_mismatch = num_episodes != int(args.required_num_episodes)
        if episode_mismatch and args.strict_required_num_episodes:
            skipped_series.append({
                "num_vehicles": int(k_value),
                "reason": "num_episodes_mismatch",
                "found_num_episodes": num_episodes,
                "required_num_episodes": int(args.required_num_episodes),
                "result_dir": str(result_dir),
            })
            continue

        average = average_payload["average"]
        metric_mean, source_key = first_available_array(
            average,
            metric_candidates,
            mapping_name,
        )
        metric_curve = np.asarray(metric_mean, dtype=float)
        if metric_curve.ndim == 2:
            metric_curve = metric_curve.mean(axis=0)
        smoothed_curve = moving_average(metric_curve, args.moving_window)
        x_values = np.arange(1, smoothed_curve.size + 1, dtype=int)

        ax.plot(
            x_values,
            smoothed_curve,
            color="black",
            linestyle=LYDRL_VQ_LINESTYLES[index % len(LYDRL_VQ_LINESTYLES)],
            linewidth=LINE_WIDTH,
            label=f"K={int(k_value)}",
        )
        used_series.append({
            "num_vehicles": int(k_value),
            "num_episodes": num_episodes,
            "required_num_episodes": int(args.required_num_episodes),
            "episode_count_mismatch": bool(episode_mismatch),
            "source_key": source_key,
            "result_dir": str(result_dir),
        })

    if not used_series:
        raise FileNotFoundError("No LyDRL average results available for the requested K values.")

    ax.set_xscale("log", base=10)
    max_slots = max(int(np.asarray(load_pickle(Path(item["result_dir"]) / "average_results.pickle")["average"][item["source_key"]]).shape[-1]) for item in used_series)
    xticks = [value for value in (1, 10, 100, 1000, 10000) if value <= max_slots]
    ax.set_xticks(xticks)
    ax.set_xlabel("Time Slots")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=GRID_ALPHA, which="both")
    ax.legend(loc="best", frameon=True)

    figure.tight_layout()
    png_path = plot_dir / output_name
    summary_path = plot_dir / f"{Path(output_name).stem}_summary.json"
    for path in (summary_path,):
        if path.exists():
            path.unlink()
    saved_png, saved_pdf = save_png_and_pdf(figure, png_path)
    plt.close(figure)

    print(json.dumps({
        "plot": str(saved_png),
        "plot_pdf": str(saved_pdf),
        "used_k_values": [item["num_vehicles"] for item in used_series],
        "skipped_k_values": [item["num_vehicles"] for item in skipped_series],
    }, ensure_ascii=False, indent=2))


def plot_lydrl_vq_timeslots(args):
    plot_lydrl_metric_timeslots(
        args=args,
        metric_candidates=[("VQlen_local", 1e-3), ("VQlen_local (Mb)", 1e3)],
        mapping_name="average vehicle virtual queue",
        y_label="Vehicle VQ (kbits)",
        output_name="lydrl_vehicle_vq_timeslots_log.png",
    )


def plot_lydrl_queue_timeslots(args):
    plot_lydrl_metric_timeslots(
        args=args,
        metric_candidates=[("Qlen_vehicles", 1e-3), ("Qlen_vehicles (Mb)", 1e3), ("Qlen_users", 1e-3), ("Qlen_users (Mb)", 1e3)],
        mapping_name="average vehicle queue length",
        y_label="Vehicle Queue (kbits)",
        output_name="lydrl_vehicle_queue_timeslots_log.png",
    )


def main():
    args = parse_args()
    if args.command == "run":
        run_study(args)
        return
    if args.command == "plot":
        plot_study(args)
        return
    if args.command == "plot-lydrl-vq-timeslots":
        plot_lydrl_vq_timeslots(args)
        return
    if args.command == "plot-lydrl-queue-timeslots":
        plot_lydrl_queue_timeslots(args)
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
