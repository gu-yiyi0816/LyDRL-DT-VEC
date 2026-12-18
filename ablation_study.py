import argparse
import json
import pickle
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
PREFERRED_VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"
DEFAULT_STUDY_ROOT = ROOT / "generated_convergence_speed_data" / "study_20260517_ablation"
DEFAULT_PAPER_DIR = ROOT / "TITS_R2"

TAIL_WINDOW = 1000
VEHICLE_QUEUE_THRESHOLD_KBITS = 15.0
EDGE_QUEUE_THRESHOLD_KBITS = 3.0
SMALL_SIZE = 24
MEDIUM_SIZE = 30
BIGGER_SIZE = 30
AXIS_LABEL_SIZE = 32
LEGEND_SIZE = 20
TITLE_SIZE = 24
LINE_WIDTH = 2.5
VALUE_LABEL_SIZE = 18
GRID_ALPHA = 0.3
FIG_SIZE = (10, 6)

CASES = {
    "full": {
        "label": "Full LyDRL",
        "mode": "learning",
        "extra_args": [],
        "color": "#111111",
        "hatch": "",
    },
    "no_vq": {
        "label": "w/o VQ",
        "mode": "learning",
        "extra_args": ["--disable-virtual-queue-control"],
        "color": "#D55E00",
        "hatch": "/",
    },
    "no_actor": {
        "label": "w/o Actor",
        "mode": "random",
        "extra_args": [],
        "color": "#0072B2",
        "hatch": "\\",
    },
    "no_backhaul": {
        "label": "w/o Backhaul",
        "mode": "learning",
        "extra_args": ["--disable-backhaul-delay"],
        "color": "#009E73",
        "hatch": ".",
    },
}

METRIC_PLOTS = (
    {
        "key": "vehicle_queue_kbits",
        "stem": "ablation_vehicle_queue",
        "ylabel": "Vehicle Queue (kbits)",
        "scale": 1.0,
    },
    {
        "key": "edge_vq_kbits",
        "stem": "ablation_edge_vq",
        "ylabel": "Edge VQ (kbits)",
        "scale": 1.0,
    },
    {
        "key": "system_power_mw",
        "stem": "ablation_system_power",
        "ylabel": "System Power (mW)",
        "scale": 1.0,
    },
    {
        "key": "qos_violation_ratio",
        "stem": "ablation_qos_violation",
        "ylabel": "QoS Violation (%)",
        "scale": 100.0,
    },
)


def resolve_python_executable():
    if PREFERRED_VENV_PYTHON.exists():
        return str(PREFERRED_VENV_PYTHON)
    raise FileNotFoundError(f"Python executable not found: {PREFERRED_VENV_PYTHON}")


def configure_font_settings():
    from matplotlib import font_manager as fm

    plt.rcdefaults()
    for path in (
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\Times New Roman.ttf",
        r"/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    ):
        if Path(path).exists():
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
        "axes.unicode_minus": False,
    })


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run and plot ablation experiments for the LyDRL T-ITS revision."
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run all ablation cases and then plot them.")
    add_common_args(run_parser)
    run_parser.add_argument("--cases", nargs="+", default=list(CASES.keys()), choices=sorted(CASES.keys()))
    run_parser.add_argument("--skip-existing", action="store_true")

    plot_parser = subparsers.add_parser("plot", help="Plot ablation results from saved average_results.pickle files.")
    plot_parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY_ROOT)
    plot_parser.add_argument("--tail-window", type=int, default=TAIL_WINDOW)
    plot_parser.add_argument("--cases", nargs="+", default=list(CASES.keys()), choices=sorted(CASES.keys()))
    plot_parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    plot_parser.add_argument("--no-copy-to-paper", action="store_true")

    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["plot"])
    return args


def add_common_args(parser):
    parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY_ROOT)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--num-slots", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amean-mbps", type=float, default=1.0)
    parser.add_argument("--n-actions", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--training-interval", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--error-level", type=float, default=0.01)
    parser.add_argument("--csi-var", type=float, default=0.0)
    parser.add_argument("--tail-window", type=int, default=TAIL_WINDOW)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--no-copy-to-paper", action="store_true")


def validate_run_scale(args):
    if int(args.num_slots) != 5000:
        raise SystemExit(
            "Formal ablation experiments must use --num-slots 5000. "
            "Short-slot smoke runs are intentionally disabled."
        )
    if int(args.num_episodes) < 1:
        raise SystemExit("Use --num-episodes >= 1 for ablation experiments.")


def run_command(command):
    print("RUN", json.dumps(command, ensure_ascii=False))
    completed = subprocess.run(command, cwd=str(ROOT), check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def average_result_paths(case_root):
    if not case_root.exists():
        return []
    return sorted(case_root.rglob("average_results.pickle"), key=lambda path: path.stat().st_mtime)


def latest_average_result(case_root):
    candidates = average_result_paths(case_root)
    if not candidates:
        return None
    return candidates[-1]


def run_case(args, case_key, python_exe):
    case = CASES[case_key]
    case_root = args.study_root / "raw_runs" / case_key
    existing = latest_average_result(case_root)
    if args.skip_existing and existing is not None:
        print(json.dumps({"case": case_key, "skipped_existing": str(existing)}, ensure_ascii=False))
        return existing

    command = [
        python_exe,
        str(ROOT / "main.py"),
        "--mode",
        case["mode"],
        "--seed",
        str(args.seed),
        "--amean-mbps",
        str(args.amean_mbps),
        "--learning-rate",
        str(args.learning_rate),
        "--n-actions",
        str(args.n_actions),
        "--num-slots",
        str(args.num_slots),
        "--num-episodes",
        str(args.num_episodes),
        "--training-interval",
        str(args.training_interval),
        "--batch-size",
        str(args.batch_size),
        "--error-level",
        str(args.error_level),
        "--csi-var",
        str(args.csi_var),
        "--skip-plots",
        "--skip-model-viz",
        "--quiet",
        "--no-early-stop",
        "--output-root",
        str(case_root),
        "--ablation-tag",
        case_key,
    ]
    command.extend(case["extra_args"])
    run_command(command)
    result = latest_average_result(case_root)
    if result is None:
        raise FileNotFoundError(f"No average_results.pickle generated for case {case_key} under {case_root}")
    return result


def load_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def tail_slice(values, tail_window):
    array = np.asarray(values, dtype=float)
    tail_window = max(1, min(int(tail_window), array.shape[-1]))
    return array[..., -tail_window:]


def tail_mean(values, tail_window, scale=1.0):
    return float(np.mean(tail_slice(values, tail_window) * scale))


def summarize_result(case_key, average_path, tail_window):
    config_path = Path(average_path).parent / "experiment_config.pickle"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment_config.pickle next to {average_path}")
    config = load_pickle(config_path)
    num_slots = int(config.get("time_max", 0)) - 1
    if num_slots != 5000:
        raise SystemExit(
            f"Refusing to plot non-formal ablation data for {case_key}: "
            f"found {num_slots} slots in {config_path}, expected 5000."
        )
    payload = load_pickle(average_path)
    avg = payload["average"]
    q_vehicle_kbits = np.asarray(avg["Qlen_vehicles"], dtype=float) / 1e3
    q_edge_kbits = np.asarray(avg["Qlen_Edge"], dtype=float) / 1e3
    vehicle_tail = tail_slice(q_vehicle_kbits, tail_window)
    edge_tail = tail_slice(q_edge_kbits, tail_window)
    qos_violation = np.mean(
        np.logical_or(
            vehicle_tail > VEHICLE_QUEUE_THRESHOLD_KBITS,
            edge_tail > EDGE_QUEUE_THRESHOLD_KBITS,
        )
    )
    return {
        "case": case_key,
        "label": CASES[case_key]["label"],
        "average_results": str(average_path),
        "num_episodes": int(payload.get("num_episodes", 0)),
        "tail_window": int(tail_window),
        "system_cost": tail_mean(avg["system_cost"], tail_window),
        "vehicle_queue_kbits": tail_mean(avg["Qlen_vehicles"], tail_window, scale=1e-3),
        "edge_queue_kbits": tail_mean(avg["Qlen_Edge"], tail_window, scale=1e-3),
        "system_power_mw": tail_mean(avg["Energy_sys"], tail_window, scale=1e3),
        "vehicle_vq_kbits": tail_mean(avg["VQlen_local"], tail_window, scale=1e-3),
        "edge_vq_kbits": tail_mean(avg["VQlen_remote"], tail_window, scale=1e-3),
        "qos_violation_ratio": float(qos_violation),
    }


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def save_figure(fig, output_stem):
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    for path in (png_path, pdf_path):
        if path.exists():
            path.unlink()
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def display_label(label):
    return label.replace("Full LyDRL", "Full\nLyDRL").replace("w/o ", "w/o\n")


def format_bar_value(value, metric_key):
    if metric_key == "qos_violation_ratio":
        return f"{value:.1f}"
    if abs(value) >= 1000:
        return f"{value:.0f}"
    if abs(value) >= 100:
        return f"{value:.1f}"
    return f"{value:.2f}"


def add_bar_value_labels(ax, bars, values, metric_key):
    if not values:
        return
    max_value = max(values)
    upper = max_value * 1.18 if max_value > 0 else 1.0
    if metric_key == "qos_violation_ratio":
        upper = min(100.0, max(max_value * 1.22 + 3.0, 10.0))
    ax.set_ylim(0.0, upper)
    offset = upper * 0.018
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            format_bar_value(value, metric_key),
            ha="center",
            va="bottom",
            fontsize=VALUE_LABEL_SIZE,
            color="black",
        )


def remove_legacy_combined_outputs(args):
    targets = [args.study_root / "plots"]
    if not args.no_copy_to_paper:
        targets.append(args.paper_dir)
    for folder in targets:
        for suffix in (".png", ".pdf"):
            path = folder / f"ablation_study_system_metrics{suffix}"
            if path.exists():
                path.unlink()


def plot_metric(args, summaries, metric_spec):
    plot_dir = args.study_root / "plots"
    labels = [display_label(item["label"]) for item in summaries]
    x = np.arange(len(labels))
    values = [item[metric_spec["key"]] * metric_spec["scale"] for item in summaries]

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    bars = ax.bar(
        x,
        values,
        width=0.62,
        color=[CASES[item["case"]]["color"] for item in summaries],
        edgecolor="black",
        linewidth=1.2,
    )
    for bar, item in zip(bars, summaries):
        bar.set_hatch(CASES[item["case"]]["hatch"])

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(metric_spec["ylabel"])
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    add_bar_value_labels(ax, bars, values, metric_spec["key"])

    fig.tight_layout()
    outputs = save_figure(fig, plot_dir / metric_spec["stem"])
    plt.close(fig)
    return outputs


def plot_summary(args, summaries):
    configure_font_settings()
    remove_legacy_combined_outputs(args)
    outputs = []
    for metric_spec in METRIC_PLOTS:
        outputs.extend(plot_metric(args, summaries, metric_spec))
    return outputs


def copy_outputs_to_paper(args, outputs):
    if args.no_copy_to_paper:
        return []
    args.paper_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in outputs:
        target = args.paper_dir / Path(path).name
        shutil.copy2(path, target)
        copied.append(target)
    return copied


def command_run(args):
    validate_run_scale(args)
    python_exe = resolve_python_executable()
    paths = {}
    for case_key in args.cases:
        paths[case_key] = run_case(args, case_key, python_exe)
    summaries, output_paths = command_plot(args)
    run_manifest = {
        "cases": {case_key: str(path) for case_key, path in paths.items()},
        "summary": summaries,
        "outputs": [str(path) for path in output_paths],
    }
    save_json(args.study_root / "ablation_run_manifest.json", run_manifest)


def command_plot(args):
    summaries = []
    for case_key in args.cases:
        average_path = latest_average_result(args.study_root / "raw_runs" / case_key)
        if average_path is None:
            raise FileNotFoundError(
                f"Missing average_results.pickle for {case_key}. Run: python ablation_study.py run"
            )
        summaries.append(summarize_result(case_key, average_path, args.tail_window))

    summary_path = args.study_root / "plots" / "ablation_study_summary.json"
    save_json(summary_path, summaries)
    figure_outputs = plot_summary(args, summaries)
    copied = copy_outputs_to_paper(args, [*figure_outputs, summary_path])
    outputs = [*figure_outputs, summary_path, *copied]
    print(json.dumps({"summary": summaries, "outputs": [str(path) for path in outputs]}, ensure_ascii=False, indent=2))
    return summaries, outputs


def main(argv=None):
    args = parse_args(argv)
    if args.command == "run":
        command_run(args)
    elif args.command == "plot":
        command_plot(args)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
