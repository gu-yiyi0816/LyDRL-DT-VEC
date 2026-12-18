import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "generated_convergence_speed_data" / "plot_all_algorithms_avg_bank"
PREFERRED_VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"


SPECS = {
    "LyDRL": {
        "mode": "learning",
        "combos": {
            "na16_lr1e3": {"n_actions": 16, "learning_rate": 1e-3},
            "na16_lr3e4": {"n_actions": 16, "learning_rate": 3e-4},
            "na64_lr1e3": {"n_actions": 64, "learning_rate": 1e-3},
            "na64_lr3e4": {"n_actions": 64, "learning_rate": 3e-4},
        },
    },
    "PPO": {
        "mode": "ppo",
        "combos": {
            "na16_lr1e3": {"n_actions": 16, "learning_rate": 1e-3},
            "na16_lr3e4": {"n_actions": 16, "learning_rate": 3e-4},
            "na64_lr1e3": {"n_actions": 64, "learning_rate": 1e-3},
            "na64_lr3e4": {"n_actions": 64, "learning_rate": 3e-4},
        },
    },
    "SAC": {
        "mode": "sac",
        "combos": {
            "na16_lr1e3": {"n_actions": 16, "learning_rate": 1e-3},
            "na16_lr3e4": {"n_actions": 16, "learning_rate": 3e-4},
            "na64_lr1e3": {"n_actions": 64, "learning_rate": 1e-3},
            "na64_lr3e4": {"n_actions": 64, "learning_rate": 3e-4},
        },
    },
    "DDPG": {
        "mode": "ddpg",
        "combos": {
            "na16_lr1e3": {"n_actions": 16, "learning_rate": 1e-3},
            "na16_lr3e4": {"n_actions": 16, "learning_rate": 3e-4},
            "na64_lr1e3": {"n_actions": 64, "learning_rate": 1e-3},
            "na64_lr3e4": {"n_actions": 64, "learning_rate": 3e-4},
        },
    },
}


def config_dir_name(mode, amean_mbps, error_level, n_actions, learning_rate, csi_var):
    return (
        f"{mode}, V=1.0e+09, Amean={amean_mbps:.1f} Mbps (poisson), "
        f"csi={csi_var:.2f}, er={error_level:.2f}, act={n_actions}, lr={learning_rate:.0e}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare merged average_results inputs and a run-map JSON for plot_all_algorithms_lr_action_combinations_log.py"
    )
    parser.add_argument("--count", type=int, required=True, help="Number of independent 1-episode runs to merge, e.g. 100 or 200.")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--amean-mbps", type=float, default=1.0)
    parser.add_argument("--num-slots", type=int, default=5000)
    parser.add_argument("--training-interval", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--error-level", type=float, default=0.0)
    parser.add_argument("--csi-var", type=float, default=0.0)
    parser.add_argument("--disable-backhaul-delay", action="store_true", default=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--generate-bank", action="store_true", help="Actually run the repeated 1-episode jobs before merging.")
    parser.add_argument("--run-map-json", type=Path, default=None, help="Where to write the generated run-map JSON.")
    parser.add_argument("--merged-root", type=Path, default=None, help="Directory to place merged average_results.pickle files.")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip combos that do not yet have enough seed pickles instead of exiting early.",
    )
    parser.add_argument(
        "--take-available",
        action="store_true",
        help="When a combo has fewer than --count seed pickles, merge all currently available seed pickles instead of failing.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=None,
        help="Optional subset of algorithms to process, e.g. LyDRL PPO DDPG.",
    )
    parser.add_argument(
        "--combos",
        nargs="+",
        default=None,
        help="Optional subset of combo keys to process, e.g. na16_lr1e3 na64_lr3e4.",
    )
    return parser.parse_args()


def selected_algorithms(args):
    if not args.algorithms:
        return list(SPECS.keys())
    requested = set(args.algorithms)
    unknown = sorted(requested.difference(SPECS.keys()))
    if unknown:
        raise ValueError(f"Unknown algorithms requested: {unknown}")
    return [algorithm for algorithm in SPECS.keys() if algorithm in requested]


def selected_combos(args, algorithm_spec):
    combos = algorithm_spec["combos"]
    if not args.combos:
        return combos.items()
    requested = set(args.combos)
    unknown = sorted(requested.difference(combos.keys()))
    if unknown:
        raise ValueError(f"Unknown combos requested: {unknown}")
    return [(combo_key, combos[combo_key]) for combo_key in combos.keys() if combo_key in requested]


def run_command(command):
    print("RUN", json.dumps(command, ensure_ascii=False))
    completed = subprocess.run(command, cwd=str(ROOT), check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def resolve_python_executable():
    if PREFERRED_VENV_PYTHON.exists():
        return str(PREFERRED_VENV_PYTHON)
    return sys.executable


def discover_seed_pickles(config_dir):
    return sorted(config_dir.glob("seed_*.pickle"), key=lambda path: path.stat().st_mtime, reverse=True)


def wrap_seed_pickles(args, python_exe, raw_pickles, staging_dir):
    wrapped_inputs = []
    staging_dir.mkdir(parents=True, exist_ok=True)
    for raw_pickle in raw_pickles:
        wrapped_output = staging_dir / raw_pickle.name.replace("seed_", "wrapped_seed_", 1)
        command = [
            python_exe,
            str(ROOT / "single_episode_to_average.py"),
            "--input",
            str(raw_pickle),
            "--output",
            str(wrapped_output),
            "--training-interval",
            str(args.training_interval),
        ]
        run_command(command)
        wrapped_inputs.append(wrapped_output)
    return wrapped_inputs


def maybe_generate_bank(args, python_exe, algorithm, mode, combo_key, combo):
    bank_root = args.output_root / f"avg{args.count}" / algorithm.lower() / combo_key
    if not args.generate_bank:
        return bank_root

    command = [
        python_exe,
        str(ROOT / "train_episode_count_bank.py"),
        "--modes",
        mode,
        "--base-seed",
        str(args.base_seed),
        "--count",
        str(args.count),
        "--stride",
        str(args.stride),
        "--amean-mbps",
        str(args.amean_mbps),
        "--num-slots",
        str(args.num_slots),
        "--n-actions",
        str(combo["n_actions"]),
        "--training-interval",
        str(args.training_interval),
        "--batch-size",
        str(args.batch_size),
        "--error-level",
        str(args.error_level),
        "--csi-var",
        str(args.csi_var),
        "--output-root",
        str(bank_root),
    ]
    command.extend([f"--learning-rate-{mode}", str(combo["learning_rate"])])
    if args.disable_backhaul_delay:
        command.append("--disable-backhaul-delay")
    run_command(command)
    return bank_root


def merge_combo(args, python_exe, bank_root, mode, combo):
    config_dir = bank_root / config_dir_name(
        mode=mode,
        amean_mbps=args.amean_mbps,
        error_level=args.error_level,
        n_actions=combo["n_actions"],
        learning_rate=combo["learning_rate"],
        csi_var=args.csi_var,
    )
    if not config_dir.exists():
        raise FileNotFoundError(
            "Config directory not found for merge: "
            f"{config_dir}. If you are preparing a new bank, pass --generate-bank. "
            "If you already have a bank elsewhere, point --output-root at that bank root."
        )

    raw_pickles = discover_seed_pickles(config_dir)
    merge_count = args.count
    if len(raw_pickles) < args.count and args.take_available:
        merge_count = len(raw_pickles)

    if merge_count <= 0:
        raise FileNotFoundError(
            "No archived single-episode seed pickles found for merge under "
            f"{config_dir}."
        )

    if len(raw_pickles) < args.count and not args.take_available:
        raise FileNotFoundError(
            "Not enough archived single-episode seed pickles for merge: "
            f"required {args.count}, found {len(raw_pickles)} under {config_dir}. "
            "Run again with --generate-bank to complete the bank, or lower --count for a smoke test."
        )

    merged_root_name = f"merged_avg{args.count}"
    if args.take_available:
        merged_root_name = f"merged_up_to_avg{args.count}"
    merged_root = args.merged_root or (args.output_root / merged_root_name)
    merged_output = merged_root / config_dir.name / "average_results.pickle"
    merged_output.parent.mkdir(parents=True, exist_ok=True)
    wrapped_dir = merged_root / "_wrapped_inputs" / config_dir.name
    wrapped_inputs = wrap_seed_pickles(args, python_exe, raw_pickles[:merge_count], wrapped_dir)
    command = [
        python_exe,
        str(ROOT / "merge_average_results.py"),
        "--inputs",
        *[str(path) for path in wrapped_inputs],
        "--output",
        str(merged_output),
    ]
    run_command(command)
    return merged_output


def main():
    args = parse_args()
    python_exe = resolve_python_executable()
    merged_root = args.merged_root or (args.output_root / f"merged_avg{args.count}")
    run_map_json = args.run_map_json or (merged_root / f"run_map_avg{args.count}.json")
    run_map = {}
    skipped = []

    for algorithm in selected_algorithms(args):
        algorithm_spec = SPECS[algorithm]
        run_map[algorithm] = {}
        mode = algorithm_spec["mode"]
        for combo_key, combo in selected_combos(args, algorithm_spec):
            bank_root = maybe_generate_bank(args, python_exe, algorithm, mode, combo_key, combo)
            try:
                merged_output = merge_combo(args, python_exe, bank_root, mode, combo)
            except FileNotFoundError as exc:
                if not args.allow_partial:
                    raise
                skipped.append({
                    "algorithm": algorithm,
                    "combo": combo_key,
                    "reason": str(exc),
                })
                print(json.dumps({
                    "skipped": True,
                    "algorithm": algorithm,
                    "combo": combo_key,
                    "reason": str(exc),
                }, ensure_ascii=False))
                continue
            run_map[algorithm][combo_key] = [str(merged_output)]

    run_map_json.parent.mkdir(parents=True, exist_ok=True)
    with run_map_json.open("w", encoding="utf-8") as handle:
        json.dump(run_map, handle, ensure_ascii=False, indent=2)

    print(json.dumps({
        "count": args.count,
        "merged_root": str(merged_root),
        "run_map_json": str(run_map_json),
        "skipped": skipped,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()