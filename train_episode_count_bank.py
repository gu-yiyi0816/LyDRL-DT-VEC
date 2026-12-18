import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "generated_convergence_speed_data" / "episode_count_bank"
PREFERRED_VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"


def config_dir_name(mode, amean_mbps, error_level, n_actions, learning_rate, csi_var):
    if csi_var is not None:
        return (
            f"{mode}, V=1.0e+09, Amean={amean_mbps:.1f} Mbps (poisson), "
            f"csi={csi_var:.2f}, er={error_level:.2f}, act={n_actions}, lr={learning_rate:.0e}"
        )
    return (
        f"{mode}, V=1.0e+09, Amean={amean_mbps:.1f} Mbps (poisson), "
        f"er={error_level:.2f}, act={n_actions}, lr={learning_rate:.0e}"
    )


def archive_single_episode_output(output_root, mode, seed, amean_mbps, error_level, n_actions, learning_rate, csi_var):
    config_dir = Path(output_root) / config_dir_name(mode, amean_mbps, error_level, n_actions, learning_rate, csi_var)
    raw_name = f"{config_dir.name}.pickle"
    raw_path = config_dir / raw_name
    archived_name = f"seed_{int(seed):05d}_{raw_name}"
    archived_path = config_dir / archived_name
    if archived_path.exists():
        return archived_path
    if not raw_path.exists():
        raise FileNotFoundError(f"Expected raw single-episode pickle not found: {raw_path}")
    try:
        shutil.move(str(raw_path), str(archived_path))
    except FileNotFoundError:
        if archived_path.exists():
            return archived_path
        raise
    return archived_path


def archived_seed_output_path(output_root, mode, seed, amean_mbps, error_level, n_actions, learning_rate, csi_var):
    config_dir = Path(output_root) / config_dir_name(mode, amean_mbps, error_level, n_actions, learning_rate, csi_var)
    raw_name = f"{config_dir.name}.pickle"
    archived_name = f"seed_{int(seed):05d}_{raw_name}"
    return config_dir / archived_name


def parse_args():
    parser = argparse.ArgumentParser(description="Run repeated 1-episode training jobs for episode-count steady-state analysis.")
    parser.add_argument("--modes", nargs="+", default=["learning", "ppo", "ddpg"], help="Training modes to run.")
    parser.add_argument("--base-seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--count", type=int, default=10, help="Number of independent 1-episode runs per mode.")
    parser.add_argument("--stride", type=int, default=100, help="Seed stride between runs.")
    parser.add_argument("--amean-mbps", type=float, default=1.0)
    parser.add_argument("--num-slots", type=int, default=5000)
    parser.add_argument("--n-actions", type=int, default=16)
    parser.add_argument("--training-interval", type=int, default=5)
    parser.add_argument("--progress-log-interval-slots", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate-learning", type=float, default=1e-3)
    parser.add_argument("--learning-rate-ppo", type=float, default=1e-3)
    parser.add_argument("--learning-rate-sac", type=float, default=1e-3)
    parser.add_argument("--learning-rate-ddpg", type=float, default=1e-3)
    parser.add_argument("--output-root", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--disable-backhaul-delay", action="store_true")
    parser.add_argument("--error-level", type=float, default=0.0)
    parser.add_argument("--csi-var", type=float, default=None)
    parser.add_argument("--force-env-bank", action="store_true", help="Generate environment bank before training.")
    return parser.parse_args()


def build_seed_list(base_seed, count, stride):
    return [int(base_seed + idx * stride) for idx in range(count)]


def learning_rate_for_mode(args, mode):
    if mode == "learning":
        return args.learning_rate_learning
    if mode == "ppo":
        return args.learning_rate_ppo
    if mode == "sac":
        return args.learning_rate_sac
    if mode == "ddpg":
        return args.learning_rate_ddpg
    raise ValueError(f"Unsupported mode: {mode}")


def resolve_python_executable():
    if PREFERRED_VENV_PYTHON.exists():
        return str(PREFERRED_VENV_PYTHON)
    return sys.executable


def run_command(command):
    print("RUN", json.dumps(command, ensure_ascii=False))
    completed = subprocess.run(command, cwd=str(ROOT), check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    seeds = build_seed_list(args.base_seed, args.count, args.stride)

    python_exe = resolve_python_executable()

    if args.force_env_bank:
        env_command = [
            python_exe,
            str(ROOT / "generate_environment_bank.py"),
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
        ]
        run_command(env_command)

    for mode in args.modes:
        lr = learning_rate_for_mode(args, mode)
        for seed in seeds:
            archived_path = archived_seed_output_path(
                output_root=output_root,
                mode=mode,
                seed=seed,
                amean_mbps=args.amean_mbps,
                error_level=args.error_level,
                n_actions=args.n_actions,
                learning_rate=lr,
                csi_var=args.csi_var,
            )
            if archived_path.exists():
                print(json.dumps({"mode": mode, "seed": seed, "archived": str(archived_path), "skipped_existing": True}, ensure_ascii=False))
                continue

            command = [
                python_exe,
                str(ROOT / "main.py"),
                "--mode",
                mode,
                "--seed",
                str(seed),
                "--amean-mbps",
                str(args.amean_mbps),
                "--learning-rate",
                str(lr),
                "--n-actions",
                str(args.n_actions),
                "--num-slots",
                str(args.num_slots),
                "--num-episodes",
                "1",
                "--training-interval",
                str(args.training_interval),
                "--batch-size",
                str(args.batch_size),
                "--skip-plots",
                "--no-early-stop",
                "--output-root",
                str(output_root),
            ]
            if args.progress_log_interval_slots is not None and args.progress_log_interval_slots > 0:
                command.extend(["--progress-log-interval-slots", str(args.progress_log_interval_slots)])
            else:
                command.append("--quiet")
            if args.error_level is not None:
                command.extend(["--error-level", str(args.error_level)])
            if args.csi_var is not None:
                command.extend(["--csi-var", str(args.csi_var)])
            if args.disable_backhaul_delay:
                command.append("--disable-backhaul-delay")
            run_command(command)
            archived_path = archive_single_episode_output(
                output_root=output_root,
                mode=mode,
                seed=seed,
                amean_mbps=args.amean_mbps,
                error_level=args.error_level,
                n_actions=args.n_actions,
                learning_rate=lr,
                csi_var=args.csi_var,
            )
            print(json.dumps({"mode": mode, "seed": seed, "archived": str(archived_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()