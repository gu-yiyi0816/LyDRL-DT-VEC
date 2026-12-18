import argparse
import json
from pathlib import Path

from arrival_task import build_task_filepath, gen_tasks
from vehicleuser import build_vehicle_filepath, gen_vehicles


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST_DIR = ROOT / "generated_convergence_speed_data" / "environment_bank"


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-generate seed-specific task and vehicle environments.")
    parser.add_argument("--base-seed", type=int, default=42, help="Base seed for generated environments.")
    parser.add_argument("--count", type=int, default=10, help="Number of environments to generate.")
    parser.add_argument("--stride", type=int, default=100, help="Seed stride between consecutive environments.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Explicit seed list. Overrides --base-seed/--count/--stride.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate files even if they already exist.")
    parser.add_argument("--manifest-dir", type=str, default=str(DEFAULT_MANIFEST_DIR), help="Directory for manifest json output.")
    args, _ = parser.parse_known_args()
    return args


def build_seed_list(args):
    if args.seeds:
        return [int(seed) for seed in args.seeds]
    return [int(args.base_seed + idx * args.stride) for idx in range(int(args.count))]


def main():
    args = parse_args()
    seeds = build_seed_list(args)
    manifest_dir = Path(args.manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "base_seed": int(args.base_seed),
        "count": int(len(seeds)),
        "stride": int(args.stride),
        "seeds": seeds,
        "files": [],
    }

    for seed in seeds:
        task_path = build_task_filepath(seed=seed)
        vehicle_path = build_vehicle_filepath(seed=seed)
        gen_tasks(seed=seed, filepath=task_path, overwrite=args.overwrite)
        gen_vehicles(seed=seed, filepath=vehicle_path, overwrite=args.overwrite, save_plots=False)
        manifest["files"].append({
            "seed": int(seed),
            "task_path": str(task_path),
            "vehicle_path": str(vehicle_path),
        })

    manifest_path = manifest_dir / f"environment_bank_base{args.base_seed}_count{len(seeds)}.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "manifest": str(manifest_path),
        "num_environments": len(seeds),
        "first_seed": seeds[0] if seeds else None,
        "last_seed": seeds[-1] if seeds else None,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()