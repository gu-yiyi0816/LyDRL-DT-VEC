import argparse
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON_EXE = ROOT / "venv" / "Scripts" / "python.exe"
PAPER_DIR = ROOT / "TITS_R2"

PLOT_COMMANDS = [
    ["Isim_compare_all_schemes_plot.py"],
    ["plot_all_algorithms_lr_action_combinations_log.py"],
    ["plot_episode_count_steady_state.py"],
    ["scalability_num_vehicles_study.py", "plot"],
    ["scalability_num_vehicles_study.py", "plot-lydrl-vq-timeslots"],
    ["IVsim_csi_error_plot.py"],
]

COPY_SPECS = [
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.0 Mbps" / "LyDRL_vs_Heuristic_baselines" / "VQlen_local_Mb_moving_avg.pdf",
        PAPER_DIR / "1.0VQlen_local_Mb_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.0 Mbps" / "LyDRL_vs_Heuristic_baselines" / "Energy_sys_mW_moving_avg.pdf",
        PAPER_DIR / "1.0Energy_sys_mW_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.0 Mbps" / "LyDRL_vs_DRL_baselines" / "VQlen_local_Mb_moving_avg.pdf",
        PAPER_DIR / "10DRL_VQlen_local_Mb_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.0 Mbps" / "LyDRL_vs_DRL_baselines" / "VQlen_remote_Mb_moving_avg.pdf",
        PAPER_DIR / "10DRL_VQlen_remote_Mb_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.0 Mbps" / "LyDRL_vs_DRL_baselines" / "System_Task_Backlog_moving_avg.pdf",
        PAPER_DIR / "10DRL_System_Task_Backlog_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.0 Mbps" / "LyDRL_vs_DRL_baselines" / "Energy_sys_mW_moving_avg.pdf",
        PAPER_DIR / "10DRL_Energy_sys_mW_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.5 Mbps" / "LyDRL_vs_DRL_baselines" / "VQlen_local_Mb_moving_avg.pdf",
        PAPER_DIR / "1.5DRL_VQlen_local_Mb_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.5 Mbps" / "LyDRL_vs_DRL_baselines" / "VQlen_remote_Mb_moving_avg.pdf",
        PAPER_DIR / "1.5DRL_VQlen_remote_Mb_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.5 Mbps" / "LyDRL_vs_DRL_baselines" / "System_Task_Backlog_moving_avg.pdf",
        PAPER_DIR / "1.5DRL_System_Task_Backlog_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_Amean=1.5 Mbps" / "LyDRL_vs_DRL_baselines" / "Energy_sys_mW_moving_avg.pdf",
        PAPER_DIR / "1.5DRL_Energy_sys_mW_moving_avg.pdf",
    ),
    (
        ROOT / "generated_convergence_speed_data" / "study_20260313_all_algorithms_lr_action_combinations_log_avg100_with_sac" / "all_algorithms_lr_action_combinations_log.pdf",
        PAPER_DIR / "all_algorithms_lr_action_combinations_log.pdf",
    ),
    (
        ROOT / "generated_convergence_speed_data" / "study_20260313_episode_count_steady_state" / "episode_count_steady_backlog_cumulative_average.pdf",
        PAPER_DIR / "episode_count_steady_backlog_cumulative_average.pdf",
    ),
    (
        ROOT / "generated_convergence_speed_data" / "study_20260313_episode_count_steady_state" / "episode_count_steady_vehicle_vq_cumulative_average.pdf",
        PAPER_DIR / "episode_count_steady_vehicle_vq_cumulative_average.pdf",
    ),
    (
        ROOT / "generated_convergence_speed_data" / "study_20260313_episode_count_steady_state" / "episode_count_steady_edge_server_vq_cumulative_average.pdf",
        PAPER_DIR / "episode_count_steady_edge_server_vq_cumulative_average.pdf",
    ),
    (
        ROOT / "generated_convergence_speed_data" / "study_20260315_scalability_num_vehicles" / "plots" / "scalability_num_vehicles_system_cost.pdf",
        PAPER_DIR / "scalability_num_vehicles_system_cost.pdf",
    ),
    (
        ROOT / "generated_convergence_speed_data" / "study_20260315_scalability_num_vehicles" / "plots" / "scalability_num_vehicles_system_power.pdf",
        PAPER_DIR / "scalability_num_vehicles_system_power.pdf",
    ),
    (
        ROOT / "generated_convergence_speed_data" / "study_20260315_scalability_num_vehicles" / "plots" / "scalability_num_vehicles_vehicle_queue_length.pdf",
        PAPER_DIR / "scalability_num_vehicles_vehicle_queue_length.pdf",
    ),
    (
        ROOT / "generated_convergence_speed_data" / "study_20260315_scalability_num_vehicles" / "plots" / "lydrl_vehicle_vq_timeslots_log.pdf",
        PAPER_DIR / "lydrl_vehicle_vq_timeslots_log.pdf",
    ),
    (
        ROOT / "IVsim" / "comparison_plots" / "dt_vehicle_queue.pdf",
        PAPER_DIR / "dt_vehicle_queue.pdf",
    ),
    (
        ROOT / "IVsim" / "comparison_plots" / "dt_system_power.pdf",
        PAPER_DIR / "dt_system_power.pdf",
    ),
    (
        ROOT / "IVsim" / "comparison_plots" / "csi_vehicle_queue.pdf",
        PAPER_DIR / "csi_vehicle_queue.pdf",
    ),
    (
        ROOT / "IVsim" / "comparison_plots" / "csi_system_power.pdf",
        PAPER_DIR / "csi_system_power.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_A1.5_V_effects" / "QoS_Violation_Ratio_moving_avg.pdf",
        PAPER_DIR / "QoS_Violation_Ratio_moving_avg.pdf",
    ),
    (
        ROOT / "Isim" / "comparison_figures_A1.5_V_effects" / "Energy_sys_mW_moving_avg.pdf",
        PAPER_DIR / "Energy_sys_mW_moving_avg.pdf",
    ),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Redraw existing paper figures from saved results and copy the PDFs into TITS_R2."
    )
    parser.add_argument("--copy-only", action="store_true", help="Skip plotting scripts and only copy existing outputs.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "generated_convergence_speed_data" / "redraw_tits_r2_figures_manifest.json")
    return parser.parse_args()


def run_plot_commands():
    if not PYTHON_EXE.exists():
        raise FileNotFoundError(f"Python executable not found: {PYTHON_EXE}")
    executed = []
    for command in PLOT_COMMANDS:
        full_command = [str(PYTHON_EXE), *command]
        print("RUN", json.dumps(full_command, ensure_ascii=False))
        completed = subprocess.run(full_command, cwd=str(ROOT), check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)
        executed.append(full_command)
    return executed


def copy_paper_figures():
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for source, target in COPY_SPECS:
        if not source.exists():
            raise FileNotFoundError(source)
        shutil.copy2(source, target)
        copied.append({"source": str(source), "target": str(target), "bytes": target.stat().st_size})
        print("COPY", json.dumps(copied[-1], ensure_ascii=False))
    return copied


def main():
    args = parse_args()
    executed = [] if args.copy_only else run_plot_commands()
    copied = copy_paper_figures()
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"executed": executed, "copied": copied}
    with args.manifest.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(json.dumps({"manifest": str(args.manifest), "copied_count": len(copied)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
