# Lyapunov-Guided Deep Reinforcement Learning for Queue-Stable Digital Twin-Aware Task Offloading in Vehicular Edge-Cloud Networks

This repository contains the simulation code of the paper with this title, published in the IEEE Transactions on Intelligent Transportation Systems.

Vehicles on a 5×5 Manhattan grid generate computation tasks at random and offload them to edge servers or to the cloud over time-varying wireless channels. A digital twin (DT) of the network estimates the state of the vehicles and the channels, and its prediction errors and the errors of the channel state information (CSI) enter the control state. The proposed Lyapunov-guided deep reinforcement learning (LyDRL) algorithm minimizes the long-term power consumption under delay-aware queue stability. A policy-based actor proposes the vehicle–server association, and a model-driven critic allocates the uplink bandwidth, the offloaded task volumes, and the processing frequencies of the vehicles, the edge, and the cloud in closed form through the drift-plus-penalty method.

## Citation

X. Gu, G. Zhang, W. Duan, M. Wen, M. Chen, and P.-H. Ho, "Lyapunov-guided deep reinforcement learning for queue-stable digital twin-aware task offloading in vehicular edge-cloud networks," *IEEE Transactions on Intelligent Transportation Systems*, vol. 27, no. 11, pp. 14765–14780, Nov. 2026, doi: [10.1109/TITS.2026.3717269](https://doi.org/10.1109/TITS.2026.3717269).

```bibtex
@article{gu2026lydrl,
  author  = {Gu, Xiaohui and Zhang, Guoan and Duan, Wei and Wen, Miaowen and Chen, Min and Ho, Pin-Han},
  title   = {Lyapunov-Guided Deep Reinforcement Learning for Queue-Stable Digital Twin-Aware Task Offloading in Vehicular Edge-Cloud Networks},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  year    = {2026},
  volume  = {27},
  number  = {11},
  pages   = {14765--14780},
  doi     = {10.1109/TITS.2026.3717269}
}
```

## Installation

The results of the paper were produced with Python 3.11, PyTorch 2.10, NumPy 2.3, SciPy 1.16, pandas 3.0, scikit-learn 1.7, and matplotlib 3.10 on Windows. A GPU is optional.

```
git clone https://github.com/gu-yiyi0816/LyDRL-DT-VEC.git
cd LyDRL-DT-VEC
python -m venv venv
venv\Scripts\activate          # Linux and macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Running a simulation

All commands are run in the root folder of the repository. The default values of the system parameters are set in `system_paras.py`, and the options below override them.

```
python main.py --mode learning --seed 42 --amean-mbps 1.0 --num-slots 5000 --num-episodes 1
```

`--mode` selects the scheme:

| Mode | Scheme |
|---|---|
| `learning` | Proposed LyDRL |
| `ppo`, `sac`, `ddpg` | DRL baselines |
| `q-learning` | Q-learning baseline |
| `exhausted` | Exhaustive search with the same analytical resource allocation |
| `greedy_qlen`, `greedy_chgain` | Queue-length and channel-gain greedy association |
| `random` | Random association |

Further options include `--num-vehicles`, `--learning-rate`, `--n-actions`, `--csi-var`, `--error-level`, `--training-interval`, `--batch-size`, `--inference-only`, `--disable-virtual-queue-control`, `--output-root`, `--skip-plots`, and `--no-early-stop` (see `system_paras.py`).

The task arrivals and the vehicle trajectories are generated at the first run of a seed and stored in `in_tasks/` and `in_vehicles/`. A bank of seeded environments can be generated in advance by

```
python generate_environment_bank.py --base-seed 42 --count 10
```

The folder `trained_models/` holds trained actor networks and replay memories of LyDRL, which `--inference-only` evaluates without further training.

## Experiments and figures

| Script | Content |
|---|---|
| `Isim_compare_all_schemes_plot.py`, `IIsim_compare_all_schemes_plot.py` | LyDRL against the heuristic and DRL baselines |
| `IIIsim_compare_parameters_plot.py` | Influence of the system parameters |
| `IVsim_csi_error_plot.py` | Robustness against CSI estimation errors |
| `ablation_study.py`, `scalability_num_vehicles_study.py` | Ablation study and scalability with the number of vehicles |
| `convergence_comparison_plot.py`, `plot_episode_count_steady_state.py`, `plot_all_algorithms_lr_action_combinations_log.py` | Convergence of the learning schemes |

The PowerShell scripts `run_one_ivsim_lydrl_point.ps1`, `run_one_ivsim_baseline.ps1`, `run_remaining_ivsim_baselines.ps1`, and `rerun_ivsim_missing.ps1` run the batches of the CSI-error experiment on Windows and expect the virtual environment in `venv/` of the repository. Results are written to folders named after each experiment group, which are not part of the repository.

## Main modules

| File | Content |
|---|---|
| `main.py` | Online control loop of all schemes |
| `system_paras.py` | System parameters and command-line options |
| `vehicleuser.py` | Vehicles, mobility on the Manhattan grid, and channel gains |
| `server.py` | Edge and cloud servers and the analytical resource allocation |
| `arrival_task.py` | Stochastic task arrivals |
| `memoryTF2conv.py` | 1D-CNN actor and replay memory of LyDRL |
| `rl_discrete_baselines.py`, `q_learning_agent.py` | PPO, SAC, DDPG, and Q-learning baselines |

## Acknowledgment

The actor and replay memory in `memoryTF2conv.py` follow the design of LyDROO ([revenol/LyDROO](https://github.com/revenol/LyDROO), MIT License), proposed in S. Bi, L. Huang, H. Wang, and Y.-J. A. Zhang, "Lyapunov-guided deep reinforcement learning for stable online computation offloading in mobile-edge computing networks," *IEEE Transactions on Wireless Communications*, vol. 20, no. 11, pp. 7519–7537, Nov. 2021, doi: [10.1109/TWC.2021.3085319](https://doi.org/10.1109/TWC.2021.3085319). Its license notice is given in `THIRD_PARTY_NOTICES.md`.

## License

This code is released under the GNU General Public License v3.0 (see `LICENSE`).
