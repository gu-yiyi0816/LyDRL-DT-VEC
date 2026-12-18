import numpy as np 
rng = np.random.default_rng()               # to be used in generating random numbers 
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from utils import *                         # self-defined utility functions 
import os
import sys
import argparse


def _parse_cli_overrides():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--mode', type=str, default=None)
    parser.add_argument('--num-vehicles', type=int, default=None)
    parser.add_argument('--num-slots', type=int, default=None)
    parser.add_argument('--amean-mbps', type=float, default=None)
    parser.add_argument('--error-level', type=float, default=None)
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--n-actions', type=int, default=None)
    parser.add_argument('--csi-var', type=float, default=None)
    parser.add_argument('--num-episodes', type=int, default=None)
    parser.add_argument('--inference-only', action='store_true')
    parser.add_argument('--min-episodes', type=int, default=None)
    parser.add_argument('--convergence-threshold', type=float, default=None)
    parser.add_argument('--early-stop', dest='early_stop', action='store_true')
    parser.add_argument('--no-early-stop', dest='no_early_stop', action='store_true')
    parser.add_argument('--continue-after-convergence', dest='continue_after_convergence', action='store_true')
    parser.add_argument('--no-continue-after-convergence', dest='no_continue_after_convergence', action='store_true')
    parser.add_argument('--limit-channel-edge', type=int, default=None)
    parser.add_argument('--limit-channel-bs', type=int, default=None)
    parser.add_argument('--backhaul-delay-ms', type=float, default=None)
    parser.add_argument('--backhaul-jitter-ms', type=float, default=None)
    parser.add_argument('--disable-backhaul-delay', action='store_true')
    parser.add_argument('--disable-virtual-queue-control', action='store_true',
                        help='Ablation: remove virtual QoS queues from the control state and DPP decisions.')
    parser.add_argument('--ablation-tag', type=str, default=None,
                        help='Optional tag appended to output directories for ablation runs.')
    parser.add_argument('--skip-plots', action='store_true')
    parser.add_argument('--skip-model-viz', action='store_true')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--progress-log-interval-slots', type=int, default=None,
                        help='Override terminal progress log interval in slots')
    parser.add_argument('--training-interval', type=int, default=None,
                        help='Override training_interval (slots between NN updates)')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch_size for NN training')
    parser.add_argument('--output-root', type=str, default=None,
                        help='Override the root directory for experiment outputs')
    args, _ = parser.parse_known_args()
    return args


_cli_args = _parse_cli_overrides()

'''
--------------------------------------------------------------------------------
        随机种子设置 - 确保公平比较不同算法
--------------------------------------------------------------------------------
'''
# 设置全局随机种子，用于不同算法间的公平比较
random_seed = 42  # 默认随机种子值

# 为确保公平比较，可以从命令行参数获取随机种子值
if len(sys.argv) > 1 and sys.argv[1].isdigit():
    random_seed = int(sys.argv[1])
    print(f"从命令行参数设置随机种子: {random_seed}")
if _cli_args.seed is not None:
    random_seed = _cli_args.seed
    print(f"从 --seed 设置随机种子: {random_seed}")


'''
--------------------------------------------------------------------------------
                            System parameters 
--------------------------------------------------------------------------------
'''
num_slots = 5e3                                # number of time slots 
if _cli_args.num_slots is not None and _cli_args.num_slots > 0:
    num_slots = int(_cli_args.num_slots)
slot_len = msec(10)                             # time slot length (to) in msec. NOTE: should be at least 10ms so that approximation for arrival task is appropriate 
total_time = int(num_slots*slot_len)            # total time in seconds 
time_max = 1 + np.int64(total_time/slot_len)    # number of time slots for indexing
assert num_slots == time_max-1, "num_slots != time_max-1"           

num_vehicles = 8                                   # number of mobile vehicles
if _cli_args.num_vehicles is not None and _cli_args.num_vehicles > 0:
    num_vehicles = int(_cli_args.num_vehicles)

bw_uplink = MHz(0.2)                            # uplink bandwidth
# bw_downlink = MHz(1)                            # downlink bandwidth 
limit_channel_EDGE = 4                          # maximum # of vehicles that can offload tasks to the EDGE in one time slot  
limit_channel_BS = 2                            # maximum # of vehicles that can offload tasks to the macro BS in one time slot 
if _cli_args.limit_channel_edge is not None and _cli_args.limit_channel_edge > 0:
    limit_channel_EDGE = int(_cli_args.limit_channel_edge)
if _cli_args.limit_channel_bs is not None and _cli_args.limit_channel_bs > 0:
    limit_channel_BS = int(_cli_args.limit_channel_bs)
bw_total_Edge = bw_uplink * limit_channel_EDGE
bw_total_mbs = bw_uplink * limit_channel_BS
BW_ALLOC_MIN = 0.05                             # minimum bandwidth allocation for each vehicle

noise_density = dBm(-174)                       # noise power spectral density (N_0) in dBm/Hz 
sigma_sq_Edge = bw_total_Edge*noise_density       # noise power of the whole bandwidth in Watt, sigma_sq = sigma^2 
sigma_sq_mbs = bw_total_mbs*noise_density       # noise power of the whole bandwidth in Watt, sigma_sq = sigma^2 
g0 = dB(-50)                                    # path-loss consistant in dBm 
# hi_smallscale_min = 0.1                       # small-scale channel gain h_i(t)   
# distance_ref = 1                               # reference distance between mobile vehicle and MEC server (d_0) in meter (m) 
gamma = 2.7601                                  # path-loss exponent       
mean_fading_log = 0; stddev_fading_log = 4      # for fading of EDGE-vehicle communication channel
mean_fading_log_BS = 0
stddev_fading_log_BS = 8 

cycles_per_bit = 737.5                      # number of cpu cycles to compute a bit (cycles/bit)
kappa = 0.1e-27                             # power constant for function power = f(frequency)
warning_enable = False                      # print warnings onto the terminal 

error_level = 0.01                       # 相对误差，鲁棒优化error level for the vehicles' and edge computation
if _cli_args.error_level is not None:
    error_level = float(_cli_args.error_level)

# CSI估计误差方差（用于“CSI Error Variance”实验）
csi_error_variance = 0.0
if _cli_args.csi_var is not None:
    csi_error_variance = max(float(_cli_args.csi_var), 0.0)

# 回传链路时延建模（用于云端/mBS卸载）
enable_backhaul_delay = True
backhaul_delay_mean = msec(8.0)                 # D_backhaul 均值（秒）
backhaul_delay_jitter_std = msec(2.0)           # 抖动标准差（秒）
if _cli_args.backhaul_delay_ms is not None:
    backhaul_delay_mean = msec(float(_cli_args.backhaul_delay_ms))
if _cli_args.backhaul_jitter_ms is not None:
    backhaul_delay_jitter_std = msec(float(_cli_args.backhaul_jitter_ms))
if _cli_args.disable_backhaul_delay:
    enable_backhaul_delay = False

disable_virtual_queue_control = bool(getattr(_cli_args, 'disable_virtual_queue_control', False))
ablation_tag = None
if getattr(_cli_args, 'ablation_tag', None):
    ablation_tag = str(_cli_args.ablation_tag).strip()

skip_plots = bool(getattr(_cli_args, 'skip_plots', False))
skip_model_viz = bool(getattr(_cli_args, 'skip_model_viz', False))
verbose_log = not bool(getattr(_cli_args, 'quiet', False))

# 将时延映射为“等效排队惩罚系数”（单位：bits）
# 解释：D_backhaul 越大，等效未服务数据越多，mBS卸载收益应下降。
backhaul_delay_penalty_scale = 1.0

cli_amean_mbps = _cli_args.amean_mbps if _cli_args.amean_mbps is not None else None
cli_learning_rate = _cli_args.learning_rate if _cli_args.learning_rate is not None else None
cli_n_actions = _cli_args.n_actions if _cli_args.n_actions is not None else None
cli_mode = _cli_args.mode.strip().lower() if _cli_args.mode else None
cli_num_episodes = _cli_args.num_episodes if _cli_args.num_episodes is not None else None
'''
--------------------------------------------------------------------------------
                            Parameters for the vehicles
--------------------------------------------------------------------------------
'''      
# NOTE: Amean*slot_len should be at least hundreds of kB so that the Possion approxmimation as Gaussian distribution is appropriate 
Amean_default_mbps = 2.0 if cli_amean_mbps is None else float(cli_amean_mbps)
Amean_vec =  np.ones(num_vehicles)*Mbits(Amean_default_mbps)              # arrival task mean in Mbps
Amean = int(np.mean(Amean_vec))
task_models = ['uniform', 'gaussian', 'poisson']    
#  Code:            0           1          2    
task_mode = task_models[2]   

fcpu_min = 0                                
fcpu_max = GHz(1.5)
# cpu frequency in GHz for vehicles
pTx_min, pTx_max = 0, mW(100)               # transmit power in mW  
b_min = 0                                   # minimum for b_i(t) (tasks offloaded in bits)
init_radius = 30                            # in meter
mean_velocity = 1.5                         # meters per second  
stddev_delta_varphi = np.pi/6               # standard deviation of varphi
d_macroBS = 500                             # distance to macro BS in meter
isVehicleLocationFixed = False               # if True, the location of the vehicle is fixed

'''
--------------------------------------------------------------------------------
                            Parameters for the EDGE 
--------------------------------------------------------------------------------
'''
ncores = num_vehicles                          # number of computation cores of one MEC server 
Edge_altitude = 50                           # in meters 
a_LOS, b_LOS = 9.61, 0.16                   # S-curve parameters for calculating PLOS
zeta_LOS = 0.5                              # attenuation effect of NLOS 
nu = 1                                      # size(output)/size(input) for task computation at the EDGE 
# pTx_Edge_max = mW(500)                       # maximum pTx for Edge (for downlink)
fcpu_Edge_min = 0                            # CPU frequency (cycles/sec) for the EDGE  
fcpu_Edge_max = GHz(10)
fcpu_core_Edge_max = GHz(1.5)                # maximum frequency for each core of the EDGE

'''
--------------------------------------------------------------------------------
                        Parameters for the optimization 
--------------------------------------------------------------------------------
'''
Vlyapunov = 1e9                       # control parameter (V) in the Lyapunov's drift-plus-penalty function 
k_max = 10                                  # maximum of repetitions in Gauss-Seidel method 
converge_cnt_thres = 1                      # same results for converge_cnt_thres -> converged 
eps_gs = 1e-4                               # Gauss-Seidel's terminate tolerence 
atol, rtol = 1e-05, 1e-05                   # absolute and relative tolerance for KKT equations and Gauss-Seidel, absolute(a - b) <= (atol + rtol * absolute(b)) 
exp_thres = 50                              # threshold for exp in 2**exp, 2**50 -> 10**15  
my_inf = dB(200)                            # if exp > exp_thres -> fval = my_inf 

psi_Edge = 1/(num_vehicles*3)               # psi indicates the importance of EDGE's energy compared to vehicles' energy
psi_vehicle = np.ones(num_vehicles)         # energy preference when optimizing each vehicle's energy

scale_vq = 1                                # scale for VQ, Z(t+1) = Z(t) + scale_vq * vq(t)     
is_penalty_qlen_used = True                 # if True, the penalty function is used for the queue length if qlen > qlen_thres   

is_qthres_fixed = True                       # if True, set qlen_thres = qlen_thres_fixed
is_qthres_infty = False                      # if True, set qlen_thres = infty
qlen_thres_vehicle_fixed = 15e3*np.ones(num_vehicles)         # in bits
qlen_thres_Edge_fixed = 3e3*np.ones(num_vehicles)           # in bits

if not is_qthres_fixed:
    if Amean == Mbits(3.0):
        qlen_thres_scale_vehicle = np.array([1.5]*num_vehicles)*100
        qlen_thres_scale_Edge = np.array([0.3]*num_vehicles)*100
    else:
        qlen_thres_scale_vehicle = np.array([1.5]*num_vehicles)
        qlen_thres_scale_Edge = np.array([0.3]*num_vehicles)
    qlen_thres_vehicle = Amean_vec*slot_len*qlen_thres_scale_vehicle
    qlen_thres_Edge = Amean_vec*slot_len*qlen_thres_scale_Edge
else:
    qlen_thres_vehicle = qlen_thres_vehicle_fixed
    qlen_thres_Edge = qlen_thres_Edge_fixed
    if is_qthres_infty:
        qlen_thres_vehicle = qlen_thres_vehicle*1000
        qlen_thres_Edge = qlen_thres_Edge*1000

'''
--------------------------------------------------------------------------------
        Parameters for the Gause-Seidel method and KKT Condition
--------------------------------------------------------------------------------
'''        
epsilon_kkt_lambd = 1e-2                    # error tolerence for terminating KKT optimization  
ITERATION_MAX_GaussSeidel = 5               # maximum of iterations for KKT optimization (i.e., finding best lambd)
ITERATION_MAX_lambd = 30 
atol_bw = 1e-3                              # absolute tolerence for Gauss-Seidel method, absolute(a - b) <= (atol + rtol*absolute(b))
rtol_bw = 1e-3                              # relative tolerence for Gauss-Seidel method

'''
--------------------------------------------------------------------------------
                        Parameters for neural network 
--------------------------------------------------------------------------------
'''    
CHFACT_EDGE = dB(100)                        # 用于缩放EDGE通道增益值的因子
CHFACT_BS = dB(115)                         # 用于缩放基站通信通道增益值的因子
QLFACT = 1/(Amean*slot_len)                 # 用于缩放队列长度的归一化因子
VQFACT = 1/(Amean*slot_len)                 # 用于缩放虚拟队列长度的归一化因子
kernal_size = 6                             # 卷积神经网络中卷积核的大小
learning_rate = 1e-3                     # 神经网络训练的学习率
if cli_learning_rate is not None:
    learning_rate = float(cli_learning_rate)

# 单 episode 收敛目标配置：learning 模式默认设置为约 3000 槽收敛。
# 5000 槽内约 500 次更新（ti=10），batch=128 在收敛速度和稳定性之间折中。
if cli_mode == 'learning':
    training_interval = 10
    batch_size = 128
else:
    training_interval = 20
    batch_size = 256

# 命令行优先，允许实验时覆盖默认值。
if getattr(_cli_args, 'training_interval', None) is not None and _cli_args.training_interval > 0:
    training_interval = int(_cli_args.training_interval)

progress_log_interval_slots = training_interval
if getattr(_cli_args, 'progress_log_interval_slots', None) is not None and _cli_args.progress_log_interval_slots > 0:
    progress_log_interval_slots = int(_cli_args.progress_log_interval_slots)

epochs = 1                                  # 每次训练的迭代次数
Memory = 1024                               # 经验回放缓冲区的容量（可存储的经验样本数量）
if getattr(_cli_args, 'batch_size', None) is not None and _cli_args.batch_size > 0:
    batch_size = int(_cli_args.batch_size)

loss_compute_interval = max(1, int(batch_size / 4))   # 计算和输出损失值的间隔（每处理多少样本计算一次损失）
stdvar_gen_action = 0.25                    # 动作生成的标准差（用于探索策略中的随机性控制）
# Delta = 32                                # 自适应K值的更新间隔（时间槽）



# 用于神经网络输入数据的缩放处理
isSklearnScalerActivated = True             # 若为True，则激活数据缩放器进行特征归一化
scaler = MinMaxScaler()                     # 使用MinMaxScaler将特征缩放到[0,1]区间
# scaler = StandardScaler()                 # 标准化缩放器（备选），将特征转换为均值为0、方差为1的分布

# 预训练模型的加载设置
load_pretrained_model = False               # 若为True，则加载预训练的模型
trained_model_modes = ['learning', 'exhausted search'] # 可选的训练模型模式
trained_model_mode = trained_model_modes[0] # 当前选择的训练模型模式


# For selecting the sever selection mode and saving the trained model
modes = ['learning', 'ppo', 'sac', 'ddpg', 'exhausted search', 'random', 'greedy (qlen)', 'greedy (chgain)']
# Code:        0             1               2           3                  4                 5 
mode_alias = {
    'learning': 'learning',
    'ppo': 'ppo',
    'sac': 'sac',
    'ddpg': 'ddpg',
    'exhausted': 'exhausted search',
    'exhausted search': 'exhausted search',
    'random': 'random',
    'greedy_qlen': 'greedy (qlen)',
    'greedy (qlen)': 'greedy (qlen)',
    'greedy_chgain': 'greedy (chgain)',
    'greedy (chgain)': 'greedy (chgain)',
    'q-learning': 'Q-learning',
    'qlearning': 'Q-learning'
}
selection_mode = modes[0]
if cli_mode in mode_alias:
    selection_mode = mode_alias[cli_mode]
is_training_model = selection_mode in ("learning", "ppo", "sac", "ddpg", "exhausted search")
load_memory = False
inference_only = bool(getattr(_cli_args, 'inference_only', False))


is_pTxmax_used = True
test_mode = False                        # if True, print details of system statistics in each time slot 

dual_connectivity = True                # if True, one vehicle can simultaneously offload tasks to both the EDGE and the BS 
new_task_generation = False    # if True, generate new arrival task and channel gains for each vehicle

is_n_actions_fixed = True               # if True, n_actions=n_actions_fixed; if False, n_actions = n_actions_scale * search space
n_actions_fixed =  32
if cli_n_actions is not None and cli_n_actions > 0:
    n_actions_fixed = int(cli_n_actions)
n_actions_scale = 0.1 

'''
--------------------------------------------------------------------------------
        For loading data and saving figures/data
--------------------------------------------------------------------------------
'''
# 定义项目基础路径
base_path = os.path.dirname(os.path.abspath(__file__))
output_root_override = None
if getattr(_cli_args, 'output_root', None):
    output_root_override = os.path.abspath(_cli_args.output_root)

##### For loading data 
vehicles_folder = os.path.join(base_path, "in_vehicles")
tasks_folder = os.path.join(base_path, "in_tasks")
models_folder = os.path.join(base_path, "trained_models")

# 修正文件名，确保与vehicleuser.py中生成的文件名匹配
vehicles_filepath = os.path.join(vehicles_folder, f"vehicles_time_{total_time}s_slot_{slot_len:.2f}s.pickle")
tasks_filepath = os.path.join(tasks_folder, f"tasks, {task_mode}, Amean={np.min(Amean_vec/1e6):.1f}-{np.max(Amean_vec/1e6):.1f} Mbps, (time={total_time}s, slot={slot_len:.2}s).pickle")

trained_model_filepath = os.path.join(models_folder, f"memoryTF2conv, train={total_time} by {trained_model_mode}.json")
trained_weights_filepath = os.path.join(models_folder, f"memoryTF2conv, train={total_time} by {trained_model_mode}.h5")

##### For saving data and figure
# CSI误差实验（含csi=0.00基线）统一路由到 IVsim/，文件夹名含 csi=X.XX，便于绘制 KPI-vs-CSI 对比图
if _cli_args.csi_var is not None:
    path_to_sim_folder = os.path.join(base_path, "IVsim")
    dir_name = "{opt_mode}, V={V:.1e}, Amean={A} Mbps ({task_mode}), csi={csi:.2f}, er={er:.2f}, act={action}, lr={lr:.0e}".format(
        opt_mode=selection_mode, V=Vlyapunov, A=Amean/1e6, task_mode=task_mode,
        csi=csi_error_variance, er=error_level, action=n_actions_fixed, lr=learning_rate)
elif selection_mode in ("ppo", "sac", "ddpg"):
    path_to_sim_folder = os.path.join(base_path, "Isim")
    dir_name = "{opt_mode}, V={V:.1e}, Amean={A} Mbps ({task_mode}), er={er:.2f}, act={action}, lr={lr:.0e}".format(
        opt_mode=selection_mode, V=Vlyapunov, A=Amean/1e6, task_mode=task_mode,
        er=error_level, action=n_actions_fixed, lr=learning_rate)
elif abs(error_level - 0.01) > 1e-6 and selection_mode not in ("ppo", "sac", "ddpg"):
    # IIIsim实验：通过改变er（预测误差）来评估鲁棒性，路由到 IVsim/ 使用er格式文件夹名
    path_to_sim_folder = os.path.join(base_path, "IVsim")
    dir_name = "{opt_mode}, V={V:.1e}, Amean={A} Mbps ({task_mode}), er={er:.2f}, act={action}, lr={lr:.0e}".format(
        opt_mode=selection_mode, V=Vlyapunov, A=Amean/1e6, task_mode=task_mode,
        er=error_level, action=n_actions_fixed, lr=learning_rate)
else:
    path_to_sim_folder = os.path.join(base_path, "IIsim")
    dir_name = "{opt_mode}, NUE={NUE}, CH={CH}, V=Vlyapunov, Amean={A} Mbps ({task_mode}), lr={lr:.0e}".format(
        opt_mode=selection_mode, NUE=num_vehicles, CH=limit_channel_EDGE, V=Vlyapunov, A=Amean/1e6, task_mode=task_mode, lr=learning_rate)

if output_root_override is not None:
    path_to_sim_folder = output_root_override

#dir_name = "{opt_mode}, V={V:.1e}, Amean={A} Mbps ({task_mode}), er={er:.2f}, act={action}, lr={lr:.0e}".format(
#        opt_mode=selection_mode, V=Vlyapunov, A=Amean/1e6, task_mode=task_mode, 
#        er=error_level, action=n_actions_fixed, lr=learning_rate)
if ablation_tag:
    safe_ablation_tag = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in ablation_tag)
    dir_name = f"{dir_name}, ablation={safe_ablation_tag}"
mypath = os.path.join(path_to_sim_folder, dir_name)
os.makedirs(mypath, exist_ok=True)

'''
--------------------------------------------------------------------------------
                        Parameters for experiments
--------------------------------------------------------------------------------
'''
# Episode设置
num_episodes = 2                # 实验重复次数
if cli_num_episodes is not None and cli_num_episodes > 0:
    num_episodes = int(cli_num_episodes)
save_each_episode = True          # 是否单独保存每个episode的数据
save_episode_figures = False      # 是否为每个episode生成图表
# 更详细的实验设置
experiment_name = f"{selection_mode}_Vlya{to_dB(Vlyapunov):.1f}dB"  # 实验名称，用于输出文件
# episode_random_seeds = None      # 可以指定每个episode使用的随机种子，None则自动生成
# 为了确保每个episode使用相同的、由全局random_seed控制的种子，并且兼容main.py对列表的期望：
episode_random_seeds = [random_seed + i*100 for i in range(num_episodes)]  # 默认给每个episode不同的种子
#episode_random_seeds = [random_seed] * num_episodes  # 如果需要所有episode使用相同的种子

# 停止条件设置
convergence_threshold = 0.05      # 收敛阈值(相对误差)
min_episodes = 3                  # 最少执行的episode数量
early_stop = False                # 是否启用早停（当结果稳定时提前结束实验），改为False以禁用早停
continue_after_convergence = True  # 即使达到收敛条件，仍然继续执行所有episodes

if _cli_args.convergence_threshold is not None:
    convergence_threshold = float(_cli_args.convergence_threshold)
if _cli_args.min_episodes is not None and _cli_args.min_episodes > 0:
    min_episodes = int(_cli_args.min_episodes)
if bool(getattr(_cli_args, 'early_stop', False)):
    early_stop = True
if bool(getattr(_cli_args, 'no_early_stop', False)):
    early_stop = False
if bool(getattr(_cli_args, 'continue_after_convergence', False)):
    continue_after_convergence = True
if bool(getattr(_cli_args, 'no_continue_after_convergence', False)):
    continue_after_convergence = False

# ================= 仿真数据处理与绘图工具 =================
import matplotlib.pyplot as plt
import pickle
import pandas as pd

def load_pickle_data(file_path):
    """通用pickle数据加载函数"""
    with open(file_path, 'rb') as f:
        return pickle.load(f)

def moving_average(arr, window=100):
    """滑动平均（用于平滑训练曲线）"""
    return pd.Series(arr).rolling(window, min_periods=1).mean().values

def plot_training_curve(curves, labels, xlabel='Episode', ylabel='Moving Avg Reward', title='Training Curve', out_path=None):
    """
    绘制多算法训练收敛曲线
    curves: list of np.array，每个算法的reward序列
    labels: list of str，对应算法名
    """
    plt.figure(figsize=(8, 5))
    for arr, label in zip(curves, labels):
        plt.plot(moving_average(arr), label=label, linewidth=2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    if out_path:
        plt.savefig(out_path, bbox_inches='tight')
    plt.show()

def plot_bar_with_error(x, means, stds, labels, xlabel, ylabel, title, out_path=None):
    """
    绘制带误差棒的柱状图（如扩展性分析）
    x: 横坐标（如车辆数）
    means, stds: shape=(n_algo, n_x)
    labels: 算法名
    """
    width = 0.18
    n = len(labels)
    plt.figure(figsize=(8, 5))
    for i in range(n):
        plt.bar([xi + i*width for xi in x], means[i], width, yerr=stds[i], label=labels[i])
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks([xi + width*(n-1)/2 for xi in x], x)
    plt.legend()
    plt.grid(True, axis='y', alpha=0.3)
    if out_path:
        plt.savefig(out_path, bbox_inches='tight')
    plt.show()

def plot_multi_curve(x, y_list, labels, xlabel, ylabel, title, out_path=None):
    """
    通用多曲线对比（如系统队列/能耗/鲁棒性等）
    x: 横坐标
    y_list: list of y序列
    labels: 曲线名
    """
    plt.figure(figsize=(8, 5))
    for y, label in zip(y_list, labels):
        plt.plot(x, y, label=label, linewidth=2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    if out_path:
        plt.savefig(out_path, bbox_inches='tight')
    plt.show()
