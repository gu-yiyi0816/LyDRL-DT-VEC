import os
import numpy as np
import matplotlib.pyplot as plt
import time as timer  
import random
try:
    import winsound  # Windows only: beep when a run finishes
except ImportError:
    winsound = None
import datetime
try:
    import tensorflow as tf
except ImportError:
    tf = None
from collections import defaultdict
from sklearn.exceptions import NotFittedError
from scipy.optimize import curve_fit

# Self-defined modules 
from utils import *                 # utility functions 
from system_paras import *          # System parameters 
from vehicleuser import * 
from server import *                # Load the class Sever
from arrival_task import *          # Load the class ArrivalTask
from memoryTF2conv import *
from rl_discrete_baselines import PPODiscreteAgent, SACDiscreteAgent, DDPGDiscreteAgent
from q_learning_agent import QLearning

MEMORY_DNN_MODES = ("learning",)
TRUE_BASELINE_MODES = ("ppo", "sac", "ddpg")
UNSUPPORTED_BASELINES = ()  # DDPG is now fully supported
DRL_SELECTION_MODES = MEMORY_DNN_MODES

# 添加路径检查和创建函数
def ensure_dir_exists(directory):
    """确保指定的目录存在，如果不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"创建目录: {directory}")


def build_per_episode_results_dir(results_dir):
    """返回保存每个 episode 全量结果的目录。"""
    return os.path.join(results_dir, "per_episode_results")


def build_per_episode_result_path(results_dir, episode_id):
    """返回单个 episode 结果文件路径。"""
    return os.path.join(
        build_per_episode_results_dir(results_dir),
        f"episode_{int(episode_id):04d}_results.pickle",
    )


def save_per_episode_result(results_dir, episode_results):
    """将单个 episode 的逐 slot 结果持久化到磁盘。"""
    per_episode_dir = build_per_episode_results_dir(results_dir)
    ensure_dir_exists(per_episode_dir)
    episode_path = build_per_episode_result_path(results_dir, episode_results['episode_id'])
    save_data(episode_results, episode_path)
    print(f"Episode {episode_results['episode_id']} 结果已保存到: {episode_path}")
    return episode_path

# 确保数据保存的目录都存在
ensure_dir_exists(mypath)
ensure_dir_exists(models_folder)
#ensure_dir_exists(vehicles_folder)
ensure_dir_exists(vehicles_folder)
ensure_dir_exists(tasks_folder)

# 打印路径信息进行确认
print(f"数据将保存到以下路径:")
print(f"- 主输出目录: {mypath}")
print(f"- 模型保存目录: {models_folder}")
print(f"- 车辆用户数据路径: {vehicles_filepath}")
print(f"- 任务数据路径: {tasks_filepath}")


def build_seeded_environment_paths(seed):
    seed = int(seed)
    return build_vehicle_filepath(seed=seed), build_task_filepath(seed=seed)


def ensure_environment_data(seed, overwrite=False):
    vehicle_path, task_path = build_seeded_environment_paths(seed)
    if overwrite or (not os.path.exists(task_path)):
        gen_tasks(seed=seed, filepath=task_path, overwrite=overwrite)
    if overwrite or (not os.path.exists(vehicle_path)):
        gen_vehicles(seed=seed, filepath=vehicle_path, overwrite=overwrite, save_plots=False)
    return vehicle_path, task_path


def resolve_environment_paths(seed=None, create_if_missing=False):
    effective_seed = int(random_seed if seed is None else seed)
    seeded_vehicle_path, seeded_task_path = build_seeded_environment_paths(effective_seed)

    if create_if_missing:
        return ensure_environment_data(effective_seed, overwrite=bool(new_task_generation))

    if os.path.exists(seeded_vehicle_path) and os.path.exists(seeded_task_path):
        return seeded_vehicle_path, seeded_task_path

    return vehicles_filepath, tasks_filepath


active_environment_seed = int(random_seed if 'random_seed' in globals() else 42)
active_vehicles_filepath, active_tasks_filepath = resolve_environment_paths(
    seed=active_environment_seed,
    create_if_missing=True,
)
print(f"- 当前环境seed: {active_environment_seed}")
print(f"- 当前车辆环境路径: {active_vehicles_filepath}")
print(f"- 当前任务环境路径: {active_tasks_filepath}")

# 设置随机种子函数中添加GPU相关设置
def set_random_seeds(seed_value=42):
    """设置所有随机数生成器的种子，确保实验可重复性"""
    np.random.seed(seed_value)
    random.seed(seed_value)
    
    # TensorFlow 2.x 的随机数设置
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    
    # 正确设置TensorFlow随机种子（若可用）
    if tf is not None:
        tf.random.set_seed(seed_value)
    
    # 设置PyTorch随机种子
    try:
        import torch
        torch.manual_seed(seed_value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed_value)
            torch.cuda.manual_seed_all(seed_value)  # 如果使用多个GPU
            
            # 使CUDA卷积操作具有确定性
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    
    print(f"Random seed set to: {seed_value}")
    
    return seed_value

# 设置随机种子，从system_paras.py中导入种子值（需要在system_paras.py中添加）
if 'random_seed' in globals():
    seed_value = set_random_seeds(random_seed)
else:
    seed_value = set_random_seeds(42)  # 默认种子值
# 添加安全缩放函数，确保缩放器已经被训练
def safe_scale_features(features, scaler, is_activated=True, scale_factors=None):
    """
    安全地对特征进行缩放，确保缩放器已被训练
    
    Args:
        features: 需要缩放的特征向量
        scaler: sklearn缩放器实例
        is_activated: 是否激活缩放器
        scale_factors: 如果缩放器未激活，使用这些因子进行手动缩放
        
    Returns:
        缩放后的特征向量
    """
    if not is_activated:
        # 使用手动缩放因子
        if scale_factors is None:
            return features
        else:
            return features * scale_factors
    
    # 使用sklearn缩放器
    try:
        # 尝试直接转换，如果缩放器未训练会引发NotFittedError
        return scaler.transform(features.reshape(1, -1))[0]
    except (NotFittedError, ValueError) as e:
        # 如果缩放器未训练或数据维度不匹配，先训练缩放器
        print(f"正在初始化缩放器: {e}")
        scaler.fit(features.reshape(1, -1))
        return scaler.transform(features.reshape(1, -1))[0]


def build_true_baseline_agent(selection_mode, action_dim):
    state_dim = num_vehicles * 6
    device = 'cuda' if globals().get('use_gpu', False) else 'cpu'
    matched_update_interval = max(1, training_interval)

    if selection_mode == "ppo":
        return PPODiscreteAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr=learning_rate,
            update_interval=matched_update_interval,
            update_epochs=max(1, epochs),
            minibatch_size=min(batch_size, 128),
            device=device,
        )
    if selection_mode == "sac":
        return SACDiscreteAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr=learning_rate,
            batch_size=min(batch_size, 128),
            replay_size=max(Memory * 10, 4096),
            update_interval=matched_update_interval,
            device=device,
        )
    if selection_mode == "ddpg":
        return DDPGDiscreteAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr_actor=learning_rate,
            lr_critic=learning_rate * 3,
            batch_size=min(batch_size, 128),
            replay_size=max(Memory * 10, 4096),
            update_interval=matched_update_interval,
            device=device,
        )
    raise ValueError(f"Unsupported true baseline mode: {selection_mode}")


def build_baseline_action_pool(full_action_list, requested_n_actions):
    total_actions = int(len(full_action_list))
    if total_actions <= 0:
        raise ValueError("Action pool is empty")

    target_actions = max(1, min(int(requested_n_actions), total_actions))
    if target_actions >= total_actions:
        return full_action_list.copy()

    chosen = np.linspace(0, total_actions - 1, num=target_actions, dtype=int)
    chosen = np.unique(chosen)
    if chosen.size < target_actions:
        remaining = [idx for idx in range(total_actions) if idx not in set(chosen.tolist())]
        chosen = np.concatenate((chosen, np.asarray(remaining[:target_actions - chosen.size], dtype=int)))
        chosen = np.sort(chosen)
    return full_action_list[chosen].copy()


def effective_virtual_queues(VQ_local, VQ_remote):
    """Return the virtual-queue signals visible to the controller."""
    if bool(globals().get('disable_virtual_queue_control', False)):
        return np.zeros_like(VQ_local), np.zeros_like(VQ_remote)
    return VQ_local, VQ_remote

'''
-----------------------------------------------------
Generate tasks and vehicles 
-----------------------------------------------------
''' 
### only generate tasks and vehicles if the files don't exist
if new_task_generation or (not os.path.exists(active_vehicles_filepath)) or (not os.path.exists(active_tasks_filepath)):
    active_vehicles_filepath, active_tasks_filepath = resolve_environment_paths(
        seed=active_environment_seed,
        create_if_missing=True,
    )


'''
-----------------------------------------------------
Initialize the neural network  
-----------------------------------------------------
'''
mem = MemoryDNN(net = [num_vehicles*kernal_size, 256, 128, num_vehicles*2],
                kernal_size = kernal_size,
                learning_rate = learning_rate,
                training_interval = training_interval,
                batch_size = batch_size,
                memory_size = Memory,
                loss_compute_interval=loss_compute_interval,
                epochs=epochs,
                use_gpu = globals().get('use_gpu', True)
                )

# 检查是否为 episode 汇总模式，如果是则跳过常规单次模拟
# 单 episode 消融也需要生成 average_results.pickle 供后续绘图汇总。
is_multi_episode_mode = 'num_episodes' in globals() and num_episodes >= 1 and __name__ == "__main__"
policy_inference_only = bool(globals().get('inference_only', False))
if policy_inference_only:
    print("[公平对比] 已启用统一推理模式：learning/ppo/sac/Q-learning 均不进行在线参数更新")

# 当不是多Episode模式时，才执行常规的单次模拟
if not is_multi_episode_mode and not bool(globals().get('skip_model_viz', False)):
    # PyTorch不支持直接绘制模型结构，这部分需要注释掉或替换
    # 可以使用torchviz或tensorwatch来可视化模型结构，但需要额外安装这些库
    try:
        from torchviz import make_dot
        
        # 生成一个示例输入
        dummy_input = torch.rand(1, int(mem.net[0]/mem.kernal_size[0]), mem.kernal_size[0]).to(mem.device)
        
        # 获取模型输出
        output = mem.model(dummy_input)
        
        # 创建计算图
        dot = make_dot(output, params=dict(mem.model.named_parameters()))
        
        # 保存图像到指定路径，而不是当前目录
        model_viz_path = os.path.join(mypath, "model_structure")
        dot.render(model_viz_path, format="png", cleanup=True)
        print(f"Model structure saved to: {model_viz_path}.png")
        
        # 显示文件是否存在的确认
        if os.path.exists(f"{model_viz_path}.png"):
            print(f"[OK] Confirmed: Model visualization file exists")
        else:
            print(f"[WARNING] Model visualization file was not found at expected location")
    except ImportError:
        print("torchviz library not installed. For visualization, please install: pip install torchviz")
    except Exception as e:
        print(f"Error visualizing model structure: {e}")

    # 打印模型摘要
    print("Model Structure Summary:")
    print(mem.model)
    total_params = sum(p.numel() for p in mem.model.parameters())
    print(f"Total parameters: {total_params}")

# 初始化Q-learning代理（如果选择了Q-learning模式）
q_agent = None
if selection_mode == "Q-learning":
    print("初始化Q-learning代理")
    
    # 先获取服务器实例以便生成动作空间
    server = Server(ncores=ncores)
    
    # 使用穷举搜索生成的所有可能动作
    m_list_bf = server.gen_actions_bf()
    
    # 根据系统参数调整Q-learning参数
    q_learning_params = {
        'learning_rate': learning_rate*2,  # 降低学习率，避免不稳定
        'discount_factor': 0.90,  # 降低折扣因子，更关注短期奖励
        'exploration_rate': 1.0,
        'exploration_decay': 0.9998,  # 更慢的探索衰减
        'min_exploration_rate': 0.1,  # 保持更高的最小探索率
        'lr_decay': 0.9999,  # 学习率衰减因子
        'min_learning_rate': 0.0005,
        'training_interval': training_interval,
        'batch_size': min(batch_size, 128),  # 减小批次大小，提升稳定性
        'memory_size': Memory,
        'target_update_freq': 100,  # 目标网络更新频率
        'use_target_network': True,  # 启用目标网络
        'gradient_clip': 1.0,  # 添加梯度剪裁
        'reward_scale': 0.01,  # 奖励缩放因子
        'prioritized_replay': True  # 启用优先级经验回放
    }
    
    q_agent = QLearning(
        state_dim=num_vehicles*6,  # 每个用户6个状态维度
        action_space=m_list_bf,  # 使用穷举搜索生成的所有可能动作
        **q_learning_params
    )
    
    # 加载预训练的Q表
    if 'load_memory' in globals() and load_memory:
        try:
            q_table_filepath = os.path.join(models_folder, f"q_table, train={total_time} by Q-learning.pickle")
            q_agent.load_q_table(q_table_filepath)
            print(f"成功加载Q表数据")
        except Exception as e:
            print(f"加载Q表时出错: {e}")
            print("将使用新的空Q表开始训练")

'''
-----------------------------------------------------
Load the neural network from json and h5 files   
-----------------------------------------------------
'''
# Load the trained model
if load_pretrained_model: 
    try:
        mem.load_model(trained_model_filepath, trained_weights_filepath)
        print("Loaded model from", trained_model_filepath, "and", trained_weights_filepath)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Will continue with newly initialized model")
    
if selection_mode in DRL_SELECTION_MODES and load_memory: 
    try:
        memory_filepath = os.path.join(models_folder, f"memory, train={total_time} by {trained_model_mode}.pickle")
        if os.path.exists(memory_filepath):
            data_load = load_data(memory_filepath)
            mem.memory = data_load['memory']
            # 从加载的数据中恢复正确的计数器值
            mem.memory_counter = min(data_load['memory_counter'], mem.memory_size)
            print(f"成功加载内存数据: {memory_filepath}")
            print(f"加载了 {mem.memory_counter} 条内存记录")
        else:
            print(f"警告: 内存文件不存在: {memory_filepath}")
            print(f"将使用新的空内存开始训练")
    except Exception as e:
        print(f"加载内存数据时出错: {e}")
        print(f"将使用新的空内存开始训练")

''' 
-----------------------------------------------------
Iterate over the MEC process 
-----------------------------------------------------
'''  
print("Sever selection mode: ", selection_mode)
mode_his = []       # store the offloading mode
k_idx_his = []      # store the index of optimal offloading actor
vehicles = load_data(active_vehicles_filepath)     # Load vehicles from a file 
tasks = load_data(active_tasks_filepath)
for idx, vehicle in enumerate(vehicles):
    vehicle.arrival_task = tasks.arrival_task[idx]
    vehicle.qlen_thres = qlen_thres_vehicle[idx]

if (not is_multi_episode_mode) and selection_mode in UNSUPPORTED_BASELINES:
    raise RuntimeError("当前代码已禁用非真实DDPG基线。请改用 --mode ppo 或 --mode sac。")
    
server = Server(ncores=ncores)                   # Initiate the MEC server 

### => generate all feasible actions for offloading decision using brute-force search  
m_list_bf = server.gen_actions_bf()                                     
if is_n_actions_fixed: 
    n_actions = n_actions_fixed      # number of actions generated by the CNN   
else: 
    n_actions = int(n_actions_scale*m_list_bf.shape[0])

baseline_agent = None
baseline_action_pool = None
if selection_mode in TRUE_BASELINE_MODES:
    baseline_action_pool = build_baseline_action_pool(m_list_bf, n_actions)
    baseline_agent = build_true_baseline_agent(selection_mode, len(baseline_action_pool))

# 只有在非多Episode模式下才执行常规单次模拟
if not is_multi_episode_mode:
    # 初始化数组来追踪到达率和服务率
    arrival_rates = np.zeros((num_vehicles, time_max))  # 任务到达率
    service_rates = np.zeros((num_vehicles, time_max))  # 任务处理率(本地+远程)
    system_stability_ratio = np.zeros(time_max)      # 系统稳定性比率(服务率/到达率)
    system_cost = np.zeros(time_max)                 # 每时隙李雅普诺夫系统代价
        
    t_start = timer.time()
    for t in range(0, time_max): 
        Qi_vec = np.array([vehicle.queue_length[t] for vehicle in vehicles])         # shape = (num_vehicles, )
        Li_vec = server.qlen[:, t].reshape(-1)                              # shape = (num_servers, )
        Hi_vec = np.array([vehicle.channel_gain[t] for vehicle in vehicles])         # shape = (num_servers, ), channel gain of the vehicle-EDGE link
        Hi_BS_vec = np.array([vehicle.channel_gain_BS[t] for vehicle in vehicles])   # shape = (num_servers, ), channel gain of the vehicle-macro BS link
        if 'csi_error_variance' in globals() and csi_error_variance > 0:
            csi_std = np.sqrt(csi_error_variance)
            noise_edge = np.random.normal(0.0, csi_std, size=Hi_vec.shape)
            noise_bs = np.random.normal(0.0, csi_std, size=Hi_BS_vec.shape)
            Hi_vec = np.maximum(Hi_vec * (1.0 + noise_edge), 1e-15)
            Hi_BS_vec = np.maximum(Hi_BS_vec * (1.0 + noise_bs), 1e-15)
        VQ_local = np.array([vehicle.vq_qlen_penalty[t] for vehicle in vehicles])    # shape = (num_vehicles, ) 
        VQ_remote = server.vq_qlen_penalty[:,t].reshape(-1)                 # shape = (num_vehicles, )
        VQ_local_ctrl, VQ_remote_ctrl = effective_virtual_queues(VQ_local, VQ_remote)
        
        # EDGE: solve optimization problem -> update qlen and energy consumption 
        fcpu_Edge_opt = server.opt_fcpu_Edge(Li_vec, VQ_remote_ctrl, t)
        
        #### 1) Actor module: generate a batch of actions 
        # scale the qlen and channel gain close to 1
        if is_training_model:
            if not isSklearnScalerActivated: 
                nn_input = np.vstack( (Hi_vec*CHFACT_EDGE, Hi_BS_vec*CHFACT_BS, Qi_vec*QLFACT, Li_vec*QLFACT, VQ_local_ctrl*QLFACT, VQ_remote_ctrl*QLFACT) ).transpose().flatten()  # like [h1, hBS1, Q1, L1, h2, hBS2, Q2, L2, ...]
                nn_input_scale = nn_input
            else:       #  isScalerActivated=True
                nn_input = np.vstack( (Hi_vec, Hi_BS_vec, Qi_vec, Li_vec, VQ_local_ctrl, VQ_remote_ctrl) ).transpose().flatten()  # like [h1, hBS1, Q1, L1, h2, Q2, L2, ...]
                if t <= training_interval: 
                    nn_input_scale = np.vstack( (Hi_vec*CHFACT_EDGE, Hi_BS_vec*CHFACT_BS, Qi_vec*QLFACT, Li_vec*QLFACT, VQ_local_ctrl*QLFACT, VQ_remote_ctrl*QLFACT) ).transpose().flatten()  # like [h1, hBS1, Q1, L1, h2, hBS2, Q2, L2, ...]
                else: 
                    nn_input_scale = safe_scale_features(nn_input, scaler, is_activated=isSklearnScalerActivated)            
        # generate a batch of feasible actions 
        ppo_logprob = None
        ppo_value = None
        if selection_mode in MEMORY_DNN_MODES:
            m_pred, m_list = mem.decode(nn_input_scale, n_actions, num_vehicles=num_vehicles)
        elif selection_mode in TRUE_BASELINE_MODES:
            deterministic = bool(policy_inference_only)
            if selection_mode == "ppo":
                action_idx, ppo_logprob, ppo_value = baseline_agent.select_action(nn_input_scale, deterministic=deterministic)
            elif selection_mode == "sac":
                action_idx, _ = baseline_agent.select_action(nn_input_scale, deterministic=deterministic)
            elif selection_mode == "ddpg":
                action_idx = baseline_agent.select_action(nn_input_scale, deterministic=deterministic)
            m_list = np.array([baseline_action_pool[action_idx]])
        elif selection_mode == "exhausted search":
            m_pred = mem.decode(nn_input_scale, n_actions, num_vehicles=num_vehicles)[0]  # get the prediction of the neural network
            m_list = m_list_bf.copy() # get all feasible actions from BF search 
        elif selection_mode == "random":
            m_idx = np.random.choice(len(m_list_bf))
            m_list = m_list_bf[m_idx].copy().reshape(1,-1)       # equivalent to m_list = np.expand_dims(m_list_bf[idx], axis=0)])
        elif selection_mode == "greedy (qlen)":
            m_list = server.assign_subchannel_greedy_qlen(Qi_vec, Li_vec, VQ_local_ctrl, VQ_remote_ctrl)
        elif selection_mode == 'greedy (chgain)':
            m_list = server.assign_subchannel_greedy_chgain(Hi_vec, Hi_BS_vec)
        elif selection_mode == "Q-learning":
            # Q-learning选择动作
            action_idx, m = q_agent.select_action(nn_input_scale, deterministic=policy_inference_only)
            m_list = np.array([m])  # 转换为包含一个动作的列表
        
    
        r_list = []         # all results of candidate offloading actions
        v_list = []         # the objective values of candidate offloading actions
        for m in m_list:
            ##### 2) Critic module: evaluate the offloading actions
            r_list.append(server.opt_task_offloading(Qi_vec, Li_vec, VQ_local_ctrl, VQ_remote_ctrl, Hi_vec, Hi_BS_vec, m[:num_vehicles], m[num_vehicles:]))  # return (fval, b_opt, pTx_vehicle)
            v_list.append(r_list[-1][0])
        
        idx_best = np.argmin(v_list)                # index of the best offloading action
        system_cost[t] = float(v_list[idx_best])
        k_idx_his.append(idx_best)                  # record the index of the smallest reward 
        alpha_opt = m_list[idx_best][:num_vehicles]    # optimal action for the bw allocation of vehicle-EDGE link (alpha)
        beta_opt = m_list[idx_best][num_vehicles:]     # optimal action for the bw allocation of vehicle-macro BS link (beta)
        offvol_Edge_opt = r_list[idx_best][1];       # optimal action for offloading decision for the EDGE link (b), given the bandwidth allocation (m)
        offvol_mbs_opt = r_list[idx_best][2];       # optimal action for offloading decision for the mBS link (b), given the bandwidth allocation (m)
        bw_alloc_Edge = r_list[idx_best][3]
        bw_alloc_mbs = r_list[idx_best][4]
        pTx_vehicle = r_list[idx_best][5]              # optimal pTx of vehicle, given the bandwidth allocation (m)
    
        ##### 3) Policy update module: update the policy
        if selection_mode in MEMORY_DNN_MODES and is_training_model and (not policy_inference_only):
            if 'nn_input' not in locals():
                nn_input = np.zeros_like(nn_input_scale)  # Initialize nn_input if undefined
            mem.encode(nn_input, m_list[idx_best], m_pred)  # remember the optimal action and learn if training interval have passed 

        if selection_mode in TRUE_BASELINE_MODES and (not policy_inference_only):
            reward = -float(v_list[idx_best])

            if t + 1 < time_max:
                next_Qi_vec = np.array([vehicle.queue_length[t+1] for vehicle in vehicles])
                next_Li_vec = server.qlen[:, t+1].reshape(-1)
                next_Hi_vec = np.array([vehicle.channel_gain[t+1] for vehicle in vehicles])
                next_Hi_BS_vec = np.array([vehicle.channel_gain_BS[t+1] for vehicle in vehicles])
                next_VQ_local = np.array([vehicle.vq_qlen_penalty[t+1] for vehicle in vehicles])
                next_VQ_remote = server.vq_qlen_penalty[:, t+1].reshape(-1)
                next_VQ_local_ctrl, next_VQ_remote_ctrl = effective_virtual_queues(next_VQ_local, next_VQ_remote)

                next_state_raw = np.vstack((next_Hi_vec, next_Hi_BS_vec, next_Qi_vec, next_Li_vec,
                                            next_VQ_local_ctrl, next_VQ_remote_ctrl)).transpose().flatten()
                if isSklearnScalerActivated:
                    next_state = safe_scale_features(next_state_raw, scaler, is_activated=True)
                else:
                    next_state = np.vstack((next_Hi_vec*CHFACT_EDGE, next_Hi_BS_vec*CHFACT_BS,
                                            next_Qi_vec*QLFACT, next_Li_vec*QLFACT,
                                            next_VQ_local_ctrl*QLFACT, next_VQ_remote_ctrl*QLFACT)).transpose().flatten()
            else:
                next_state = nn_input_scale

            done = (t == time_max - 1)
            if selection_mode == "ppo":
                baseline_agent.store(nn_input_scale, int(action_idx), float(ppo_logprob), float(ppo_value), reward, done)
                baseline_agent.update_if_needed(force=False)
            elif selection_mode == "sac":
                baseline_agent.store(nn_input_scale, int(action_idx), reward, next_state, done)
                baseline_agent.update_if_needed()
            elif selection_mode == "ddpg":
                baseline_agent.store(nn_input_scale, int(action_idx), reward, next_state, done)
                baseline_agent.update_if_needed()
    
        # Q-learning模式下，更新Q表时使用多元素奖励
        if selection_mode == "Q-learning" and (not policy_inference_only):
            # 计算多元素奖励：队列稳定性、能量消耗、任务完成率
            # 1. 负的目标函数值
            obj_reward = -v_list[idx_best]
            
            # 2. 队列稳定性奖励（队列长度越接近阈值越好）
            queue_penalty = 0
            for i in range(num_vehicles):
                # 本地队列惩罚
                if Qi_vec[i] > qlen_thres_vehicle[i]:
                    queue_penalty -= (Qi_vec[i] - qlen_thres_vehicle[i]) / qlen_thres_vehicle[i]
                # 远程队列惩罚
                if Li_vec[i] > qlen_thres_Edge[i]:
                    queue_penalty -= (Li_vec[i] - qlen_thres_Edge[i]) / qlen_thres_Edge[i]
            
            # 3. 能量消耗奖励
            energy_penalty = -np.sum(pTx_vehicle) * 0.01  # 发射功率惩罚
            
            # 4. 任务处理奖励
            task_reward = (np.sum(offvol_Edge_opt) + np.sum(offvol_mbs_opt)) * 0.001
            
            # 综合奖励
            reward = obj_reward * 0.6 + queue_penalty * 0.2 + energy_penalty * 0.1 + task_reward * 0.1
            
            # 获取下一个状态（下一时间槽）的状态向量
            if t+1 < time_max:
                next_Qi_vec = np.array([vehicle.queue_length[t+1] for vehicle in vehicles])
                next_Li_vec = server.qlen[:, t+1].reshape(-1)
                next_Hi_vec = np.array([vehicle.channel_gain[t+1] for vehicle in vehicles])
                next_Hi_BS_vec = np.array([vehicle.channel_gain_BS[t+1] for vehicle in vehicles])
                next_VQ_local = np.array([vehicle.vq_qlen_penalty[t+1] for vehicle in vehicles])
                next_VQ_remote = server.vq_qlen_penalty[:,t+1].reshape(-1)
                
                # 将所有特征叠加为一个向量
                next_state_raw = np.vstack((next_Hi_vec, next_Hi_BS_vec, next_Qi_vec, next_Li_vec, next_VQ_local, next_VQ_remote)).transpose().flatten()
                
                # 使用安全缩放函数处理特征缩放
                if isSklearnScalerActivated:
                    # 使用sklearn缩放器进行缩放，确保已训练
                    next_state = safe_scale_features(
                        next_state_raw, 
                        scaler, 
                        is_activated=True
                    )
                else:
                    # 使用手动缩放因子
                    scale_factors = np.hstack([
                        np.ones(num_vehicles) * CHFACT_EDGE,  # Hi_vec
                        np.ones(num_vehicles) * CHFACT_BS,   # Hi_BS_vec
                        np.ones(num_vehicles) * QLFACT,      # Qi_vec
                        np.ones(num_vehicles) * QLFACT,      # Li_vec
                        np.ones(num_vehicles) * QLFACT,      # VQ_local
                        np.ones(num_vehicles) * QLFACT       # VQ_remote
                    ])
                    next_state = next_state_raw * scale_factors
            else:
                # 如果是最后一个时间槽，则设置为当前状态
                next_state = nn_input_scale
            
            # 更新Q表
            q_agent.learn(nn_input_scale, action_idx, reward, next_state)
        
            # 定期打印Q-learning状态
            if verbose_log and t % max(1, progress_log_interval_slots) == 0:
                status = q_agent.get_status_report()
                print(f"\nQ-learning状态报告(t={t}):")
                print(f"状态数量: {status['states_count']}, 探索率: {status['exploration_rate']:.3f}, 学习率: {status['learning_rate']:.5f}")
                print(f"平均奖励: {status['avg_reward']:.3f}, 记忆大小: {status['memory_size']}/{status['memory_counter']}")
    
        mode_his.append(m_list[idx_best])
        
        # The EDGE: update states
        if t+1 < time_max:
            qlen = server.qlen[:,t] - fcpu_Edge_opt*slot_len/cycles_per_bit 
            server.qlen[:,t+1] = np.where( qlen >= 0, qlen, 0) + offvol_Edge_opt*alpha_opt  
            vqlen = server.vq_qlen_penalty[:,t] + scale_vq * (server.qlen[:,t+1] - qlen_thres_Edge)
            server.vq_qlen_penalty[:,t+1] = np.where( vqlen >= 0, vqlen, 0)   
        # server.pw_commun[time] = np.sum(cal_pTx_Edge(beta_vec=beta_opt, fc_vec=fcpu_Edge_opt, Hi_vec=Hi_vec)) # power -> do not count slot_len 
        # server.pw_comput[time] = server.ncores * kappa * (np.sum(fcpu_Edge_opt)/server.ncores)**3            # do not count slot_len, tasks are equally shared by all cores  
        server.pw_comput[t] =  kappa * np.sum(fcpu_Edge_opt**3)            
        
        # Vehicles: offload tasks to MEC server(s) following instructions given by the EDGE 
        for id, vehicle in enumerate(vehicles): 
            vehicle.tasks_offloaded_to_server[t] = offvol_Edge_opt[id] + offvol_mbs_opt[id]
            vehicle.power_transmit[t] = pTx_vehicle[id] 
        
            # Optimization for local computation at the vehicle side 
            tasks_backlog = vehicle.queue_length[t] - vehicle.tasks_offloaded_to_server[t]
            assert tasks_backlog+1 >= 0, "Error: tasks_backlog < 0" 
            tasks_backlog = np.where(tasks_backlog > 0, tasks_backlog, 0) 
            fcpu_local, pw_local, task_local = vehicle.opt_fcpu_local(t, tasks_backlog, VQ_local_ctrl[id])           
        
            vehicle.cpu_frequency[t] = fcpu_local 
            vehicle.power_local_computation[t] = pw_local         
            vehicle.tasks_computed_locally[t] = task_local   
            vehicle.update_queue(t)    # update vehicle.queue_length[t+1] and vehicle.vq_qlen_penalty[t+1]
            vehicle.update_power(t)    # update vehicle.pw_total[t]
    
    
        # 计算当前时隙的到达率-服务率稳定性比率
        for id, vehicle in enumerate(vehicles):
            arrival_rates[id, t] = vehicle.arrival_task[t]
            service_rates[id, t] = vehicle.tasks_computed_locally[t] + vehicle.tasks_offloaded_to_server[t]
    
        # 计算系统整体的稳定性比率(>1表示系统稳定)
        total_arrival = np.sum(arrival_rates[:, t])
        total_service = np.sum(service_rates[:, t])
        system_stability_ratio[t] = total_service / total_arrival if total_arrival > 0 else float('inf')
    
        # Calculate moving-average of the system energy consumption   
        energy_sys_tmp = 0 
        rolling_interval_e = 300      
        if t < rolling_interval_e: 
            t0 = 0
        else: 
            t0 = t - rolling_interval_e

        # 安全计算能量平均值，避免NaN
        for id, vehicle in enumerate(vehicles):
            # 只在有有效数据时计算平均值
            if t > t0:  # 确保有数据可计算
                vehicle_energy_avg = np.mean(vehicle.pw_total[t0:t]) if t0 < t else 0
                energy_sys_tmp = energy_sys_tmp + psi_vehicle[id] * vehicle_energy_avg

        # 同样安全计算EDGE能量
        if t > t0:
            Edge_energy_avg = np.mean(server.pw_comput[t0:t]) if t0 < t else 0
            energy_sys_tmp = energy_sys_tmp + psi_Edge * Edge_energy_avg
    
        # For tracking 
        np.set_printoptions(precision=3) 
        scale_qlen = 1e6 
        if verbose_log and (t % max(1, progress_log_interval_slots) == 0 or t == time_max-1):
            train_loss_his = []
            test_loss_his = []
            if selection_mode in MEMORY_DNN_MODES:
                train_loss_his = list(mem.cost_his)
                test_loss_his = list(mem.test_cost_his)
            elif selection_mode in TRUE_BASELINE_MODES and baseline_agent is not None:
                train_loss_his = list(getattr(baseline_agent, 'loss_history', []))
                test_loss_his = list(getattr(baseline_agent, 'value_loss_history', []))

            if is_training_model and t >= training_interval and len(train_loss_his) > 0 and len(test_loss_his) > 0:
                print("\ntime = {x}/{tmax:.0f} \ttrain loss = {y:.2f} \ttest loss = {z:.2f} \tenergy({w}) = {e:.0f} mW".format(
                    x=t, tmax=num_slots,  
                    y=train_loss_his[-1] if train_loss_his else 0,
                    z=test_loss_his[-1] if test_loss_his else 0,
                    w=rolling_interval_e, 
                    e=energy_sys_tmp/1e-3 if not np.isnan(energy_sys_tmp) else 0 ))
            else: 
                print("\ntime = {}".format(t))
            print('qlen_vehicle =\t', Qi_vec/scale_qlen, 'Mb', ', average=', np.mean(Qi_vec/scale_qlen), ' Mb,', f"thres={np.mean(qlen_thres_vehicle)/scale_qlen} Mb")
            print('qlen_Edge = \t', Li_vec/scale_qlen, 'Mb', ', average=', np.mean(Li_vec/scale_qlen), ' Mb,', f"thres={np.mean(qlen_thres_Edge)/scale_qlen} Mb")
            print('vqlen (local) = ', VQ_local/scale_qlen)
            print('vqlen (remote) = ', VQ_remote/scale_qlen)
                
        if test_mode and t % max(1, progress_log_interval_slots) == 0:    
            # print(f'\ntime = {t*slot_len}/{total_time}s, Vlya =', "{:.1e}".format(Vlyapunov), ', Amean = ', f"{Amean/scale_qlen} Mbps" )
            print(f'\ntime = {t}/{int(num_slots)}, Vlya =', "{:.1e}".format(Vlyapunov), ', Amean = ', f"{Amean/scale_qlen} Mbps")
            print("\tenergy(UTD) = {e:.0f} mW".format(e=energy_sys_tmp/1e-3 ))
            print('qlen_vehicle =\t', Qi_vec/scale_qlen, 'Mb', ', average=', np.mean(Qi_vec/scale_qlen), ' Mb,', f"thres={np.mean(qlen_thres_vehicle)/scale_qlen} Mb")
            print('qlen_Edge = \t', Li_vec/scale_qlen, 'Mb', ', average=', np.mean(Li_vec/scale_qlen), ' Mb,', f"thres={np.mean(qlen_thres_Edge)/scale_qlen} Mb")
            print('vqlen (local) = \t', VQ_local/scale_qlen)
            print('vqlen (remote) = \t', VQ_remote/scale_qlen)
            task_local = np.array([vehicle.tasks_computed_locally[t] for vehicle in vehicles])
            print('tasks offloaded to Edge =\t', offvol_Edge_opt/scale_qlen, 'Mb,', 'sum = ', np.around(np.sum(offvol_Edge_opt/scale_qlen), decimals=3), 'Mb')
            print('tasks offloaded to mbs =\t', offvol_mbs_opt/scale_qlen, 'Mb,', 'sum = ', np.around(np.sum(offvol_mbs_opt/scale_qlen), decimals=3), 'Mb')
            print('tasks c.locally =\t', task_local/scale_qlen, 'Mb,', 'sum = ', np.around(np.sum(task_local/scale_qlen), decimals=3), 'Mb')
            task_remote = fcpu_Edge_opt*slot_len/cycles_per_bit
            print('tasks c.remotely =\t', task_remote/scale_qlen, 'Mb,', 'sum = ', np.around(np.sum(task_remote/scale_qlen), decimals=3), 'Mb')
            task_arrival = np.array([vehicle.arrival_task[t] for vehicle in vehicles])
            print('task arrival =\t', task_arrival/scale_qlen, 'Mb,', 'sum = ', np.around(np.sum(task_arrival/scale_qlen), decimals=3), 'Mb')
            
            print('Hi (EDGE)=\t', Hi_vec, 'dB')
            print('Hi (BS) =\t', Hi_BS_vec, 'dB')
            print('alpha (EDGE) = \t', m_list[k_idx_his[-1]][:num_vehicles], ', sum=', np.sum(m_list[k_idx_his[-1]][:num_vehicles]))
            print('beta (BS) = \t', m_list[k_idx_his[-1]][num_vehicles:], ', sum=', np.sum(m_list[k_idx_his[-1]][num_vehicles:]))
            print('bw_alloc_Edge=\t', bw_alloc_Edge, 'sum=', np.sum(bw_alloc_Edge))
            print('bw_alloc_mbs=\t', bw_alloc_mbs, 'sum=', np.sum(bw_alloc_mbs))
            fcpu_vehicle = np.array([vehicle.cpu_frequency[t] for vehicle in vehicles])
            print('fcpu_vehicle =\t', fcpu_vehicle/1e9, 'GHz', ', sum=', np.around(np.sum(fcpu_vehicle/1e9), decimals=3), 'GHz')
            print('fcpu_Edge = \t', fcpu_Edge_opt/1e9, 'GHz', ', sum=', np.around(np.sum(fcpu_Edge_opt/1e9), decimals=3), 'GHz')
            
            pw_commun_vehicle = np.round([vehicle.power_transmit[t]/1e-3 for vehicle in vehicles])
            pw_comput_vehicle = np.round([vehicle.power_local_computation[t]/1e-3 for vehicle in vehicles])
            print('pw_vehicle(commun) = \t', pw_commun_vehicle, 'mW,', 'sum =', np.sum(pw_commun_vehicle), 'mW', ', avg=', np.mean(pw_commun_vehicle), 'mW')
            print('pw_vehicle(comput) = \t', pw_comput_vehicle, 'mW,', 'sum = ', np.sum(pw_comput_vehicle), 'mW', ', avg=', np.mean(pw_comput_vehicle), 'mW')
            pw_server = kappa * fcpu_Edge_opt**3
            print('pw_Edge(comput) = \t', pw_server/1e-3 , 'mW,', 'sum =', np.round(np.sum(pw_server)/1e-3), 'mW')
            assert np.all(task_local + offvol_Edge_opt + offvol_mbs_opt <= Qi_vec+1), "Error: task_local + task_offload > Qi_vec"
            assert np.all(task_remote <= Li_vec+1), "Error: task_remote > Li_vec"
            print('\n')

    # 常规单次模拟完成后的代码
    run_time=timer.time()-t_start
    print("\n\nSimulation finished.")
    print("Simulation time = {t:.2f}s".format(t=run_time))

    if hasattr(mem, 'device') and mem.device.type == 'cuda':
        print(f"GPU内存使用情况:")
        print(f" - 已分配: {torch.cuda.memory_allocated(0)/1024**2:.1f} MB")
        print(f" - 已缓存: {torch.cuda.memory_reserved(0)/1024**2:.1f} MB")

    ''' 
    -----------------------------------------------------
    Calculate KPIs and plot figures for each vehicle
    -----------------------------------------------------
    '''  

    # Plot training loss
    train_loss_his = []
    test_loss_his = []
    if selection_mode in MEMORY_DNN_MODES:
        train_loss_his = list(mem.cost_his)
        test_loss_his = list(mem.test_cost_his)
    elif selection_mode in TRUE_BASELINE_MODES and baseline_agent is not None:
        train_loss_his = list(getattr(baseline_agent, 'loss_history', []))
        test_loss_his = list(getattr(baseline_agent, 'value_loss_history', []))

    if (not skip_plots) and len(train_loss_his) > 0:
        fig = plt.figure()
        x_train = np.arange(len(train_loss_his)) * training_interval
        plt.plot(x_train, train_loss_his, '-b', label='Train Loss')
        if len(test_loss_his) > 0:
            x_test = np.arange(len(test_loss_his)) * training_interval
            plt.plot(x_test, test_loss_his, '-r', label='Test Loss')
        plt.ylabel('Loss')
        plt.xlabel('Time')
        plt.grid(True) 
        plt.legend()
        plt.title(selection_mode)
        plt.savefig(mypath + f'/train_loss.png')
        plt.close(fig)


    # 在训练结束时保存Q表数据
    if selection_mode == "Q-learning":
        q_table_filepath = os.path.join(models_folder, f"q_table, train={total_time} by Q-learning.pickle")
        q_agent.save_q_table(q_table_filepath)
        
        # 绘制Q-learning损失和奖励曲线
        if not skip_plots:
            plt.figure(figsize=(12, 6))
        
            # 损失曲线 - 确保有数据再绘图
            if len(q_agent.cost_his) > 0:
                plt.subplot(1, 2, 1)
                plt.plot(np.arange(len(q_agent.cost_his))*q_agent.training_interval, q_agent.cost_his, '-b', label='Training Loss')
                if len(q_agent.test_cost_his) > 0:
                    plt.plot(np.arange(len(q_agent.test_cost_his))*(q_agent.training_interval*5), 
                             q_agent.test_cost_his, '-r', label='Test Loss')
                plt.ylabel('Loss')
                plt.xlabel('Time')
                plt.grid(True) 
                plt.legend()
                plt.title("Q-learning Loss")
            # 奖励曲线 - 同样确保有数据
            if hasattr(q_agent, 'rewards_history') and len(q_agent.rewards_history) > 0:
                plt.subplot(1, 2, 1 if len(q_agent.cost_his) == 0 else 2)
                window_size = min(500, len(q_agent.rewards_history))
                if window_size > 0:
                    rewards = np.array(q_agent.rewards_history)
                    rewards_smoothed = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
                    plt.plot(rewards_smoothed, '-g', label='Smoothed Rewards')
                    plt.ylabel('Reward Value')
                    plt.xlabel('Training Steps')
                    plt.grid(True)
                    plt.legend()
                    plt.title("Q-learning Rewards")
            
            plt.tight_layout()
            plt.savefig(mypath + f'/q_learning_performance.png')
            plt.close()
        
        # 额外保存Q-learning的性能分析数据
        q_learning_data = {
            'cost_history': q_agent.cost_his,
            'test_cost_history': q_agent.test_cost_his,
            'average_reward': q_agent.avg_reward,
            'states_count': len(q_agent.q_table),
            'final_exploration_rate': q_agent.exploration_rate,
            'final_learning_rate': q_agent.learning_rate
        }
        save_data(q_learning_data, os.path.join(mypath, "q_learning_analytics.pickle"))
        print(f"Q-learning分析数据已保存")

    if not skip_plots:
        for id, vehicle in enumerate(vehicles):
            Qi = vehicle.queue_length
            Ai = vehicle.arrival_task
            task_local = vehicle.tasks_computed_locally            # tasks computed locally 
            task_offload = vehicle.tasks_offloaded_to_server       # tasks offloaded to server 

            fig = plt.figure()
            plt.plot(export_moving_average(Qi/1e3),label="qlen (local)")
            plt.plot(export_moving_average(Ai/1e3),label="arrival tasks")
            plt.plot(export_moving_average(task_local/1e3),label='local tasks')
            plt.plot(export_moving_average(task_offload/1e3),label='offloaded tasks')  
            plt.plot(export_moving_average(server.qlen[id,:]/1e3), label='qlen (remote)') 
            plt.plot(export_moving_average(vehicle.vq_qlen_penalty/1e3), label="vqlen (local)")
            plt.plot(export_moving_average(server.vq_qlen_penalty[id,:]/1e3), label="vqlen (remote)")
            plt.legend()
            plt.grid(True)
            plt.xlabel("time")
            plt.ylabel("stats (in kbits)")
            plt.xticks(np.arange(0,time_max,step=time_max/10,dtype=int))
            plt.title(selection_mode)
            plt.savefig(mypath + f'/vehicle{id}.png')
            plt.close(fig)

    # 在训练结束时保存内存数据
    if selection_mode in MEMORY_DNN_MODES:
        memory_filepath = os.path.join(models_folder, f"memory, train={total_time} by {trained_model_mode}.pickle")
        mem.save_memory(memory_filepath) 

    ''' 
    -----------------------------------------------------
    Exporting simulation results to files 
    and plot figures of moving averages of KPIs 
    -----------------------------------------------------
    '''  
    moving_window_size = 500

    ##### Saving data
    save_data(vehicles, os.path.join(mypath, "vehicles.pickle"))
    save_data(server, os.path.join(mypath, "server.pickle"))
    print('Saved figures and data of each vehicle.')  

    ##### Save the DNN model
    if selection_mode in MEMORY_DNN_MODES:
        # 确保保存模型的目录存在
        ensure_dir_exists(models_folder)
        
        model_save_path = os.path.join(models_folder, f"memoryTF2conv, train={total_time} by {selection_mode}.json")
        weights_save_path = os.path.join(models_folder, f"memoryTF2conv, train={total_time} by {selection_mode}.pt")
        
        mem.save_model(model_save_path, weights_save_path)
        
        # export the memory 
        memory_save_path = os.path.join(mypath, "memory.pickle")
        data = {'memory': mem.memory}
        save_data(data, memory_save_path)
        print(f"保存训练记忆到: {memory_save_path}")

    # Plot moving averages of KPIs
    Qlen_vehicles = np.array([vehicle.queue_length for vehicle in vehicles]).reshape(num_vehicles,-1)  # shape = (num_uer, time_max)
    Qlen_Edge = server.qlen.reshape(num_vehicles,-1) # shape = (num_uer, time_max)
    Energy_vehicles = np.array([vehicle.pw_total for vehicle in vehicles]).reshape(num_vehicles,-1)  # shape = (num_uer, time_max)
    Energy_Edge = (server.pw_commun + server.pw_comput) # shape = (time_max,)
    Energy_sys = np.sum(psi_vehicle.reshape(num_vehicles,1)*Energy_vehicles, axis=0) + psi_Edge*Energy_Edge # shape = (time_max,)
    vqlen_local = np.array([vehicle.vq_qlen_penalty for vehicle in vehicles]).reshape(num_vehicles,-1)  # shape = (num_uer, time_max)
    vqlen_remote = server.vq_qlen_penalty.reshape(num_vehicles,-1) # shape = (num_uer, time_max)
    if not skip_plots:
        plot_moving_average(np.mean(Qlen_vehicles, axis=0)/1e3, rolling_intv=moving_window_size, ylabel='Average Data Queue of Vehicles, Qi (kbits)', filepath=mypath, title=selection_mode)
        plot_moving_average(np.mean(Qlen_Edge, axis=0)/1e3, rolling_intv=moving_window_size, ylabel='Average Data Queue of EDGE, Li (kbits)', filepath=mypath, title=selection_mode)
        plot_moving_average(np.mean(Energy_vehicles, axis=0)/1e-3, rolling_intv=moving_window_size, ylabel='Average Energy Consumption of Vehicles, Ei (mW)', filepath=mypath, title=selection_mode)
        plot_moving_average(Energy_Edge/1e-3, rolling_intv=moving_window_size, ylabel='Average Energy Consumption of EDGE, EEdge (mW)', filepath=mypath, title=selection_mode)
        plot_moving_average(Energy_sys/1e-3, rolling_intv=moving_window_size, ylabel='Average Energy Consumption of System (Weighted Sum), Esys (mW)', filepath=mypath, title=selection_mode)
        plot_moving_average(np.mean(vqlen_local, axis=0)/1e3, rolling_intv=moving_window_size, ylabel='Average VQlen of Vehicles, vqlen_local (kbits)', filepath=mypath, title=selection_mode)
        plot_moving_average(np.mean(vqlen_remote, axis=0)/1e3, rolling_intv=moving_window_size, ylabel='Average VQlen of EDGE, vqlen_remote (kbits)', filepath=mypath, title=selection_mode)
        print('Plotted figures of moving averages of KPIs.')
        # 绘制系统稳定性比率图表
        plot_moving_average(system_stability_ratio, rolling_intv=moving_window_size, 
                           ylabel='System Stability Ratio (Service Rate_Arrival Rate)', 
                           filepath=mypath, title=selection_mode)

        # 绘制收敛区间放大图
        if time_max > moving_window_size * 2:
            # 仅展示后半部分数据
            start_idx = time_max // 2
            plot_moving_average(system_stability_ratio[start_idx:], rolling_intv=moving_window_size, 
                               ylabel='System Stability Ratio (Later Half)', 
                               filepath=mypath, title=selection_mode)
        
    # Export moving averages of KPIs to a pickle file 
    data = {'Qlen_vehicles (Mb)': Qlen_vehicles/1e6, 
            'Qlen_Edge (Mb)': Qlen_Edge/1e6, 
            'Energy_vehicles (mW)': Energy_vehicles/1e-3, 
            'Energy_Edge (mW)': (Energy_Edge/1e-3).reshape(1,-1), 
            'Energy_sys (mW)': (Energy_sys/1e-3).reshape(1,-1),
            'System_cost': system_cost.reshape(1,-1),
            'VQlen_local (Mb)': vqlen_local/1e6,
            'VQlen_remote (Mb)': vqlen_remote/1e6,
            'Arrival_rates (Mb)': arrival_rates/1e6,
            'Service_rates (Mb)': service_rates/1e6,
            'Stability_ratio': system_stability_ratio.reshape(1,-1)
            }
    save_data(data, os.path.join(mypath, "{x}.pickle".format(x=dir_name)))
    print(f'Exported moving averages of KPI to a pickle file')


    # Export system parameters to a text file (metadata) 
    metadata={
        "num of slots": int(num_slots), 
        "slot duration (s)": slot_len,
        "num of vehicles" : num_vehicles, 
        "bandwidth (MHz)" : bw_uplink/1e6, 
        "limit channel of EDGE": limit_channel_EDGE, 
        "limit channel of mBS": limit_channel_BS, 
        "Arrival rate (Mbps)": Amean/1e6, 
        "task model": task_mode,
        "fcpu_max of vehicle (GHz)": fcpu_max/1e9,
        "fcpu_max of one core of EDGE (GHz)": fcpu_core_Edge_max/1e9, 
        "Vlya (dB)": to_dB(Vlyapunov),
        "psi_Edge": psi_Edge, 
        "psi_vehicle": psi_vehicle, 
        "qthres for vehicle (kb)": qlen_thres_vehicle/1e3, 
        "qthres for Edge (kb)": qlen_thres_Edge/1e3, 
        "learning rate": learning_rate, 
        "num of actions": n_actions,
        "training interval": training_interval,
        "memory size": Memory, 
        "batch size": batch_size, 
        "std_var for generating actions": stdvar_gen_action, 
        "server selection mode" : selection_mode, 
        "dual connectivity": dual_connectivity, # True/False  
        "runtime (sec)": run_time   # simulation time in seconds 
    }

    with open(os.path.join(mypath, "system_parameters.txt"), 'w') as f: 
        for key, value in metadata.items(): 
            f.write('%s: %s\n' % (key, value)) 
            

    print(f'Exported meta data to a txt file.')

    print(f'Folder path: "{mypath}"')

    print('程序执行完成！')
    if verbose_log:
        if winsound is not None: winsound.Beep(1000, 1000)  # 1000Hz的声音持续1000毫秒(1秒)

# run_episode 负责构造并返回单个 episode 的全量逐 slot 结果
def run_episode(episode_id, seed=None):
    """
    运行单个训练/测试episode
    
    参数:
    episode_id: episode的ID
    seed: 随机种子
    
    返回:
    episode_results: 包含该episode所有结果的字典
    """
    print(f"\n{'='*20} 开始执行 Episode {episode_id} {'='*20}")
    policy_inference_only = bool(globals().get('inference_only', False))
    
    # 设置随机种子
    if seed is not None:
        set_random_seeds(seed)
        print(f"Episode {episode_id} 使用随机种子: {seed}")
    else:
        # 为每个episode使用不同的随机种子
        seed_value = random_seed + episode_id if 'random_seed' in globals() else episode_id
        set_random_seeds(seed_value)
        print(f"Episode {episode_id} 使用随机种子: {seed_value}")
    
    # 初始化神经网络（仅MemoryDNN模式使用）
    mem = None
    if selection_mode in MEMORY_DNN_MODES or selection_mode == "exhausted search":
        mem = MemoryDNN(net = [num_vehicles*kernal_size, 256, 128, num_vehicles*2],
                        kernal_size = kernal_size,
                        learning_rate = learning_rate,
                        training_interval = training_interval,
                        batch_size = batch_size,
                        memory_size = Memory,
                        loss_compute_interval=loss_compute_interval,
                        epochs=epochs,
                        use_gpu = globals().get('use_gpu', True)
                        )

    # 初始化真实基线智能体
    baseline_agent = None
    
    # 模型可视化 (仅在第一个episode执行)
    if episode_id == 0 and mem is not None and not bool(globals().get('skip_model_viz', False)):
        try:
            from torchviz import make_dot
            dummy_input = torch.rand(1, int(mem.net[0]/mem.kernal_size[0]), mem.kernal_size[0]).to(mem.device)
            output = mem.model(dummy_input)
            dot = make_dot(output, params=dict(mem.model.named_parameters()))
            dot.render("model_structure", format="png")
            print("模型结构已保存为 model_structure.png")
        except Exception as e:
            print(f"可视化模型结构时出错: {e}")

        # 打印模型摘要
        print("模型结构摘要:")
        print(mem.model)
        total_params = sum(p.numel() for p in mem.model.parameters())
        print(f"总参数数量: {total_params}")
    
    # 加载预训练模型
    if load_pretrained_model and mem is not None:
        try:
            mem.load_model(trained_model_filepath, trained_weights_filepath)
            print(f"已加载预训练模型: {trained_model_filepath}")
        except Exception as e:
            print(f"加载模型失败: {e}")
    
    # 加载内存数据
    if selection_mode in MEMORY_DNN_MODES and load_memory and mem is not None:
        try:
            memory_filepath = os.path.join(models_folder, f"memory, train={total_time} by {trained_model_mode}.pickle")
            if os.path.exists(memory_filepath):
                data_load = load_data(memory_filepath)
                mem.memory = data_load['memory']
                mem.memory_counter = min(data_load['memory_counter'], mem.memory_size)
                print(f"已加载内存数据，共 {mem.memory_counter} 条记录")
        except Exception as e:
            print(f"加载内存数据失败: {e}")
    
    # 初始化Q-learning代理(如果需要)
    q_agent = None
    if selection_mode == "Q-learning":
        print("初始化Q-learning代理")
        server_init = Server(ncores=ncores)
        m_list_bf = server_init.gen_actions_bf()
        
        q_learning_params = {
            'learning_rate': learning_rate*2,
            'discount_factor': 0.90,
            'exploration_rate': 1.0,
            'exploration_decay': 0.9998,
            'min_exploration_rate': 0.1,
            'lr_decay': 0.9999,
            'min_learning_rate': 0.0005,
            'training_interval': training_interval,
            'batch_size': min(batch_size, 128),
            'memory_size': Memory,
            'target_update_freq': 100,
            'use_target_network': True,
            'gradient_clip': 1.0,
            'reward_scale': 0.01,
            'prioritized_replay': True
        }
        if policy_inference_only:
            q_learning_params['exploration_rate'] = 0.0
            q_learning_params['min_exploration_rate'] = 0.0
            q_learning_params['exploration_decay'] = 1.0
        
        q_agent = QLearning(
            state_dim=num_vehicles*6,
            action_space=m_list_bf,
            **q_learning_params
        )
        
        if load_memory:
            try:
                q_table_filepath = os.path.join(models_folder, f"q_table, train={total_time} by Q-learning.pickle")
                q_agent.load_q_table(q_table_filepath)
                print("已加载Q表数据")
            except Exception as e:
                print(f"加载Q表失败: {e}")

    if selection_mode in TRUE_BASELINE_MODES:
        action_dim = len(m_list_bf) if 'm_list_bf' in locals() else None
        if action_dim is None:
            server_init = Server(ncores=ncores)
            action_dim = len(server_init.gen_actions_bf())
        baseline_agent = build_true_baseline_agent(selection_mode, action_dim)
    
    baseline_action_pool = None

    # 加载用户和任务数据
    print("加载用户和任务数据...")
    episode_vehicle_path, episode_task_path = resolve_environment_paths(seed=seed, create_if_missing=True)
    print(f"Episode {episode_id} 环境文件: vehicles={episode_vehicle_path}, tasks={episode_task_path}")
    vehicles = load_data(episode_vehicle_path)
    tasks = load_data(episode_task_path)
    
    for idx, vehicle in enumerate(vehicles):
        vehicle.arrival_task = tasks.arrival_task[idx]
        vehicle.qlen_thres = qlen_thres_vehicle[idx]
    
    # 初始化服务器
    server = Server(ncores=ncores)
    
    # 生成所有可行动作
    m_list_bf = server.gen_actions_bf()
    if is_n_actions_fixed:
        n_actions = n_actions_fixed
    else:
        n_actions = int(n_actions_scale*m_list_bf.shape[0])

    if selection_mode in TRUE_BASELINE_MODES:
        baseline_action_pool = build_baseline_action_pool(m_list_bf, n_actions)
        baseline_agent = build_true_baseline_agent(selection_mode, len(baseline_action_pool))
    
    # 初始化性能指标追踪数组
    arrival_rates = np.zeros((num_vehicles, time_max))
    service_rates = np.zeros((num_vehicles, time_max))
    system_stability_ratio = np.zeros(time_max)
    system_cost = np.zeros(time_max)
    mode_his = []
    k_idx_his = []
    
    # 开始仿真
    print(f"开始Episode {episode_id}的仿真循环 ({time_max} 个时间槽)...")
    t_start = timer.time()
    
    for t in range(0, time_max):
        # 获取当前状态
        Qi_vec = np.array([vehicle.queue_length[t] for vehicle in vehicles])
        Li_vec = server.qlen[:, t].reshape(-1)
        Hi_vec = np.array([vehicle.channel_gain[t] for vehicle in vehicles])
        Hi_BS_vec = np.array([vehicle.channel_gain_BS[t] for vehicle in vehicles])
        if 'csi_error_variance' in globals() and csi_error_variance > 0:
            csi_std = np.sqrt(csi_error_variance)
            noise_edge = np.random.normal(0.0, csi_std, size=Hi_vec.shape)
            noise_bs = np.random.normal(0.0, csi_std, size=Hi_BS_vec.shape)
            Hi_vec = np.maximum(Hi_vec * (1.0 + noise_edge), 1e-15)
            Hi_BS_vec = np.maximum(Hi_BS_vec * (1.0 + noise_bs), 1e-15)
        VQ_local = np.array([vehicle.vq_qlen_penalty[t] for vehicle in vehicles])
        VQ_remote = server.vq_qlen_penalty[:,t].reshape(-1)
        VQ_local_ctrl, VQ_remote_ctrl = effective_virtual_queues(VQ_local, VQ_remote)
        
        # 为计算服务器优化CPU频率
        fcpu_Edge_opt = server.opt_fcpu_Edge(Li_vec, VQ_remote_ctrl, t)
        
        # 生成和处理状态输入
        if is_training_model:
            if isSklearnScalerActivated: 
                nn_input = np.vstack((Hi_vec, Hi_BS_vec, Qi_vec, Li_vec, VQ_local_ctrl, VQ_remote_ctrl)).transpose().flatten() 
                if t <= training_interval:
                    nn_input_scale = np.vstack((Hi_vec*CHFACT_EDGE, Hi_BS_vec*CHFACT_BS, 
                                             Qi_vec*QLFACT, Li_vec*QLFACT, 
                                             VQ_local_ctrl*QLFACT, VQ_remote_ctrl*QLFACT)).transpose().flatten()
                else:
                    nn_input_scale = safe_scale_features(nn_input, scaler, is_activated=isSklearnScalerActivated)
            else:
                nn_input = np.vstack((Hi_vec*CHFACT_EDGE, Hi_BS_vec*CHFACT_BS, 
                                   Qi_vec*QLFACT, Li_vec*QLFACT, 
                                   VQ_local_ctrl*QLFACT, VQ_remote_ctrl*QLFACT)).transpose().flatten()
                nn_input_scale = nn_input
        else:
            nn_input = np.vstack((Hi_vec*CHFACT_EDGE, Hi_BS_vec*CHFACT_BS,
                                  Qi_vec*QLFACT, Li_vec*QLFACT,
                                  VQ_local_ctrl*QLFACT, VQ_remote_ctrl*QLFACT)).transpose().flatten()
            nn_input_scale = nn_input
        
        # 根据选择模式决定动作
        ppo_logprob = None
        ppo_value = None
        if selection_mode in MEMORY_DNN_MODES:
            m_pred, m_list = mem.decode(nn_input_scale, n_actions, num_vehicles=num_vehicles)
        elif selection_mode in TRUE_BASELINE_MODES:
            deterministic = bool(policy_inference_only)
            if selection_mode == "ppo":
                action_idx, ppo_logprob, ppo_value = baseline_agent.select_action(nn_input_scale, deterministic=deterministic)
            elif selection_mode == "sac":
                action_idx, _ = baseline_agent.select_action(nn_input_scale, deterministic=deterministic)
            elif selection_mode == "ddpg":
                action_idx = baseline_agent.select_action(nn_input_scale, deterministic=deterministic)
            m_list = np.array([baseline_action_pool[action_idx]])
        elif selection_mode == "exhausted search":
            m_pred = mem.decode(nn_input_scale, n_actions, num_vehicles=num_vehicles)[0]
            m_list = m_list_bf.copy()
        elif selection_mode == "random":
            m_idx = np.random.choice(len(m_list_bf))
            m_list = m_list_bf[m_idx].copy().reshape(1,-1)
        elif selection_mode == "greedy (qlen)":
            m_list = server.assign_subchannel_greedy_qlen(Qi_vec, Li_vec, VQ_local_ctrl, VQ_remote_ctrl)
        elif selection_mode == 'greedy (chgain)':
            m_list = server.assign_subchannel_greedy_chgain(Hi_vec, Hi_BS_vec)
        elif selection_mode == "Q-learning":
            action_idx, m = q_agent.select_action(nn_input_scale, deterministic=policy_inference_only)
            m_list = np.array([m])
        
        # 评估所有候选动作
        r_list = []
        v_list = []
        for m in m_list:
            r_list.append(server.opt_task_offloading(Qi_vec, Li_vec, VQ_local_ctrl, VQ_remote_ctrl, 
                                                 Hi_vec, Hi_BS_vec, 
                                                 m[:num_vehicles], m[num_vehicles:]))
            v_list.append(r_list[-1][0])
        
        # 选择最优动作
        idx_best = np.argmin(v_list)
        system_cost[t] = float(v_list[idx_best])
        k_idx_his.append(idx_best)
        alpha_opt = m_list[idx_best][:num_vehicles]
        beta_opt = m_list[idx_best][num_vehicles:]
        offvol_Edge_opt = r_list[idx_best][1]
        offvol_mbs_opt = r_list[idx_best][2]
        bw_alloc_Edge = r_list[idx_best][3]
        bw_alloc_mbs = r_list[idx_best][4]
        pTx_vehicle = r_list[idx_best][5]
        
        # 更新策略
        if selection_mode in MEMORY_DNN_MODES and is_training_model and (not policy_inference_only):
            if 'nn_input' not in locals():
                nn_input = np.zeros_like(nn_input_scale)
            mem.encode(nn_input, m_list[idx_best], m_pred)

        # PPO/SAC 更新
        if selection_mode in TRUE_BASELINE_MODES and (not policy_inference_only):
            reward = -float(v_list[idx_best])

            if t + 1 < time_max:
                next_Qi_vec = np.array([vehicle.queue_length[t+1] for vehicle in vehicles])
                next_Li_vec = server.qlen[:, t+1].reshape(-1)
                next_Hi_vec = np.array([vehicle.channel_gain[t+1] for vehicle in vehicles])
                next_Hi_BS_vec = np.array([vehicle.channel_gain_BS[t+1] for vehicle in vehicles])
                next_VQ_local = np.array([vehicle.vq_qlen_penalty[t+1] for vehicle in vehicles])
                next_VQ_remote = server.vq_qlen_penalty[:, t+1].reshape(-1)
                next_VQ_local_ctrl, next_VQ_remote_ctrl = effective_virtual_queues(next_VQ_local, next_VQ_remote)

                next_state_raw = np.vstack((next_Hi_vec, next_Hi_BS_vec, next_Qi_vec, next_Li_vec,
                                            next_VQ_local_ctrl, next_VQ_remote_ctrl)).transpose().flatten()
                if isSklearnScalerActivated:
                    next_state = safe_scale_features(next_state_raw, scaler, is_activated=True)
                else:
                    next_state = np.vstack((next_Hi_vec*CHFACT_EDGE, next_Hi_BS_vec*CHFACT_BS,
                                            next_Qi_vec*QLFACT, next_Li_vec*QLFACT,
                                            next_VQ_local_ctrl*QLFACT, next_VQ_remote_ctrl*QLFACT)).transpose().flatten()
            else:
                next_state = nn_input_scale

            done = (t == time_max - 1)
            if selection_mode == "ppo":
                baseline_agent.store(nn_input_scale, int(action_idx), float(ppo_logprob), float(ppo_value), reward, done)
                baseline_agent.update_if_needed(force=False)
            elif selection_mode == "sac":
                baseline_agent.store(nn_input_scale, int(action_idx), reward, next_state, done)
                baseline_agent.update_if_needed()
            elif selection_mode == "ddpg":
                baseline_agent.store(nn_input_scale, int(action_idx), reward, next_state, done)
                baseline_agent.update_if_needed()
        
        # Q-learning更新
        if selection_mode == "Q-learning" and (not policy_inference_only):
            # 计算奖励
            obj_reward = -v_list[idx_best]
            
            queue_penalty = 0
            for i in range(num_vehicles):
                if Qi_vec[i] > qlen_thres_vehicle[i]:
                    queue_penalty -= (Qi_vec[i] - qlen_thres_vehicle[i]) / qlen_thres_vehicle[i]
                if Li_vec[i] > qlen_thres_Edge[i]:
                    queue_penalty -= (Li_vec[i] - qlen_thres_Edge[i]) / qlen_thres_Edge[i]
            
            energy_penalty = -np.sum(pTx_vehicle) * 0.01
            task_reward = (np.sum(offvol_Edge_opt) + np.sum(offvol_mbs_opt)) * 0.001
            reward = obj_reward*0.6 + queue_penalty*0.2 + energy_penalty*0.1 + task_reward*0.1
            
            # 获取下一状态
            if t+1 < time_max:
                next_Qi_vec = np.array([vehicle.queue_length[t+1] for vehicle in vehicles])
                next_Li_vec = server.qlen[:, t+1].reshape(-1)
                next_Hi_vec = np.array([vehicle.channel_gain[t+1] for vehicle in vehicles])
                next_Hi_BS_vec = np.array([vehicle.channel_gain_BS[t+1] for vehicle in vehicles])
                next_VQ_local = np.array([vehicle.vq_qlen_penalty[t+1] for vehicle in vehicles])
                next_VQ_remote = server.vq_qlen_penalty[:,t+1].reshape(-1)
                
                next_state_raw = np.vstack((next_Hi_vec, next_Hi_BS_vec, next_Qi_vec, next_Li_vec, 
                                         next_VQ_local, next_VQ_remote)).transpose().flatten()
                
                if isSklearnScalerActivated:
                    next_state = safe_scale_features(next_state_raw, scaler, is_activated=True)
                else:
                    scale_factors = np.hstack([
                        np.ones(num_vehicles) * CHFACT_EDGE,  # Hi_vec
                        np.ones(num_vehicles) * CHFACT_BS,   # Hi_BS_vec
                        np.ones(num_vehicles) * QLFACT,      # Qi_vec
                        np.ones(num_vehicles) * QLFACT,      # Li_vec
                        np.ones(num_vehicles) * QLFACT,      # VQ_local
                        np.ones(num_vehicles) * QLFACT       # VQ_remote
                    ])
                    next_state = next_state_raw * scale_factors
            else:
                next_state = nn_input_scale
            
            # 更新Q表
            q_agent.learn(nn_input_scale, action_idx, reward, next_state)
        
        mode_his.append(m_list[idx_best])
        
        # 更新服务器状态
        if t+1 < time_max:
            qlen = server.qlen[:,t] - fcpu_Edge_opt*slot_len/cycles_per_bit 
            server.qlen[:,t+1] = np.where( qlen >= 0, qlen, 0) + offvol_Edge_opt*alpha_opt  
            vqlen = server.vq_qlen_penalty[:,t] + scale_vq * (server.qlen[:,t+1] - qlen_thres_Edge)
            server.vq_qlen_penalty[:,t+1] = np.where( vqlen >= 0, vqlen, 0)   
        # server.pw_commun[time] = np.sum(cal_pTx_Edge(beta_vec=beta_opt, fc_vec=fcpu_Edge_opt, Hi_vec=Hi_vec)) # power -> do not count slot_len 
        # server.pw_comput[time] = server.ncores * kappa * (np.sum(fcpu_Edge_opt)/server.ncores)**3            # do not count slot_len, tasks are equally shared by all cores  
        server.pw_comput[t] =  kappa * np.sum(fcpu_Edge_opt**3)            
        
        # 更新用户状态
        for id, vehicle in enumerate(vehicles): 
            vehicle.tasks_offloaded_to_server[t] = offvol_Edge_opt[id] + offvol_mbs_opt[id]
            vehicle.power_transmit[t] = pTx_vehicle[id] 
        
            # 本地计算优化
            tasks_backlog = vehicle.queue_length[t] - vehicle.tasks_offloaded_to_server[t]
            assert tasks_backlog+1 >= 0, "Error: tasks_backlog < 0" 
            tasks_backlog = np.where(tasks_backlog > 0, tasks_backlog, 0) 
            fcpu_local, pw_local, task_local = vehicle.opt_fcpu_local(t, tasks_backlog, VQ_local_ctrl[id])           
        
            vehicle.cpu_frequency[t] = fcpu_local 
            vehicle.power_local_computation[t] = pw_local         
            vehicle.tasks_computed_locally[t] = task_local   
            vehicle.update_queue(t)    # update vehicle.queue_length[t+1] and vehicle.vq_qlen_penalty[t+1]
            vehicle.update_power(t)    # update vehicle.pw_total[t]
    
    
        # 计算性能指标
        for id, vehicle in enumerate(vehicles):
            arrival_rates[id, t] = vehicle.arrival_task[t]
            service_rates[id, t] = vehicle.tasks_computed_locally[t] + vehicle.tasks_offloaded_to_server[t]
        
        total_arrival = np.sum(arrival_rates[:, t])
        total_service = np.sum(service_rates[:, t])
        system_stability_ratio[t] = total_service / total_arrival if total_arrival > 0 else float('inf')
        
        # 输出日志
        if t % 200 == 0 or t == time_max-1:
            progress = (t+1) / time_max * 100
            elapsed = timer.time() - t_start
            estimated_total = elapsed / (t+1) * time_max
            remaining = estimated_total - elapsed
            
            print(f"\rEpisode {episode_id}: {t+1}/{time_max} " 
                  f"[{progress:.1f}%] - 已用时间: {elapsed:.1f}s, 剩余时间: {remaining:.1f}s "
                  f"系统稳定性: {np.mean(system_stability_ratio[max(0, t-100):t+1]):.3f}", end="")
    
    run_time = timer.time() - t_start
    print(f"\nEpisode {episode_id} 完成，用时: {run_time:.2f}s")
    
    # 创建并返回当前episode的结果字典
    episode_results = {
        'episode_id': episode_id,
        'seed': seed,
        'vehicles_filepath': episode_vehicle_path,
        'tasks_filepath': episode_task_path,
        'runtime': run_time,
        'system_cost': system_cost,
        'system_stability_ratio': system_stability_ratio,
        'Qlen_vehicles': np.array([vehicle.queue_length for vehicle in vehicles]).reshape(num_vehicles,-1),
        'Qlen_Edge': server.qlen.reshape(num_vehicles,-1),
        'Energy_vehicles': np.array([vehicle.pw_total for vehicle in vehicles]).reshape(num_vehicles,-1),
        'Energy_Edge': (server.pw_commun + server.pw_comput),
        'Energy_sys': np.sum(psi_vehicle.reshape(num_vehicles,1)*np.array([vehicle.pw_total for vehicle in vehicles]).reshape(num_vehicles,-1), axis=0) + psi_Edge*(server.pw_commun + server.pw_comput),
        'VQlen_local': np.array([vehicle.vq_qlen_penalty for vehicle in vehicles]).reshape(num_vehicles,-1),
        'VQlen_remote': server.vq_qlen_penalty.reshape(num_vehicles,-1),
        'Arrival_rates': arrival_rates,
        'Service_rates': service_rates
    }
    
    # 保存训练损失数据（仅在训练模式下）
    if is_training_model:
        if selection_mode in MEMORY_DNN_MODES and mem is not None:
            episode_results['cost_his'] = list(mem.cost_his)
            episode_results['test_cost_his'] = list(mem.test_cost_his)
            episode_results['training_interval'] = mem.training_interval
        elif selection_mode in TRUE_BASELINE_MODES and baseline_agent is not None:
            episode_results['cost_his'] = list(baseline_agent.loss_history)
            episode_results['test_cost_his'] = list(getattr(baseline_agent, 'value_loss_history', []))
            episode_results['training_interval'] = training_interval
    
    return episode_results

# 修改analyze_episodes_results函数，简化输出
def analyze_episodes_results(all_episodes_results):
    """分析多个episode的结果并计算统计指标"""
    num_completed = len(all_episodes_results)
    if num_completed == 0:
        return None
    
    print(f"\n{'='*20} 分析 {num_completed} 个Episodes的结果 {'='*20}")
    
    # 初始化结果字典
    combined_results = defaultdict(list)

    def is_numeric_aggregate_candidate(value):
        try:
            array = np.asarray(value)
        except Exception:
            return False
        return array.dtype.kind in "biufc"
    
    # 不参与数组平均的键（标量或变长列表）
    skip_keys = {
        'episode_id',
        'seed',
        'runtime',
        'cost_his',
        'test_cost_his',
        'training_interval',
        'vehicles_filepath',
        'tasks_filepath',
    }
    
    # 收集所有episodes的指标
    for episode_result in all_episodes_results:
        for key, value in episode_result.items():
            if key not in skip_keys and is_numeric_aggregate_candidate(value):
                combined_results[key].append(value)
    
    # 计算平均值
    average_results = {}
    for key, values in combined_results.items():
        average_results[key] = np.mean(values, axis=0)
    
    # 计算标准差
    std_results = {}
    for key, values in combined_results.items():
        std_results[key] = np.std(values, axis=0)
    
    # 打印运行时间统计
    runtimes = [result['runtime'] for result in all_episodes_results]
    print(f"平均运行时间: {np.mean(runtimes):.2f}s, 最短: {np.min(runtimes):.2f}s, "
          f"最长: {np.max(runtimes):.2f}s, 标准差: {np.std(runtimes):.2f}s")
    
    # 打印系统稳定性比率统计
    final_stability_ratios = [result['system_stability_ratio'][-100:].mean() 
                             for result in all_episodes_results]
    print(f"最终系统稳定性比率: {np.mean(final_stability_ratios):.4f} ± {np.std(final_stability_ratios):.4f}")
    
    # 平均队列长度
    avg_vehicle_queue = np.mean([np.mean(result['Qlen_vehicles'], axis=0)[-100:].mean()/1e6 
                             for result in all_episodes_results])
    avg_Edge_queue = np.mean([np.mean(result['Qlen_Edge'], axis=0)[-100:].mean()/1e6 
                            for result in all_episodes_results])
    print(f"平均用户队列长度: {avg_vehicle_queue:.4f} Mb")
    print(f"平均EDGE队列长度: {avg_Edge_queue:.4f} Mb")
    
    # 平均能耗
    avg_vehicle_energy = np.mean([np.mean(result['Energy_vehicles'], axis=0)[-100:].mean()/1e-3 
                              for result in all_episodes_results])
    avg_Edge_energy = np.mean([result['Energy_Edge'][-100:].mean()/1e-3 
                             for result in all_episodes_results])
    print(f"平均用户能耗: {avg_vehicle_energy:.4f} mW")
    print(f"平均EDGE能耗: {avg_Edge_energy:.4f} mW")
    
    # 检查实验结果的稳定性/收敛性
    if num_completed >= 3:
        stability_variance = np.var(final_stability_ratios)
        print(f"系统稳定性比率方差: {stability_variance:.6f} "
              f"({'稳定' if stability_variance < 0.01 else '不稳定'})")
    
    # 收集所有episode的训练损失数据
    all_cost_his = [r['cost_his'] for r in all_episodes_results if 'cost_his' in r]
    all_test_cost_his = [r['test_cost_his'] for r in all_episodes_results if 'test_cost_his' in r]
    train_interval = all_episodes_results[0].get('training_interval', training_interval) if all_episodes_results else training_interval
    
    # 减少存储的原始数据量，只保留统计信息
    return {
        'average': average_results,
        'std': std_results,
        'num_episodes': num_completed,
        'runtime_stats': {
            'mean': np.mean(runtimes),
            'min': np.min(runtimes),
            'max': np.max(runtimes),
            'std': np.std(runtimes)
        },
        'final_stability_ratio': {
            'mean': np.mean(final_stability_ratios),
            'std': np.std(final_stability_ratios),
            'values': final_stability_ratios
        },
        'all_cost_his': all_cost_his,
        'all_test_cost_his': all_test_cost_his,
        'training_interval': train_interval
    }

# 辅助函数：绘制移动平均图表
def plot_episodes_moving_average(data, window_size=100, title='', ylabel='', save_path='', prefix='data', color='b'):
    """
    绘制数据的移动平均图表
    
    Args:
        data: 形状为(1, time_slots)的数组
        window_size: 移动平均窗口大小
        title: 图表标题
        ylabel: Y轴标签
        save_path: 保存路径
        prefix: 文件名前缀
        color: 曲线颜色
        
    Returns:
        ma_data: 移动平均后的数据
        filepath: 保存的文件路径
    """
    plt.figure(figsize=(10, 6))
    
    # 计算移动平均
    ma_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        if i < window_size:
            ma_data[0, i] = np.mean(data[0, :i+1])
        else:
            ma_data[0, i] = np.mean(data[0, i-window_size+1:i+1])
    
    # 使用标准matplotlib颜色映射
    # 原始数据使用半透明的基础颜色
    plt.plot(data[0], color, alpha=0.3, label='Raw Data')
    
    # 移动平均使用更深的颜色 - 根据基本色选择对应的深色
    dark_colors = {
        'b': 'navy',      # 蓝色 -> 深蓝色
        'r': 'darkred',   # 红色 -> 深红色
        'g': 'darkgreen', # 绿色 -> 深绿色
        'c': 'darkcyan',  # 青色 -> 深青色
        'm': 'darkmagenta', # 品红 -> 深品红
        'y': 'olive',     # 黄色 -> 橄榄色
        'k': 'dimgray',   # 黑色 -> 深灰色
        'purple': 'indigo' # 紫色 -> 靛蓝色
    }
    
    # 如果找不到对应的深色，则默认使用蓝色
    dark_color = dark_colors.get(color, 'navy')
    
    plt.plot(ma_data[0], dark_color, linewidth=2, label=f'Moving Average (Window={window_size})')
    
    plt.ylabel(ylabel, fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title(f"{title} - Moving Average Analysis (Window={window_size})", fontsize=14)
    plt.tight_layout()
    
    # 保存图表
    filepath = os.path.join(save_path, f"{prefix}_ma_{window_size}.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    
    return ma_data, filepath

# 修改visualize_episodes_results函数，适应没有单轮数据的情况
def visualize_episodes_results(analysis_results, save_path, num_episodes):
    """根据分析结果创建汇总图表"""
    if analysis_results is None:
        print("Cannot create charts: no analysis results")
        return
    
    print(f"\n{'='*20} Creating Multi-Episode Visualization Charts {'='*20}")
    ensure_dir_exists(save_path)
    
    # 0. 绘制训练损失曲线 (train_loss.png)
    all_cost_his = analysis_results.get('all_cost_his', [])
    all_test_cost_his = analysis_results.get('all_test_cost_his', [])
    train_interval = analysis_results.get('training_interval', training_interval)
    
    if len(all_cost_his) > 0 and any(len(c) > 0 for c in all_cost_his):
        plt.figure(figsize=(10, 6))
        
        # 绘制每个episode的损失曲线（半透明）
        for ep_idx, (cost_h, test_h) in enumerate(zip(all_cost_his, all_test_cost_his)):
            if len(cost_h) > 0:
                x_axis = np.arange(len(cost_h)) * train_interval
                plt.plot(x_axis, cost_h, 'b-', alpha=0.2)
                if len(test_h) > 0:
                    plt.plot(x_axis[:len(test_h)], test_h, 'r-', alpha=0.2)
        
        # 将所有episode的损失对齐到最短长度后计算平均
        min_len = min(len(c) for c in all_cost_his if len(c) > 0)
        if min_len > 0:
            cost_matrix = np.array([c[:min_len] for c in all_cost_his if len(c) > 0])
            cost_mean = np.mean(cost_matrix, axis=0)
            x_axis_mean = np.arange(min_len) * train_interval
            plt.plot(x_axis_mean, cost_mean, 'b-', linewidth=2, label='Train Loss (Mean)')
            
            test_valid = [t[:min_len] for t in all_test_cost_his if len(t) >= min_len]
            if len(test_valid) > 0:
                test_matrix = np.array(test_valid)
                test_mean = np.mean(test_matrix, axis=0)
                plt.plot(x_axis_mean, test_mean, 'r-', linewidth=2, label='Test Loss (Mean)')
        
        plt.ylabel('Loss')
        plt.xlabel('Time Frames')
        plt.grid(True)
        plt.legend()
        plt.title(f'{selection_mode} - Training Loss ({num_episodes} Episodes)')
        plt.tight_layout()
        train_loss_path = os.path.join(save_path, 'train_loss.png')
        plt.savefig(train_loss_path, dpi=300)
        plt.close()
        print(f"[OK] Saved: {train_loss_path}")
    
    # 1. 系统稳定性比率图
    plt.figure(figsize=(10, 6))
    stability_mean = analysis_results['average']['system_stability_ratio']
    stability_std = analysis_results['std']['system_stability_ratio']
    
    plt.plot(stability_mean, 'b-', label='Mean')
    plt.fill_between(range(len(stability_mean)),
                    stability_mean - stability_std,
                    stability_mean + stability_std,
                    alpha=0.2, color='b', label='Std Dev')
    
    plt.ylabel('System Stability Ratio', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.title(f'{selection_mode} - System Stability Ratio (Avg of {num_episodes} Episodes)', fontsize=14)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_stability_ratio.png"), dpi=300)
    plt.close()
    
    # 验证文件是否成功保存 - 使用ASCII符号而不是Unicode
    stability_chart_path = os.path.join(save_path, "multi_episode_stability_ratio.png")
    if os.path.exists(stability_chart_path):
        print(f"[OK] Saved: {stability_chart_path}")
    else:
        print(f"[ERROR] Failed to save: {stability_chart_path}")
    
    # 2. 队列长度图
    plt.figure(figsize=(10, 6))
    
    vehicle_queue_mean = np.mean(analysis_results['average']['Qlen_vehicles'], axis=0)/1e3
    vehicle_queue_std = np.mean(analysis_results['std']['Qlen_vehicles'], axis=0)/1e3
    
    Edge_queue_mean = np.mean(analysis_results['average']['Qlen_Edge'], axis=0)/1e3
    Edge_queue_std = np.mean(analysis_results['std']['Qlen_Edge'], axis=0)/1e3
    
    plt.plot(vehicle_queue_mean, 'r-', label='Vehicle Queue')
    plt.fill_between(range(len(vehicle_queue_mean)),
                    vehicle_queue_mean - vehicle_queue_std,
                    vehicle_queue_mean + vehicle_queue_std,
                    alpha=0.1, color='r')
    
    plt.plot(Edge_queue_mean, 'g-', label='EDGE Queue')
    plt.fill_between(range(len(Edge_queue_mean)),
                    Edge_queue_mean - Edge_queue_std,
                    Edge_queue_mean + Edge_queue_std,
                    alpha=0.1, color='g')
    
    plt.ylabel('Queue Length (kbits)', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_queue_length.png"), dpi=300)
    plt.close()
    
    # 3. 能耗图
    plt.figure(figsize=(10, 6))
    
    vehicle_energy_mean = np.mean(analysis_results['average']['Energy_vehicles'], axis=0)/1e-3
    vehicle_energy_std = np.mean(analysis_results['std']['Energy_vehicles'], axis=0)/1e-3
    
    Edge_energy_mean = analysis_results['average']['Energy_Edge']/1e-3
    Edge_energy_std = np.mean(analysis_results['std']['Energy_Edge'], axis=0)/1e-3
    
    plt.plot(vehicle_energy_mean, 'b-', label='Vehicle Energy')
    plt.fill_between(range(len(vehicle_energy_mean)),
                    vehicle_energy_mean - vehicle_energy_std,
                    vehicle_energy_mean + vehicle_energy_std,
                    alpha=0.1, color='b')
    
    plt.plot(Edge_energy_mean, 'm-', label='EDGE Energy')
    plt.fill_between(range(len(Edge_energy_mean)),
                    Edge_energy_mean - Edge_energy_std,
                    Edge_energy_mean + Edge_energy_std,
                    alpha=0.1, color='m')
    
    plt.ylabel('Energy Consumption (mW)', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_energy.png"), dpi=300)
    plt.close()
    
    # 4. VQ Length (Virtual Queue Length) 图表
    plt.figure(figsize=(10, 6))
    vq_local_mean = np.mean(analysis_results['average']['VQlen_local'], axis=0)/1e3
    vq_local_std = np.mean(analysis_results['std']['VQlen_local'], axis=0)/1e3
    
    vq_remote_mean = np.mean(analysis_results['average']['VQlen_remote'], axis=0)/1e3
    vq_remote_std = np.mean(analysis_results['std']['VQlen_remote'], axis=0)/1e3
    
    plt.plot(vq_local_mean, 'c-', label='Local VQ Length')
    plt.fill_between(range(len(vq_local_mean)),
                   vq_local_mean - vq_local_std,
                   vq_local_mean + vq_local_std,
                   alpha=0.1, color='c')
                   
    plt.plot(vq_remote_mean, 'y-', label='Remote VQ Length')
    plt.fill_between(range(len(vq_remote_mean)),
                   vq_remote_mean - vq_remote_std,
                   vq_remote_mean + vq_remote_std,
                   alpha=0.1, color='y')
    
    plt.ylabel('Virtual Queue Length (kbits)', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_vq_length.png"), dpi=300)
    plt.close()
    
    # 5. 到达率和服务率图表
    plt.figure(figsize=(10, 6))
    arrival_mean = np.mean(analysis_results['average']['Arrival_rates'], axis=0)/1e3
    arrival_std = np.mean(analysis_results['std']['Arrival_rates'], axis=0)/1e3
    
    service_mean = np.mean(analysis_results['average']['Service_rates'], axis=0)/1e3
    service_std = np.mean(analysis_results['std']['Service_rates'], axis=0)/1e3
    
    plt.plot(arrival_mean, 'orange', label='Arrival Rate')
    plt.fill_between(range(len(arrival_mean)),
                   arrival_mean - arrival_std,
                   arrival_mean + arrival_std,
                   alpha=0.1, color='orange')
                   
    plt.plot(service_mean, 'purple', label='Service Rate')
    plt.fill_between(range(len(service_mean)),
                   service_mean - service_std,
                   service_mean + service_std,
                   alpha=0.1, color='purple')
    
    plt.ylabel('Rate (kbits/slot)', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_rates.png"), dpi=300)
    plt.close()
    
    # 6. 系统能耗图表
    plt.figure(figsize=(10, 6))
    sys_energy_mean = analysis_results['average']['Energy_sys']/1e-3
    sys_energy_std = analysis_results['std']['Energy_sys']/1e-3
    
    plt.plot(sys_energy_mean, 'k-', label='System Energy')
    plt.fill_between(range(len(sys_energy_mean)),
                   sys_energy_mean - sys_energy_std,
                   sys_energy_mean + sys_energy_std,
                   alpha=0.1, color='k')
    
    plt.ylabel('System Energy Consumption (mW)', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_system_energy.png"), dpi=300)
    plt.close()
    
    # 7. 使用移动平均滤波后的系统稳定性比率图 (使用相同的移动窗口大小)
    moving_window_size = 500
    plt.figure(figsize=(10, 6))
    
    # 应用移动平均滤波
    stability_ma = np.zeros_like(stability_mean)
    for i in range(len(stability_mean)):
        if i < moving_window_size:
            stability_ma[i] = np.mean(stability_mean[:i+1])
        else:
            stability_ma[i] = np.mean(stability_mean[i-moving_window_size+1:i+1])
    
    plt.plot(stability_mean, 'b-', alpha=0.3, label='Raw Data')
    plt.plot(stability_ma, 'darkblue', linewidth=2, label=f'Moving Average (Window={moving_window_size})')
    plt.ylabel('System Stability Ratio (Moving Average)', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_stability_ma.png"), dpi=300)
    plt.close()
    
    # 7.1 EDGE队列长度的移动平均分析
    plt.figure(figsize=(10, 6))
    Edge_queue_ma = np.zeros_like(Edge_queue_mean)
    
    for i in range(len(Edge_queue_mean)):
        if i < moving_window_size:
            Edge_queue_ma[i] = np.mean(Edge_queue_mean[:i+1])
        else:
            Edge_queue_ma[i] = np.mean(Edge_queue_mean[i-moving_window_size+1:i+1])
    
    plt.plot(Edge_queue_mean, 'g-', alpha=0.3, label='Raw EDGE Queue')
    plt.plot(Edge_queue_ma, 'darkgreen', linewidth=2, label=f'Moving Average (Window={moving_window_size})')
    plt.ylabel('EDGE Queue Length (kbits)', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title(f"{selection_mode} - EDGE Queue Length Moving Average", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_Edge_queue_ma.png"), dpi=300)
    plt.close()
    
    # 7.2 用户队列长度的移动平均分析
    plt.figure(figsize=(10, 6))
    vehicle_queue_ma = np.zeros_like(vehicle_queue_mean)
    
    for i in range(len(vehicle_queue_mean)):
        if i < moving_window_size:
            vehicle_queue_ma[i] = np.mean(vehicle_queue_mean[:i+1])
        else:
            vehicle_queue_ma[i] = np.mean(vehicle_queue_mean[i-moving_window_size+1:i+1])
    
    plt.plot(vehicle_queue_mean, 'r-', alpha=0.3, label='Raw Vehicle Queue')
    plt.plot(vehicle_queue_ma, 'darkred', linewidth=2, label=f'Moving Average (Window={moving_window_size})')
    plt.ylabel('Vehicle Queue Length (kbits)', fontsize=12)
    plt.xlabel('Time Slot', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title(f"{selection_mode} - Vehicle Queue Length Moving Average", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "multi_episode_vehicle_queue_ma.png"), dpi=300)
    plt.close()
    
    # 8. 收敛性分析图 - 每个episode的最终稳定性比率
    plt.figure(figsize=(8, 5))
    
    # 使用保存的最终稳定性比率值而不是从原始数据重新计算
    final_ratios = analysis_results['final_stability_ratio']['values']
    plt.plot(range(1, len(final_ratios)+1), final_ratios, 'bo-')
    plt.axhline(y=np.mean(final_ratios), color='r', linestyle='--', 
               label=f'Mean: {np.mean(final_ratios):.4f}')
    
    plt.fill_between(range(1, len(final_ratios)+1),
                    [np.mean(final_ratios)-np.std(final_ratios)]*len(final_ratios),
                    [np.mean(final_ratios)+np.std(final_ratios)]*len(final_ratios),
                    alpha=0.2, color='r',
                    label=f'Std Dev: {np.std(final_ratios):.4f}')
    
    plt.ylabel('Final System Stability Ratio', fontsize=12)
    plt.xlabel('Episode', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.title(f'{selection_mode} - System Stability Convergence Analysis', fontsize=14)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "episode_convergence.png"), dpi=300)
    plt.close()
    
    # 9. 添加新的移动平均分析，将所有episodes平均后再计算移动平均
    # 使用统一的窗口大小为500，移除多窗口大小的设置
    window_size = 500  # 统一的移动平均窗口大小
    
    # 系统稳定性比率
    ma_data, filepath = plot_episodes_moving_average(
        analysis_results['average']['system_stability_ratio'].reshape(1, -1),
        window_size=window_size,
        title=f'{selection_mode} - System Stability Ratio',
        ylabel='System Stability Ratio',
        save_path=save_path,
        prefix='stability',
        color='b'
    )
    print(f"[OK] Saved: {filepath}")
    
    # 用户队列长度
    vehicle_queue_mean = np.mean(analysis_results['average']['Qlen_vehicles'], axis=0)/1e3
    ma_data, filepath = plot_episodes_moving_average(
        vehicle_queue_mean.reshape(1, -1),
        window_size=window_size,
        title=f'{selection_mode} - Vehicle Queue Length',
        ylabel='Queue Length (kbits)',
        save_path=save_path,
        prefix='queue_vehicle',
        color='r'
    )
    print(f"[OK] Saved: {filepath}")
    
    # EDGE队列长度
    Edge_queue_mean = np.mean(analysis_results['average']['Qlen_Edge'], axis=0)/1e3
    ma_data, filepath = plot_episodes_moving_average(
        Edge_queue_mean.reshape(1, -1),
        window_size=window_size,
        title=f'{selection_mode} - EDGE Queue Length',
        ylabel='Queue Length (kbits)',
        save_path=save_path,
        prefix='queue_Edge',
        color='g'
    )
    print(f"[OK] Saved: {filepath}")
    
    # 能耗
    energy_sys = analysis_results['average']['Energy_sys']/1e-3
    ma_data, filepath = plot_episodes_moving_average(
        energy_sys.reshape(1, -1),
        window_size=window_size,
        title=f'{selection_mode} - System Energy Consumption',
        ylabel='System Energy Consumption (mW)',
        save_path=save_path,
        prefix='energy',
        color='g'
    )
    print(f"[OK] Saved: {filepath}")

    # 10. 添加系统稳定性收敛过程的详细分析
    # 绘制每50个时间槽的平均稳定性比率
    interval = 50
    slots = len(stability_mean)
    slot_groups = slots // interval
    
    avg_stability = []
    std_stability = []
    
    for i in range(slot_groups):
        start_idx = i * interval
        end_idx = start_idx + interval
        if end_idx > slots:
            end_idx = slots
            
        segment = stability_mean[start_idx:end_idx]
        avg_stability.append(np.mean(segment))
        std_stability.append(np.std(segment))
    
    plt.figure(figsize=(12, 6))
    plt.plot(range(interval, (slot_groups+1)*interval, interval), avg_stability, 'bo-')
    
    # 添加标准差区间
    plt.fill_between(range(interval, (slot_groups+1)*interval, interval),
                    np.array(avg_stability) - np.array(std_stability),
                    np.array(avg_stability) + np.array(std_stability),
                    alpha=0.2, color='b')
                    
    plt.grid(True, alpha=0.3)
    plt.xlabel('Time Slot', fontsize=12)
    plt.ylabel('System Stability Ratio', fontsize=12)
    plt.title(f'{selection_mode} - System Stability Convergence Process (Every {interval} Time Slots)', fontsize=14)
    
    # 添加趋势线
    def exp_func(x, a, b, c):
        return a * (1 - np.exp(-b * x)) + c
        
    try:
        x_data = np.array(range(interval, (slot_groups+1)*interval, interval))
        y_data = np.array(avg_stability)
        
        # 只有当数据点足够多时才拟合趋势线
        if len(x_data) > 5:
            popt, pcov = curve_fit(exp_func, x_data, y_data, p0=[1, 0.001, 1])
            x_fit = np.linspace(interval, slot_groups*interval, 1000)
            y_fit = exp_func(x_fit, *popt)
            
            plt.plot(x_fit, y_fit, 'r-', linewidth=2, 
                    label=f'Fitted Curve: {popt[0]:.2f}*(1-exp(-{popt[1]:.5f}*x))+{popt[2]:.2f}')
            plt.legend()
    except Exception as e:
        print(f"Trend line fitting failed: {e}")
    
    plt.savefig(os.path.join(save_path, "stability_convergence_analysis.png"), dpi=300)
    plt.close()
    
    print(f"多Episode可视化图表已保存到: {save_path}")
    
# 修改主程序中的 episode 汇总执行逻辑，添加更详细的控制选项
if __name__ == "__main__" and 'num_episodes' in globals() and num_episodes >= 1:
    print(f"\n{'='*40}")
    print(f"开始执行多Episode实验: {experiment_name}")
    print(f"实验模式: {selection_mode}, V={Vlyapunov:.1e}, 任务模型: {task_mode}")
    print(f"计划执行 {num_episodes} 个Episodes")
    if early_stop:
        print(f"早停机制已启用: 最少执行{min_episodes}个Episodes, 收敛阈值={convergence_threshold:.4f}")
    else:
        print(f"早停机制已禁用: 将执行全部{num_episodes}个Episodes")
    print(f"{'='*40}\n")
    
    # 创建实验结果保存目录 - 使用更简洁的命名
    experiment_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    multi_episode_path = os.path.join(mypath, f"results_{selection_mode}_{experiment_timestamp}")
    ensure_dir_exists(multi_episode_path)
    
    # 准备随机种子
    if episode_random_seeds is None:
        # 使用基础种子生成一系列随机种子
        base_seed = random_seed if 'random_seed' in globals() else 42
        episode_random_seeds = [base_seed + i*100 for i in range(num_episodes)]
    elif len(episode_random_seeds) == 1 and num_episodes > 1:
        # 如果只提供了一个种子但要运行多个episodes，则询问是否确实想要使用相同的种子
        print(f"[注意] 检测到只设置了一个随机种子({episode_random_seeds[0]})用于所有{num_episodes}个Episodes")
        print(f"[注意] 这会导致所有Episodes使用完全相同的随机种子，除非运行参数不同，否则结果将完全相同")
        print(f"[注意] 如果这是故意的（例如为了测试代码一致性），请忽略此消息")
    
    # 记录实验开始时间
    experiment_start_time = timer.time()
    
    # 保存实验配置
    config = {
        'experiment_name': experiment_name,
        'selection_mode': selection_mode,
        'num_episodes': num_episodes,
        'random_seeds': episode_random_seeds,
        'early_stop': early_stop,
        'convergence_threshold': convergence_threshold,
        'min_episodes': min_episodes,
        'time_max': time_max,
        'num_vehicles': num_vehicles,
        'task_mode': task_mode,
        'Vlyapunov': Vlyapunov,
        'timestamp': experiment_timestamp,
        
        # 添加系统配置参数
        'system': {
            'slot_len': slot_len,
            'total_time': total_time,
            'random_seed': random_seed,
            'dual_connectivity': dual_connectivity,
            'limit_channel_EDGE': limit_channel_EDGE,
            'limit_channel_BS': limit_channel_BS,
            'error_level': error_level,
            'csi_error_variance': csi_error_variance,
            'enable_backhaul_delay': enable_backhaul_delay,
            'backhaul_delay_mean_ms': backhaul_delay_mean / msec(1),
            'backhaul_delay_jitter_ms': backhaul_delay_jitter_std / msec(1),
            'disable_virtual_queue_control': bool(globals().get('disable_virtual_queue_control', False)),
            'ablation_tag': globals().get('ablation_tag', None),
        },
        
        # 添加任务相关参数
        'task': {
            'Amean': Amean/1e6,  # 转换为Mbps方便查看
            'Amean_vec': Amean_vec/1e6,
            'cycles_per_bit': cycles_per_bit,
        },
        
        # 添加队列阈值参数
        'queue': {
            'qlen_thres_vehicle': qlen_thres_vehicle.tolist(),
            'qlen_thres_Edge': qlen_thres_Edge.tolist(),
            'scale_vq': scale_vq,
            'is_penalty_qlen_used': is_penalty_qlen_used,
        },
        
        # 添加能量和计算相关参数
        'energy': {
            'psi_Edge': psi_Edge,
            'psi_vehicle': psi_vehicle.tolist(),
            'kappa': kappa,
            'fcpu_max_vehicle': fcpu_max/1e9,  # GHz
            'fcpu_max_Edge': fcpu_Edge_max/1e9,  # GHz
        },
        
        # 添加资源分配参数
        'resources': {
            'bw_uplink': bw_uplink/1e6,  # MHz
            'BW_ALLOC_MIN': BW_ALLOC_MIN,
            'ncores': ncores,
        },
        
        # 添加算法训练参数
        'training': {
            'is_training_model': is_training_model,
            'inference_only': bool(globals().get('inference_only', False)),
            'learning_rate': learning_rate,
            'training_interval': training_interval,
            'batch_size': batch_size,
            'memory_size': Memory,
            'epochs': epochs,
            'load_pretrained_model': load_pretrained_model,
            'load_memory': load_memory,
            'n_actions': n_actions_fixed if is_n_actions_fixed else int(n_actions_scale*len(m_list_bf)),
        },
        
        # 添加文件路径信息
        'paths': {
            'results_dir': multi_episode_path,
            'per_episode_results_dir': build_per_episode_results_dir(multi_episode_path),
            'models_folder': models_folder,
            'vehicles_filepath': vehicles_filepath,
            'tasks_filepath': tasks_filepath,
            'trained_model_filepath': trained_model_filepath if load_pretrained_model else None,
        }
    }
    save_data(config, os.path.join(multi_episode_path, "experiment_config.pickle"))
    
    # 执行所有episodes
    all_episodes_results = []
    
    # 循环执行每个episode
    for episode_id in range(num_episodes):
        # 设置当前episode的随机种子
        seed = episode_random_seeds[episode_id]
        
        # 运行单个episode
        episode_results = run_episode(episode_id, seed)
        all_episodes_results.append(episode_results)
        save_per_episode_result(multi_episode_path, episode_results)
        
        # 分析当前的结果
        current_analysis = analyze_episodes_results(all_episodes_results)
        
        # 判断是否已经收敛（如果启用了早停）
        if early_stop and episode_id >= min_episodes - 1:
            stability_ratios = [result['system_stability_ratio'][-100:].mean() 
                              for result in all_episodes_results]
            
            # 计算相对标准差：标准差/平均值
            mean_ratio = np.mean(stability_ratios)
            std_ratio = np.std(stability_ratios)
            relative_std = std_ratio / mean_ratio if mean_ratio > 0 else 0
            
            print(f"当前相对标准差: {relative_std:.4f}, 收敛阈值: {convergence_threshold:.4f}")
            
            if relative_std < convergence_threshold:
                print(f"\n实验已收敛! 在完成{episode_id+1}个Episodes后达到收敛条件。")
                print(f"相对标准差({relative_std:.4f}) < 收敛阈值({convergence_threshold:.4f})")
                
                # 添加询问是否继续执行所有episodes的选项
                if continue_after_convergence:
                    print(f"根据配置，将继续执行剩余Episodes以完成全部{num_episodes}次实验")
                else:
                    print(f"提前停止实验，不再执行剩余Episodes")
                    break
    
    # 计算实验总用时
    experiment_duration = timer.time() - experiment_start_time
    
    # 分析所有episodes的结果
    final_analysis = analyze_episodes_results(all_episodes_results)
    final_analysis['experiment_duration'] = experiment_duration
    
    # 保存分析结果
    save_data(final_analysis, os.path.join(multi_episode_path, "average_results.pickle"))
    
    # 创建可视化图表
    if not skip_plots:
        visualize_episodes_results(final_analysis, multi_episode_path, len(all_episodes_results))
    
    # 清理内存中的原始数据
    all_episodes_results = None
    
    # 打印最终结果汇总
    print(f"\n{'='*40}")
    print(f"实验 {experiment_name} 完成，共执行了 {final_analysis['num_episodes']} 个Episodes")
    print(f"最终系统稳定性比率: {final_analysis['final_stability_ratio']['mean']:.4f} ± "
          f"{final_analysis['final_stability_ratio']['std']:.4f}")
    # 添加实验总用时
    hours, remainder = divmod(experiment_duration, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"实验总用时: {int(hours):02d}:{int(minutes):02d}:{seconds:.2f}")
    print(f"实验平均结果已保存到: {multi_episode_path}")
    print(f"{'='*40}\n")
    
    # 程序结束时播放提示音
    print('多Episode模拟执行完成！')
    if verbose_log:
        if winsound is not None: winsound.Beep(1000, 1000)
