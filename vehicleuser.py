import numpy as np
import matplotlib.pyplot as plt
import os
import random
from matplotlib.animation import FuncAnimation
from matplotlib import animation
import matplotlib.patches as patches

from utils import *                 

# 包装对 system_paras 的导入：若缺少 scikit-learn，给出清晰安装提示并退出
try:
    from system_paras import *          
except ModuleNotFoundError as e:
    if getattr(e, "name", "") in ("sklearn", "scikit-learn") or "sklearn" in str(e):
        print(
            "检测到缺少依赖: scikit-learn。\n"
            "请在当前虚拟环境中执行以下命令安装:\n"
            "  python -m pip install -U pip\n"
            "  python -m pip install scikit-learn\n"
            "注意: 不要安装 'sklearn' 包，应安装 'scikit-learn'。"
        )
        raise SystemExit(1)
    raise

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

rng = np.random.default_rng(random_seed)


def _vehicle_seed_folder():
    current_dir = os.path.abspath(os.path.dirname(__file__))
    return os.path.join(current_dir, "in_vehicles", "by_seed")


def build_vehicle_filename(seed=None):
    prefix = f"vehicles_seed_{int(seed)}_" if seed is not None else "vehicles_"
    return f"{prefix}time_{total_time}s_slot_{slot_len:.2f}s.pickle"


def build_vehicle_filepath(seed=None):
    current_dir = os.path.abspath(os.path.dirname(__file__))
    vehicles_folder = os.path.join(current_dir, "in_vehicles")
    if seed is None:
        return os.path.join(vehicles_folder, build_vehicle_filename(seed=None))
    return os.path.join(_vehicle_seed_folder(), build_vehicle_filename(seed=seed))


def configure_vehicle_generation_seed(seed=None):
    global rng
    effective_seed = random_seed if seed is None else int(seed)
    rng = np.random.default_rng(effective_seed)
    np.random.seed(effective_seed)
    random.seed(effective_seed)
    return effective_seed


def _vehicle_trace_seed(cartesian_coords):
    start_x = int(round(float(cartesian_coords[0, 0])))
    start_y = int(round(float(cartesian_coords[0, 1])))
    return int(random_seed + start_x * 1009 + start_y * 9173)

# 定义城市网格布局
GRID_SIZE = 200  # 每个网格大小 (m)
GRID_NUM = 5     # 网格数量 (5x5网格)
MAX_COORD = GRID_SIZE * GRID_NUM  # 坐标最大值

# 定义城市街道
STREETS_H = [i * GRID_SIZE for i in range(GRID_NUM + 1)]  # 水平街道
STREETS_V = [i * GRID_SIZE for i in range(GRID_NUM + 1)]  # 垂直街道

# 交通参数
SPEEDS = {
    'fast': 40,     # 快速道路 (m/s)
    'normal': 25,   # 普通街道 (m/s)
    'slow': 15,     # 拥堵街道 (m/s)
    'junction': 10  # 交叉路口 (m/s)
}

# 随机生成街道交通状况
traffic_conditions = {
    'horizontal': [random.choice(['fast', 'normal', 'slow']) for _ in range(len(STREETS_H))],
    'vertical': [random.choice(['fast', 'normal', 'slow']) for _ in range(len(STREETS_V))]
}

def create_parked_coords():
    """
    在城市区块周边随机生成一个停车位置
    """
    blocks = [
        [20, 20, 170, 170], [220, 20, 370, 170], [420, 20, 570, 170], [620, 20, 770, 170], [820, 20, 970, 170],
        [20, 220, 170, 370], [220, 220, 370, 370], [420, 220, 570, 370], [620, 220, 770, 370], [820, 220, 970, 370],
        [20, 420, 170, 570], [220, 420, 370, 570], [420, 420, 570, 570], [620, 420, 770, 570], [820, 420, 970, 570],
        [20, 620, 170, 770], [220, 620, 370, 770], [420, 620, 570, 770], [620, 620, 770, 770], [820, 620, 970, 770],
        [20, 820, 170, 970], [220, 820, 370, 970], [420, 820, 570, 970], [620, 820, 770, 970], [820, 820, 970, 970],
    ]

    block = blocks[np.random.choice(len(blocks))]
    x_min = block[0]
    y_min = block[1]
    x_max = block[2]
    y_max = block[3]
    width = abs(x_max - x_min)
    height = abs(y_max - y_min)
    
    # 计算矩形周长
    perimeter = 2 * (width + height)
    
    # 生成0到周长之间的随机数
    rand_num = random.uniform(0, perimeter)
    
    # 确定点在矩形的哪一边
    if rand_num < width:
        return (x_min + rand_num, y_min)
    elif rand_num < width + height:
        return (x_max, y_min + rand_num - width)
    elif rand_num < 2 * width + height:
        return (x_max - (rand_num - width - height), y_max)
    else:
        return (x_min, y_max - (rand_num - 2 * width - height))

def create_random_walk(timesteps, start_x=None, start_y=None):
    """
    Generate realistic random walk trajectories on city streets
    
    Args:
        timesteps: Number of time steps, should equal time_max
        start_x, start_y: Optional starting position
    """
    # Ensure sufficient points are generated
    timesteps = max(timesteps, time_max)
    
    # If no starting point specified, choose a random intersection
    if start_x is None or start_y is None:
        # Start at intersections, not just at grid boundaries
        possible_x = [i * GRID_SIZE for i in range(GRID_NUM + 1)]
        possible_y = [i * GRID_SIZE for i in range(GRID_NUM + 1)]
        start_x = random.choice(possible_x)
        start_y = random.choice(possible_y)
    
    # Initialize speed and direction
    speed = random.choice([5, 10, 15])  # Moderate initial speed
    dirs = ["up", "right", "down", "left"]
    
    # Choose initial direction that leads into the grid
    if start_x == 0:
        dir = "right"  # If at left edge, go right
    elif start_x == MAX_COORD:
        dir = "left"   # If at right edge, go left
    elif start_y == 0:
        dir = "up"     # If at bottom edge, go up
    elif start_y == MAX_COORD:
        dir = "down"   # If at top edge, go down
    else:
        dir = random.choice(dirs)  # If internal, choose random
    
    # Initialize coordinate array
    coords = np.zeros((timesteps, 2))
    coords[0][0] = start_x
    coords[0][1] = start_y
    
    # Track how many steps we've moved in current direction
    steps_in_direction = 0
    max_steps_same_dir = random.randint(3, 10)  # Vary path lengths
    
    # Generate trajectory points
    for t in range(1, timesteps):
        x, y = coords[t-1][0], coords[t-1][1]
        
        # At intersections, can potentially change direction
        at_intersection = (x % GRID_SIZE == 0 and y % GRID_SIZE == 0)
        
        # Also consider changing direction after moving some distance in same direction
        steps_in_direction += 1
        change_direction_probability = 0.2  # Base probability
        
        # Increase probability of turning if we've gone straight for a while
        if steps_in_direction > max_steps_same_dir:
            change_direction_probability = 0.7
        
        if at_intersection and random.random() < change_direction_probability:
            # Prepare valid directions based on current position
            possible_dirs = []
            
            # Only allow directions that lead to valid roads
            if x > 0:
                possible_dirs.append("left")
            if x < MAX_COORD:
                possible_dirs.append("right")
            if y > 0:
                possible_dirs.append("down")
            if y < MAX_COORD:
                possible_dirs.append("up")
            
            # Avoid U-turns (prefer not to go back the way we came)
            opposite = {"up": "down", "down": "up", "left": "right", "right": "left"}
            if opposite[dir] in possible_dirs and len(possible_dirs) > 1 and random.random() < 0.7:
                possible_dirs.remove(opposite[dir])
            
            # Choose a new direction
            if possible_dirs:  # Only change if there are valid options
                dir = random.choice(possible_dirs)
                steps_in_direction = 0
                max_steps_same_dir = random.randint(3, 10)  # Reset max steps for new direction
                
                # Update speed based on the new road
                if dir in ["up", "down"]:  # Vertical street
                    street_idx = int(x // GRID_SIZE)
                    if street_idx < len(traffic_conditions['vertical']):
                        traffic_type = traffic_conditions['vertical'][street_idx]
                        speed = SPEEDS[traffic_type] * random.uniform(0.9, 1.1)
                else:  # Horizontal street
                    street_idx = int(y // GRID_SIZE)
                    if street_idx < len(traffic_conditions['horizontal']):
                        traffic_type = traffic_conditions['horizontal'][street_idx]
                        speed = SPEEDS[traffic_type] * random.uniform(0.9, 1.1)
        
        # Calculate next position based on direction and speed
        # Also ensure we don't exceed road boundaries
        if dir == "up":
            next_y = y + speed
            # If we'd overshoot an intersection, stop at the intersection
            if y % GRID_SIZE != 0 and next_y // GRID_SIZE > y // GRID_SIZE:
                next_y = ((y // GRID_SIZE) + 1) * GRID_SIZE
            y = min(next_y, MAX_COORD)
        elif dir == "right":
            next_x = x + speed
            if x % GRID_SIZE != 0 and next_x // GRID_SIZE > x // GRID_SIZE:
                next_x = ((x // GRID_SIZE) + 1) * GRID_SIZE
            x = min(next_x, MAX_COORD)
        elif dir == "down":
            next_y = y - speed
            if y % GRID_SIZE != 0 and next_y // GRID_SIZE < y // GRID_SIZE:
                next_y = (y // GRID_SIZE) * GRID_SIZE
            y = max(next_y, 0)
        elif dir == "left":
            next_x = x - speed
            if x % GRID_SIZE != 0 and next_x // GRID_SIZE < x // GRID_SIZE:
                next_x = (x // GRID_SIZE) * GRID_SIZE
            x = max(next_x, 0)
        
        # Save new position
        coords[t][0] = x
        coords[t][1] = y
        
        # If we're at a grid edge, ensure next move is inward
        if x == 0 and dir == "left":
            dir = "right"
            steps_in_direction = 0
        elif x == MAX_COORD and dir == "right":
            dir = "left"
            steps_in_direction = 0
        elif y == 0 and dir == "down":
            dir = "up"
            steps_in_direction = 0
        elif y == MAX_COORD and dir == "up":
            dir = "down"
            steps_in_direction = 0
    
    return coords

def cart_to_polar(x, y):
    """
    将笛卡尔坐标转换为极坐标
    """
    r = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)
    return r, phi

def polar_to_cart(r, phi):
    """
    将极坐标转换为笛卡尔坐标
    """
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    return x, y

class Vehicle:
    def __init__(self, phi=None, r0=None, stddev_delta_varphi=None, varphi0=None, mean_delta_r=None):
        """Initialize vehicle using city grid random walk model"""
        # 确保time_max值正确
        from system_paras import time_max, qlen_thres_vehicle
        print(f"Initializing vehicle arrays with time_max = {time_max}")
     
        # 初始化任务和队列相关数组
        self.arrival_task = np.zeros(time_max)
        self.queue_length = np.zeros(time_max)
        self.vq_qlen_penalty = np.zeros(time_max)
        
        # 初始化计算资源相关数组
        self.cpu_frequency = np.zeros(time_max)
        self.tasks_computed_locally = np.zeros(time_max)
        
        # 初始化任务卸载跟踪数组
        self.tasks_offloaded_to_edge = np.zeros(time_max)    # 追踪卸载到边缘服务器的任务
        self.tasks_offloaded_to_cloud = np.zeros(time_max)   # 追踪卸载到云服务器的任务
        
        # 初始化功耗相关数组
        self.power_transmit = np.zeros(time_max)              # 传输功耗
        self.power_local_computation = np.zeros(time_max)     # 本地计算功耗
        self.pw_total = np.zeros(time_max)                    # 总功耗
        
        # Add all intersection points
        possible_starts = []
        for i in range(GRID_NUM + 1):
            for j in range(GRID_NUM + 1):
                possible_starts.append((i * GRID_SIZE, j * GRID_SIZE))
        
        # Choose a random starting point from all intersections
        start_x, start_y = random.choice(possible_starts)
        
        # Generate path with exactly time_max points
        coords = create_random_walk(time_max, start_x, start_y)
        
        # Ensure we have exactly time_max points
        self.cartesian_coords = coords[:time_max]
        if len(self.cartesian_coords) < time_max:
            # Fill remaining points if needed
            last_point = self.cartesian_coords[-1]
            padding = np.tile(last_point, (time_max - len(self.cartesian_coords), 1))
            self.cartesian_coords = np.vstack((self.cartesian_coords, padding))
        
        # 初始化极坐标数组
        self.radius = np.zeros(time_max)
        self.varphi = np.zeros(time_max)
        
        # 计算场景中心点坐标 - 边缘服务器位置
        center_x, center_y = MAX_COORD / 2, MAX_COORD / 2
        
        # 向量化计算极坐标，避免逐元素循环
        x_centered = self.cartesian_coords[:, 0] - center_x
        y_centered = self.cartesian_coords[:, 1] - center_y
        self.radius = np.sqrt(x_centered**2 + y_centered**2)
        self.varphi = np.arctan2(y_centered, x_centered)
        
        # 保存初始方向信息
        self.phi = 0  # 不再需要，保留以兼容原代码
        
        # 计算信道增益
        self._calculate_channel_gain()
        self._ensure_local_error_trace()
        
        # Initialize power consumption and task variables
        self.tasks_offloaded_to_server = np.zeros(time_max)     

    def _ensure_local_error_trace(self):
        if hasattr(self, 'local_error_trace') and len(self.local_error_trace) == time_max:
            return
        trace_rng = np.random.default_rng(_vehicle_trace_seed(self.cartesian_coords))
        self.local_error_trace = trace_rng.uniform(-error_level, error_level, size=time_max) if error_level > 0 else np.zeros(time_max)
        
    def _calculate_channel_gain(self):
        """统一计算信道增益的私有方法，避免代码重复"""
        # Channel gain of the vehicle-EDGE link (Edge)
        theta = np.arctan(Edge_altitude / self.radius)  # elevation angle btw vehicle and Edge
        PLOS = 1 / (1 + a_LOS * np.exp(-b_LOS * (theta - a_LOS)))
        fading = dB((mean_fading_log + stddev_fading_log * rng.standard_normal(time_max)))
        self.channel_gain_nofading = (PLOS + zeta_LOS * (1 - PLOS)) * g0 / (Edge_altitude**2 + self.radius**2)**(gamma/2)
        self.channel_gain = self.channel_gain_nofading * fading
        
        # Channel gain of the vehicle-mBS link (Cloud)
        fading_Cloud = dB((mean_fading_log_BS + stddev_fading_log_BS * rng.standard_normal(time_max)))
        self.channel_gain_BS = fading_Cloud * g0 / d_macroBS**gamma
        
    def generate_channel_gain(self, t, is_cloud=False):
        """重用统一的信道增益计算方法，确保始终能获得有效的信道增益"""
        # 确保信道增益属性存在
        if not hasattr(self, 'channel_gain_BS') or self.channel_gain_BS is None:
            self._calculate_channel_gain()
        
        # 返回相应的信道增益
        if is_cloud:
            return self.channel_gain_BS[t] if t < len(self.channel_gain_BS) else 0
        else:
            return self.channel_gain[t] if t < len(self.channel_gain) else 0
    
    def __getattr__(self, name):
        """处理属性访问时的回退逻辑，确保在访问不存在的关键属性时能自动计算"""
        if name == 'channel_gain_BS':
            # 如果尝试访问channel_gain_BS但它不存在，计算它
            print(f"自动计算缺失属性: {name}")
            self._calculate_channel_gain()
            return self.channel_gain_BS
        elif name == 'channel_gain' or name == 'channel_gain_nofading':
            # 同样处理channel_gain相关属性
            print(f"自动计算缺失属性: {name}")
            self._calculate_channel_gain()
            return getattr(self, name)
        # 对于其他属性，保持正常的属性错误
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    #### Compute tasks locally: 
    def opt_fcpu_local(self, t, tasks_backlog, VQ_local_i):
        '''
        Arguments:
        - tasks_backlog = tasks (in the queue at the end of the previous slot) - tasks (offloaded)
        - VQ_local = virtual queue for penalty if qlen > a specific threshold
        - error_level = 预测偏差率，范围[0,1]，0表示无偏差，0.1表示10%的偏差
    
        Return: 
        cpu_frequency, tasks_computed_locally, power_local_computation
        '''
        tasks_backlog_sum = tasks_backlog + VQ_local_i
    
        # 计算理想的CPU频率
        cpu_freq_optimal_est = np.min([
            np.min([fcpu_max, tasks_backlog * cycles_per_bit / slot_len]), 
            np.sqrt(tasks_backlog_sum*slot_len/(3*kappa*Vlyapunov*cycles_per_bit))
        ])
    
        # 添加预测偏差
        if error_level > 0:
            self._ensure_local_error_trace()
            error_factor = self.local_error_trace[t]
            delta_cpu_freq = error_factor# * cpu_freq_optimal_est
            cpu_freq_optimal = cpu_freq_optimal_est + delta_cpu_freq
        
            # 确保偏差后的频率不超过最大频率限制
            cpu_freq_optimal = min(cpu_freq_optimal, fcpu_max)
            cpu_freq_optimal = max(cpu_freq_optimal, 0)
        else:
            cpu_freq_optimal = cpu_freq_optimal_est
    
        # 计算功耗和处理任务数量
        pw_computation_local = kappa * cpu_freq_optimal**3      # power consumption for local computation 
        tasks_computed_locally = slot_len * cpu_freq_optimal / cycles_per_bit  # update task computed locally
    
        return (cpu_freq_optimal, pw_computation_local, tasks_computed_locally)
   
    
    ##### Update the queue length after task computation and task offloading 
    def update_queue(self, t): 
        if t+1 < time_max:          # so that (t+1) <= (time_max-1)
            self.queue_length[t+1] = self.arrival_task[t] + np.max([0, self.queue_length[t] - \
                (self.tasks_computed_locally[t] + self.tasks_offloaded_to_server[t])])
            self.vq_qlen_penalty[t+1] = np.max([0, self.vq_qlen_penalty[t] + scale_vq * (self.queue_length[t+1] - self.qlen_thres)])

    ##### Update power consumption, note: power, not energy -> do not count slot_len 
    def update_power(self, t):
        self.pw_total[t] = self.power_local_computation[t] + self.power_transmit[t] 

    def offload_tasks(self, t, edge_server, cloud_server):
        # Adjust task offloading based on current location and channel conditions
        edge_offload = min(self.queue_length[t], edge_server.available_capacity(t))
        cloud_offload = min(self.queue_length[t] - edge_offload, cloud_server.available_capacity(t))
        self.tasks_offloaded_to_server[t] = edge_offload + cloud_offload
        return edge_offload, cloud_offload

def create_vehicle_movement_animation(vehicles, save_path):
    """Create and save animation of vehicle movement trajectories"""
    print("Starting to create vehicle movement animation...")
    
    # Initialize figure
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Draw city grid
    # Horizontal streets
    for i, y in enumerate(STREETS_H):
        if i < len(traffic_conditions['horizontal']):
            traffic_type = traffic_conditions['horizontal'][i]
            if traffic_type == 'fast':
                color = 'green'
            elif traffic_type == 'normal':
                color = 'orange'
            else:  # slow
                color = 'red'
            ax.plot([0, MAX_COORD], [y, y], color=color, linewidth=2.5, alpha=0.7)
    
    # Vertical streets
    for i, x in enumerate(STREETS_V):
        if i < len(traffic_conditions['vertical']):
            traffic_type = traffic_conditions['vertical'][i]
            if traffic_type == 'fast':
                color = 'green'
            elif traffic_type == 'normal':
                color = 'orange'
            else:  # slow
                color = 'red'
            ax.plot([x, x], [0, MAX_COORD], color=color, linewidth=2.5, alpha=0.7)
    
    # Mark city blocks
    for i in range(GRID_NUM):
        for j in range(GRID_NUM):
            block_text = f"Block {i+1}-{j+1}"
            ax.text(i*GRID_SIZE + GRID_SIZE/2, j*GRID_SIZE + GRID_SIZE/2, 
                     block_text, fontsize=9, ha='center', va='center', 
                     bbox=dict(facecolor='white', alpha=0.5))
    
    # Draw edge server position
    center_x, center_y = MAX_COORD/2, MAX_COORD/2
    edge_server = ax.plot(center_x, center_y, 'k^', markersize=12, label="Edge Server")[0]
    
    # Add cloud server position
    cloud_x = MAX_COORD + 200
    cloud_y = MAX_COORD / 2
    cloud_server = ax.plot(cloud_x, cloud_y, 'bs', markersize=15, label="Cloud Server")[0]
    
    # Add connection line between edge and cloud
    ax.plot([center_x, cloud_x], [center_y, cloud_y], 'b--', linewidth=1.5, alpha=0.6)
    
    # 为每辆车创建一个点对象用于动画
    vehicle_colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'purple', 'brown', 'olive']
    n_plot = min(num_vehicles, len(vehicle_colors))
    
    # 存储每辆车的轨迹线条和当前位置点
    vehicle_traces = []
    vehicle_markers = []
    
    # 初始化时间文本
    time_text = ax.text(0.05, 0.95, '', transform=ax.transAxes, fontsize=12,
                       bbox=dict(facecolor='white', alpha=0.7))
    
    # 初始化 - 为每个车辆创建一个带有初始点的轨迹线和标记
    for i in range(n_plot):
        # 确保每辆车至少有一个点
        initial_x = vehicles[i].cartesian_coords[0, 0]
        initial_y = vehicles[i].cartesian_coords[0, 1]
        
        # 创建轨迹线 - 使用初始点避免空序列
        trace, = ax.plot([initial_x], [initial_y], color=vehicle_colors[i], lw=2, alpha=0.5, label=f"车辆 {i+1} 轨迹")
        vehicle_traces.append(trace)
        
        # 创建当前位置标记 - 使用初始点避免空序列
        marker, = ax.plot([initial_x], [initial_y], 'o', color=vehicle_colors[i], markersize=8, label=f"车辆 {i+1}")
        vehicle_markers.append(marker)
    
    # 设置图表属性
    ax.set_xlim(-50, cloud_x + 100)
    ax.set_ylim(-50, MAX_COORD+50)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('Vehicle Movement Trajectories in City Road Network')
    
    # Add legend - show each vehicle only once
    handles = [edge_server, cloud_server] + vehicle_markers
    labels = ["Edge Server", "Cloud Server"] + [f"Vehicle {i+1}" for i in range(n_plot)]
    ax.legend(handles=handles, labels=labels, loc='upper right')
    
    # Add traffic condition explanation
    fig.text(0.10, 0.05, "Road Colors: Green=Fast(40m/s), Orange=Normal(25m/s), Red=Congested(15m/s)", 
               fontsize=10, bbox=dict(facecolor='white', alpha=0.7))
    
    # 获取所有车辆轨迹中的最大帧数
    max_frames = 0
    for v in vehicles[:n_plot]:
        max_frames = max(max_frames, len(v.cartesian_coords))
    
    # 限制帧数以避免动画过长，但确保覆盖整个时间范围
    total_frames = min(300, max_frames)  # 最多300帧
    frame_step = max(1, max_frames // total_frames)
    
    # 定义更新函数
    def update(frame):
        # 计算实际时间索引，确保最后一帧是最终状态
        if frame == total_frames - 1:
            frame_idx = max_frames - 1
        else:
            frame_idx = frame * frame_step
        
        # 更新时间文本
        current_time = frame_idx * slot_len
        time_text.set_text(f'Time: {current_time:.2f} s ({frame_idx}/{max_frames-1})')
        
        # 对于每辆车，更新轨迹和当前位置
        for i, vehicle in enumerate(vehicles[:n_plot]):
            if frame_idx < len(vehicle.cartesian_coords):
                # 获取当前时间点及之前的所有坐标
                x_trace = vehicle.cartesian_coords[:frame_idx+1, 0]
                y_trace = vehicle.cartesian_coords[:frame_idx+1, 1]
                
                # 确保至少有一个点
                if len(x_trace) > 0:
                    # 更新轨迹线
                    vehicle_traces[i].set_data(x_trace, y_trace)
                    
                    # 更新当前位置标记 - 将单个值转换为列表
                    vehicle_markers[i].set_data([x_trace[-1]], [y_trace[-1]])
                
        return [time_text] + vehicle_traces + vehicle_markers
    
    # 创建动画
    print(f"创建动画，总共 {total_frames} 帧...")
    
    # 使用animation对象而不是FuncAnimation，避免自动添加到全局列表
    anim = animation.FuncAnimation(
        fig, update, frames=total_frames, interval=50, blit=True, repeat=False
    )
    
    # 保存为GIF
    print(f"保存动画到 {save_path}...")
    
    # 检查pillow库是否安装，使用不同的写入方法
    success = False
    
    # 首先尝试使用pillow (最常见)
    try:
        writer = animation.PillowWriter(fps=15)
        anim.save(save_path, writer=writer, dpi=150)
        print(f"使用'pillow'保存动画成功")
        success = True
    except Exception as e:
        print(f"使用'pillow'保存动画失败: {str(e)}")
    
    # 如果pillow失败，尝试使用ffmpeg
    if not success:
        try:
            writer = animation.FFMpegWriter(fps=15)
            anim.save(save_path, writer=writer)
            print(f"使用'ffmpeg'保存动画成功")
            success = True
        except Exception as e:
            print(f"使用'ffmpeg'保存动画失败: {str(e)}")
    
    # 如果ffmpeg也失败，尝试使用imagemagick
    if not success:
        try:
            writer = animation.ImageMagickWriter(fps=15)
            anim.save(save_path, writer=writer, dpi=150)
            print(f"使用'imagemagick'保存动画成功")
            success = True
        except Exception as e:
            print(f"使用'imagemagick'保存动画失败: {str(e)}")
    
    # 如果所有方法都失败，尝试最简单的方法
    if not success:
        try:
            print("尝试使用默认方法保存动画...")
            anim.save(save_path, fps=15, dpi=150)
            print("使用默认方法保存动画成功")
            success = True
        except Exception as e:
            print(f"所有尝试均失败，无法保存动画: {str(e)}")
    
    # 安全关闭图表，避免内存泄漏
    plt.close(fig)
    
    # 清理动画对象
    del anim
    
    return save_path if success else None

def gen_vehicles(seed=None, filepath=None, overwrite=False, save_plots=True):
    # 确保目录存在
    effective_seed = configure_vehicle_generation_seed(seed)
    current_dir = os.path.abspath(os.path.dirname(__file__))
    vehicles_folder = os.path.join(current_dir, "in_vehicles")
    ensure_dir(vehicles_folder)

    pickle_fn = build_vehicle_filename(seed=seed)
    chgain_fn = f"channel_gain_time_{total_time}s_slot_{slot_len:.2f}s.png"
    locations_fn = f"locations_time_{total_time}s_slot_{slot_len:.2f}s.png"

    pickle_filepath = filepath or os.path.join(vehicles_folder if seed is None else _vehicle_seed_folder(), pickle_fn)
    ensure_dir(os.path.dirname(pickle_filepath))
    
    # 打印完整文件路径
    print(f"pickle文件路径: {pickle_filepath}")
    print(f"位置图文件路径: {os.path.join(vehicles_folder, locations_fn)}")
    print(f"信道增益图文件路径: {os.path.join(vehicles_folder, chgain_fn)}")
    
    # 检查现有数据
    vehicles = None
    if os.path.exists(pickle_filepath) and not overwrite:
        import warnings
        warnings.warn(f'Data of vehicles existed, filepath = "{pickle_filepath}"')
        try:
            vehicles = load_data(pickle_filepath)
            print(f"从文件加载车辆数据: {pickle_filepath}")
            
            # 确保所有车辆对象都有必要的属性
            for vehicle in vehicles:
                if not hasattr(vehicle, 'channel_gain_BS'):
                    print("检测到车辆对象缺少channel_gain_BS属性，重新计算信道增益...")
                    # 确保vehicle有_calculate_channel_gain方法
                    if not hasattr(vehicle, '_calculate_channel_gain'):
                        # 如果没有该方法，动态添加
                        def calculate_gain_method(self):
                            theta = np.arctan(Edge_altitude / self.radius)
                            PLOS = 1 / (1 + a_LOS * np.exp(-b_LOS * (theta - a_LOS)))
                            fading = dB((mean_fading_log + stddev_fading_log * rng.standard_normal(time_max)))
                            self.channel_gain_nofading = (PLOS + zeta_LOS * (1 - PLOS)) * g0 / (Edge_altitude**2 + self.radius**2)**(gamma/2)
                            self.channel_gain = self.channel_gain_nofading * fading
                            
                            fading_Cloud = dB((mean_fading_log_BS + stddev_fading_log_BS * rng.standard_normal(time_max)))
                            self.channel_gain_BS = fading_Cloud * g0 / d_macroBS**gamma
                        
                        import types
                        vehicle._calculate_channel_gain = types.MethodType(calculate_gain_method, vehicle)
                    
                    # 计算信道增益
                    vehicle._calculate_channel_gain()
            
            return vehicles
        except Exception as e:
            print(f"加载车辆数据时出错: {str(e)}，将创建新数据")
    
    # 创建新的车辆数据
    print("开始创建新的车辆数据...")
    vehicles = []
    
    # 生成车辆对象
    for i in range(num_vehicles):
        vehicles.append(Vehicle())
    
    # 保存数据到文件
    try:
        save_data(vehicles, pickle_filepath)
        print(f'成功生成并保存车辆数据: seed={effective_seed}, "{pickle_filepath}"')
    except Exception as e:
        print(f"保存车辆数据时出错: {str(e)}")
    
    if not save_plots:
        return vehicles

    # 为绘图定义颜色
    lines_color = ['-b', '-g', '-r', '-c', '-m', '-k']
    dots_color = ['ob', 'og', 'or', 'oc', 'om', 'ok']
    n_plot = min(3, len(vehicles))
    
    # 设置matplotlib支持中文
    try:
        import matplotlib
        matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False
        print("已设置matplotlib支持中文显示")
    except Exception as e:
        print(f"设置中文字体时出错: {str(e)}")
    
    # 绘制车辆位置图
    try:
        print("开始绘制车辆位置图...")
        plt.figure(figsize=(12, 12))
        
        # 绘制城市网格
        # 水平街道
        for i, y in enumerate(STREETS_H):
            if i < len(traffic_conditions['horizontal']):
                traffic_type = traffic_conditions['horizontal'][i]
                if traffic_type == 'fast':
                    color = 'green'
                elif traffic_type == 'normal':
                    color = 'orange'
                else:  # slow
                    color = 'red'
                plt.plot([0, MAX_COORD], [y, y], color=color, linewidth=2.5, alpha=0.7)
        
        # 垂直街道
        for i, x in enumerate(STREETS_V):
            if i < len(traffic_conditions['vertical']):
                traffic_type = traffic_conditions['vertical'][i]
                if traffic_type == 'fast':
                    color = 'green'
                elif traffic_type == 'normal':
                    color = 'orange'
                else:  # slow
                    color = 'red'
                plt.plot([x, x], [0, MAX_COORD], color=color, linewidth=2.5, alpha=0.7)
        
        # 标记城市区块
        for i in range(GRID_NUM):
            for j in range(GRID_NUM):
                block_text = f"区块 {i+1}-{j+1}"
                plt.text(i*GRID_SIZE + GRID_SIZE/2, j*GRID_SIZE + GRID_SIZE/2, 
                         block_text, fontsize=14, ha='center', va='center', 
                         bbox=dict(facecolor='white', alpha=0.5))
        
        # 绘制边缘服务器位置
        center_x, center_y = MAX_COORD/2, MAX_COORD/2
        plt.plot(center_x, center_y, 'k^', markersize=12, label="边缘服务器")
        
        # 定义颜色和标记
        lines_color = ['-b', '-g', '-r', '-c', '-m', '-y', '-k', '--b']  # 扩展颜色列表
        dots_color = ['ob', 'og', 'or', 'oc', 'om', 'oy', 'ok', 'ob']
        n_plot = min(num_vehicles, len(lines_color))
        
        # 绘制车辆轨迹
        for idx, vehicle in enumerate(vehicles):
            if idx >= n_plot:
                break
            plt.plot(vehicle.cartesian_coords[:, 0], vehicle.cartesian_coords[:, 1], 
                     lines_color[idx], label=f"车辆 {idx+1}", linewidth=2)
            plt.plot(vehicle.cartesian_coords[0, 0], vehicle.cartesian_coords[0, 1], 
                     dots_color[idx], markersize=8)
            plt.plot(vehicle.cartesian_coords[-1, 0], vehicle.cartesian_coords[-1, 1], 
                     'x'+lines_color[idx][0], markersize=8)
        
        plt.xlim(-50, MAX_COORD+50)
        plt.ylim(-50, MAX_COORD+50)
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.xlabel('x (m)', fontsize=14)
        plt.ylabel('y (m)', fontsize=14)
        plt.title('城市道路网络中的车辆移动轨迹')
        
        # 将图例放置在右上角外侧，更紧凑的布局
        plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1.00), fontsize=9,
                  frameon=True, fancybox=True, shadow=True, framealpha=0.9)
        
        # 添加交通状况说明
        plt.figtext(0.15, 0.02, "道路颜色: 绿色=畅通(40m/s), 橙色=正常(25m/s), 红色=拥堵(15m/s)", 
                   fontsize=10, bbox=dict(facecolor='white', alpha=0.7))
        
        # 保存图像
        locations_path = os.path.join(vehicles_folder, locations_fn)
        print(f"正在保存位置图到: {locations_path}")
        
        # 保存图像
        plt.tight_layout()
        plt.savefig(locations_path, dpi=300, bbox_inches='tight')
        print(f"位置图保存成功: {locations_path}")
        plt.close()
        
        # 检查文件是否成功创建
        if os.path.exists(locations_path):
            print(f"已确认位置图文件创建成功: {locations_path}")
            print(f"文件大小: {os.path.getsize(locations_path)} 字节")
        else:
            print(f"警告: 保存图片后文件不存在: {locations_path}")
            
    except Exception as e:
        import traceback
        print(f"绘制或保存位置图时出错: {str(e)}")
        traceback.print_exc()
    
    # 绘制信道增益图
    try:
        print(f"开始绘制信道增益图...")
        plt.figure(figsize=(10, 6))
        
        # 清除之前的内容，解决可能的图形叠加问题
        plt.clf()
        
        # 确保有足够的颜色
        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']  # 简单颜色代码
        line_styles = ['-', '--', '-.', ':']  # 不同的线型
        
        n_plot = min(num_vehicles, len(colors))
        
        # 不要限制显示的时间范围，显示全部数据
        tmax = time_max  # 显示全部时间段
        
        for idx, vehicle in enumerate(vehicles):
            if idx >= n_plot:
                break
                
            color = colors[idx]  # 获取颜色
            
            # 绘制边缘服务器信道增益 - 使用实线
            plt.plot(range(0, time_max)[:tmax], 
                    to_dB(vehicle.channel_gain[:tmax]), 
                    linestyle='-', color=color, 
                    label=f"车辆 {idx+1}, 边缘", linewidth=1.5)
            
            # 绘制云服务器信道增益 - 使用虚线
            plt.plot(range(0, time_max)[:tmax], 
                    to_dB(vehicle.channel_gain_BS[:tmax]), 
                    linestyle='--', color=color, 
                    label=f"车辆 {idx+1}, 云", linewidth=1.5)
        
        plt.xlabel('时间槽', fontsize=14)
        plt.ylabel('信道增益 (dB)', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best', fontsize=10)
        plt.title('信道增益随时间变化', fontsize=14)
        plt.tight_layout()
        
        # 保存图像
        chgain_path = os.path.join(vehicles_folder, chgain_fn)
        print(f"正在保存信道增益图到: {chgain_path}")
        plt.savefig(chgain_path, dpi=300, bbox_inches='tight')
        print(f"信道增益图保存成功: {chgain_path}")
        
        # 显式关闭图形
        plt.close()
        
        # 检查文件是否成功创建
        if os.path.exists(chgain_path):
            print(f"已确认信道增益图文件创建成功: {chgain_path}")
            print(f"文件大小: {os.path.getsize(chgain_path)} 字节")
        
    except Exception as e:
        import traceback
        print(f"绘制或保存信道增益图时出错: {str(e)}")
        traceback.print_exc()
    
    return vehicles

def plot_vehicle_locations(vehicles):
    """Function to draw vehicle location map with enhanced trajectory visibility"""
    try:
        # Create storage folder
        current_dir = os.path.abspath(os.path.dirname(__file__))
        vehicles_folder = os.path.join(current_dir, "in_vehicles")
        ensure_dir(vehicles_folder)
        
        # Figure initialization
        # 增大画布尺寸，便于更高分辨率导出
        plt.figure(figsize=(18, 14))
        
        # Draw gray background roads as base layer
        # Horizontal roads
        for y in STREETS_H:
            plt.plot([0, MAX_COORD], [y, y], color='lightgray', linewidth=6, alpha=0.3, zorder=1)
        
        # Vertical roads
        for x in STREETS_V:
            plt.plot([x, x], [0, MAX_COORD], color='lightgray', linewidth=6, alpha=0.3, zorder=1)
        
        # Draw colored roads representing traffic conditions
        # Horizontal streets
        for i, y in enumerate(STREETS_H):
            if i < len(traffic_conditions['horizontal']):
                traffic_type = traffic_conditions['horizontal'][i]
                if traffic_type == 'fast':
                    color = 'green'
                elif traffic_type == 'normal':
                    color = 'orange'
                else:  # slow
                    color = 'red'
                plt.plot([0, MAX_COORD], [y, y], color=color, linewidth=2, alpha=0.7, zorder=2)
        
        # Vertical streets
        for i, x in enumerate(STREETS_V):
            if i < len(traffic_conditions['vertical']):
                traffic_type = traffic_conditions['vertical'][i]
                if traffic_type == 'fast':
                    color = 'green'
                elif traffic_type == 'normal':
                    color = 'orange'
                else:  # slow
                    color = 'red'
                plt.plot([x, x], [0, MAX_COORD], color=color, linewidth=2, alpha=0.7, zorder=2)
        
        # Mark city blocks
        for i in range(GRID_NUM):
            for j in range(GRID_NUM):
                block_text = f"Block {i+1}-{j+1}"
                # 增大区块标签字体
                plt.text(i*GRID_SIZE + GRID_SIZE/2, j*GRID_SIZE + GRID_SIZE/2, 
                         block_text, fontsize=20, ha='center', va='center', 
                         bbox=dict(facecolor='white', alpha=0.5), zorder=3)
        
        # Draw edge server position (center of the grid)
        center_x, center_y = MAX_COORD/2, MAX_COORD/2
        plt.plot(center_x, center_y, 'k^', markersize=20, label="Edge Server", zorder=5)
        
        # Add cloud server position outside the grid
        cloud_x = MAX_COORD + 200  # Position cloud server to the right of the grid
        cloud_y = MAX_COORD / 2    # Same y-level as the edge server
        
        # Draw cloud server with a distinctive marker
        plt.plot(cloud_x, cloud_y, 'bs', markersize=20, label="Cloud Server", zorder=5)
        '''# 增大注释字体
        plt.annotate("Distance to Cloud: "+str(d_macroBS)+"m", 
                     xy=(cloud_x, cloud_y), xytext=(cloud_x-100, cloud_y+50),
                     arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2"),
                     bbox=dict(boxstyle="round,pad=0.3", fc="skyblue", alpha=0.8),
                     fontsize=20, zorder=6)'''
        
        # Define colors and markers - using more prominent colors and thicker lines
        colors = ['blue', 'red', 'purple', 'green', 'darkorange', 'magenta', 'cyan', 'brown']
        line_styles = ['-', '--', '-.', ':']
        marker_styles = ['o', 's', '^', 'D', 'v', 'p', '*', 'h']
        
        n_plot = min(num_vehicles, len(colors))
        
        # Draw vehicle trajectories with bold lines - 修复格式错误
        for idx, vehicle in enumerate(vehicles):
            if idx >= n_plot:
                break
                
            # 分别设置线型和颜色，而不是组合在一起
            linestyle = line_styles[idx % len(line_styles)]
            color = colors[idx % len(colors)]
            marker = marker_styles[idx % len(marker_styles)]
            
            # 绘制轨迹
            plt.plot(vehicle.cartesian_coords[:, 0], vehicle.cartesian_coords[:, 1], 
                    linestyle=linestyle, color=color, 
                    label=f"Vehicle {idx+1}", linewidth=3, zorder=4)
            
            # 绘制起点
            plt.plot(vehicle.cartesian_coords[0, 0], vehicle.cartesian_coords[0, 1], 
                    marker=marker, color=color, 
                    markersize=10, zorder=4)
            
            # 绘制终点
            plt.plot(vehicle.cartesian_coords[-1, 0], vehicle.cartesian_coords[-1, 1], 
                    marker='x', color=color, markersize=10, zorder=4)
        
        plt.xlim(-50, cloud_x + 50)
        plt.ylim(-50, MAX_COORD+50)
        plt.grid(True, linestyle='--', alpha=0.3)
        # 增大坐标轴与标题字体
        plt.xlabel('x (m)', fontsize=20)
        plt.ylabel('y (m)', fontsize=20)
        #plt.title('Vehicle Movement Trajectories in City Road Network', fontsize=20)
        # 增大刻度字体
        ax = plt.gca()
        ax.tick_params(axis='both', labelsize=20)
        
        # 增大图例字体
        plt.legend(
            loc='upper left',
            bbox_to_anchor=(0.815, 1.00),  # 向右移动图例
            fontsize=20,                  # 增大字体
            frameon=True,
            fancybox=True,
            shadow=True,
            framealpha=0.9
        )
        
        # 增大说明文字字体
        plt.figtext(0.10, 0.965, "Road Colors: Green=Fast(40m/s), Orange=Normal(25m/s), Red=Congested(15m/s)", 
                    fontsize=20, bbox=dict(facecolor='white', alpha=0.7))

        # Save image - Use a more distinctive filename
        locations_fn = f"vehicle_trajectories_with_cloud_{total_time}s.png"
        locations_path = os.path.join(vehicles_folder, locations_fn)
        
        # 保存图像
        plt.tight_layout()
        # 提升导出分辨率
        plt.savefig(locations_path, dpi=800, bbox_inches='tight')
        print(f"Enhanced location map saved successfully: {locations_path}")
        plt.close()
        
        # Verify the file exists
        if os.path.exists(locations_path):
            print(f"已确认位置图文件创建成功: {locations_path}")
            print(f"文件大小: {os.path.getsize(locations_path)} 字节")
        else:
            print(f"警告: 保存图片后文件不存在: {locations_path}")
        
        return locations_path
        
    except Exception as e:
        import traceback
        print(f"Error plotting vehicle locations: {str(e)}")
        traceback.print_exc()
        return None

# Main function to generate or load vehicles and plot trajectories
def generate_and_plot_vehicles(plot_type="all"):
    """Main function to generate/load vehicles and create all plots"""
    print(f"Generating vehicle data and plots (type: {plot_type})...")
    
    # Step 1: Generate or load vehicle data
    vehicles = gen_vehicles()
    
    # Step 2: Create enhanced location plot with both Edge and Cloud servers
    if plot_type in ["all", "locations"]:
        print("\n========== Creating Enhanced Location Map ==========")
        location_file = plot_vehicle_locations(vehicles)
        if location_file:
            print(f"Vehicle location map saved to: {location_file}")
    
    # Step 3: Create channel gain plots
    if plot_type in ["all", "channel"]:
        print("\n========== Creating Channel Gain Plot ==========")
        chgain_file = plot_channel_gains(vehicles)
        if chgain_file:
            print(f"Channel gain plot saved to: {chgain_file}")
    
    # Step 4: Create animation
    if plot_type in ["all", "animation"]:
        print("\n========== Creating Animation ==========")
        animation_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                     "in_vehicles", 
                                     f"vehicle_movement_animation_{total_time}s.gif")
        
        if not os.path.exists(animation_file):
            try:
                print("Animation file does not exist, creating new animation...")
                create_vehicle_movement_animation(vehicles, animation_file)
                print(f"Vehicle movement animation saved to: {animation_file}")
            except Exception as e:
                import traceback
                print(f"Failed to create animation: {str(e)}")
                traceback.print_exc()
        else:
            print(f"Animation file already exists, skipping creation: {animation_file}")
    
    # Confirm all files were created
    print("\n========== File Generation Summary ==========")
    try:
        vehicles_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "in_vehicles")
        print("Generated files in directory:")
        for file in os.listdir(vehicles_folder):
            if file.endswith('.png') or file.endswith('.gif'):
                file_path = os.path.join(vehicles_folder, file)
                file_size = os.path.getsize(file_path)
                print(f" - {file} ({file_size} bytes)")
    except Exception as e:
        print(f"Error listing directory contents: {str(e)}")
            
    print("\nVehicle trajectory generation complete!")

def plot_channel_gains(vehicles):
    """Create a dedicated plot for channel gains to both Edge and Cloud servers"""
    try:
        # Create storage folder
        current_dir = os.path.abspath(os.path.dirname(__file__))
        vehicles_folder = os.path.join(current_dir, "in_vehicles")
        ensure_dir(vehicles_folder)
        
        # Improved channel gain visualization
        plt.figure(figsize=(12, 8))
        
        # Define color schemes for better differentiation
        edge_colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'purple']
        cloud_colors = ['darkblue', 'darkgreen', 'darkred', 'darkcyan', 'darkmagenta', 'olive', 'gray', 'indigo']
        line_styles = ['-', '--', '-.', ':']
        
        # Limit number of vehicles to plot
        n_plot = min(num_vehicles, len(edge_colors))
        
        # 确保所有车辆都有必要的信道增益属性
        for vehicle in vehicles[:n_plot]:
            if not hasattr(vehicle, 'channel_gain_BS'):
                print("检测到车辆缺少channel_gain_BS属性，尝试计算...")
                if hasattr(vehicle, '_calculate_channel_gain'):
                    vehicle._calculate_channel_gain()
                else:
                    print("警告：车辆对象没有_calculate_channel_gain方法，无法生成信道增益")
                    return None
        
        # Draw legends for edge and cloud separately for clarity
        for idx, vehicle in enumerate(vehicles):
            if idx >= n_plot:
                break
                
            # Plot edge server channel gain with solid line
            edge_line, = plt.plot(range(0, time_max), 
                            to_dB(vehicle.channel_gain), 
                            color=edge_colors[idx], 
                            linestyle=line_styles[idx % len(line_styles)],
                            linewidth=1.5,
                            label=f"Vehicle {idx+1} to Edge")
            
            # Plot cloud server channel gain with dashed line
            cloud_line, = plt.plot(range(0, time_max), 
                            to_dB(vehicle.channel_gain_BS), 
                            color=cloud_colors[idx],
                            linestyle=line_styles[(idx+2) % len(line_styles)],
                            linewidth=1.5, 
                            label=f"Vehicle {idx+1} to Cloud")
        
        # Add horizontal line showing minimum acceptable channel gain (if applicable)
        # plt.axhline(y=-100, color='red', linestyle='--', label="Minimum Required Gain")
        
        # Improve plot formatting
        plt.xlabel('Time Slots', fontsize=14)
        plt.ylabel('Channel Gain (dB)', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.title('Channel Gain Variation Over Time for Edge and Cloud Connections', fontsize=14)
        
        # Create two-column legend
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=10)
        
        # Add explanatory text
        plt.figtext(0.5, 0.01, 
                   "Cloud channel exhibits greater variance due to increased distance and environmental factors",
                   ha='center', fontsize=10, 
                   bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'))
        
        # Save the plot
        chgain_fn = f"channel_gain_edge_cloud_comparison_{total_time}s.png"
        chgain_path = os.path.join(vehicles_folder, chgain_fn)
        plt.tight_layout()
        plt.savefig(chgain_path, dpi=300, bbox_inches='tight')
        print(f"Channel gain comparison saved successfully: {chgain_path}")
        plt.close()
        
        # Verify file creation
        if os.path.exists(chgain_path):
            print(f"确认信道增益文件创建成功: {chgain_path}")
            print(f"文件大小: {os.path.getsize(chgain_path)} 字节")
        
        return chgain_path
        
    except Exception as e:
        import traceback
        print(f"Error plotting channel gains: {str(e)}")
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # 为避免多次图像渲染错误，在入口处设置非交互模式
    plt.ioff()  # 关闭交互模式
    
    # 创建in_vehicles目录
    try:
        current_dir = os.path.abspath(os.path.dirname(__file__))
        vehicles_folder = os.path.join(current_dir, "in_vehicles")
        ensure_dir(vehicles_folder)
        print(f"Ensured output directory exists: {vehicles_folder}")
    except Exception as e:
        print(f"Error creating directory: {str(e)}")
    
    # Force regeneration of all images if they already exist
    try:
        for filename in os.listdir(vehicles_folder):
            if filename.endswith('.png') or filename.endswith('.gif'):
                filepath = os.path.join(vehicles_folder, filename)
                os.remove(filepath)
                print(f"Removed existing file: {filepath}")
    except Exception as e:
        print(f"Error cleaning directory: {str(e)}")
    
    # 检查是否有命令行参数用于指定绘图类型
    import sys
    plot_type = "all"  # 默认绘制所有图表
    if len(sys.argv) > 1:
        plot_type = sys.argv[1].lower()
    
    # 强制执行所有绘图
    print("\n========== Starting Vehicle Trajectory Generation ==========")
    generate_and_plot_vehicles(plot_type)
    
    print("\n========== ALL DONE ==========")
    # List all generated files
    try:
        print("\nFinal list of generated files:")
        for filename in os.listdir(vehicles_folder):
            if filename.endswith('.png') or filename.endswith('..gif'):
                filepath = os.path.join(vehicles_folder, filename)
                print(f" - {filename} ({os.path.getsize(filepath)} bytes)")
    except Exception as e:
        print(f"Error listing files: {str(e)}")


