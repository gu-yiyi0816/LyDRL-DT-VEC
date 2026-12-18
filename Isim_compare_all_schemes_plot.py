import os
import pickle
import matplotlib
matplotlib.use('Agg')  # 设置后端
import matplotlib.pyplot as plt
plt.rcdefaults()
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 30,
    'axes.titlesize': 22,
    'axes.labelsize': 32,
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
    'legend.fontsize': 20,
    'figure.titlesize': 26,
    'lines.linewidth': 2.5,
    'lines.markersize': 8,
    'text.usetex': False,
    'text.color': 'black',
    'axes.labelcolor': 'black',
    'axes.titlecolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'legend.labelcolor': 'black',
    'mathtext.fontset': 'stix',
    'mathtext.default': 'regular',
})
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# 统一的字体和样式设置 - 修改为需要的字号
SMALL_SIZE = 24
MEDIUM_SIZE = 30
BIGGER_SIZE = 30
LARGE_SIZE = 30
AXIS_LABEL_SIZE = 32
LEGEND_SIZE = 20
TITLE_SIZE = 24  # 标题字体大小

# 统一的线条和标记设置
LINE_WIDTH = 2.5
MARKER_SIZE = 0
GRID_ALPHA = 0.3

# 固定队列阈值（来自 system_paras.py）
# 车辆侧阈值: 15e3 bits -> 15 kbits
# 边缘侧阈值: 3e3 bits -> 3 kbits
Q_THRESHOLD_USER_KBITS = 15e3 / 1e3
Q_THRESHOLD_EDGE_KBITS = 3e3 / 1e3

# 移除 plt.rcdefaults() 调用，确保设置不被复位
# 一次性全局设置字体和样式
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': MEDIUM_SIZE,
    'axes.titlesize': TITLE_SIZE,       # 标题大小
    'axes.labelsize': AXIS_LABEL_SIZE,  # 轴标签大小
    'xtick.labelsize': SMALL_SIZE,      # 刻度标签大小
    'ytick.labelsize': SMALL_SIZE,      # 刻度标签大小
    'legend.fontsize': LEGEND_SIZE,     # 图例大小
    'figure.titlesize': BIGGER_SIZE,
    'lines.linewidth': LINE_WIDTH,
    'lines.markersize': MARKER_SIZE,
    'figure.dpi': 300,                  # 统一设置DPI为600
    'savefig.dpi': 300,                 # 统一设置DPI为600
    'text.usetex': False,               # 禁用LaTeX渲染
    'mathtext.fontset': 'stix',         # 使用STIX字体集
    'mathtext.default': 'regular',
    'text.color': 'black',              # 确保文本颜色为纯黑
    'axes.labelcolor': 'black',         # 确保坐标轴标签为纯黑
    'axes.titlecolor': 'black',         # 确保标题颜色为纯黑
    'xtick.color': 'black',             # 确保x轴刻度标签为纯黑
    'ytick.color': 'black',             # 确保y轴刻度标签为纯黑
    'legend.labelcolor': 'black'        # 确保图例文本为纯黑
})

# 新增：是否在绘图前检查pickle键名
ENABLE_PICKLE_KEYS_INSPECTION = True
# 新增：简单数据缓存，供各处复用
_data_cache = {}

def save_png_and_pdf(fig, png_path, **savefig_kwargs):
    pdf_path = os.path.splitext(png_path)[0] + '.pdf'
    for path in (png_path, pdf_path):
        if os.path.exists(path):
            os.remove(path)
    fig.savefig(png_path, **savefig_kwargs)
    fig.savefig(pdf_path, **savefig_kwargs)
    return pdf_path

# 统一的标签映射函数
def get_scheme_display_name(scheme):
    """
    统一的方案名称映射，用于图例显示
    """
    scheme_mapping = {
        "learning": "LyDRL",
        "ppo": "PPO",
        "ddpg": "DDPG",
        "sac": "SAC",
        "q-learning": "Q-learning",
        "greedy (chgain)": "Channel-Gain Greedy",
        "greedy (qlen)": "Queue-Length Greedy", 
        "exhausted search": "Exhaustive Search"
    }
    return scheme_mapping.get(scheme, scheme)


DEFAULT_SCHEME_STYLE = {"color": "black", "linestyle": "-", "marker": ".", "markersize": 4}

SCHEME_STYLES = {
    "learning": {"color": "black", "linestyle": "-", "marker": "o", "markersize": MARKER_SIZE},
    "ppo": {"color": "crimson", "linestyle": "--", "marker": "s", "markersize": MARKER_SIZE},
    "sac": {"color": "teal", "linestyle": "-.", "marker": "v", "markersize": MARKER_SIZE},
    "ddpg": {"color": "darkorchid", "linestyle": ":", "marker": "^", "markersize": MARKER_SIZE},
    "q-learning": {"color": "darkorange", "linestyle": "-.", "marker": "p", "markersize": MARKER_SIZE},
    "exhausted search": {"color": "firebrick", "linestyle": "--", "marker": "D", "markersize": MARKER_SIZE},
    "greedy (chgain)": {"color": "forestgreen", "linestyle": "-.", "marker": "^", "markersize": MARKER_SIZE},
    "greedy (qlen)": {"color": "darkorange", "linestyle": ":", "marker": "d", "markersize": MARKER_SIZE},
}


def get_scheme_plot_style(scheme):
    return SCHEME_STYLES.get(scheme, DEFAULT_SCHEME_STYLE)

# 统一的图例顺序
LEGEND_ORDER = [
    "LyDRL",
    "PPO",
    "SAC",
    "Q-learning",
    "Exhaustive Search", 
    "Channel-Gain Greedy",
    "Queue-Length Greedy"
]

REQUIRE_REAL_DRL_BASELINES = False
REQUIRED_DRL_BASELINES = ["PPO", "SAC"]


def discover_real_drl_folders(amean_value):
    """
    自动发现 Isim 下 Amean 指定负载的 PPO/SAC/DDPG 文件夹。
    仅返回真实存在的目录，不生成任何代理数据。
    """
    ROOT_ISIM_DRL = output_root_dir
    if not os.path.exists(ROOT_ISIM_DRL):
        return []
    out = []
    amean_tag = f"Amean={amean_value} Mbps"
    for name in os.listdir(ROOT_ISIM_DRL):
        full = os.path.join(ROOT_ISIM_DRL, name)
        if not os.path.isdir(full):
            continue
        lower = name.lower()
        if amean_tag not in name:
            continue
        if lower.startswith("ppo,") or lower.startswith("sac,") or lower.startswith("ddpg,"):
            out.append(full)   # 返回绝对路径
    return sorted(out)


def discover_isim_folders_by_schemes(amean_value, schemes, required_v=None):
    """
    自动发现 Isim 下 Amean 指定负载且前缀在 schemes 中的文件夹。
    可选按 V 值过滤（例如 required_v='1.0e+09'）。
    返回绝对路径列表。
    """
    root_isim = output_root_dir
    if not os.path.exists(root_isim):
        return []

    amean_tag = f"Amean={amean_value} Mbps"
    scheme_prefixes = [f"{s.lower()}," for s in schemes]

    out = []
    for name in os.listdir(root_isim):
        full = os.path.join(root_isim, name)
        if not os.path.isdir(full):
            continue
        if amean_tag not in name:
            continue
        if required_v and f"V={required_v}" not in name:
            continue
        lower = name.lower()
        if any(lower.startswith(prefix) for prefix in scheme_prefixes):
            out.append(full)
    return sorted(out)


def merge_unique(base_list, extra_list):
    merged = list(base_list)
    for it in extra_list:
        if it not in merged:
            merged.append(it)
    return merged


def discover_qlearning_folders(amean_value):
    """
    自动发现 IIsim 下 Amean 指定负载的 Q-learning 文件夹。
    返回绝对路径列表，不生成任何代理数据。
    """
    root_iisim = root_dirI
    if not os.path.exists(root_iisim):
        return []
    out = []
    amean_tag = f"Amean={amean_value} Mbps"
    for name in os.listdir(root_iisim):
        full = os.path.join(root_iisim, name)
        if not os.path.isdir(full):
            continue
        if amean_tag not in name:
            continue
        if name.lower().startswith("q-learning,"):
            out.append(full)  # 返回绝对路径
    return sorted(out)


def resolve_folder_path(folder):
    """
    解析文件夹路径：若已是绝对路径（跨目录读取如 IIsim），直接返回；
    否则视为相对于 root_dirI 的路径。
    """
    if os.path.isabs(folder):
        return folder
    return os.path.join(root_dirI, folder)


def extract_scheme_name(folder):
    """
    从文件夹名/绝对路径中提取方案名称（第一个逗号前的部分，去首尾空格，小写）。
    """
    basename = os.path.basename(folder) if os.path.isabs(folder) else folder
    return basename.split(",")[0].strip().lower()


def split_folders_for_two_comparisons(folders):
    """
    将方案拆分为两组：
    1) LyDRL vs 深度强化学习基线（PPO/SAC/DDPG）
    2) LyDRL vs 启发式基线（Exhaustive/Greedy）
    """
    drl_group_schemes = {"learning", "ppo", "sac", "ddpg"}
    heuristic_group_schemes = {"learning", "exhausted search", "greedy (chgain)", "greedy (qlen)"}

    drl_group = []
    heuristic_group = []
    for folder in folders:
        scheme = extract_scheme_name(folder)
        if scheme in drl_group_schemes:
            drl_group.append(folder)
        if scheme in heuristic_group_schemes:
            heuristic_group.append(folder)
    return drl_group, heuristic_group


# 强制覆盖已存在文件的设置
FORCE_OVERWRITE = True

# 设置root目录（用于相对路径读取）
root_dirI = str(SCRIPT_DIR / "IIsim")
# 图表输出根目录（按用户要求保存到 Isim）
output_root_dir = str(SCRIPT_DIR / "Isim")

# Sliding average window
rolling_window = 600  # Consistently use 500 as the window size

# Function to load KPI metrics from average_results.pickle files
def load_kpi_metrics_from_results():
    """
    返回默认的KPI指标配置
    """
    # Default KPI metrics
    default_metrics = {
        "Qlen_users (Mb)": ("Avg. Data Queue (Vehicles)", "Vehicle Queue (kbits)"),
        "Qlen_Edge (Mb)": ("Avg. Data Queue (Edge Server)", "Edge Queue (kbits)"),
        "Energy_users (mW)": ("Avg. Power Consumption (Vehicles)", "Vehicle Power (mW)"),
        "Energy_Edge (mW)": ("Avg. Power Consumption (Edge Server)", "Edge Power (mW)"),
        "Energy_sys (mW)": ("Avg. Power Consumption (System)", "System Power (mW)"),
        "VQlen_local (Mb)": ("Avg. VQ Length (Vehicles)", "Vehicle VQ (kbits)"),
        "VQlen_remote (Mb)": ("Avg. VQ Length (Edge Server)", "Edge VQ (kbits)"),
        "Stability_ratio": ("System Stability Ratio", "Service/Arrival Rate"),
        "system_stability_ratio": ("System Stability Ratio", "Service/Arrival Rate")
    }
    
    print("使用默认KPI指标配置")
    return default_metrics


def add_queue_threshold_line_if_needed(kpi_key):
    """仅在队列KPI图上叠加固定阈值横线。"""
    if kpi_key == "Qlen_users (Mb)":
        plt.axhline(
            y=Q_THRESHOLD_USER_KBITS,
            color="black",
            linestyle=(0, (4, 2)),
            linewidth=2.0,
            alpha=0.9,
            label=f"Vehicle queue threshold",
        )
    elif kpi_key == "Qlen_Edge (Mb)":
        plt.axhline(
            y=Q_THRESHOLD_EDGE_KBITS,
            color="black",
            linestyle=(0, (4, 2)),
            linewidth=2.0,
            alpha=0.9,
            label=f"Edge queue threshold",
        )

# New data reading helper function - Read data according to the naming format of system_paras.py
def load_simulation_data(folder_path, folder_name):
    """
    Load simulation data from the specified directory.
    
    Args:
        folder_path: Full path of the folder
        folder_name: Folder name
        
    Returns:
        data: Loaded data dictionary
        None: Always returns None for vehicles data
    """
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        print(f"文件夹不存在: {folder_path}")
        return None, None
        
    # 首先检查是否存在results_目录（多episode结果目录）
    try:
        result_dirs = [d for d in os.listdir(folder_path) if d.startswith("results_") and os.path.isdir(os.path.join(folder_path, d))]
    except Exception as e:
        print(f"读取目录时出错 {folder_path}: {e}")
        result_dirs = []
    
    # 如果存在results_目录，从average_results.pickle加载数据
    # 修复：从新到旧遍历，选择“最新且可用”的结果目录，避免最新目录仅有experiment_config导致丢曲线
    if result_dirs:
        result_dirs.sort(key=lambda d: os.path.getmtime(os.path.join(folder_path, d)), reverse=True)
        for result_dir in result_dirs:
            avg_results_path = os.path.join(folder_path, result_dir, "average_results.pickle")
            if not os.path.exists(avg_results_path):
                continue
            try:
                print(f"从多episode结果加载数据: {avg_results_path}")
                with open(avg_results_path, 'rb') as f:
                    results_data = pickle.load(f)

                if 'average' in results_data:
                    # 返回平均结果数据和None（不需要vehicles数据）
                    return results_data['average'], None
                else:
                    print(f"'average'键不在结果数据中: {avg_results_path}")
            except Exception as e:
                print(f"加载average_results.pickle时出错: {e}")
    
    # 如果没有找到results_目录，尝试直接查找目录下的average_results.pickle
    direct_avg_path = os.path.join(folder_path, "average_results.pickle")
    if os.path.exists(direct_avg_path):
        try:
            print(f"加载数据: {direct_avg_path}")
            with open(direct_avg_path, 'rb') as f:
                results_data = pickle.load(f)
            
            if 'average' in results_data:
                return results_data['average'], None
            else:
                print(f"'average'键不在结果数据中: {direct_avg_path}")
                return None, None
        except Exception as e:
            print(f"加载average_results.pickle时出错: {e}")
            return None, None
    
    print(f"未在目录中找到average_results.pickle: {folder_path}")
    return None, None

# 创建一个空函数以防其他地方调用
def ensure_dark_text_settings():
    """已移除该函数的实际功能，因为设置已全局应用"""
    pass

# 新增：检查指定文件夹的 .pickle 键名并尝试为每个KPI找到匹配的实际键
def inspect_pickle_keys(folders, group_name=""):
    if not folders:
        return
    print(f"\n[检查] {group_name} 的 .pickle 键名与KPI匹配：")
    # 使用默认KPI集合
    kpi_metrics = load_kpi_metrics_from_results()

    for folder in folders:
        folder_path = resolve_folder_path(folder)
        data, _ = load_simulation_data(folder_path, folder)
        if data is None:
            print(f"- {folder}: 无法加载数据（未找到average_results.pickle或数据为空）")
            continue

        if isinstance(data, dict):
            keys = sorted(list(data.keys()))
            print(f"- {folder}: 发现 {len(keys)} 个键")
            print(f"  可用键列表: {keys}")

        # 针对每个KPI，尝试匹配实际键
        for kpi_key in kpi_metrics.keys():
            possible = _build_possible_keys(kpi_key)
            matched = next((k for k in possible if isinstance(data, dict) and k in data), None)
            if matched:
                print(f"  KPI '{kpi_key}' -> 使用数据键 '{matched}'")
            else:
                print(f"  KPI '{kpi_key}' -> 未找到匹配键（尝试过: {possible}）")

# 统一的键匹配与单位转换工具
def _build_possible_keys(kpi_key):
    base = [
        kpi_key,
        kpi_key.replace(' (Mb)', ''),
        kpi_key.replace(' (mW)', ''),
        kpi_key.replace('Qlen_', '').replace(' (Mb)', '')
    ]
    special = {
        "Qlen_users (Mb)": ["Qlen_users", "Qlen_vehicles", "queue_length", "user_queue"],
        "Qlen_Edge (Mb)": ["Qlen_Edge", "Edge_queue", "server_queue", "Qlen_uav", "Qlen_server"],
        "Energy_users (mW)": ["Energy_users", "Energy_vehicles", "user_energy"],
        "Energy_Edge (mW)": ["Energy_Edge", "Edge_energy", "server_energy", "Energy_uav", "Energy_server"],
        "Energy_sys (mW)": ["Energy_sys", "system_energy", "total_energy"],
        "VQlen_local (Mb)": ["VQlen_local", "virtual_queue_local"],
        "VQlen_remote (Mb)": ["VQlen_remote", "virtual_queue_remote"],
        "Stability_ratio": ["system_stability_ratio", "stability_ratio", "service_arrival_ratio"],
        "system_stability_ratio": ["Stability_ratio", "stability_ratio", "service_arrival_ratio"]
    }
    if kpi_key in special:
        base.extend(special[kpi_key])
    return base

def extract_kpi_series(data, kpi_key):
    """
    返回与kpi_key匹配的时间序列，并统一单位。
        注意：pickle 中所有带 (Mb)/(mW) 后缀的键实际存储值仍为 bits/W，
    后缀仅为标签，不代表已转换。因此无论键名后缀如何，一律做转换。
            Qlen/VQlen: bits -> kbits (/ 1e3)
      Energy:     W    -> mW (* 1e3)
    """
    if data is None or not isinstance(data, dict):
        return None
    matched_key = None
    for k in _build_possible_keys(kpi_key):
        if k in data:
            matched_key = k
            break
    if not matched_key:
        return None

    raw = data[matched_key]
    arr = np.array(raw)
    if arr.ndim == 2 and arr.shape[0] > 1:
        arr = np.mean(arr, axis=0)
    elif arr.ndim > 2:
        arr = np.squeeze(arr)

    # 无论键名是否含 (Mb)/(mW) 后缀，均做单位转换
    # （pickle 中带后缀的键实际存储的是 bits/W，后缀是误导性标签）
    if "Qlen" in kpi_key or "VQlen" in kpi_key:
        arr = arr / 1e3  # bits -> kbits
    elif "Energy" in kpi_key:
        arr = arr * 1e3  # W -> mW
    # Stability ratio 无需换算

    return arr

def extract_queue_aggregate_series(data, queue_kind, aggregate='max'):
    """
    提取队列类二维时序并按车辆维做聚合。

    Args:
        data: average_results 中的 average 字典
        queue_kind: 'vehicle' 或 'edge'
        aggregate: 'max' / 'mean' / 'sum'

    Returns:
        聚合后的 1D 时间序列，单位为 kbits
    """
    if data is None or not isinstance(data, dict):
        return None

    candidate_map = {
        'vehicle': ["Qlen_users (Mb)", "Qlen_users", "Qlen_vehicles (Mb)", "Qlen_vehicles", "queue_length", "user_queue"],
        'edge': ["Qlen_Edge (Mb)", "Qlen_Edge", "Qlen_uav (Mb)", "Qlen_uav", "Edge_queue", "server_queue", "Qlen_server"],
    }
    candidates = candidate_map.get(queue_kind, [])
    matched_key = next((k for k in candidates if k in data), None)
    if matched_key is None:
        return None

    arr = np.asarray(data[matched_key], dtype=float)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim == 1:
        series = arr
    elif arr.ndim == 2:
        if aggregate == 'max':
            series = np.max(arr, axis=0)
        elif aggregate == 'sum':
            series = np.sum(arr, axis=0)
        else:
            series = np.mean(arr, axis=0)
    else:
        return None

    return np.asarray(series, dtype=float) / 1e3

def extract_throughput_mb(data):
    """
    返回系统吞吐量时间序列（kbits）。
    所有 Service_rates 键（无论是否带 (Mb) 后缀）实际存储 bits/slot，
    统一除以 1e3 转换为 kbits/slot。
    """
    if data is None or not isinstance(data, dict):
        return None
    for k in ["Service_rates (Mb)", "Service_rates", "service_rates (Mb)",
              "service_rates", "throughput", "served_bits"]:
        if k in data:
            total = np.sum(np.array(data[k]), axis=0) / 1e3  # bits -> kbits
            return np.array(total)
    return None

def extract_backlog_mb(data):
    """
    返回系统积压量（kbits）时间序列：
    backlog ≈ sum(Q_users) - sum(Service) + sum(Arrival)，全部统一为 kbits
    若缺Arrival/Service，则退化为 sum(Q_users)
    """
    if data is None or not isinstance(data, dict):
        return None
    # 队列（优先Mb）
    q_candidates = ["Qlen_users (Mb)", "Qlen_users", "Qlen_vehicles", "queue_length", "user_queue"]
    qkey = next((k for k in q_candidates if k in data), None)
    if qkey is None:
        return None
    q = np.array(data[qkey])
    if q.ndim == 2 and q.shape[0] > 1:
        q_sum = np.sum(q, axis=0)
    else:
        q_sum = np.array(q).flatten()
    q_sum = q_sum / 1e3  # 始终从 bits 转换为 kbits（键名后缀不可靠）

    # 到达与服务（统一Mb）
    a_candidates = ["Arrival_rates (Mb)", "arrival_rates (Mb)", "Arrival_rates", "arrival_rates"]
    s_candidates = ["Service_rates (Mb)", "service_rates (Mb)", "Service_rates", "service_rates"]
    akey = next((k for k in a_candidates if k in data), None)
    skey = next((k for k in s_candidates if k in data), None)

    if akey is not None and skey is not None:
        a = np.array(data[akey])
        s = np.array(data[skey])
        a_sum = np.sum(a, axis=0) / 1e3  # bits -> kbits
        s_sum = np.sum(s, axis=0) / 1e3  # bits -> kbits
        backlog = np.maximum(q_sum - s_sum + a_sum, 0.0)
        return np.array(backlog)
    else:
        return q_sum

def plot_queue_aggregate_metric(valid_folders, output_dir, label_map, title_stub, ylabel,
                                queue_kind, aggregate='max'):
    plt.figure(figsize=(10, 6))
    has_data = False
    ensure_dark_text_settings()

    for folder in valid_folders:
        folder_path = resolve_folder_path(folder)
        data, _ = load_simulation_data(folder_path, folder)
        if data is None:
            continue

        series = extract_queue_aggregate_series(data, queue_kind=queue_kind, aggregate=aggregate)
        if series is None:
            print(f"无法从文件夹 {folder} 提取 {aggregate}_{queue_kind}_queue 数据")
            continue

        ma = pd.DataFrame(series).rolling(rolling_window, min_periods=1).mean().values.flatten()
        scheme = extract_scheme_name(folder)
        label = label_map[folder] if label_map and folder in label_map else get_scheme_display_name(scheme)
        style = get_scheme_plot_style(scheme)

        plt.plot(
            np.arange(1, len(ma) + 1), ma,
            label=label,
            linewidth=LINE_WIDTH,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=style["markersize"],
            markevery=len(ma)//20 if len(ma) > 20 else 1
        )
        has_data = True

    if not has_data:
        plt.close()
        print(f"跳过绘制 {title_stub}，没有找到有效数据")
        return

    plt.xscale('log')
    plt.xlabel('Time Slot', color='black')
    plt.ylabel(ylabel, color='black')

    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    sorted_items = sorted(by_label.items(),
                         key=lambda item: LEGEND_ORDER.index(item[0])
                         if item[0] in LEGEND_ORDER else len(LEGEND_ORDER))
    sorted_labels, sorted_handles = zip(*sorted_items) if sorted_items else ([], [])
    legend = plt.legend(sorted_handles, sorted_labels, frameon=True)
    for text in legend.get_texts():
        text.set_color('black')

    plt.grid(True, alpha=GRID_ALPHA)
    plt.tight_layout()
    output_file = os.path.join(output_dir, f"{title_stub}_moving_avg.png")
    save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
    plt.close()

def plot_queue_aggregate_metric_v(valid_folders, output_dir, label_map, title_stub, ylabel,
                                  queue_kind, aggregate='max'):
    plt.figure(figsize=(10, 6))
    has_data = False
    added_to_legend = {}
    ensure_dark_text_settings()

    v_line_styles = [
        {"color": "black", "linestyle": "-", "marker": "o", "markersize": MARKER_SIZE},
        {"color": "black", "linestyle": "--", "marker": "s", "markersize": MARKER_SIZE},
        {"color": "black", "linestyle": "-.", "marker": "^", "markersize": MARKER_SIZE},
        {"color": "black", "linestyle": ":", "marker": "d", "markersize": MARKER_SIZE},
        {"color": "black", "linestyle": (0, (3, 1, 1, 1)), "marker": "x", "markersize": MARKER_SIZE}
    ]

    v_style_mapping = {}
    for folder in valid_folders:
        if label_map and folder in label_map:
            label = label_map[folder]
            try:
                if "$10^{" in label:
                    exp_value = label.split("$10^{")[1].split("}")[0]
                    if exp_value not in v_style_mapping:
                        v_style_mapping[exp_value] = len(v_style_mapping) % len(v_line_styles)
            except:
                pass

    for i, folder in enumerate(valid_folders):
        folder_path = os.path.join(root_dirI, folder)
        data, _ = load_simulation_data(folder_path, folder)
        if data is None:
            continue

        series = extract_queue_aggregate_series(data, queue_kind=queue_kind, aggregate=aggregate)
        if series is None:
            print(f"无法从文件夹 {folder} 提取 {aggregate}_{queue_kind}_queue 数据")
            continue

        ma = pd.DataFrame(series).rolling(rolling_window, min_periods=1).mean().values.flatten()

        if label_map and folder in label_map:
            label = label_map[folder]
            try:
                if "$10^{" in label:
                    exp_value = label.split("$10^{")[1].split("}")[0]
                    style_index = v_style_mapping.get(exp_value, i % len(v_line_styles))
                else:
                    style_index = i % len(v_line_styles)
            except:
                style_index = i % len(v_line_styles)
        else:
            label = get_scheme_display_name(folder.split(",")[0])
            style_index = i % len(v_line_styles)
        style = v_line_styles[style_index]

        if label not in added_to_legend:
            plt.plot(np.arange(1, len(ma) + 1), ma,
                     label=label, linewidth=LINE_WIDTH,
                     color=style["color"], linestyle=style["linestyle"],
                     marker=style["marker"], markersize=style["markersize"],
                     markevery=len(ma)//20 if len(ma) > 20 else 1)
            added_to_legend[label] = True
        else:
            plt.plot(np.arange(1, len(ma) + 1), ma,
                     linewidth=LINE_WIDTH,
                     color=style["color"], linestyle=style["linestyle"],
                     marker=style["marker"], markersize=style["markersize"],
                     markevery=len(ma)//20 if len(ma) > 20 else 1)
        has_data = True

    if not has_data:
        plt.close()
        print(f"跳过绘制 {title_stub}，没有找到有效数据")
        return

    plt.xscale('log')
    plt.xlabel('Time Slot')
    plt.ylabel(ylabel)
    legend = plt.legend(frameon=True)
    for text in legend.get_texts():
        text.set_color('black')
    plt.grid(True, alpha=GRID_ALPHA)
    plt.tight_layout()
    output_file = os.path.join(output_dir, f"{title_stub}_moving_avg.png")
    save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
    plt.close()

# Used to draw KPI indicators function
def plot_kpi_metrics(folders, output_dir, kpi_metrics, amean_value=None, label_map=None):
    """
    比较不同算法（如 learning/greedy 等）的 KPI 曲线
    """
    # 如果启用强制覆盖，清理输出目录
    if FORCE_OVERWRITE and os.path.exists(output_dir):
        import shutil
        shutil.rmtree(output_dir)
        print(f"清理输出目录: {output_dir}")
    
    os.makedirs(output_dir, exist_ok=True)

    kbits_value = int(float(amean_value) * 10) if amean_value else 0
    title_suffix = f" ($\\mathbb{{E}}[A_k]={kbits_value}$ kbits/slot)" if amean_value else ""

    # 过滤存在的文件夹
    valid_folders = []
    for folder in folders:
        if os.path.exists(resolve_folder_path(folder)):
            valid_folders.append(folder)
        else:
            print(f"警告: 跳过不存在的文件夹 {folder}")
    if not valid_folders:
        print("错误: 没有找到有效的文件夹进行比较，跳过绘图")
        return

    # 逐个 KPI 绘图
    for key, (title, ylabel) in kpi_metrics.items():
        plt.figure(figsize=(10, 6))
        ensure_dark_text_settings()
        has_data = False
        series_by_label = {}

        for folder in valid_folders:
            folder_path = resolve_folder_path(folder)
            data, _ = load_simulation_data(folder_path, folder)
            if data is None:
                continue
            series = extract_kpi_series(data, key)
            if series is None:
                print(f"在文件夹 {folder} 中未找到指标 {key} 的匹配键")
                if hasattr(data, 'keys'):
                    print(f"可用的键: {list(data.keys())}")
                continue
            ma = pd.DataFrame(series).rolling(window=rolling_window, min_periods=1).mean().values.flatten()
            scheme = extract_scheme_name(folder)
            if label_map and folder in label_map:
                label = label_map[folder]
            else:
                label = get_scheme_display_name(scheme)
            style = get_scheme_plot_style(scheme)
            plt.plot(
                np.arange(1, len(ma) + 1), ma,
                label=label,
                linewidth=LINE_WIDTH,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markersize=style["markersize"],
                markevery=len(ma)//20 if len(ma) > 20 else 1
            )
            series_by_label[label] = ma
            has_data = True

        if REQUIRE_REAL_DRL_BASELINES and key in ("Energy_sys (mW)", "Qlen_users (Mb)"):
            missing = [lbl for lbl in REQUIRED_DRL_BASELINES if lbl not in series_by_label]
            if missing:
                plt.close()
                raise RuntimeError(
                    f"缺少真实DRL基线数据: {missing} @ Amean={amean_value} Mbps, KPI={key}. "
                    f"请先运行对应PPO/SAC仿真并生成 Isim 结果目录。")

        if not has_data:
            plt.close()
            print(f"跳过绘制 {key}，没有找到有效数据")
            continue

        add_queue_threshold_line_if_needed(key)
        plt.xscale('log')
        plt.xlabel('Time Slot', color='black')
        plt.ylabel(ylabel, color='black')

        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        sorted_items = sorted(by_label.items(), 
                             key=lambda item: LEGEND_ORDER.index(item[0]) 
                             if item[0] in LEGEND_ORDER else len(LEGEND_ORDER))
        sorted_labels, sorted_handles = zip(*sorted_items) if sorted_items else ([], [])
        legend = plt.legend(sorted_handles, sorted_labels, frameon=True)
        for text in legend.get_texts():
            text.set_color('black')

        plt.grid(True, alpha=GRID_ALPHA)
        plt.tight_layout()
        filename = key.replace(" ", "_").replace("(", "").replace(")", "")
        output_file = os.path.join(output_dir, f"{filename}_moving_avg.png")
        save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
        plt.close()

    # Additional indicator analysis
    # 1. System throughput
    plt.figure(figsize=(10, 6))
    has_data = False
    ensure_dark_text_settings()
    for folder in valid_folders:
        folder_path = os.path.join(root_dirI, folder)
        data, _ = load_simulation_data(folder_path, folder)
        if data is None:
            continue

        total_mb = extract_throughput_mb(data)
        if total_mb is None:
            print(f"无法获取文件夹 {folder} 的吞吐量数据")
            continue

        ma = pd.DataFrame(total_mb).rolling(rolling_window, min_periods=1).mean().values.flatten()
        # 标签与样式
        scheme = folder.split(",")[0]
        # 使用统一的标签映射，但如果有自定义映射则优先使用
        if label_map and folder in label_map:
            label = label_map[folder]
        else:
            label = get_scheme_display_name(scheme)
        style = get_scheme_plot_style(scheme)

        plt.plot(np.arange(1, len(ma) + 1), ma,
                 label=label, linewidth=LINE_WIDTH,
                 color=style["color"], linestyle=style["linestyle"],
                 marker=style["marker"], markersize=style["markersize"],
                 markevery=len(ma)//20 if len(ma) > 20 else 1)
        has_data = True
    if has_data:
        #plt.title(f'System Throughput{title_suffix}')
        plt.xscale('log')
        plt.xlabel('Time Slot')
        plt.ylabel('Processed Tasks (kbits)')
        
        # 去重图例并按照统一顺序排序
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        
        # 按照LEGEND_ORDER排序
        sorted_items = sorted(by_label.items(), 
                             key=lambda item: LEGEND_ORDER.index(item[0]) 
                             if item[0] in LEGEND_ORDER else len(LEGEND_ORDER))
        sorted_labels, sorted_handles = zip(*sorted_items) if sorted_items else ([], [])
        
        legend = plt.legend(sorted_handles, sorted_labels, frameon=True)
        for text in legend.get_texts():
            text.set_color('black')
        
        plt.grid(True, alpha=GRID_ALPHA)
        plt.tight_layout()
        output_file = os.path.join(output_dir, "System_Throughput_moving_avg.png")
        save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
        plt.close()
    
    # 2. System backlog
    plt.figure(figsize=(10, 6))
    has_data = False
    ensure_dark_text_settings()
    
    for folder in valid_folders:
        folder_path = resolve_folder_path(folder)
        data, _ = load_simulation_data(folder_path, folder)
        
        if data is None:
            continue
        
        # 从不同数据源获取系统积压量
        backlog_mb = extract_backlog_mb(data)
        if backlog_mb is None:
            continue

        ma = pd.DataFrame(backlog_mb).rolling(rolling_window, min_periods=1).mean().values.flatten()
        
        # 标签与样式
        scheme = extract_scheme_name(folder)
        # 使用统一的标签映射，但如果有自定义映射则优先使用
        if label_map and folder in label_map:
            label = label_map[folder]
        else:
            label = get_scheme_display_name(scheme)
        style = get_scheme_plot_style(scheme)

        plt.plot(np.arange(1, len(ma) + 1), ma,
                 label=label, linewidth=LINE_WIDTH,
                 color=style["color"], linestyle=style["linestyle"],
                 marker=style["marker"], markersize=style["markersize"],
                 markevery=len(ma)//20 if len(ma) > 20 else 1)
        has_data = True
    if has_data:
        #plt.title(f"System Task Backlog{title_suffix}")
        plt.xscale('log')
        plt.xlabel('Time Slot')
        plt.ylabel('System Backlog (kbits)')
        
        # 去重图例并按照统一顺序排序
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))

        if REQUIRE_REAL_DRL_BASELINES:
            missing_backlog = [lbl for lbl in REQUIRED_DRL_BASELINES if lbl not in by_label]
            if missing_backlog:
                plt.close()
                raise RuntimeError(
                    f"系统积压图缺少真实DRL基线数据: {missing_backlog} @ Amean={amean_value} Mbps. "
                    f"请先运行对应PPO/SAC仿真并生成 Isim 结果目录。")
        
        # 按照LEGEND_ORDER排序
        sorted_items = sorted(by_label.items(), 
                             key=lambda item: LEGEND_ORDER.index(item[0]) 
                             if item[0] in LEGEND_ORDER else len(LEGEND_ORDER))
        sorted_labels, sorted_handles = zip(*sorted_items) if sorted_items else ([], [])
        
        legend = plt.legend(sorted_handles, sorted_labels, frameon=True)
        for text in legend.get_texts():
            text.set_color('black')
            
        plt.grid(True, alpha=GRID_ALPHA)
        plt.tight_layout()
        output_file = os.path.join(output_dir, "System_Task_Backlog_moving_avg.png")
        save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
        plt.close()

    plot_queue_aggregate_metric(
        valid_folders=valid_folders,
        output_dir=output_dir,
        label_map=label_map,
        title_stub="Max_Vehicle_Queue",
        ylabel="Max Vehicle Queue (kbits)",
        queue_kind='vehicle',
        aggregate='max',
    )
    plot_queue_aggregate_metric(
        valid_folders=valid_folders,
        output_dir=output_dir,
        label_map=label_map,
        title_stub="Max_Edge_Queue",
        ylabel="Max Edge Queue (kbits)",
        queue_kind='edge',
        aggregate='max',
    )
        
# 添加plot_kpi_metrics_v函数
def plot_kpi_metrics_v(folders, output_dir, kpi_metrics, amean_value=None, label_map=None):
    """
    Draw KPI indicators for the given folder list with custom labels for legend
    
    Args:
        folders: List of folder names
        output_dir: Output directory path
        kpi_metrics: KPI indicator dictionary
        amean_value: Data arrival rate value (for title)
        label_map: Dictionary mapping folder names to custom labels for legend
    """
    
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # 确保文本为深色
    ensure_dark_text_settings()
    
    
    kbits_value = int(float(amean_value) * 10) if amean_value else 0
    # 修复：使用 f-string 正确插值
    title_suffix = f" ($\\mathbb{{E}}[A_k]={kbits_value}$ kbits/slot)" if amean_value else ""
    
    # 定义V值比较的线型样式（使用渐变色彩和不同线型）
    v_line_styles = [
        {"color": "black", "linestyle": "-", "marker": "o", "markersize": MARKER_SIZE},
        {"color": "black", "linestyle": "--", "marker": "s", "markersize": MARKER_SIZE},
        {"color": "black", "linestyle": "-.", "marker": "^", "markersize": MARKER_SIZE},
        {"color": "black", "linestyle": ":", "marker": "d", "markersize": MARKER_SIZE},
        {"color": "black", "linestyle": (0, (3, 1, 1, 1)), "marker": "x", "markersize": MARKER_SIZE}
    ]
    
    # 检查有效的文件夹
    valid_folders = []
    for folder in folders:
        folder_path = os.path.join(root_dirI, folder)
        if os.path.exists(folder_path):
            valid_folders.append(folder)
        else:
            print(f"警告: 跳过不存在的文件夹 {folder}")
    
    if not valid_folders:
        print(f"错误: 没有找到有效的文件夹进行比较，跳过绘图")
        return
    
    # 创建一个映射，将V值与其样式索引关联
    v_style_mapping = {}
    
    # 对所有有效文件夹预处理，确保相同V值使用一致的样式
    for folder in valid_folders:
        if label_map and folder in label_map:
            label = label_map[folder]
            # 从标签中提取V值的指数部分，例如从"V=$10^{9}$"提取"9"
            try:
                if "$10^{" in label:
                    exp_value = label.split("$10^{")[1].split("}")[0]
                    if exp_value not in v_style_mapping:
                        v_style_mapping[exp_value] = len(v_style_mapping) % len(v_line_styles)
            except:
                pass

    # Draw KPI indicators
    for key, (title, ylabel) in kpi_metrics.items():
        plt.figure(figsize=(10, 6))
        has_data = False
        ensure_dark_text_settings()
        added_to_legend = {}

        for i, folder in enumerate(valid_folders):
            folder_path = os.path.join(root_dirI, folder)
            if folder not in _data_cache:
                _data_cache[folder] = load_simulation_data(folder_path, folder)
            data, vehicles = _data_cache[folder]
            if data is None:
                continue

            # 使用统一提取函数：自动匹配键并做单位转换
            series = extract_kpi_series(data, key)
            if series is None:
                print(f"在文件夹 {folder} 中未找到指标 {key} 的匹配键")
                if hasattr(data, 'keys'):
                    print(f"可用的键: {list(data.keys())}")
                continue

            ma = pd.DataFrame(series).rolling(window=rolling_window, min_periods=1).mean().values.flatten()

            # 标签与样式
            if label_map and folder in label_map:
                label = label_map[folder]
                if "V=$10^" in label and "}" not in label:
                    V_value = folder.split("V=")[1].split(",")[0].strip()
                    try:
                        exp_value = int(V_value.split('e+')[1])
                        label = f"V=$10^{{{exp_value}}}$"
                    except:
                        pass
            else:
                scheme = folder.split(",")[0]
                label = scheme

            # 线型索引
            try:
                if "$10^{" in label:
                    exp_value = label.split("$10^{")[1].split("}")[0]
                    style_index = v_style_mapping.get(exp_value, i % len(v_line_styles))
                else:
                    style_index = i % len(v_line_styles)
            except:
                style_index = i % len(v_line_styles)
            style = v_line_styles[style_index]

            if label not in added_to_legend:
                plt.plot(np.arange(1, len(ma) + 1), ma,
                         label=label, linewidth=LINE_WIDTH,
                         color=style["color"], linestyle=style["linestyle"],
                         marker=style["marker"], markersize=style["markersize"],
                         markevery=len(ma)//20 if len(ma) > 20 else 1)
                added_to_legend[label] = True
            else:
                plt.plot(np.arange(1, len(ma) + 1), ma,
                         linewidth=LINE_WIDTH,
                         color=style["color"], linestyle=style["linestyle"],
                         marker=style["marker"], markersize=style["markersize"],
                         markevery=len(ma)//20 if len(ma) > 20 else 1)
            has_data = True

        if not has_data:
            plt.close()
            print(f"跳过绘制 {key}，没有找到有效数据")
            continue

        #plt.title(f"{title}{title_suffix}")
        add_queue_threshold_line_if_needed(key)
        plt.xscale('log')
        plt.xlabel('Time Slot')
        plt.ylabel(ylabel)

        # 去重图例
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        legend = plt.legend(by_label.values(), by_label.keys(), frameon=True)
        for text in legend.get_texts():
            text.set_color('black')

        plt.grid(True, alpha=GRID_ALPHA)
        plt.tight_layout()
        filename = key.replace(" ", "_").replace("(", "").replace(")", "")
        output_file = os.path.join(output_dir, f"{filename}_moving_avg.png")
        save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
        plt.close()

    # Additional indicator analysis
    # 1. System throughput
    plt.figure(figsize=(10, 6))
    has_data = False
    added_to_legend = {}
    ensure_dark_text_settings()
    for i, folder in enumerate(valid_folders):
        folder_path = os.path.join(root_dirI, folder)
        data, vehicles = load_simulation_data(folder_path, folder)
        if data is None:
            continue

        total_mb = extract_throughput_mb(data)
        if total_mb is None:
            print(f"无法获取文件夹 {folder} 的吞吐量数据")
            continue

        ma = pd.DataFrame(total_mb).rolling(rolling_window, min_periods=1).mean().values.flatten()
        
        # 为V值比较使用不同的线型
        if label_map and folder in label_map:
            label = label_map[folder]
            # 从标签中提取V值的指数部分，用于确定样式
            try:
                if "$10^{" in label:
                    exp_value = label.split("$10^{")[1].split("}")[0]
                    style_index = v_style_mapping.get(exp_value, i % len(v_line_styles))
                else:
                    style_index = i % len(v_line_styles)
            except:
                style_index = i % len(v_line_styles)
            style = v_line_styles[style_index]
        else:
            # 兜底使用默认样式
            scheme = folder.split(",")[0]
            label = get_scheme_display_name(scheme)
            style = get_scheme_plot_style(scheme)

        if label not in added_to_legend:
            plt.plot(np.arange(1, len(ma) + 1), ma,
                     label=label, linewidth=LINE_WIDTH,
                     color=style["color"], linestyle=style["linestyle"],
                     marker=style["marker"], markersize=style["markersize"],
                     markevery=len(ma)//20 if len(ma) > 20 else 1)
            added_to_legend[label] = True
        else:
            plt.plot(np.arange(1, len(ma) + 1), ma,
                     linewidth=LINE_WIDTH,
                     color=style["color"], linestyle=style["linestyle"],
                     marker=style["marker"], markersize=style["markersize"],
                     markevery=len(ma)//20 if len(ma) > 20 else 1)
        has_data = True
    if has_data:
        #plt.title(f'System Throughput{title_suffix}')
        plt.xscale('log')
        plt.xlabel('Time Slot')
        plt.ylabel('Processed Tasks (kbits)')
        
        # 添加图例但不设置fontsize
        legend = plt.legend(frameon=True)
        for text in legend.get_texts():
            text.set_color('black')
        
        plt.grid(True, alpha=GRID_ALPHA)
        plt.tight_layout()
        output_file = os.path.join(output_dir, "System_Throughput_moving_avg.png")
        save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
        plt.close()
    
    # 2. System backlog
    plt.figure(figsize=(10, 6))
    has_data = False
    added_to_legend = {}
    ensure_dark_text_settings()
    
    for i, folder in enumerate(valid_folders):
        folder_path = os.path.join(root_dirI, folder)
        data, vehicles = load_simulation_data(folder_path, folder)
        
        if data is None:
            continue
        
        # 从不同数据源获取系统积压量
        backlog_mb = extract_backlog_mb(data)
        if backlog_mb is None:
            continue

        ma = pd.DataFrame(backlog_mb).rolling(rolling_window, min_periods=1).mean().values.flatten()
        
        # 为V值比较使用不同的线型
        if label_map and folder in label_map:
            label = label_map[folder]
            # 从标签中提取V值的指数部分，用于确定样式
            try:
                if "$10^{" in label:
                    exp_value = label.split("$10^{")[1].split("}")[0]
                    style_index = v_style_mapping.get(exp_value, i % len(v_line_styles))
                else:
                    style_index = i % len(v_line_styles)
            except:
                style_index = i % len(v_line_styles)
            style = v_line_styles[style_index]
        else:
            # 兜底使用默认样式
            scheme = folder.split(",")[0]
            label = get_scheme_display_name(scheme)
            style = get_scheme_plot_style(scheme)

        if label not in added_to_legend:
            plt.plot(np.arange(1, len(ma) + 1), ma,
                     label=label, linewidth=LINE_WIDTH,
                     color=style["color"], linestyle=style["linestyle"],
                     marker=style["marker"], markersize=style["markersize"],
                     markevery=len(ma)//20 if len(ma) > 20 else 1)
            added_to_legend[label] = True
        else:
            plt.plot(np.arange(1, len(ma) + 1), ma,
                     linewidth=LINE_WIDTH,
                     color=style["color"], linestyle=style["linestyle"],
                     marker=style["marker"], markersize=style["markersize"],
                     markevery=len(ma)//20 if len(ma) > 20 else 1)
        has_data = True
    if has_data:
        #plt.title(f"System Task Backlog{title_suffix}")
        plt.xscale('log')
        plt.xlabel('Time Slot')
        plt.ylabel('System Backlog (kbits)')
        plt.legend(frameon=True)
        plt.grid(alpha=GRID_ALPHA)
        plt.tight_layout()
        output_file = os.path.join(output_dir, "System_Task_Backlog_moving_avg.png")
        save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
        plt.close()

    plot_queue_aggregate_metric_v(
        valid_folders=valid_folders,
        output_dir=output_dir,
        label_map=label_map,
        title_stub="Max_Vehicle_Queue",
        ylabel="Max Vehicle Queue (kbits)",
        queue_kind='vehicle',
        aggregate='max',
    )
    plot_queue_aggregate_metric_v(
        valid_folders=valid_folders,
        output_dir=output_dir,
        label_map=label_map,
        title_stub="Max_Edge_Queue",
        ylabel="Max Edge Queue (kbits)",
        queue_kind='edge',
        aggregate='max',
    )
    
    # 3. Queue violation ratio
    plt.figure(figsize=(10, 6))
    has_data = False
    added_to_legend = {}
    ensure_dark_text_settings()
    
    for i, folder in enumerate(valid_folders):
        folder_path = os.path.join(root_dirI, folder)
        data, vehicles = load_simulation_data(folder_path, folder)

        if data is None or (vehicles is None and "Qlen_users (Mb)" not in data and "Qlen_users" not in data and "Qlen_vehicles" not in data):
            continue
        
        # 从不同数据源计算队列违规率
        if vehicles is not None and "Qlen_users (Mb)" in data:
            queue = np.array([v.queue_length for v in vehicles])
            threshold = np.mean(data["Qlen_users (Mb)"]) * 1.5
            violation = (queue > threshold * 1e6).sum(axis=0) / len(vehicles)
        elif "Qlen_users" in data:
            queue = data["Qlen_users"]
            threshold = np.mean(queue) * 1.5
            violation = (queue > threshold).sum(axis=0) / queue.shape[0]
        elif "Qlen_vehicles" in data:
            queue = data["Qlen_vehicles"]
            threshold = np.mean(queue) * 1.5
            violation = (queue > threshold).sum(axis=0) / queue.shape[0]
        else:
            continue
            
        ma = pd.DataFrame(violation).rolling(rolling_window, min_periods=1).mean().values.flatten()
        
        # 为V值比较使用不同的线型
        if label_map and folder in label_map:
            label = label_map[folder]
            # 从标签中提取V值的指数部分，用于确定样式
            try:
                if "$10^{" in label:
                    exp_value = label.split("$10^{")[1].split("}")[0]
                    style_index = v_style_mapping.get(exp_value, i % len(v_line_styles))
                else:
                    style_index = i % len(v_line_styles)
            except:
                style_index = i % len(v_line_styles)
            style = v_line_styles[style_index]
        else:
            # 兜底使用默认样式
            scheme = folder.split(",")[0]
            label = get_scheme_display_name(scheme)
            style = get_scheme_plot_style(scheme)

        if label not in added_to_legend:
            plt.plot(np.arange(1, len(ma) + 1), ma,
                     label=label, linewidth=LINE_WIDTH,
                     color=style["color"], linestyle=style["linestyle"],
                     marker=style["marker"], markersize=style["markersize"],
                     markevery=len(ma)//20 if len(ma) > 20 else 1)
            added_to_legend[label] = True
        else:
            plt.plot(np.arange(1, len(ma) + 1), ma,
                     linewidth=LINE_WIDTH,
                     color=style["color"], linestyle=style["linestyle"],
                     marker=style["marker"], markersize=style["markersize"],
                     markevery=len(ma)//20 if len(ma) > 20 else 1)
        has_data = True
    if has_data:
        #plt.title(f"QoS Violation Ratio{title_suffix}")
        plt.xscale('log')
        plt.xlabel('Time Slot')
        plt.ylabel('QoS Violation (%)')
        plt.legend(frameon=True)
        plt.grid(alpha=GRID_ALPHA)
        plt.tight_layout()
        output_file = os.path.join(output_dir, "QoS_Violation_Ratio_moving_avg.png")
        save_png_and_pdf(plt.gcf(), output_file, bbox_inches='tight')
        plt.close()
    
'''
---------------------------------------------------------------
A = 0.5 Mbps Compare Different Schemes
---------------------------------------------------------------
'''

# 从 Isim 自动发现该负载下各方案目录
folder_names_A0 = discover_isim_folders_by_schemes(
    "0.5",
    ["learning", "exhausted search", "greedy (chgain)", "greedy (qlen)", "ppo", "sac", "ddpg"],
    required_v="1.0e+09"
)

# 添加代码以检查这些文件夹是否实际存在
print("检查A=0.5 Mbps的文件夹...")
existing_folders_A0 = []
for folder in folder_names_A0:
    folder_path = resolve_folder_path(folder)
    if os.path.exists(folder_path):
        existing_folders_A0.append(folder)
        print(f"  - 存在: {folder}")
    else:
        print(f"  - 不存在: {folder}")

if not existing_folders_A0:
    print("警告: 没有找到A=0.5 Mbps的文件夹，将跳过此比较")
else:
    # Load KPI metrics from results
    kpi_metrics = load_kpi_metrics_from_results()

    # 新增：先检查 .pickle 键名
    if ENABLE_PICKLE_KEYS_INSPECTION:
        inspect_pickle_keys(existing_folders_A0, "A=0.5 Mbps")

    # Read and plot - A=0.5 Mbps（按两组分别输出）
    output_dirI0 = os.path.join(output_root_dir, "comparison_figures_Amean=0.5 Mbps")
    drl_folders_A0, heuristic_folders_A0 = split_folders_for_two_comparisons(existing_folders_A0)

    output_dirI0_drl = os.path.join(output_dirI0, "LyDRL_vs_DRL_baselines")
    output_dirI0_heuristic = os.path.join(output_dirI0, "LyDRL_vs_Heuristic_baselines")

    if drl_folders_A0:
        plot_kpi_metrics(drl_folders_A0, output_dirI0_drl, kpi_metrics, amean_value="0.5")
        print(f"保存A=0.5 Mbps (LyDRL vs DRL) 比较图表到: {output_dirI0_drl}")
    else:
        print("警告: A=0.5 Mbps 未找到可用DRL基线文件夹，跳过LyDRL vs DRL绘图")

    if heuristic_folders_A0:
        plot_kpi_metrics(heuristic_folders_A0, output_dirI0_heuristic, kpi_metrics, amean_value="0.5")
        print(f"保存A=0.5 Mbps (LyDRL vs Heuristic) 比较图表到: {output_dirI0_heuristic}")
    else:
        print("警告: A=0.5 Mbps 未找到可用启发式基线文件夹，跳过LyDRL vs Heuristic绘图")

'''
---------------------------------------------------------------
A = 1.0 Mbps Compare Different Schemes
---------------------------------------------------------------
'''
print("\n检查A=1.0 Mbps的文件夹...")
folder_names_A1 = discover_isim_folders_by_schemes(
    "1.0",
    ["learning", "exhausted search", "greedy (chgain)", "greedy (qlen)", "ppo", "sac", "ddpg"],
    required_v="1.0e+09"
)

existing_folders_A1 = []
for folder in folder_names_A1:
    folder_path = resolve_folder_path(folder)
    if os.path.exists(folder_path):
        existing_folders_A1.append(folder)
        print(f"  - 存在: {folder}")
    else:
        print(f"  - 不存在: {folder}")

if not existing_folders_A1:
    print("警告: 没有找到A=1.0 Mbps的文件夹，将跳过此比较")
else:
    # 若未定义 kpi_metrics，则载入默认
    try:
        kpi_metrics
    except NameError:
        kpi_metrics = load_kpi_metrics_from_results()

    # 新增：先检查 .pickle 键名
    if ENABLE_PICKLE_KEYS_INSPECTION:
        inspect_pickle_keys(existing_folders_A1, "A=1.0 Mbps")

    # Read and plot - A=1.0 Mbps（按两组分别输出）
    output_dirI1 = os.path.join(output_root_dir, "comparison_figures_Amean=1.0 Mbps")
    drl_folders_A1, heuristic_folders_A1 = split_folders_for_two_comparisons(existing_folders_A1)

    output_dirI1_drl = os.path.join(output_dirI1, "LyDRL_vs_DRL_baselines")
    output_dirI1_heuristic = os.path.join(output_dirI1, "LyDRL_vs_Heuristic_baselines")

    if drl_folders_A1:
        plot_kpi_metrics(drl_folders_A1, output_dirI1_drl, kpi_metrics, amean_value="1.0")
        print(f"保存A=1.0 Mbps (LyDRL vs DRL) 比较图表到: {output_dirI1_drl}")
    else:
        print("警告: A=1.0 Mbps 未找到可用DRL基线文件夹，跳过LyDRL vs DRL绘图")

    if heuristic_folders_A1:
        plot_kpi_metrics(heuristic_folders_A1, output_dirI1_heuristic, kpi_metrics, amean_value="1.0")
        print(f"保存A=1.0 Mbps (LyDRL vs Heuristic) 比较图表到: {output_dirI1_heuristic}")
    else:
        print("警告: A=1.0 Mbps 未找到可用启发式基线文件夹，跳过LyDRL vs Heuristic绘图")

'''
---------------------------------------------------------------
A = 1.5 Mbps Compare Different Schemes
---------------------------------------------------------------
'''
print("\n检查A=1.5 Mbps的文件夹...")
folder_names_A2 = discover_isim_folders_by_schemes(
    "1.5",
    ["learning", "exhausted search", "greedy (chgain)", "greedy (qlen)", "ppo", "sac", "ddpg"],
    required_v="1.0e+09"
)

existing_folders_A2 = []
for folder in folder_names_A2:
    folder_path = resolve_folder_path(folder)
    if os.path.exists(folder_path):
        existing_folders_A2.append(folder)
        print(f"  - 存在: {folder}")
    else:
        print(f"  - 不存在: {folder}")

if not existing_folders_A2:
    print("警告: 没有找到A=1.5 Mbps的文件夹，将跳过此比较")
else:
    # 若未定义 kpi_metrics，则载入默认
    try:
        kpi_metrics
    except NameError:
        kpi_metrics = load_kpi_metrics_from_results()

    # 新增：先检查 .pickle 键名
    if ENABLE_PICKLE_KEYS_INSPECTION:
        inspect_pickle_keys(existing_folders_A2, "A=1.5 Mbps")

    # Read and plot - A=1.5 Mbps（按两组分别输出）
    output_dirI2 = os.path.join(output_root_dir, "comparison_figures_Amean=1.5 Mbps")
    drl_folders_A2, heuristic_folders_A2 = split_folders_for_two_comparisons(existing_folders_A2)

    output_dirI2_drl = os.path.join(output_dirI2, "LyDRL_vs_DRL_baselines")
    output_dirI2_heuristic = os.path.join(output_dirI2, "LyDRL_vs_Heuristic_baselines")

    if drl_folders_A2:
        plot_kpi_metrics(drl_folders_A2, output_dirI2_drl, kpi_metrics, amean_value="1.5")
        print(f"保存A=1.5 Mbps (LyDRL vs DRL) 比较图表到: {output_dirI2_drl}")
    else:
        print("警告: A=1.5 Mbps 未找到可用DRL基线文件夹，跳过LyDRL vs DRL绘图")

    if heuristic_folders_A2:
        plot_kpi_metrics(heuristic_folders_A2, output_dirI2_heuristic, kpi_metrics, amean_value="1.5")
        print(f"保存A=1.5 Mbps (LyDRL vs Heuristic) 比较图表到: {output_dirI2_heuristic}")
    else:
        print("警告: A=1.5 Mbps 未找到可用启发式基线文件夹，跳过LyDRL vs Heuristic绘图")

'''
---------------------------------------------------------------
Comparison of Different Lyapunov Parameter (V) Values - Grouped by Task Arrival Rate
---------------------------------------------------------------
'''
# 检查使用不同V值的文件夹是否存在
print("\n检查不同V值的文件夹...")
V_values = ["1.0e+09", "1.0e+10", "1.0e+11", "1.0e+12"]
A_values = ["1.0", "1.5", "2.0"]

# 只使用存在的文件夹
V_folders_by_A = {}
for A_value in A_values:
    print(f"\n检查A={A_value} Mbps的不同V值文件夹:")
    V_folders_by_A[A_value] = []
    # 创建文件夹与V值的映射，以便为图例添加V值标签
    V_label_map = {}
    
    for V_value in V_values:
        folder = f"learning, V={V_value}, Amean={A_value} Mbps (poisson), er=0.01, act=32, lr=1e-03"
        folder_path = os.path.join(output_root_dir, folder)
        
        if os.path.exists(folder_path):
            V_folders_by_A[A_value].append(folder_path)
            # 将文件夹名称与格式化后的V值标签进行映射
            # 将科学计数法转换成更易读的形式 (例如：V=1.0e+09 -> V=10^9)
            exp_value = int(V_value.split('e+')[1])
            V_label_map[folder_path] = f"V=$10^{{{exp_value}}}$"
            print(f"  - 存在: {V_label_map[folder_path]} (原值: V={V_value})")
        else:
            print(f"  - 不存在: V={V_value}")
    
    # 为当前A值保存V标签映射
    V_folders_by_A[f"{A_value}_labels"] = V_label_map

# 只为存在文件夹的参数组合绘制图表，使用修改后的函数
for A_value, folders in V_folders_by_A.items():
    # 跳过标签映射字典
    if A_value.endswith('_labels'):
        continue
        
    if folders:
        # 获取对应的V值标签映射
        label_map = V_folders_by_A.get(f"{A_value}_labels", {})
        output_dir = os.path.join(output_root_dir, f"comparison_figures_A{A_value}_V_effects")
        # 使用新的绘图函数，传入标签映射
        plot_kpi_metrics_v(folders, output_dir, kpi_metrics, amean_value=A_value, label_map=label_map)
        print(f"保存A={A_value} Mbps，不同V值的比较图表到: {output_dir}")
    else:
        print(f"警告: 没有找到A={A_value} Mbps的不同V值文件夹，跳过此比较")

