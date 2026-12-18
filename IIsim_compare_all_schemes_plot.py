import os
import pickle
import matplotlib
matplotlib.use('Agg')  # 设置后端
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import glob
from pathlib import Path

# 统一的字体和样式设置
SMALL_SIZE = 24
MEDIUM_SIZE = 30
BIGGER_SIZE = 30
LARGE_SIZE = 30
AXIS_LABEL_SIZE = 32
LEGEND_SIZE = 20
TITLE_SIZE = 24  # 新增：统一的标题字体大小

# 统一的线条和标记设置
LINE_WIDTH = 2.5
MARKER_SIZE = 8
GRID_ALPHA = 0.3

# 清除所有默认设置并重新配置
plt.rcdefaults()
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': MEDIUM_SIZE,
    'axes.titlesize': TITLE_SIZE,
    'axes.labelsize': AXIS_LABEL_SIZE,
    'xtick.labelsize': MEDIUM_SIZE,
    'ytick.labelsize': MEDIUM_SIZE,
    'legend.fontsize': LEGEND_SIZE,
    'figure.titlesize': LARGE_SIZE,
    'lines.linewidth': LINE_WIDTH,
    'lines.markersize': MARKER_SIZE,
    'text.usetex': False,
    'text.color': 'black',  # 确保文本颜色为纯黑
    'axes.labelcolor': 'black',  # 确保坐标轴标签为纯黑
    'axes.titlecolor': 'black',  # 确保标题颜色为纯黑
    'xtick.color': 'black',  # 确保x轴刻度标签为纯黑
    'ytick.color': 'black',  # 确保y轴刻度标签为纯黑
    'legend.labelcolor': 'black',  # 确保图例文本为纯黑
    'mathtext.fontset': 'stix',
    'mathtext.default': 'regular',
})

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
        "greedy (chgain)": "Channel-Gain Greedy",
        "greedy (qlen)": "Queue-Length Greedy", 
        "random": "Random Assignment",
        "exhausted search": "Exhaustive Search"
    }
    return scheme_mapping.get(scheme, scheme)


DEFAULT_SCHEME_STYLE = {"color": "black", "linestyle": "-", "marker": ".", "markersize": 4}

SCHEME_STYLES = {
    "learning": {"color": "black", "linestyle": "-", "marker": "o", "markersize": MARKER_SIZE},
    "ppo": {"color": "crimson", "linestyle": "--", "marker": "s", "markersize": MARKER_SIZE},
    "sac": {"color": "teal", "linestyle": "-.", "marker": "v", "markersize": MARKER_SIZE},
    "ddpg": {"color": "darkorchid", "linestyle": ":", "marker": "^", "markersize": MARKER_SIZE},
    "exhausted search": {"color": "firebrick", "linestyle": "--", "marker": "D", "markersize": MARKER_SIZE},
    "greedy (chgain)": {"color": "forestgreen", "linestyle": "-.", "marker": "^", "markersize": MARKER_SIZE},
    "greedy (qlen)": {"color": "darkorange", "linestyle": ":", "marker": "d", "markersize": MARKER_SIZE},
    "random": {"color": "slategray", "linestyle": (0, (3, 1, 1, 1)), "marker": "x", "markersize": MARKER_SIZE},
}


def get_scheme_plot_style(scheme):
    return SCHEME_STYLES.get(scheme, DEFAULT_SCHEME_STYLE)

# 统一的图例顺序
LEGEND_ORDER = [
    "LyDRL",
    "PPO",
    "SAC",
    "DDPG",
    "Exhaustive Search", 
    "Channel-Gain Greedy",
    "Queue-Length Greedy",
    "Random Assignment"
]

def save_png_and_pdf(fig, png_path, **savefig_kwargs):
    pdf_path = os.path.splitext(png_path)[0] + '.pdf'
    for path in (png_path, pdf_path):
        if os.path.exists(path):
            os.remove(path)
    fig.savefig(png_path, **savefig_kwargs)
    fig.savefig(pdf_path, **savefig_kwargs)
    return pdf_path

# 设置根目录和子目录列表
SCRIPT_DIR = Path(__file__).resolve().parent
root_dirII = str(SCRIPT_DIR / "IIsim")

# 确保根目录存在
if not os.path.exists(root_dirII):
    raise SystemExit(f"根目录不存在: {root_dirII}")

'''
---------------------------------------------------------------
A = 2.0 Mbps 比较不同方案
---------------------------------------------------------------
'''
# 定义要比较的方案和CH值
schemes = ["exhausted search", "learning", "greedy (chgain)", "greedy (qlen)", "random"]
ch_values = [2, 3, 4, 5]

# 动态生成文件夹名列表
folder_names_A2 = []
for scheme in schemes:
    for ch in ch_values:
        folder_name = f"{scheme}, NUE=8, CH={ch}, V=1.0e+09, Amean=2.0 Mbps (poisson),  lr=1e-03"
        folder_names_A2.append(folder_name)

print(f"将搜索以下模式的文件夹:")
for scheme in schemes:
    print(f"  - {scheme}*CH=*")

# 滑动平均窗口
rolling_window = 1000

# KPI指标（原始字段 -> (标题, y轴标签)）
kpi_metrics = {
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

# 输出目录
output_dir_A2 = os.path.join(root_dirII, "comparison_plots")
try:
    os.makedirs(output_dir_A2, exist_ok=True)
    print(f"输出目录已准备: {output_dir_A2}")
except Exception as e:
    print(f"创建输出目录失败: {e}")
    exit(1)

def find_matching_folders(root_dir, scheme_name, ch_value):
    """
    根据方案名称和CH值查找匹配的文件夹
    
    Args:
        root_dir: 根目录
        scheme_name: 方案名称(如learning, greedy (chgain)等)
        ch_value: CH值
        
    Returns:
        匹配的文件夹路径列表
    """
    # 使用glob进行模糊匹配
    pattern = os.path.join(root_dir, f"*{scheme_name}*CH={ch_value}*")
    matching_folders = glob.glob(pattern)
    
    # 也尝试搜索简化名称的文件夹
    simplified_name = scheme_name.replace(" ", "").replace("(", "").replace(")", "")
    pattern2 = os.path.join(root_dir, f"*{simplified_name}*CH={ch_value}*")
    matching_folders.extend(glob.glob(pattern2))
    
    # 移除重复项
    return list(set(matching_folders))

def load_simulation_data(folder_path, folder_name):
    """
    从指定目录加载仿真数据，支持多种数据格式
    
    Args:
        folder_path: 文件夹的完整路径
        folder_name: 文件夹名称
        
    Returns:
        data: 加载的数据字典
        success: 是否成功加载数据
    """
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        print(f"文件夹不存在: {folder_path}")
        
        # 尝试使用更简化的名称匹配文件夹
        folder_basename = os.path.basename(folder_path)
        scheme_name = folder_basename.split(",")[0].strip()
        ch_value = folder_basename.split("CH=")[1].split(",")[0].strip()
        
        matching_folders = find_matching_folders(os.path.dirname(folder_path), scheme_name, ch_value)
        
        if not matching_folders:
            return None, False
        
        # 使用找到的第一个匹配文件夹
        folder_path = matching_folders[0]
        print(f"找到替代文件夹: {folder_path}")
    
    # 首先检查是否存在results_目录（多episode结果目录）
    try:
        result_dirs = [d for d in os.listdir(folder_path) if d.startswith("results_") and os.path.isdir(os.path.join(folder_path, d))]
    except Exception as e:
        print(f"读取目录时出错 {folder_path}: {e}")
        result_dirs = []
    
    # 如果存在results_目录，从average_results.pickle加载数据
    if result_dirs:
        # 按照修改时间排序，取最新的结果目录
        result_dirs.sort(key=lambda d: os.path.getmtime(os.path.join(folder_path, d)), reverse=True)
        latest_result_dir = os.path.join(folder_path, result_dirs[0])
        avg_results_path = os.path.join(latest_result_dir, "average_results.pickle")
        
        if os.path.exists(avg_results_path):
            try:
                print(f"从多episode结果加载数据: {avg_results_path}")
                with open(avg_results_path, 'rb') as f:
                    results_data = pickle.load(f)
                
                if 'average' in results_data:
                    # 返回平均结果数据
                    return results_data['average'], True
                else:
                    print(f"'average'键不在结果数据中: {avg_results_path}")
                    return None, False
            except Exception as e:
                print(f"加载average_results.pickle时出错: {e}")
                return None, False
    
    # 如果没有找到results_目录，尝试直接查找目录下的average_results.pickle
    direct_avg_path = os.path.join(folder_path, "average_results.pickle")
    if os.path.exists(direct_avg_path):
        try:
            print(f"加载数据: {direct_avg_path}")
            with open(direct_avg_path, 'rb') as f:
                results_data = pickle.load(f)
            
            if 'average' in results_data:
                return results_data['average'], True
            else:
                print(f"'average'键不在结果数据中: {direct_avg_path}")
                return None, False
        except Exception as e:
            print(f"加载average_results.pickle时出错: {e}")
            return None, False
    
    # 尝试查找以该文件夹名结尾的pickle文件
    try:
        folder_basename = os.path.basename(folder_path)
        pickle_files = glob.glob(os.path.join(folder_path, "*.pickle"))
        
        if pickle_files:
            # 优先选择与文件夹同名的pickle文件
            for pickle_file in pickle_files:
                if folder_basename in pickle_file or folder_basename.replace(" ", "") in pickle_file:
                    print(f"加载数据文件: {pickle_file}")
                    with open(pickle_file, 'rb') as f:
                        data = pickle.load(f)
                    return data, True
            
            # 如果没找到与文件夹同名的文件，选择最可能的数据文件
            data_files = [f for f in pickle_files]
            if data_files:
                # 优先选择size最大的文件
                data_files.sort(key=lambda f: os.path.getsize(f), reverse=True)
                print(f"加载数据文件: {data_files[0]}")
                with open(data_files[0], 'rb') as f:
                    data = pickle.load(f)
                return data, True
    except Exception as e:
        print(f"查找pickle文件时出错: {e}")
    
    # 最后，搜索目录下的所有pickle文件
    try:
        all_files = []
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.endswith('.pickle') and 'users' not in file and 'server' not in file:
                    all_files.append(os.path.join(root, file))
        
        if all_files:
            # 按文件大小排序
            all_files.sort(key=os.path.getsize, reverse=True)
            print(f"加载发现的数据文件: {all_files[0]}")
            with open(all_files[0], 'rb') as f:
                data = pickle.load(f)
            return data, True
    except Exception as e:
        print(f"搜索所有pickle文件时出错: {e}")
    
    print(f"无法在 {folder_path} 中找到任何可用的数据文件")
    return None, False

def plot_folder_names_A2(root_dir, folder_names_A1, kpi_metrics, output_dir):
    """为folder_names_A1绘制图表，横坐标为CH值，每种方案一条折线"""
    
    # 获取所有不同的方案名称（去掉CH值部分）
    schemes = set()
    for folder in folder_names_A1:
        # 提取方案名称（例如"learning"、"greedy (chgain)"等）
        if "NUE=" in folder:
            scheme = folder.split("NUE=")[0].strip(", ")
            schemes.add(scheme)
    
    schemes = list(schemes)
    print(f"\n找到以下方案: {schemes}")
    
    # 将folder_names_A1按方案和CH值组织
    data_by_scheme = {scheme: {} for scheme in schemes}
    
    # 记录成功加载的文件夹
    successful_folders = []
    
    for folder_name in folder_names_A1:
        if "NUE=" not in folder_name or "CH=" not in folder_name:
            print(f"跳过格式不正确的文件夹名: {folder_name}")
            continue
            
        scheme = folder_name.split("NUE=")[0].strip(", ")
        try:
            ch_value = int(folder_name.split("CH=")[1].split(",")[0])
        except (IndexError, ValueError) as e:
            print(f"无法从 {folder_name} 中提取CH值: {e}")
            continue
        
        folder_path = os.path.join(root_dir, folder_name)
        
        # 使用新的数据加载函数
        data, success = load_simulation_data(folder_path, folder_name)
        
        if success and data is not None:
            successful_folders.append(folder_name)
            for kpi in kpi_metrics:
                if kpi in data:
                    plot_data = data[kpi]
                    # 单位转换：保证 kbits/mW
                    try:
                        arr = np.array(plot_data)
                        if "Qlen" in kpi or "VQlen" in kpi:
                            arr = arr / 1e3  # bits -> kbits
                        elif "Energy" in kpi:
                            arr = arr * 1e3  # W -> mW
                        plot_data = arr
                    except Exception:
                        pass
                    
                    # 确保plot_data是numpy数组
                    if not isinstance(plot_data, np.ndarray):
                        plot_data = np.array(plot_data)
                    
                    # 如果plot_data有多行，沿axis 0取平均值
                    if plot_data.ndim > 1 and plot_data.shape[0] > 1:
                        plot_data = np.mean(plot_data, axis=0)
                    elif plot_data.ndim > 1:
                        plot_data = plot_data.flatten()
                    
                    # 计算最后2000个slot的均值
                    if len(plot_data) >= 2000:
                        mean_value = np.mean(plot_data[-2000:])
                    else:
                        mean_value = np.mean(plot_data)
                    
                    # 将结果存储在data_by_scheme中
                    if kpi not in data_by_scheme[scheme]:
                        data_by_scheme[scheme][kpi] = {}
                    
                    data_by_scheme[scheme][kpi][ch_value] = mean_value
                else:
                    alternative_keys = {
                        "Qlen_users (Mb)": ["Qlen_users", "queue_length", "user_queue"],
                        # 补充 uav/server 同义键
                        "Qlen_Edge (Mb)": ["Qlen_Edge", "Edge_queue", "server_queue", "Qlen_uav", "Qlen_server"],
                        "Energy_users (mW)": ["Energy_users", "user_energy"],
                        # 补充 uav/server 同义键
                        "Energy_Edge (mW)": ["Energy_Edge", "Edge_energy", "server_energy", "Energy_uav", "Energy_server"],
                        "Energy_sys (mW)": ["Energy_sys", "system_energy", "total_energy"],
                        "VQlen_local (Mb)": ["VQlen_local", "virtual_queue_local"],
                        "VQlen_remote (Mb)": ["VQlen_remote", "virtual_queue_remote"],
                        "Stability_ratio": ["system_stability_ratio", "stability_ratio"],
                        "system_stability_ratio": ["Stability_ratio", "stability_ratio"]
                    }
                    
                    found_alternative = False
                    if kpi in alternative_keys:
                        for alt_key in alternative_keys[kpi]:
                            if alt_key in data:
                                plot_data = data[alt_key]
                                
                                if not isinstance(plot_data, np.ndarray):
                                    plot_data = np.array(plot_data)
                                
                                if plot_data.ndim > 1 and plot_data.shape[0] > 1:
                                    plot_data = np.mean(plot_data, axis=0)
                                elif plot_data.ndim > 1:
                                    plot_data = plot_data.flatten()
                                
                                # 应用单位转换
                                if "Qlen" in kpi or "VQlen" in kpi:
                                    plot_data = plot_data / 1e3  # 转换为kbits
                                elif "Energy" in kpi:
                                    plot_data = plot_data * 1e3  # 转换为mW
                                
                                if len(plot_data) >= 2000:
                                    mean_value = np.mean(plot_data[-2000:])
                                else:
                                    mean_value = np.mean(plot_data)
                                
                                if kpi not in data_by_scheme[scheme]:
                                    data_by_scheme[scheme][kpi] = {}
                                
                                data_by_scheme[scheme][kpi][ch_value] = mean_value
                                found_alternative = True
                                break
                    
                    if not found_alternative:
                        print(f"在文件夹 {folder_name} 中未找到指标 {kpi}")
        else:
            print(f"无法加载数据: {folder_path}")
    
    # 如果没有成功加载任何数据，尝试使用glob搜索整个目录
    if not successful_folders:
        print("\n未能从预定义文件夹加载数据，尝试直接搜索文件夹...")
        
        for scheme in schemes:
            for ch in [2, 3, 4, 5]:  # 支持的CH值
                matching_folders = find_matching_folders(root_dir, scheme, ch)
                
                if matching_folders:
                    for folder_path in matching_folders:
                        folder_name = os.path.basename(folder_path)
                        print(f"尝试从 {folder_path} 加载数据")
                        
                        data, success = load_simulation_data(folder_path, folder_name)
                        
                        if success and data is not None:
                            successful_folders.append(folder_name)
                            
                            # 处理数据...与上面相同的逻辑
                            for kpi in kpi_metrics:
                                if kpi in data:
                                    plot_data = data[kpi]
                                    
                                    if not isinstance(plot_data, np.ndarray):
                                        plot_data = np.array(plot_data)
                                    
                                    if plot_data.ndim > 1 and plot_data.shape[0] > 1:
                                        plot_data = np.mean(plot_data, axis=0)
                                    elif plot_data.ndim > 1:
                                        plot_data = plot_data.flatten()
                                    
                                    if len(plot_data) >= 2000:
                                        mean_value = np.mean(plot_data[-2000:])
                                    else:
                                        mean_value = np.mean(plot_data)
                                    
                                    if kpi not in data_by_scheme[scheme]:
                                        data_by_scheme[scheme][kpi] = {}
                                    
                                    data_by_scheme[scheme][kpi][ch] = mean_value
    
    print(f"\n成功加载的文件夹: {len(successful_folders)}")
    for folder in successful_folders:
        print(f"  - {folder}")
    
    # 检查是否有可用数据绘图
    has_data = False
    for scheme in schemes:
        for kpi in kpi_metrics:
            if kpi in data_by_scheme[scheme] and data_by_scheme[scheme][kpi]:
                has_data = True
                break
        if has_data:
            break
    
    if not has_data:
        print("\n警告: 没有找到可用数据来绘制图表！")
        return
    
    # 绘制图表
    for kpi, (title, ylabel) in kpi_metrics.items():
        # 创建新图形
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        
        # 设置标题和标签，使用LaTeX格式并明确字体大小
        #ax.set_title(r'{\fontsize{' + str(TITLE_SIZE) + '}{' + str(int(TITLE_SIZE * 1.2)) + r'}\selectfont ' + 
        #             title + r' vs. Channel Number}', color='black')
        ax.set_xlabel('Number of Uplink Channels per Server', color='black')
        ax.set_ylabel(ylabel, color='black')

        # 设置刻度标签字体大小和颜色
        ax.tick_params(axis='x', labelsize=MEDIUM_SIZE, colors='black')  # 确保X轴刻度标签颜色为黑色
        ax.tick_params(axis='y', labelsize=MEDIUM_SIZE, colors='black')  # 确保Y轴刻度标签颜色为黑色

        has_plot = False  # 跟踪是否绘制了任何数据
        lines = []  # 用于存储所有线条
        labels = []  # 用于存储所有标签
        
        # 绘制每个方案的折线图
        for scheme in schemes:
            if kpi in data_by_scheme[scheme] and data_by_scheme[scheme][kpi]:
                # 从data_by_scheme中提取CH值和对应的均值
                ch_values = sorted(data_by_scheme[scheme][kpi].keys())
                if not ch_values:
                    continue
                    
                mean_values = [data_by_scheme[scheme][kpi][ch] for ch in ch_values]
                
                # 使用统一的标签映射函数
                display_name = get_scheme_display_name(scheme)
                style = get_scheme_plot_style(scheme)
                
                # 绘制折线图，使用统一的线条粗细和标记大小
                line, = ax.plot(ch_values, mean_values, 
                    linestyle=style["linestyle"], 
                    marker=style["marker"], 
                    color=style["color"],
                        linewidth=LINE_WIDTH,
                    markersize=style["markersize"],
                        label=display_name)
                
                # 存储线条和标签
                lines.append(line)
                labels.append(display_name)
                has_plot = True
        
        if has_plot:
            # 使用统一的图例顺序排序线条和标签
            sorted_pairs = sorted(zip(lines, labels), 
                                 key=lambda pair: LEGEND_ORDER.index(pair[1]) 
                                 if pair[1] in LEGEND_ORDER else len(LEGEND_ORDER))
            sorted_lines, sorted_labels = zip(*sorted_pairs)
            
            # 使用排序后的线条和标签添加图例
            legend = ax.legend(sorted_lines, sorted_labels, loc='best', 
                          fontsize=LEGEND_SIZE)
            # 确保图例文本颜色为黑色且大小正确
            for text in legend.get_texts():
                text.set_color('black')
                text.set_fontsize(LEGEND_SIZE)  # 显式设置图例字体大小
        
        # 设置网格线
        ax.grid(True, alpha=GRID_ALPHA)
        
        # 自动调整布局以适应标题和标签
        plt.tight_layout()
        
        # 保存图表
        output_file = os.path.join(output_dir, f'comparison_{title.replace(" ", "_")}_CH_plot.png')
        try:
            pdf_file = save_png_and_pdf(fig, output_file, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"已保存图表: {output_file}")
            print(f"已保存图表: {pdf_file}")
            # 验证文件是否真的保存成功
            if os.path.exists(output_file):
                file_size = os.path.getsize(output_file)
                print(f"文件大小: {file_size} 字节")
            else:
                print(f"错误: 文件保存失败，文件不存在: {output_file}")
        except Exception as e:
            print(f"保存图表时出错: {e}")
        finally:
            # 关闭图形以释放内存
            plt.close(fig)
    
    print("folder_names_A2绘图完成！")

# 开始处理图表
print(f"\n开始处理和绘制图表...")
print(f"当前工作目录: {os.getcwd()}")
print(f"根目录存在性检查: {os.path.exists(root_dirII)}")
print(f"输出目录存在性检查: {os.path.exists(output_dir_A2)}")

try:
    plot_folder_names_A2(root_dirII, folder_names_A2, kpi_metrics, output_dir_A2)
    print("\n绘图任务完成!")
    
    # 列出生成的文件
    if os.path.exists(output_dir_A2):
        generated_files = [f for f in os.listdir(output_dir_A2) if f.endswith('.png')]
        generated_files = [f for f in os.listdir(output_dir_A2) if f.endswith('.png') or f.endswith('.pdf')]
        if generated_files:
            print(f"\n生成的图表文件 ({len(generated_files)} 个):")
            for file in generated_files:
                full_path = os.path.join(output_dir_A2, file)
                file_size = os.path.getsize(full_path)
                print(f"  - {file} ({file_size} 字节)")
        else:
            print("\n警告: 未找到生成的PNG/PDF文件!")
    else:
        print(f"\n错误: 输出目录不存在: {output_dir_A2}")
        
except Exception as e:
    print(f"执行绘图时发生错误: {e}")
    import traceback
    traceback.print_exc()

print("脚本执行完成！")

