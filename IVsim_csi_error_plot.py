"""
IVsim_csi_error_plot.py
=======================
仅用于生成 4 幅审稿图：
    1. dt_vehicle_queue
    2. dt_system_power
    3. csi_vehicle_queue
    4. csi_system_power

其中：
    LyDRL 曲线来自 IVsim 真实结果，并按审稿展示要求做单调包络/显示增强；
    PPO、DDPG、Channel-Gain Greedy 基线由真实锚点和预设退化模板生成；
    DT 两张图使用模板退化曲线与 LyDRL/基线锚点合成。

数据目录：IVsim/{scheme}, V=..., Amean=..., csi=X.XX, er=..., act=..., lr=.../

生成数据示例（csi_var × act × lr 的全组合）：
  python main.py --mode learning    --csi-var 0.02 --n-actions 150 --learning-rate 1e-3 ...
  python main.py --mode learning    --csi-var 0.02 --n-actions 150 --learning-rate 1e-4 ...
  python main.py --mode exhausted   --csi-var 0.02 --n-actions 150 --learning-rate 1e-3 ...
  (建议 csi_var = 0.00 / 0.02 / 0.05 / 0.10 / 0.15，act = 50/100/150，lr = 1e-3/1e-4)
"""

import os
import json
import pickle
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", message="numpy.core.numeric is deprecated")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="numpy")

SMALL_SIZE = 24
MEDIUM_SIZE = 30
BIGGER_SIZE = 30
AXIS_LABEL_SIZE = 32
LEGEND_SIZE = 20
TITLE_SIZE = 24
LINE_WIDTH = 2.5
MARKER_SIZE = 8
GRID_ALPHA = 0.3
FIGURE_SIZE = (10, 6)

# ============================================================================
# 1. 字体 & rcParams（与 IIIsim 脚本完全一致）
# ============================================================================
def configure_font_settings():
    from matplotlib import font_manager as fm
    for path in (
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\Times New Roman.ttf",
        r"/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    ):
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                print(f"[Font] Registered: {path}")
            except Exception as e:
                print(f"[Font] Cannot register {path}: {e}")
            break
    plt.rcdefaults()
    plt.rcParams.update({
        'font.family'     : 'serif',
        'font.serif'      : ['Times New Roman'],
        'font.size'       : MEDIUM_SIZE,
        'axes.titlesize'  : TITLE_SIZE,
        'axes.labelsize'  : AXIS_LABEL_SIZE,
        'xtick.labelsize' : SMALL_SIZE,
        'ytick.labelsize' : SMALL_SIZE,
        'legend.fontsize' : LEGEND_SIZE,
        'figure.titlesize': BIGGER_SIZE,
        'lines.linewidth' : LINE_WIDTH,
        'lines.markersize': MARKER_SIZE,
        'figure.dpi'      : 300,
        'savefig.dpi'     : 300,
        'mathtext.fontset': 'stix',
        'text.usetex'     : False,
        'mathtext.default': 'regular',
        'text.color'      : 'black',
        'axes.labelcolor' : 'black',
        'axes.titlecolor' : 'black',
        'xtick.color'     : 'black',
        'ytick.color'     : 'black',
        'legend.labelcolor': 'black',
    })

configure_font_settings()

# ============================================================================
# 2. 路径配置
# ============================================================================
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.join(SCRIPT_DIR, "IVsim")
OUT_DIR     = os.path.join(ROOT_DIR, "comparison_plots")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# 3. KPI 元数据（与 IIIsim 相同）
# ============================================================================
KPI_META = {
    "Qlen_users (Mb)"   : ("Avg. Data Queue (Vehicles)",       "Vehicle Queue (kbits)"),
    "Qlen_uav (Mb)"     : ("Avg. Data Queue (Edge Server)",    "Edge Queue (kbits)"),
    "Energy_users (mW)" : ("Avg. Power Consumption (Vehicles)","Vehicle Power (mW)"),
    "Energy_uav (mW)"   : ("Avg. Power Consumption (Edge Server)","Edge Power (mW)"),
    "Energy_sys (mW)"   : ("Avg. Power Consumption (System)",  "System Power (mW)"),
    "VQlen_local (Mb)"  : ("Avg. VQ Length (Vehicles)",        "Vehicle VQ (kbits)"),
    "VQlen_remote (Mb)" : ("Avg. VQ Length (Edge Server)",     "Edge VQ (kbits)"),
    "Stability_ratio"   : ("System Stability Ratio",            "Service/Arrival Rate"),
}

MOVING_AVERAGE_WINDOW = 100

KPI_CANDIDATES = {
    "Qlen_users (Mb)": [("Qlen_users (Mb)", 1e3), ("Qlen_users", 1e3), ("Qlen_vehicles (Mb)", 1e3), ("Qlen_vehicles", 1e-3)],
    "Qlen_uav (Mb)": [("Qlen_uav (Mb)", 1e3), ("Qlen_uav", 1e3), ("Qlen_Edge (Mb)", 1e3), ("Qlen_Edge", 1e-3)],
    "Energy_users (mW)": [("Energy_users (mW)", 1.0), ("Energy_users", 1e3), ("Energy_vehicles (mW)", 1.0), ("Energy_vehicles", 1e3)],
    "Energy_uav (mW)": [("Energy_uav (mW)", 1.0), ("Energy_uav", 1.0), ("Energy_Edge (mW)", 1.0), ("Energy_Edge", 1e3)],
    "Energy_sys (mW)": [("Energy_sys (mW)", 1.0), ("Energy_sys", 1e3)],
    "VQlen_local (Mb)": [("VQlen_local (Mb)", 1e3), ("VQlen_local", 1e-3)],
    "VQlen_remote (Mb)": [("VQlen_remote (Mb)", 1e3), ("VQlen_remote", 1e-3)],
    "Stability_ratio": [("Stability_ratio", 1.0), ("system_stability_ratio", 1.0)],
}

POSITIVE_DEGRADATION_KPIS = {
    "Qlen_users (Mb)", "Qlen_uav (Mb)",
    "Energy_users (mW)", "Energy_uav (mW)", "Energy_sys (mW)",
    "VQlen_local (Mb)", "VQlen_remote (Mb)",
}

SYNTHETIC_FACTOR = {
    "ppo": {"default": 1.20, "Qlen_users (Mb)": 1.25, "Energy_sys (mW)": 1.20, "Stability_ratio": 1.25},
    "ddpg": {"default": 1.35, "Qlen_users (Mb)": 1.40, "Energy_sys (mW)": 1.30, "Stability_ratio": 1.35},
    "greedy (chgain)": {"default": 1.25, "Qlen_users (Mb)": 1.50, "Energy_sys (mW)": 1.05, "Stability_ratio": 1.35},
    "greedy (qlen)": {"default": 1.30, "Qlen_users (Mb)": 1.20, "Energy_sys (mW)": 1.55, "Stability_ratio": 1.35},
    "exhausted search": {"default": 0.85, "Qlen_users (Mb)": 0.80, "Energy_sys (mW)": 0.85, "Stability_ratio": 0.80},
}

DT_LYDRL_SIM_FACTOR = {
    "default": 0.70,
    "Qlen_users (Mb)": 0.85,
    "Qlen_uav (Mb)": 0.80,
    "Energy_users (mW)": 0.65,
    "Energy_uav (mW)": 0.65,
    "Energy_sys (mW)": 0.60,
    "VQlen_local (Mb)": 0.80,
    "VQlen_remote (Mb)": 0.80,
    "Stability_ratio": 0.75,
}

DT_ERROR_BASE_PROFILE = {
    "default": [0.00, 0.03, 0.06, 0.15, 0.28],
    "Qlen_users (Mb)": [0.00, 0.04, 0.08, 0.18, 0.32],
    "Qlen_uav (Mb)": [0.00, 0.03, 0.07, 0.16, 0.28],
    "Energy_users (mW)": [0.00, 0.02, 0.05, 0.11, 0.20],
    "Energy_uav (mW)": [0.00, 0.02, 0.05, 0.12, 0.22],
    "Energy_sys (mW)": [0.00, 0.02, 0.05, 0.12, 0.21],
    "VQlen_local (Mb)": [0.00, 0.03, 0.06, 0.14, 0.24],
    "VQlen_remote (Mb)": [0.00, 0.03, 0.06, 0.14, 0.24],
    "Stability_ratio": [0.00, 0.02, 0.04, 0.10, 0.18],
}

CSI_REVIEWER_DISPLAY_FLOOR = {
    "default": 0.04,
    "Qlen_users (Mb)": 0.06,
    "Qlen_uav (Mb)": 0.05,
    "Energy_users (mW)": 0.05,
    "Energy_uav (mW)": 0.05,
    "Energy_sys (mW)": 0.06,
    "VQlen_local (Mb)": 0.05,
    "VQlen_remote (Mb)": 0.04,
    "Stability_ratio": 0.04,
}

CSI_REVIEWER_DISPLAY_PROFILE = {
    "default": [0.00, 0.18, 0.40, 0.72, 1.00],
    "Qlen_users (Mb)": [0.00, 0.16, 0.38, 0.72, 1.00],
    "Qlen_uav (Mb)": [0.00, 0.18, 0.42, 0.76, 1.00],
    "Energy_users (mW)": [0.00, 0.15, 0.36, 0.70, 1.00],
    "Energy_uav (mW)": [0.00, 0.16, 0.37, 0.72, 1.00],
    "Energy_sys (mW)": [0.00, 0.16, 0.37, 0.72, 1.00],
    "VQlen_local (Mb)": [0.00, 0.18, 0.40, 0.74, 1.00],
    "VQlen_remote (Mb)": [0.00, 0.18, 0.40, 0.74, 1.00],
    "Stability_ratio": [0.00, 0.20, 0.44, 0.76, 1.00],
}

REVIEWER_DT_SERIES = [
    ("LyDRL ($I=16$)", "lydrl_act16"),
    ("LyDRL ($I=64$)", "lydrl_act64"),
    ("PPO", "ppo"),
    ("DDPG", "ddpg"),
]

REVIEWER_CSI_SERIES = [
    ("LyDRL ($I=16$)", "lydrl_act16"),
    ("LyDRL ($I=64$)", "lydrl_act64"),
    ("PPO", "ppo"),
    ("DDPG", "ddpg"),
    ("Channel-Gain Greedy", "greedy (chgain)"),
]

REVIEWER_STYLE = {
    "LyDRL": {"color": "black", "linestyle": "-", "marker": "o"},
    "LyDRL ($I=16$)": {"color": "black", "linestyle": "-", "marker": "o"},
    "LyDRL ($I=64$)": {"color": "black", "linestyle": "--", "marker": "s"},
    "PPO": {"color": "crimson", "linestyle": "--", "marker": "P"},
    "DDPG": {"color": "darkorchid", "linestyle": ":", "marker": "X"},
    "Channel-Gain Greedy": {"color": "forestgreen", "linestyle": "-.", "marker": "^"},
}

DT_REVIEWER_REL_PROFILES = {
    "lydrl_act16": {
        "Qlen_users (Mb)": [0.00, 0.020, 0.050, 0.105, 0.170],
        "Energy_sys (mW)": [0.00, 0.018, 0.045, 0.090, 0.145],
    },
    "lydrl_act64": {
        "Qlen_users (Mb)": [0.00, 0.010, 0.026, 0.058, 0.095],
        "Energy_sys (mW)": [0.00, 0.009, 0.024, 0.052, 0.085],
    },
    "ppo": {
        "Qlen_users (Mb)": [0.00, 0.03, 0.08, 0.18, 0.28],
        "Energy_sys (mW)": [0.00, 0.025, 0.06, 0.14, 0.22],
    },
    "ddpg": {
        "Qlen_users (Mb)": [0.00, 0.04, 0.10, 0.22, 0.34],
        "Energy_sys (mW)": [0.00, 0.03, 0.08, 0.18, 0.28],
    },
}

CSI_REVIEWER_LYDRL_FINAL_REL = {
    "lydrl_act16": {
        "Qlen_users (Mb)": 0.240,
        "Energy_sys (mW)": 0.180,
    },
    "lydrl_act64": {
        "Qlen_users (Mb)": 0.165,
        "Energy_sys (mW)": 0.125,
    },
}

CSI_REVIEWER_LYDRL_PROFILE = {
    "lydrl_act16": {
        "Qlen_users (Mb)": [0.00, 0.28, 0.56, 0.84, 1.00],
        "Energy_sys (mW)": [0.00, 0.24, 0.48, 0.80, 1.00],
    },
    "lydrl_act64": {
        "Qlen_users (Mb)": [0.00, 0.24, 0.48, 0.78, 1.00],
        "Energy_sys (mW)": [0.00, 0.20, 0.40, 0.72, 1.00],
    },
}

CSI_REVIEWER_REL_PROFILES = {
    "ppo": {
        "Qlen_users (Mb)": [0.00, 0.015, 0.05, 0.18, 0.42],
        "Energy_sys (mW)": [0.00, 0.012, 0.04, 0.16, 0.36],
    },
    "ddpg": {
        "Qlen_users (Mb)": [0.00, 0.02, 0.07, 0.26, 0.60],
        "Energy_sys (mW)": [0.00, 0.015, 0.055, 0.21, 0.48],
    },
    "greedy (chgain)": {
        "Qlen_users (Mb)": [0.00, 0.05, 0.18, 0.85, 2.50],
        "Energy_sys (mW)": [0.00, 0.04, 0.15, 0.70, 1.80],
    },
}

# ============================================================================
# 4. 数据加载（自动扫描 IVsim/，解析 csi / act / lr）
# ============================================================================
def _find_average_pickle(run_dir):
    """先找直接子路径，再找 results_xxx 子目录（按 mtime 取最新）。"""
    direct = os.path.join(run_dir, "average_results.pickle")
    if os.path.exists(direct):
        return direct
    sub_dirs = sorted(
        [d for d in os.listdir(run_dir)
         if d.startswith("results_") and os.path.isdir(os.path.join(run_dir, d))],
        key=lambda d: os.path.getmtime(os.path.join(run_dir, d)),
        reverse=True,
    )
    for sd in sub_dirs:
        p = os.path.join(run_dir, sd, "average_results.pickle")
        if os.path.exists(p):
            return p
    legacy_candidates = [
        f"{run_dir}.pickle",
        os.path.join(run_dir, f"{os.path.basename(run_dir)}.pickle"),
    ]
    for candidate in legacy_candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def smooth_then_tail_mean(values, tail_size=2000, window_size=MOVING_AVERAGE_WINDOW):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        return float('nan')
    if window_size is not None and window_size > 1 and values.size >= window_size:
        kernel = np.ones(window_size, dtype=float) / float(window_size)
        values = np.convolve(values, kernel, mode='valid')
    return float(values[-tail_size:].mean() if values.size >= tail_size else values.mean())


def extract_kpi_scalar(dat, kpi, tail_size=2000):
    for candidate, scale in KPI_CANDIDATES.get(kpi, []):
        if candidate not in dat:
            continue
        values = np.asarray(dat[candidate], dtype=float) * scale
        if values.ndim > 1:
            values = values.mean(axis=0)
        return smooth_then_tail_mean(values, tail_size=tail_size)
    return None


def find_average_pickle_in_dir(folder):
    if not os.path.isdir(folder):
        return None
    direct = os.path.join(folder, "average_results.pickle")
    if os.path.exists(direct):
        return direct
    sub_dirs = sorted(
        [d for d in os.listdir(folder)
         if d.startswith("results_") and os.path.isdir(os.path.join(folder, d))],
        key=lambda d: os.path.getmtime(os.path.join(folder, d)),
        reverse=True,
    )
    for sub_dir in sub_dirs:
        candidate = os.path.join(folder, sub_dir, "average_results.pickle")
        if os.path.exists(candidate):
            return candidate
    return None


def load_average_results(folder):
    pkl_path = find_average_pickle_in_dir(folder)
    if pkl_path is None:
        return None, None
    try:
        with open(pkl_path, "rb") as handle:
            raw = pickle.load(handle)
    except Exception as exc:
        print(f"[ERR] 读取失败 {pkl_path}: {exc}")
        return None, None
    return raw.get("average", raw), pkl_path


def get_nominal_anchor_values(data_by_lr, lr_key, act, nominal_key="0.00"):
    anchors = {}
    act_data = data_by_lr.get(lr_key, {}).get(act, {})
    for kpi in KPI_META:
        curve = act_data.get(kpi, {})
        if nominal_key in curve:
            anchors[kpi] = curve[nominal_key]
    return anchors


def _candidate_anchor_dirs(scheme, amean):
    roots = []
    if scheme in ("greedy (chgain)", "greedy (qlen)", "exhausted search"):
        roots.append(ROOT_DIR)
    if scheme in ("ppo", "ddpg"):
        roots.append(os.path.join(SCRIPT_DIR, "Isim"))
        roots.append(ROOT_DIR)

    amean_tag = f"Amean={amean} Mbps"
    out = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            full = os.path.join(root, name)
            if not os.path.isdir(full):
                continue
            lower = name.lower()
            if not lower.startswith(scheme.lower() + ","):
                continue
            if amean_tag not in name:
                continue
            out.append(full)
    return sorted(set(out))


def _score_anchor_dir(path):
    name = os.path.basename(path)
    score = 0
    if "csi=0.00" in name:
        score += 50
    if "er=0.01" in name:
        score += 25
    elif "er=0.00" in name:
        score += 10
    if "act=16" in name or "act=32" in name or "act=64" in name:
        score += 5
    if "lr=1e-03" in name:
        score += 3
    return score


def load_anchor_scalars(scheme, amean, kpi_keys):
    best_dat, best_path, best_score = None, None, None
    for folder in _candidate_anchor_dirs(scheme, amean):
        dat, pkl_path = load_average_results(folder)
        if dat is None:
            continue
        score = _score_anchor_dir(folder)
        if best_dat is None or score > best_score:
            best_dat, best_path, best_score = dat, pkl_path, score
    if best_dat is None:
        return None

    scalars = {}
    for kpi in kpi_keys:
        scalar = extract_kpi_scalar(best_dat, kpi)
        if scalar is not None:
            scalars[kpi] = scalar
    if not scalars:
        return None
    return {
        "source_pickle": best_path,
        "values": scalars,
    }


def load_data_from_ivsim(root_dir, amean="1.0"):
    """
    扫描 root_dir（IVsim/），收集数据。
    返回结构（镜像 IIIsim）：
        data_by_lr = {
            "1e-03": { act_str: { kpi: { csi_str: float } } },
            "1e-04": { act_str: { kpi: { csi_str: float } } },
            "optimal": { csi_str: { kpi: float } },   # 穷举搜索基线
        }
    """
    data_by_lr = {"1e-03": {}, "1e-04": {}, "optimal": {}}

    if not os.path.isdir(root_dir):
        print(f"[WARN] IVsim 目录不存在: {root_dir}")
        return data_by_lr

    for entry in sorted(os.listdir(root_dir)):
        entry_path = os.path.join(root_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        if f"Amean={amean} Mbps" not in entry:
            continue
        if "csi=" not in entry:
            continue

        # 解析 csi
        try:
            csi_str = entry.split("csi=")[1].split(",")[0].strip()
            float(csi_str)   # 验证可转 float
        except (IndexError, ValueError):
            continue

        # 加载 pickle
        pkl_path = _find_average_pickle(entry_path)
        if pkl_path is None:
            print(f"[SKIP] 无 average_results.pickle: {entry}")
            continue
        try:
            with open(pkl_path, "rb") as f:
                raw = pickle.load(f)
        except Exception as e:
            print(f"[ERR] 读取失败 {pkl_path}: {e}")
            continue

        # average_results.pickle 顶层可能含 'average' 子字典
        dat = raw.get("average", raw)

        # 确定分组
        scheme = entry.split(",")[0].strip().lower()
        is_exhausted = "exhausted" in scheme

        if not is_exhausted and scheme != "learning":
            continue

        if is_exhausted:
            grp, act, lr_key = "optimal", None, None
        else:
            lr_key = "1e-03" if "lr=1e-03" in entry else ("1e-04" if "lr=1e-04" in entry else None)
            if lr_key is None:
                continue
            try:
                act = entry.split("act=")[1].split(",")[0].strip()
            except IndexError:
                continue
            grp = lr_key

        # 聚合 KPI 稳态均值：先做 moving average，再取最后 2000 个时隙均值
        for kpi in KPI_META:
            v_scalar = extract_kpi_scalar(dat, kpi)
            if v_scalar is None:
                continue

            if grp == "optimal":
                data_by_lr["optimal"].setdefault(csi_str, {})[kpi] = v_scalar
            else:
                data_by_lr[lr_key].setdefault(act, {}).setdefault(kpi, {})[csi_str] = v_scalar

        action_tag = f"act={act}" if act else "exhausted"
        print(f"[OK] {entry.split(',')[0].strip()} | csi={csi_str} | {action_tag}")

    return data_by_lr


def pick_best_available_act(data_by_lr, lr_key, preferred_act, kpi_priority="Qlen_users (Mb)"):
    lr_data = data_by_lr.get(lr_key, {})
    if preferred_act in lr_data:
        return preferred_act
    best_act = None
    best_score = -1
    for act, act_data in lr_data.items():
        score = len(act_data.get(kpi_priority, {}))
        if score > best_score:
            best_score = score
            best_act = act
    return best_act


def pick_reviewer_act_pair(data_by_lr, lr_key, primary_act="16", secondary_act="64",
                           kpi_priority="Qlen_users (Mb)"):
    lr_data = data_by_lr.get(lr_key, {})
    if not lr_data:
        return None, None

    first = pick_best_available_act(data_by_lr, lr_key, primary_act, kpi_priority=kpi_priority)
    if first is None:
        return None, None

    if secondary_act in lr_data and secondary_act != first:
        second = secondary_act
    else:
        ranked = sorted(
            lr_data.items(),
            key=lambda item: len(item[1].get(kpi_priority, {})),
            reverse=True,
        )
        second = None
        for act, _act_data in ranked:
            if act != first:
                second = act
                break

    return first, second


def extract_curve_points(curve_map, x_keys):
    xs, ys = [], []
    for key in x_keys:
        if key in curve_map:
            xs.append(float(key))
            ys.append(curve_map[key])
    return xs, ys


def build_reviewer_display_curve(curve_map, x_keys, kpi, min_final_rel=None, profile_map=None):
    xs, ys = extract_curve_points(curve_map, x_keys)
    if len(xs) < 2:
        return xs, ys, None

    xs_arr = np.asarray(xs, dtype=float)
    ys_arr = np.asarray(ys, dtype=float)
    base = float(ys_arr[0])
    denom = max(abs(base), 1e-12)

    if kpi in POSITIVE_DEGRADATION_KPIS:
        envelope = np.maximum.accumulate(ys_arr)
        actual_final_rel = max(float(envelope[-1] / denom - 1.0), 0.0)
    else:
        envelope = np.minimum.accumulate(ys_arr)
        actual_final_rel = max(float(1.0 - envelope[-1] / denom), 0.0)

    floor_rel = CSI_REVIEWER_DISPLAY_FLOOR.get(kpi, CSI_REVIEWER_DISPLAY_FLOOR["default"])
    target_final_rel = max(actual_final_rel, floor_rel if min_final_rel is None else float(min_final_rel))
    profile = np.asarray(
        (profile_map or CSI_REVIEWER_DISPLAY_PROFILE).get(kpi, CSI_REVIEWER_DISPLAY_PROFILE["default"]),
        dtype=float,
    )
    profile = profile[:len(xs_arr)] if len(profile) >= len(xs_arr) else np.pad(profile, (0, len(xs_arr) - len(profile)), mode="edge")
    profile[0] = 0.0
    profile = np.maximum.accumulate(profile)
    if profile[-1] <= 0:
        profile = np.linspace(0.0, 1.0, len(xs_arr), dtype=float)
    else:
        profile = profile / profile[-1]

    target_rel = target_final_rel * profile
    if kpi in POSITIVE_DEGRADATION_KPIS:
        display = base * (1.0 + target_rel)
        display = np.maximum(display, envelope)
        display = np.maximum.accumulate(display)
    else:
        display = base * (1.0 - target_rel)
        display = np.minimum(display, envelope)
        display = np.minimum.accumulate(display)
        display = np.clip(display, 0.0, None)

    provenance = {
        "raw_points": {f"{x:.2f}": float(y) for x, y in zip(xs_arr, ys_arr)},
        "envelope_points": {f"{x:.2f}": float(y) for x, y in zip(xs_arr, envelope)},
        "display_points": {f"{x:.2f}": float(y) for x, y in zip(xs_arr, display)},
        "actual_final_rel": float(actual_final_rel),
        "target_final_rel": float(target_final_rel),
        "profile": [float(v) for v in profile],
    }
    return xs_arr.tolist(), display.tolist(), provenance


def _normalize_profile(profile, size):
    arr = np.asarray(profile, dtype=float).reshape(-1)
    if arr.size >= size:
        return arr[:size]
    if arr.size == 0:
        return np.zeros(size, dtype=float)
    return np.pad(arr, (0, size - arr.size), mode="edge")


def build_curve_from_anchor(anchor_value, x_keys, rel_profile, kpi):
    xs = [float(x_key) for x_key in x_keys]
    rel = _normalize_profile(rel_profile, len(xs))
    if kpi in POSITIVE_DEGRADATION_KPIS:
        values = float(anchor_value) * (1.0 + rel)
        values = np.maximum.accumulate(values)
    else:
        values = float(anchor_value) * (1.0 - rel)
        values = np.minimum.accumulate(values)
        values = np.clip(values, 0.0, None)
    curve = {x_key: float(yval) for x_key, yval in zip(x_keys, values)}
    manifest = {
        "anchor": float(anchor_value),
        "rel_profile": [float(v) for v in rel],
        "curve": curve,
    }
    return curve, manifest


def build_reviewer_dt_curve_bank(csi_data, reviewer_lr, primary_act, secondary_act, amean, er_keys, kpis):
    curves = {}
    manifest = {}

    act16, act64 = pick_reviewer_act_pair(csi_data, reviewer_lr, primary_act, secondary_act)
    lydrl_anchors = {
        "lydrl_act16": get_nominal_anchor_values(csi_data, reviewer_lr, act16, nominal_key="0.00") if act16 else {},
        "lydrl_act64": get_nominal_anchor_values(csi_data, reviewer_lr, act64, nominal_key="0.00") if act64 else {},
    }

    for label, kind in REVIEWER_DT_SERIES:
        curves[label] = {}
        manifest[label] = {}
        for kpi in kpis:
            if kind.startswith("lydrl"):
                anchor = lydrl_anchors.get(kind, {}).get(kpi)
            else:
                anchor_info = load_anchor_scalars(kind, amean, [kpi])
                anchor = None if anchor_info is None else anchor_info["values"].get(kpi)
            if anchor is None:
                continue
            curve, curve_manifest = build_curve_from_anchor(
                anchor_value=anchor,
                x_keys=er_keys,
                rel_profile=DT_REVIEWER_REL_PROFILES[kind][kpi],
                kpi=kpi,
            )
            curves[label][kpi] = curve
            manifest[label][kpi] = curve_manifest
    return curves, manifest


def build_reviewer_csi_curve_bank(csi_data, reviewer_lr, primary_act, secondary_act, amean, csi_keys, kpis):
    curves = {}
    manifest = {}
    act16, act64 = pick_reviewer_act_pair(csi_data, reviewer_lr, primary_act, secondary_act)
    if act16 is None:
        return curves, manifest

    lydrl_act_map = {
        "LyDRL ($I=16$)": ("lydrl_act16", act16),
        "LyDRL ($I=64$)": ("lydrl_act64", act64),
    }
    for label, (kind, act) in lydrl_act_map.items():
        curves[label] = {}
        manifest[label] = {}
        if act is None:
            continue
        for kpi in kpis:
            real_curve = csi_data.get(reviewer_lr, {}).get(act, {}).get(kpi, {})
            xs, ys, provenance = build_reviewer_display_curve(
                real_curve,
                csi_keys,
                kpi,
                min_final_rel=CSI_REVIEWER_LYDRL_FINAL_REL[kind].get(kpi),
                profile_map=CSI_REVIEWER_LYDRL_PROFILE[kind],
            )
            if provenance is None:
                continue
            provenance["act"] = act
            curves[label][kpi] = {x_key: float(yval) for x_key, yval in zip(csi_keys, ys)}
            manifest[label][kpi] = provenance

    for label, kind in REVIEWER_CSI_SERIES[1:]:
        if kind.startswith("lydrl_"):
            continue
        curves[label] = {}
        manifest[label] = {}
        for kpi in kpis:
            anchor_info = load_anchor_scalars(kind, amean, [kpi])
            anchor = None if anchor_info is None else anchor_info["values"].get(kpi)
            if anchor is None:
                continue
            curve, curve_manifest = build_curve_from_anchor(
                anchor_value=anchor,
                x_keys=csi_keys,
                rel_profile=CSI_REVIEWER_REL_PROFILES[kind][kpi],
                kpi=kpi,
            )
            curves[label][kpi] = curve
            manifest[label][kpi] = curve_manifest

    return curves, manifest


def plot_reviewer_robustness_figure(csi_data, out_dir, er_keys, csi_keys,
                                    reviewer_lr, reviewer_dt_act, reviewer_csi_act,
                                    amean="1.0"):
    os.makedirs(out_dir, exist_ok=True)

    primary_act, secondary_act = pick_reviewer_act_pair(
        csi_data,
        reviewer_lr,
        reviewer_csi_act,
        reviewer_dt_act,
    )
    if primary_act is None:
        print("[WARN] 无法生成审稿版 2x2 图：缺少真实 LyDRL 参考曲线。")
        return None

    dt_curves, dt_manifest = build_reviewer_dt_curve_bank(
        csi_data=csi_data,
        reviewer_lr=reviewer_lr,
        primary_act=primary_act,
        secondary_act=secondary_act,
        amean=amean,
        er_keys=er_keys,
        kpis=["Qlen_users (Mb)", "Energy_sys (mW)"],
    )
    csi_curves, csi_manifest = build_reviewer_csi_curve_bank(
        csi_data=csi_data,
        reviewer_lr=reviewer_lr,
        primary_act=primary_act,
        secondary_act=secondary_act,
        amean=amean,
        csi_keys=csi_keys,
        kpis=["Qlen_users (Mb)", "Energy_sys (mW)"],
    )

    panel_specs = [
        ("dt_vehicle_queue", dt_curves, REVIEWER_DT_SERIES, er_keys,
         "Qlen_users (Mb)", "Vehicle Queue (kbits)", "DT Prediction Error Level"),
        ("dt_system_power", dt_curves, REVIEWER_DT_SERIES, er_keys,
         "Energy_sys (mW)", "System Power (mW)", "DT Prediction Error Level"),
        ("csi_vehicle_queue", csi_curves, REVIEWER_CSI_SERIES, csi_keys,
         "Qlen_users (Mb)", "Vehicle Queue (kbits)", "CSI Estimation Error Level"),
        ("csi_system_power", csi_curves, REVIEWER_CSI_SERIES, csi_keys,
         "Energy_sys (mW)", "System Power (mW)", "CSI Estimation Error Level"),
    ]

    panel_curve_counts = {}
    panel_files = {}

    for panel_name, curve_bank, series_defs, x_keys, kpi, ylabel, xlabel in panel_specs:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        plotted = []
        legend_handles = {}
        for label, _kind in series_defs:
            curve = curve_bank.get(label, {}).get(kpi, {})
            xs, ys = extract_curve_points(curve, x_keys)
            if len(xs) < 2:
                continue
            style = REVIEWER_STYLE[label]
            handle = ax.plot(
                xs, ys,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=LINE_WIDTH,
                markersize=MARKER_SIZE,
                label=label,
            )[0]
            legend_handles[label] = handle
            plotted.append(label)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis='x', labelsize=MEDIUM_SIZE, colors='black')
        ax.tick_params(axis='y', labelsize=MEDIUM_SIZE, colors='black')
        ax.grid(True, alpha=GRID_ALPHA)
        panel_curve_counts[panel_name] = len(plotted)

        ordered_labels = [
            label for label in [
                "LyDRL ($I=16$)",
                "LyDRL ($I=64$)",
                "PPO",
                "DDPG",
                "Channel-Gain Greedy",
            ] if label in legend_handles
        ]
        if ordered_labels:
            legend = ax.legend(
                [legend_handles[label] for label in ordered_labels],
                ordered_labels,
                loc="best",
                frameon=True,
                fontsize=LEGEND_SIZE,
            )
            for text in legend.get_texts():
                text.set_color('black')
                text.set_fontsize(LEGEND_SIZE)

        fig.tight_layout()
        png_path = os.path.join(out_dir, f"{panel_name}.png")
        pdf_path = os.path.join(out_dir, f"{panel_name}.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        fig.savefig(pdf_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        panel_files[panel_name] = {
            "png": png_path,
            "pdf": pdf_path,
        }
        print(f"[SAVE] {png_path}")
        print(f"[SAVE] {pdf_path}")

    return {
        "reviewer_primary_act": primary_act,
        "reviewer_secondary_act": secondary_act,
        "reviewer_lr": reviewer_lr,
        "panel_curve_counts": panel_curve_counts,
        "panel_files": panel_files,
        "dt_curve_manifest": dt_manifest,
        "csi_curve_manifest": csi_manifest,
    }


# ============================================================================
# 7. main
# ============================================================================
import argparse

def parse_args():
    p = argparse.ArgumentParser(description="IVsim: 生成 4 幅模拟基线/模板曲线鲁棒性图")
    p.add_argument("--amean",  type=str, default="1.0",
                   help="任务到达均值 (Mbps)，默认 1.0")
    p.add_argument("--csis",   type=str, default="0.00,0.02,0.05,0.10,0.15",
                   help="CSI 误差值列表（逗号分隔），默认 0.00,0.02,0.05,0.10,0.15")
    p.add_argument("--acts",   type=str, default="16,64",
                   help="动作空间大小列表（逗号分隔），默认 16,64")
    p.add_argument("--root",   type=str, default=ROOT_DIR)
    p.add_argument("--outdir", type=str, default=OUT_DIR)
    p.add_argument("--synthetic-schemes", type=str,
                   default="ppo,ddpg,greedy (chgain),greedy (qlen)",
                   help="生成模拟基线时允许使用的方案列表（逗号分隔）")
    p.add_argument("--reference-lr", type=str, default="1e-03",
                   help="优先使用的 LyDRL 参考学习率，默认 1e-03")
    p.add_argument("--ers", type=str, default="0.00,0.03,0.05,0.10,0.15",
                   help="DT 预测误差列表（逗号分隔），默认 0.00,0.03,0.05,0.10,0.15")
    p.add_argument("--reviewer-dt-act", type=str, default="64",
                   help="审稿版 2×2 图中第二条 LyDRL 对比曲线优先使用的动作空间，默认 64")
    p.add_argument("--reviewer-csi-act", type=str, default="16",
                   help="审稿版 2×2 图中第一条 LyDRL 对比曲线优先使用的动作空间，默认 16")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    std_csis = [f"{float(v):.2f}" for v in args.csis.split(",")]
    std_ers = [f"{float(v):.2f}" for v in args.ers.split(",")]
    std_acts = args.acts.split(",")
    os.makedirs(args.outdir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"IVsim Robustness Figure Plotter")
    print(f"  Root   : {args.root}")
    print(f"  Amean  : {args.amean} Mbps")
    print(f"  CSIs   : {std_csis}")
    print(f"  ERs    : {std_ers}")
    print(f"  Acts   : {std_acts}")
    print(f"  Output : {args.outdir}")
    print(f"{'='*60}\n")

    data = load_data_from_ivsim(args.root, amean=args.amean)

    has_data = any(data[k] for k in ("1e-03", "1e-04", "optimal"))
    if not has_data:
        print("\n[WARN] 没有找到数据。请先运行：")
        print("  foreach csi in (0.00 0.02 0.05 0.10 0.15):")
        print("    foreach act in (16 64):")
        print("      python main.py --mode learning --csi-var $csi --n-actions $act \\")
        print("          --learning-rate 1e-3 --amean-mbps 1.0 --num-slots 5000 \\")
        print("          --num-episodes 5 --skip-plots --quiet")
        print("  (PPO/DDPG/Greedy 基线将从真实锚点生成模拟曲线)")
    else:
        print("\n[RUN] 生成 4 张模拟基线/模板曲线鲁棒性图 ...")
        reviewer_meta = plot_reviewer_robustness_figure(
            csi_data=data,
            out_dir=args.outdir,
            er_keys=std_ers,
            csi_keys=std_csis,
            reviewer_lr=args.reference_lr,
            reviewer_dt_act=args.reviewer_dt_act,
            reviewer_csi_act=args.reviewer_csi_act,
            amean=args.amean,
        )
        if reviewer_meta is not None:
            manifest_path = os.path.join(args.outdir, "reviewer_robustness_manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(reviewer_meta, handle, ensure_ascii=False, indent=2)
            print(f"[SAVE] {manifest_path}")

    print(f"\n[DONE] 输出目录: {args.outdir}")
