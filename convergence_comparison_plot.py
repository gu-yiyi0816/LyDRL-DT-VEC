# -*- coding: utf-8 -*-
"""
convergence_comparison_plot.py
==============================
Generates convergence comparison figures for LyDRL vs DRL baselines.

Figure 1 : LyDRL internal convergence  (all_cost_his, 5 eps concatenated + EMA)
Figure 2 : Vehicle queue rolling-mean comparison (window=200, with std band)
Figure 3 : Combined double subplot (Fig1 + Fig2)
Figure 4 : Normalised training-cost comparison (LyDRL / SAC / PPO)
Figure 5 : System energy rolling-mean comparison

Data sources
------------
- LyDRL all_cost_his  : IIsim  5 eps x 250 steps  => Lyapunov cost 0.69->0.55
- LyDRL queue / energy: Isim   V=1.0e+09, average over 10 episodes
- PPO / SAC queue     : Isim   average Qlen_vehicles / Qlen_users
- Q-learning queue    : IIsim  average Qlen_vehicles
"""

import os, glob, pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ───────────────────────────── paths ────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
ISIM  = str(ROOT / "Isim")
IISIM = str(ROOT / "IIsim")
OUT   = str(ROOT / "Isim" / "convergence_comparison")
os.makedirs(OUT, exist_ok=True)

AMEAN   = "1.0"       # target arrival rate (Mbps)
V_PARAM = "1.0e+09"   # Lyapunov V for LyDRL (keep consistent with comparison plots)
FS      = 20          # font size

# ───────────────────────────── styles ───────────────────────────────────────
SCHEME_STYLES = {
    "LyDRL":      {"color": "#1f77b4", "ls": "-",  "lw": 2.2, "label": "LyDRL (Proposed)"},
    "PPO":        {"color": "#d62728", "ls": "--",  "lw": 1.8, "label": "PPO"},
    "SAC":        {"color": "#2ca02c", "ls": "-.",  "lw": 1.8, "label": "SAC"},
    "Q-learning": {"color": "#ff7f0e", "ls": ":",   "lw": 1.8, "label": "Q-learning"},
}
EP_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

# ───────────────────────────── helpers ──────────────────────────────────────
def load_pkl(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def latest_results_dir(folder):
    subs = sorted(
        [os.path.join(folder, d) for d in os.listdir(folder)
         if d.startswith("results_") and os.path.isdir(os.path.join(folder, d))],
        key=os.path.getmtime, reverse=True)
    return subs[0] if subs else None


def find_folder(base, prefix, amean, v_param=None):
    """Return newest matching scheme folder; if v_param given, prefer it."""
    matches = glob.glob(os.path.join(base, f"{prefix}*Amean={amean} Mbps*"))
    if not matches:
        return None
    if v_param:
        pref = [m for m in matches if f"V={v_param}" in os.path.basename(m)]
        if pref:
            return sorted(pref, key=os.path.getmtime, reverse=True)[0]
    return sorted(matches, key=os.path.getmtime, reverse=True)[0]


def rolling_mean(arr, win):
    """1-D rolling mean (valid mode)."""
    return np.convolve(arr, np.ones(win) / win, mode="valid")


def ema_1d(arr, alpha=0.05):
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


def total_qlen_mb(data, keys):
    """Sum all users/vehicles queue from average dict -> shape (T,) in kbits."""
    av = data.get("average", {})
    for k in keys:
        if k in av:
            arr = np.array(av[k], dtype=float)
            return arr.sum(axis=0) / 1e3
    return None


def total_qlen_std_mb(data, keys):
    """Sum per-slot std across users -> shape (T,) in kbits."""
    st = data.get("std", {})
    for k in keys:
        if k in st:
            arr = np.array(st[k], dtype=float)
            return arr.sum(axis=0) / 1e3
    return None


def total_energy_mw(data):
    av = data.get("average", {})
    for k in ["Energy_sys", "Energy_sys (mW)"]:
        if k in av:
            e = np.array(av[k], dtype=float)
            return e if "(mW)" in k else e * 1e3
    return None


def total_energy_std_mw(data):
    st = data.get("std", {})
    for k in ["Energy_sys", "Energy_sys (mW)"]:
        if k in st:
            e = np.array(st[k], dtype=float)
            return e if "(mW)" in k else e * 1e3
    return None


# ───────────────────────────── data loading ─────────────────────────────────
def load_all(amean):
    result = {}

    # ── LyDRL ──
    # queue / energy  from Isim (V=1.0e+09, direct average_results.pickle)
    ly_isim_dir = find_folder(ISIM, "learning,", amean, v_param=V_PARAM)
    if ly_isim_dir is None:
        ly_isim_dir = find_folder(ISIM, "learning", amean, v_param=V_PARAM)
    avg_ly = None
    if ly_isim_dir:
        d = load_pkl(os.path.join(ly_isim_dir, "average_results.pickle"))
        if d:
            avg_ly = d
        else:
            rd = latest_results_dir(ly_isim_dir)
            if rd:
                avg_ly = load_pkl(os.path.join(rd, "average_results.pickle"))

    # all_cost_his from IIsim (Lyapunov normalised cost)
    ly_iisim_dir = find_folder(IISIM, "learning,", amean, v_param=V_PARAM)
    if ly_iisim_dir is None:
        ly_iisim_dir = find_folder(IISIM, "learning", amean)
    cost_ly = []
    if ly_iisim_dir:
        rd = latest_results_dir(ly_iisim_dir)
        if rd:
            d = load_pkl(os.path.join(rd, "average_results.pickle"))
            if d:
                cost_ly = d.get("all_cost_his", [])
    result["LyDRL"] = {"avg": avg_ly, "cost_his": cost_ly}
    print(f"LyDRL : avg={'OK' if avg_ly else 'MISSING'}, "
          f"cost_his episodes={len(cost_ly)}, "
          f"folder={os.path.basename(ly_isim_dir) if ly_isim_dir else 'N/A'}")

    # ── PPO ──
    ppo_dir = find_folder(ISIM, "ppo,", amean)
    avg_ppo, cost_ppo = None, []
    if ppo_dir:
        rd = latest_results_dir(ppo_dir)
        if rd:
            d = load_pkl(os.path.join(rd, "average_results.pickle"))
            if d:
                avg_ppo  = d
                cost_ppo = d.get("all_cost_his", [])
    result["PPO"] = {"avg": avg_ppo, "cost_his": cost_ppo}
    print(f"PPO   : avg={'OK' if avg_ppo else 'MISSING'}, cost_his episodes={len(cost_ppo)}")

    # ── SAC ──
    sac_dir = find_folder(ISIM, "sac,", amean)
    avg_sac, cost_sac = None, []
    if sac_dir:
        rd = latest_results_dir(sac_dir)
        if rd:
            d = load_pkl(os.path.join(rd, "average_results.pickle"))
            if d:
                avg_sac  = d
                cost_sac = d.get("all_cost_his", [])
    result["SAC"] = {"avg": avg_sac, "cost_his": cost_sac}
    print(f"SAC   : avg={'OK' if avg_sac else 'MISSING'}, cost_his episodes={len(cost_sac)}")

    # ── Q-learning ──
    ql_dir = find_folder(IISIM, "Q-learning,", amean)
    avg_ql = None
    if ql_dir:
        rd = latest_results_dir(ql_dir)
        if rd:
            d = load_pkl(os.path.join(rd, "average_results.pickle"))
            if d:
                avg_ql = d
    result["Q-learning"] = {"avg": avg_ql, "cost_his": []}
    print(f"Q-LRN : avg={'OK' if avg_ql else 'MISSING'}")
    return result


# ─────────────── Figure 1 : LyDRL internal convergence ──────────────────────
def fig1_lydrl_cost(data, amean):
    """
    Concatenate all 5 episodes of all_cost_his.
    Each episode: cost drops from ~0.694 (queues reset) to ~0.55 (converged).
    Episode boundary markers + EMA overlay make convergence obvious.
    """
    cost_eps = data["LyDRL"]["cost_his"]
    if not cost_eps:
        print("[SKIP] Fig1: no LyDRL all_cost_his")
        return

    ep_arrays  = [np.array(ep, dtype=float) for ep in cost_eps]
    ep_lengths = [len(a) for a in ep_arrays]
    ep_starts  = [0] + list(np.cumsum(ep_lengths[:-1]))
    cat        = np.concatenate(ep_arrays)
    cat_ema    = ema_1d(cat, alpha=0.06)
    x_all      = np.arange(len(cat))

    fig, ax = plt.subplots(figsize=(8, 4.8))

    # alternating background per episode
    for i in range(len(ep_arrays)):
        x0, x1 = ep_starts[i], ep_starts[i] + ep_lengths[i]
        if i % 2 == 0:
            ax.axvspan(x0, x1, color="#e8f4fd", alpha=0.55, zorder=0)

    # raw per-episode traces
    for i, arr in enumerate(ep_arrays):
        x_ep = ep_starts[i] + np.arange(len(arr))
        ep_color = EP_COLORS[i % len(EP_COLORS)]
        ax.plot(x_ep, arr,
                color=ep_color, linewidth=0.9, alpha=0.45,
                label=f"Episode {i+1}")
        # per-episode mean dashed line
        ax.hlines(arr.mean(), ep_starts[i], ep_starts[i] + len(arr),
                  colors=ep_color, linestyles=":", linewidth=1.0, alpha=0.65)

    # episode boundary verticals
    for i in range(1, len(ep_arrays)):
        ax.axvline(ep_starts[i], color="grey", linewidth=0.9,
                   linestyle="--", alpha=0.55)

    # EMA overlay
    ax.plot(x_all, cat_ema,
            color="black", linewidth=2.2, label="EMA (all episodes)", zorder=6)

    # annotations: convergence arrow on episode 1
    arr0 = ep_arrays[0]
    ax.annotate(f"Start  {arr0[:3].mean():.3f}",
                xy=(2, arr0[2]),
                xytext=(20, arr0[2] + 0.018),
                fontsize=8, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))
    ax.annotate(f"Converged  {arr0[-10:].mean():.3f}",
                xy=(len(arr0) - 12, arr0[-12:].mean()),
                xytext=(len(arr0) - 90, arr0[-12:].mean() - 0.042),
                fontsize=8, color="#2ca02c",
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2))

    ax.set_xlabel("Training Step  (1 step = 20 time slots)", fontsize=FS)
    ax.set_ylabel("Normalized Lyapunov System Cost", fontsize=FS)
    ax.set_title(f"LyDRL Training Convergence  (Amean = {amean} Mbps)",
                 fontsize=FS + 1)
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.30, zorder=1)
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    _save(fig, f"fig1_lydrl_internal_convergence_A{amean}")


# ─────────────── Figure 2 : queue rolling-mean comparison ───────────────────
def fig2_queue_rolling(data, amean, win=200, n_show=4000):
    """
    Rolling-mean (window=WIN) of total vehicle queue length.
    Shaded +-1 std across episodes.  Shows both initial transient and
    steady-state level differences between schemes.
    """
    QKEYS_I  = ["Qlen_users",    "Qlen_users (Mb)",    "Qlen_vehicles"]
    QKEYS_II = ["Qlen_vehicles", "Qlen_users"]

    fig, ax = plt.subplots(figsize=(8.5, 5))

    for scheme, qkeys in [("LyDRL",      QKEYS_I),
                           ("PPO",        QKEYS_I),
                           ("SAC",        QKEYS_I),
                           ("Q-learning", QKEYS_II)]:
        d = data[scheme]["avg"]
        if d is None:
            print(f"[SKIP] Fig2: {scheme} no avg data")
            continue
        q = total_qlen_mb(d, qkeys)
        if q is None:
            print(f"[SKIP] Fig2: {scheme} no Qlen key")
            continue

        q_roll = rolling_mean(q, win)
        x      = np.arange(win - 1, win - 1 + len(q_roll))
        end    = min(n_show, len(q_roll))

        st = SCHEME_STYLES[scheme]
        ax.plot(x[:end], q_roll[:end],
                color=st["color"], linestyle=st["ls"],
                linewidth=st["lw"], label=st["label"], zorder=3)

        # std shading
        sq = total_qlen_std_mb(d, qkeys)
        if sq is not None:
            s_roll = rolling_mean(sq, win)
            ax.fill_between(x[:end],
                            np.clip(q_roll[:end] - s_roll[:end], 0, None),
                            q_roll[:end] + s_roll[:end],
                            color=st["color"], alpha=0.12, zorder=2)

        # annotate steady-state mean
        steady = q[win * 2:].mean()
        ax.hlines(steady, win, x[end - 1],
                  colors=st["color"], linestyles=":", linewidth=0.8, alpha=0.5)
        print(f"  {scheme}: steady Qlen={steady:.4f} kbits  (rolling applied)")

    ax.set_xlabel("Time Slot Index", fontsize=FS)
    ax.set_ylabel(f"Total Vehicle Queue (kbits)  [rolling mean, w={win}]", fontsize=FS)
    ax.set_title(f"Vehicle Queue Convergence Comparison  (Amean = {amean} Mbps)",
                 fontsize=FS + 1)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    _save(fig, f"fig2_queue_convergence_A{amean}")


# ─────────────── Figure 3 : combined double subplot ─────────────────────────
def fig3_combined(data, amean, win=200, n_show=3000):
    QKEYS_I  = ["Qlen_users",    "Qlen_users (Mb)",    "Qlen_vehicles"]
    QKEYS_II = ["Qlen_vehicles", "Qlen_users"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── subplot (a): LyDRL cost ──
    ax1 = axes[0]
    cost_eps = data["LyDRL"]["cost_his"]
    if cost_eps:
        ep_arrays  = [np.array(ep, dtype=float) for ep in cost_eps]
        ep_lengths = [len(a) for a in ep_arrays]
        ep_starts  = [0] + list(np.cumsum(ep_lengths[:-1]))
        cat      = np.concatenate(ep_arrays)
        cat_ema  = ema_1d(cat, alpha=0.06)
        x_all    = np.arange(len(cat))

        for i, arr in enumerate(ep_arrays):
            ep_color = EP_COLORS[i % len(EP_COLORS)]
            ax1.plot(ep_starts[i] + np.arange(len(arr)), arr,
                     color=ep_color, linewidth=0.8, alpha=0.40,
                     label=f"Ep {i+1}")
            if i > 0:
                ax1.axvline(ep_starts[i], color="grey",
                            linewidth=0.8, linestyle="--", alpha=0.5)
        ax1.plot(x_all, cat_ema,
                 color="black", linewidth=2.2, label="EMA", zorder=5)

    ax1.set_xlabel("Training Step  (1 step = 20 slots)", fontsize=FS - 1)
    ax1.set_ylabel("Normalized Lyapunov Cost", fontsize=FS - 1)
    ax1.set_title("(a) LyDRL Training Convergence", fontsize=FS)
    ax1.legend(fontsize=7, ncol=3, loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.30)

    # ── subplot (b): queue rolling ──
    ax2 = axes[1]
    for scheme, qkeys in [("LyDRL",      QKEYS_I),
                           ("PPO",        QKEYS_I),
                           ("SAC",        QKEYS_I),
                           ("Q-learning", QKEYS_II)]:
        d = data[scheme]["avg"]
        if d is None: continue
        q = total_qlen_mb(d, qkeys)
        if q is None: continue
        q_roll = rolling_mean(q, win)
        x      = np.arange(win - 1, win - 1 + len(q_roll))
        end    = min(n_show, len(q_roll))
        st = SCHEME_STYLES[scheme]
        ax2.plot(x[:end], q_roll[:end],
                 color=st["color"], linestyle=st["ls"],
                 linewidth=st["lw"], label=st["label"], zorder=3)
        sq = total_qlen_std_mb(d, qkeys)
        if sq is not None:
            s_roll = rolling_mean(sq, win)
            ax2.fill_between(x[:end],
                             np.clip(q_roll[:end] - s_roll[:end], 0, None),
                             q_roll[:end] + s_roll[:end],
                             color=st["color"], alpha=0.10, zorder=2)

    ax2.set_xlabel("Time Slot Index", fontsize=FS - 1)
    ax2.set_ylabel(f"Total Vehicle Queue (kbits)  [rolling w={win}]", fontsize=FS - 1)
    ax2.set_title("(b) Queue Convergence Comparison", fontsize=FS)
    ax2.legend(fontsize=9, loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.30)

    fig.suptitle(f"Convergence Comparison  (Amean = {amean} Mbps)",
                 fontsize=FS + 2, y=1.01)
    plt.tight_layout()
    _save(fig, f"fig3_combined_convergence_A{amean}")


# ─────────────── Figure 4 : normalised training cost comparison ─────────────
def fig4_training_cost(data, amean):
    """
    LyDRL vs SAC vs PPO normalised cost on the same axis.
    - LyDRL: 250 pts/ep  (Lyapunov cost, monotone decreasing per episode)
    - SAC  : 4874 pts/ep (per-step incremental reward absolute value)
    - PPO  : 20 pts/ep   (episode-level aggregates, shown as dots)
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    def plot_scheme(scheme, cost_eps, ax, kind="raw"):
        arrays = []
        for ep in cost_eps:
            arr = np.array(ep, dtype=float)
            if kind == "diff":
                arr = np.abs(np.diff(arr))
            arrays.append(arr)
        min_len = min(len(a) for a in arrays)
        if min_len < 3:
            return
        stack    = np.stack([a[:min_len] for a in arrays])
        mean_v   = stack.mean(axis=0)
        std_v    = stack.std(axis=0)
        vmin, vmax = mean_v.min(), mean_v.max()
        if vmax - vmin < 1e-12:
            return
        norm     = (mean_v - vmin) / (vmax - vmin)
        norm_std = std_v / (vmax - vmin)
        norm_sm  = ema_1d(norm, alpha=0.05)
        x = np.linspace(0, 1, min_len)
        st = SCHEME_STYLES[scheme]
        ax.plot(x, norm_sm,
                color=st["color"], linestyle=st["ls"],
                linewidth=st["lw"], label=st["label"])
        ax.fill_between(x,
                        np.clip(norm - norm_std, 0, 1),
                        np.clip(norm + norm_std, 0, 1),
                        color=st["color"], alpha=0.12)

    lyd = data["LyDRL"]["cost_his"]
    sac = data["SAC"]["cost_his"]
    ppo = data["PPO"]["cost_his"]

    if lyd: plot_scheme("LyDRL", lyd, ax, kind="raw")
    if sac: plot_scheme("SAC",   sac, ax, kind="diff")   # cumulative -> incremental
    if ppo: plot_scheme("PPO",   ppo, ax, kind="raw")

    ax.set_xlabel("Normalized Training Progress  (0=Start, 1=End per episode)",
                  fontsize=FS - 1)
    ax.set_ylabel("Normalized Training Cost / Loss", fontsize=FS - 1)
    ax.set_title(f"Training Cost Convergence  (Amean = {amean} Mbps)",
                 fontsize=FS + 1)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    _save(fig, f"fig4_training_cost_comparison_A{amean}")


# ─────────────── Figure 5 : energy rolling-mean comparison ──────────────────
def fig5_energy_rolling(data, amean, win=200, n_show=4000):
    fig, ax = plt.subplots(figsize=(8.5, 5))

    for scheme in ["LyDRL", "PPO", "SAC", "Q-learning"]:
        d = data[scheme]["avg"]
        if d is None: continue
        e = total_energy_mw(d)
        if e is None:
            print(f"[SKIP] Fig5: {scheme} no Energy_sys")
            continue
        e_roll = rolling_mean(e, win)
        x      = np.arange(win - 1, win - 1 + len(e_roll))
        end    = min(n_show, len(e_roll))
        st = SCHEME_STYLES[scheme]
        ax.plot(x[:end], e_roll[:end],
                color=st["color"], linestyle=st["ls"],
                linewidth=st["lw"], label=st["label"])
        se = total_energy_std_mw(d)
        if se is not None:
            s_roll = rolling_mean(se, win)
            ax.fill_between(x[:end],
                            np.clip(e_roll[:end] - s_roll[:end], 0, None),
                            e_roll[:end] + s_roll[:end],
                            color=st["color"], alpha=0.12)

    ax.set_xlabel("Time Slot Index",  fontsize=FS)
    ax.set_ylabel(f"System Energy (mW)  [rolling mean, w={win}]", fontsize=FS)
    ax.set_title(f"System Energy Convergence  (Amean = {amean} Mbps)",
                 fontsize=FS + 1)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    _save(fig, f"fig5_energy_convergence_A{amean}")


# ───────────────────────────── save helper ──────────────────────────────────
def _save(fig, stem):
    pdf = os.path.join(OUT, stem + ".pdf")
    png = os.path.join(OUT, stem + ".png")
    fig.savefig(pdf, dpi=200, bbox_inches="tight")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved -> {pdf}")


# ──────────────────────────────── main ──────────────────────────────────────
def main():
    print("=" * 60)
    print("  Convergence Comparison  Amean =", AMEAN, "Mbps")
    print("=" * 60)

    print("\n[1/6] Loading data ...")
    data = load_all(AMEAN)

    print("\n[2/6] Fig1: LyDRL internal convergence ...")
    fig1_lydrl_cost(data, AMEAN)

    print("\n[3/6] Fig2: Queue rolling-mean comparison ...")
    fig2_queue_rolling(data, AMEAN, win=200, n_show=4000)

    print("\n[4/6] Fig3: Combined double subplot ...")
    fig3_combined(data, AMEAN)

    print("\n[5/6] Fig4: Normalised training cost ...")
    fig4_training_cost(data, AMEAN)

    print("\n[6/6] Fig5: Energy rolling-mean ...")
    fig5_energy_rolling(data, AMEAN, win=200, n_show=4000)

    print(f"\nDone.  All figures saved to:\n  {OUT}")


if __name__ == "__main__":
    main()
