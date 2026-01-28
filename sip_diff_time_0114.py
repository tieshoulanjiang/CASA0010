# -*- coding: utf-8 -*-
"""
SIP Sensitivity Analysis (Time Budgets) — NumeroZona <-> home_zone
改进点：
  - gini_total_curve.png：双轴合并图例，区分两条线
  - 地图位置：可自定义布局（布局矩阵或自动 nrows/ncols）
  - 色标：支持 global / robust(截尾分位) / log / per-panel 四种模式
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import LogLocator, LogFormatter


# ========= paths & params =========
PATH_SHP = r"D:\0UCL\004\data\shp\bk\SPcity_xy.shp"  # OD zone shapefile
BASE_DIR = r"D:\0UCL\004_new2\result1\time budget\time"
OUT_DIR = r"D:\0UCL\004_new2\result1\time budget\new"
os.makedirs(OUT_DIR, exist_ok=True)

# 预算&字段
BUDGETS  = [30, 60, 90, 120]
ZONE_KEY = "NumeroZona"   # 你确认的区划编号字段

# 地图布局（两种选一个）：
# 方案 A：用布局矩阵（精确控制位置&顺序）
MAP_LAYOUT = [
    [30, 60],
    [90, 120],
]
# ===== 间距参数（地图-地图、边界留白）=====
WSPACE = 0   # 子图之间横向间距（越大越宽）
HSPACE = 0.08   # 子图之间纵向间距
LEFT   = 0   # 画布左留白（0~1，画布宽度的比例）
RIGHT  = 0.85   # 右留白
TOP    = 0.96   # 上留白
BOTTOM = 0.04   # 下留白

# ===== 每张地图自身的“贴边感”=====
AX_DATA_PAD = 0.002  # 相对地图宽高的缓冲（越小越贴边）；如 0.002 = 0.2%

# ===== 共享色标与子图群的距离 =====
CBAR_FRACTION = 0.03  # 色标厚度相对
CBAR_PAD      = 0.1# 色标与子图群的间距（越小越靠近）

# 方案 B：如果不想写矩阵，就注释掉上面的 MAP_LAYOUT，
# 然后给出 MAP_NROWS, MAP_NCOLS（将按 BUDGETS 顺序填充）：
MAP_NROWS, MAP_NCOLS = 2, 2

# 色标模式（任选其一）：
COLOR_MODE = "log"    # "global" | "robust" | "log" | "per-panel"
ROBUST_Q = (2, 98)       # robust 分位数截尾（仅对 robust 有效）。例如 (2,98)/(5,95)

# 取值列优先级（按你CSV列名）
# VALUE_COL_PRIORITY = ("sip_home", "sip", "share")
VALUE_COL_PRIORITY = ("share", "sip")

# 统一风格
CMAP = "viridis"
import numpy as np

def add_north_arrow(ax, x=0.08, y=0.90, size=0.08, label="N"):
    ax.annotate(
        label,
        xy=(x, y), xytext=(x, y - size),
        xycoords=ax.transAxes,
        ha="center", va="center",
        fontsize=12, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", lw=1.5),
        zorder=999
    )

def add_scalebar_meters(ax, length_km=10, x=0.06, y=0.06, linewidth=3):
    """
    适用于投影坐标系（单位为米），如 EPSG:31983。
    length_km：比例尺长度（km）
    x,y：比例尺左端点在图幅中的相对位置（0~1，按当前 xlim/ylim 计算）
    """
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    length_m = length_km * 1000.0

    x_start = xlim[0] + (xlim[1] - xlim[0]) * x
    y_start = ylim[0] + (ylim[1] - ylim[0]) * y
    x_end = x_start + length_m

    ax.plot([x_start, x_end], [y_start, y_start], color="black", lw=linewidth,
            solid_capstyle="butt", zorder=999)

    tick_h = (ylim[1] - ylim[0]) * 0.01
    ax.plot([x_start, x_start], [y_start, y_start + tick_h], color="black", lw=linewidth, zorder=999)
    ax.plot([x_end, x_end], [y_start, y_start + tick_h], color="black", lw=linewidth, zorder=999)

    ax.text((x_start + x_end) / 2, y_start + tick_h * 1.2,
            f"{length_km} km",
            ha="center", va="bottom", fontsize=10, color="black",
            zorder=999,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))

# ========= utils =========
def gini(array, weights=None) -> float:
    x = np.asarray(array, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    if weights is None:
        w = np.ones_like(x)
    else:
        w = np.asarray(weights, dtype=float)
        w = w[:len(x)]
    if np.all(x == 0) or np.sum(w) == 0:
        return 0.0
    idx = np.argsort(x)
    x, w = x[idx], w[idx]
    cw = np.cumsum(w)
    cxw = np.cumsum(x * w)
    B = np.sum((cxw / cxw[-1]) * (w / cw[-1]))
    return float(1 - 2 * B)

def to_int_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")

def pick_value_col(df: pd.DataFrame) -> str:
    for c in VALUE_COL_PRIORITY:
        if c in df.columns:
            return c
    raise KeyError(f"No SIP value column found; expected one of: {VALUE_COL_PRIORITY}. Actual: {list(df.columns)}")

def _ensure_home_zone(df: pd.DataFrame) -> pd.DataFrame:
    if "home_zone" not in df.columns:
        aliases = [c for c in df.columns if c.lower() in ("home_zone", "home", "zone", "origin", "zona", "zona_id")]
        if aliases:
            df = df.rename(columns={aliases[0]: "home_zone"})
        else:
            raise KeyError(f"Missing 'home_zone' column. Columns: {list(df.columns)}")
    return df

def _collect_vals_for_scale(base_dir, budgets, val_col_priority):
    """用来估计全局/稳健色标范围；返回所有值的concat数组"""
    vals_all = []
    for b in budgets:
        df = pd.read_csv(os.path.join(base_dir, f"sip_by_home_{b}.csv"))
        df = _ensure_home_zone(df)
        val_col = pick_value_col(df)
        vals = pd.to_numeric(df[val_col], errors="coerce").to_numpy()
        vals_all.append(vals)
    if not vals_all:
        return np.array([])
    return np.concatenate(vals_all)

# ========= main =========
def main():
    # 读区划
    zones = gpd.read_file(PATH_SHP)
    # zones = zones.to_crs("EPSG:4326") if zones.crs else zones.set_crs("EPSG:4326")
    zones = zones.to_crs("EPSG:31983") if zones.crs else zones.set_crs("EPSG:31983")

    if ZONE_KEY not in zones.columns:
        raise KeyError(f"Shapefile missing '{ZONE_KEY}'. Columns: {list(zones.columns)}")
    zones["_zone_int"] = to_int_series(zones[ZONE_KEY])
    if zones["_zone_int"].isna().all():
        raise ValueError(f"Cannot coerce zones['{ZONE_KEY}'] to Int64. Sample: {zones[ZONE_KEY].head().tolist()}")

    # ----- 色标准备 -----
    global_norm = None
    per_panel_norms = {}  # COLOR_MODE == "per-panel" 时使用

    if COLOR_MODE in ("global", "robust", "log"):
        all_vals = _collect_vals_for_scale(BASE_DIR, BUDGETS, VALUE_COL_PRIORITY)
        all_vals = all_vals[np.isfinite(all_vals)]
        if all_vals.size == 0:
            raise ValueError("No finite SIP values found in CSVs.")

        if COLOR_MODE == "global":
            vmin, vmax = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
            if vmin == vmax: vmin = 0.0
            global_norm = Normalize(vmin=vmin, vmax=vmax)

        elif COLOR_MODE == "robust":
            qlow, qhigh = np.percentile(all_vals, ROBUST_Q)
            # 防御性：保证非退化
            if not np.isfinite(qlow): qlow = float(np.nanmin(all_vals))
            if not np.isfinite(qhigh): qhigh = float(np.nanmax(all_vals))
            if qlow == qhigh:
                qlow = float(np.nanmin(all_vals)); qhigh = float(np.nanmax(all_vals))
            global_norm = Normalize(vmin=qlow, vmax=qhigh)

        elif COLOR_MODE == "log":
            # 对数色标要求 >0；非正数统一映射成很小的正数
            positive_vals = all_vals[all_vals > 0]
            if positive_vals.size == 0:
                # 回退到 global
                vmin, vmax = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
                if vmin == vmax: vmin = 0.0
                global_norm = Normalize(vmin=vmin, vmax=vmax)
            else:
                vmin, vmax = max(positive_vals.min(), 1e-6), positive_vals.max()
                global_norm = LogNorm(vmin=vmin, vmax=vmax)

    # ----- 统计与地图 -----
    stats_rows = []
    gini_values = {}
    total_values = {}

    # 布局：使用 MAP_LAYOUT 或 nrows/ncols
    if isinstance(globals().get("MAP_LAYOUT"), list) and MAP_LAYOUT:
        nrows, ncols = len(MAP_LAYOUT), len(MAP_LAYOUT[0])
        budgets_in_order = sum(MAP_LAYOUT, [])  # 按矩阵行优先展开
    else:
        nrows, ncols = MAP_NROWS, MAP_NCOLS
        budgets_in_order = BUDGETS

    # fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 5*nrows), constrained_layout=True)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    # 兼容 axes 既可能是2D array也可能是1D
    axes_arr = np.array(axes).reshape(nrows, ncols)

    # 如果 per-panel，需要先把每个面板自身的 vmin/vmax 算出
    if COLOR_MODE == "per-panel":
        for b in budgets_in_order:
            df = pd.read_csv(os.path.join(BASE_DIR, f"sip_by_home_{b}.csv"))
            df = _ensure_home_zone(df)
            val_col = pick_value_col(df)
            vals = pd.to_numeric(df[val_col], errors="coerce").to_numpy()
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                per_panel_norms[b] = Normalize(vmin=0, vmax=1)
            else:
                vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
                if vmin == vmax: vmin = 0.0
                per_panel_norms[b] = Normalize(vmin=vmin, vmax=vmax)

    # 全局边距 & 子图间距
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=TOP, bottom=BOTTOM,
                        wspace=WSPACE, hspace=HSPACE)

    stats_rows = []
    gini_values = {}
    total_values = {}

    # —— 绘制地图 —— #
    k = 0
    for r in range(nrows):
        for c in range(ncols):
            ax = axes_arr[r, c]
            if k >= len(budgets_in_order):
                ax.axis("off")
                continue

            b = budgets_in_order[k]
            k += 1

            path_by_home = os.path.join(BASE_DIR, f"sip_by_home_{b}.csv")
            path_total = os.path.join(BASE_DIR, f"sip_result_{b}.csv")

            sip_df = pd.read_csv(path_by_home)
            sip_df = _ensure_home_zone(sip_df)
            val_col = pick_value_col(sip_df)
            sip_df["_home_int"] = to_int_series(sip_df["home_zone"])

            gdf = zones.merge(
                sip_df[["_home_int", val_col]],
                left_on="_zone_int",
                right_on="_home_int",
                how="left"
            )

            # 统计（你原有的统计逻辑）
            vals = pd.to_numeric(gdf[val_col], errors="coerce").fillna(0.0).to_numpy()
            qs = np.percentile(vals, [10, 25, 50, 75, 90])
            g = gini(vals)
            total_df = pd.read_csv(path_total)
            sip_total_val = float(total_df["sip_total"].iloc[0])

            gini_values[b] = g
            total_values[b] = sip_total_val
            stats_rows.append({
                "budget": b,
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "p10": float(qs[0]), "p25": float(qs[1]), "p50": float(qs[2]),
                "p75": float(qs[3]), "p90": float(qs[4]),
                "gini": float(g),
                "sip_total": float(sip_total_val),
            })

            # —— 绘图（log 色标，非正值裁剪）——
            if isinstance(global_norm, LogNorm):
                col_plot = f"_{val_col}_pos"
                v = pd.to_numeric(gdf[val_col], errors="coerce").fillna(0.0).clip(lower=1e-6)
                gdf[col_plot] = v
                plot_col = col_plot
            else:
                plot_col = val_col

            gdf.plot(column=plot_col, cmap=CMAP, norm=global_norm,
                     ax=ax, edgecolor="none", legend=False)

            # —— 细调每张地图“贴边感” —— #
            # 用总包围盒 + 少量 buffer，避免留白过多或切边
            minx, miny, maxx, maxy = gdf.total_bounds
            dx = (maxx - minx) * AX_DATA_PAD
            dy = (maxy - miny) * AX_DATA_PAD
            ax.set_xlim(minx - dx, maxx + dx)
            ax.set_ylim(miny - dy, maxy + dy)

            # ✅ add scalebar + north arrow (AFTER setting x/y limits)
            add_scalebar_meters(ax, length_km=10, x=0.7, y=0.1)
            add_north_arrow(ax, x=0.8, y=0.3, size=0.08)

            ax.set_title(f"SIP Share by Home Zone (b={b} min)")
            # ax.set_title(f"SIP by Home (b={b} min)")
            ax.set_axis_off()

    # —— 共享色标（右侧） —— #
    sm = ScalarMappable(norm=global_norm, cmap=CMAP)
    sm.set_array([])

    cbar = fig.colorbar(sm, ax=axes_arr.ravel().tolist(),
                        fraction=CBAR_FRACTION, pad=CBAR_PAD)

    if isinstance(global_norm, LogNorm):
        cbar.locator = LogLocator(base=10)
        cbar.formatter = LogFormatter(base=10)
        cbar.update_ticks()
        # cbar.ax.set_ylabel("SIP by Home (log scale)")
        cbar.ax.set_ylabel("SIP Share by Home Zone (log scale)")
    else:
        cbar.set_label("SIP Share by Home Zone")
        # cbar.set_label("SIP by Home")

    fig.savefig(os.path.join(OUT_DIR, "sip_maps_budgets.png"), dpi=300)
    plt.close(fig)

    # 保存统计
    stats_df = pd.DataFrame(stats_rows).sort_values("budget")
    stats_df.to_csv(os.path.join(OUT_DIR, "sip_sensitivity_stats.csv"), index=False)

    # ===== Gini + Total（双轴，带合并图例） =====
    fig, ax1 = plt.subplots(figsize=(7, 5))
    x = sorted(gini_values.keys())
    y_gini  = [gini_values[b] for b in x]
    y_total = [total_values[b] for b in x]

    line1, = ax1.plot(x, y_gini, marker="o", label="Gini of SIP")
    ax1.set_xlabel("Time Budget (minutes)")
    ax1.set_ylabel("Gini of SIP")
    ax1.grid(True)

    ax2 = ax1.twinx()
    line2, = ax2.plot(x, y_total, marker="s", linestyle="--", color="tab:red", label="SIP Total")
    ax2.set_ylabel("SIP Total")

    # —— 合并两轴图例（关键！）——
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", bbox_to_anchor=(0.7, 0.98), frameon=True)

    plt.title("SIP Inequality and Total vs Time Budget")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "gini_total_curve.png"), dpi=300)
    plt.close(fig)

    print("✅ Done. Outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
