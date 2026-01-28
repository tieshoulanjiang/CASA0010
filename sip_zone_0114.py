# -*- coding: utf-8 -*-
"""
SIP by Home Zone — Choropleth + Descriptive Stats + Jenks (custom legend)

输出：
  1) 连续色地图：sip_share_by_home_zone.png
  2) Jenks 地图（区间文本图例）：sip_share_by_home_zone_jenks.png
  3) 统计：sip_zone_stats.csv（mean/median/std/min/max/p10/p25/p50/p75/p90）
  4) 分布图：sip_share_distribution.png、sip_share_histogram_only.png、sip_share_ecdf_only.png、sip_share_boxplot.png
  5) Top/Bottom：top10_by_share.csv、bottom10_by_share_nonzero.csv、bottom10_by_share_all.csv
  6) Jenks 断点：jenks_bins.csv
"""

import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import matplotlib.patches as mpatches

# ============== 配置（按需修改） ==============

PATH_SIP_HOME = r"D:\0UCL\004_new2\result\sip_60\sip_by_home.csv"
PATH_ZONES    = r"D:\0UCL\004\data\shp\bk\SPcity_xy.shp"
OUTPUT_DIR    = r"D:\0UCL\004_new2\result1\sip_60\maps1"

# 若明确知道区划ID字段，可在此指定；否则留空自动识别（支持 home_zone / NumeroZona 等）
ZONES_ID_FIELD = ""    # 例如 "home_zone" 或 "NumeroZona"；为空则自动探测

# 绘图参数
N_CLASSES      = 5
CMAP           = "OrRd"
FIGSIZE        = (10, 10)
TITLE_CONT     = "SIP Share by Home Zone (Continuous)"
TITLE_JENKS    = "SIP Share by Home Zone (Jenks Natural Breaks)"
LEGEND_AS_PERCENT = False   # Jenks 图例是否用百分比区间

# —— Jenks 图例位置（你可以在这里改动位置）——
JENKS_LEGEND_LOC  = "lower right"     # 常用：'lower right'/'upper right' 等
# bbox_to_anchor=(x, y)；以坐标轴为参照系 (0,0) 左下角，(1,1) 右上角。
# 默认把图例从最右下角往上抬一点点（y=0.12）——你可以改这个 y 值来微调高度。
JENKS_LEGEND_BBOX = (1.0, 0.12)

# ============== 工具函数 ==============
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



def ensure_dir(d: str):
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def detect_zone_id_column(gdf: gpd.GeoDataFrame) -> str:
    """自动识别区号字段；包含 home_zone / NumeroZona 等常见名。"""
    candidates = [
        "home_zone", "HOME_ZONE",
        "NumeroZona", "NUMEROZONA", "numerozona",
        "zone_id", "ZONE_ID", "Zone_ID",
        "zone", "ZONE",
        "id", "ID", "Id",
        "ZONA", "zona",
        "from_id", "to_id",
    ]
    for c in candidates:
        if c in gdf.columns:
            return c
    # 回退：尝试数值型唯一键
    num_cols = [c for c in gdf.columns if pd.api.types.is_numeric_dtype(gdf[c])]
    for c in num_cols:
        if gdf[c].nunique(dropna=True) == len(gdf):
            return c
    raise ValueError("无法自动识别区划ID字段，请设置 ZONES_ID_FIELD。"
                     f"现有字段：{list(gdf.columns)}")

def load_zones(path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        print("[WARN] 区划没有 CRS（.prj），建议补充或在读取后手动指定。")
    return gdf

def clamp_share(x: pd.Series) -> pd.Series:
    y = pd.to_numeric(x, errors="coerce")
    y = y.where(np.isfinite(y), np.nan).clip(lower=0, upper=1)
    return y

def describe_series(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {"count": 0, "mean": np.nan, "median": np.nan, "std": np.nan,
                "min": np.nan, "max": np.nan, "p10": np.nan, "p25": np.nan,
                "p50": np.nan, "p75": np.nan, "p90": np.nan}
    q = s.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "count": int(s.count()),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std(ddof=1)) if s.count() > 1 else 0.0,
        "min": float(s.min()),
        "max": float(s.max()),
        "p10": float(q.loc[0.1]),
        "p25": float(q.loc[0.25]),
        "p50": float(q.loc[0.5]),
        "p75": float(q.loc[0.75]),
        "p90": float(q.loc[0.9]),
    }

def classify_quantiles(s: pd.Series, k: int):
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    q = np.linspace(0, 1, k + 1)
    bins = np.quantile(s, q)
    bins = np.unique(bins)
    if len(bins) - 1 < k:
        bins = np.linspace(s.min(), s.max(), k + 1)
    labels = [f"Q{i+1}" for i in range(len(bins) - 1)]
    return bins, labels

def format_interval_labels(jenks_bins, min_edge=None, as_percent=False, decimals=3):
    """
    将 jenks 的上界数组转为 [a–b) 形式标签（最后一段闭区间）。
    min_edge: 下界，默认用 share 的理论下界 0.0。
    """
    edges = [float(getattr(b, "item", lambda: b)()) for b in jenks_bins]  # 兼容 numpy scalar
    if min_edge is None:
        min_edge = 0.0
    lower = [min_edge] + edges[:-1]
    upper = edges

    def fmt(v):
        if as_percent:
            return f"{v*100:.{decimals}f}%"
        return f"{v:.{decimals}f}"

    labels = []
    for i, (a, b) in enumerate(zip(lower, upper)):
        if i < len(upper) - 1:
            labels.append(f"[{fmt(a)}–{fmt(b)})")
        else:
            labels.append(f"[{fmt(a)}–{fmt(b)}]")  # 最后一段闭区间
    return labels

def get_colormap(cmap_name: str, n_classes: int):
    """Matplotlib 3.7+ 推荐写法（避免弃用警告）"""
    return matplotlib.colormaps.get_cmap(cmap_name).resampled(n_classes)

def plot_hist_only(values, out_png, bins=30):
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(values, bins=bins, alpha=0.85)
    ax.set_xlabel("SIP Share")
    ax.set_ylabel("Count")
    ax.set_title("Histogram of SIP Share")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)

def plot_ecdf_only(values, out_png):
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    x = np.sort(values)
    y = np.linspace(0, 1, len(values), endpoint=True)
    ax.plot(x, y, lw=2)
    ax.set_xlabel("SIP Share")
    ax.set_ylabel("Cumulative probability")
    ax.set_title("ECDF of SIP Share")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)

def plot_jenks_with_custom_legend(
    gdf, value_col, jenks_bins, out_png,
    cmap_name="OrRd", title="SIP Share (Jenks)",
    figsize=(10,10), legend_as_percent=False,
    base_color="#f0f0f0",
    legend_loc=JENKS_LEGEND_LOC,
    legend_bbox=JENKS_LEGEND_BBOX
):
    """
    使用 userdefined + jenks_bins 渲染离散色；自绘右下角（可微调）区间文本图例。
    你可以通过函数参数 legend_loc / legend_bbox 微调图例位置。
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    gdf.plot(ax=ax, color=base_color, linewidth=0.2, edgecolor="white")

    # 使用 userdefined + bins 绘图（不让 GeoPandas 自带 legend）
    gdf.plot(
        column=value_col,
        cmap=cmap_name,
        linewidth=0.3,
        edgecolor="grey",
        legend=False,
        scheme="userdefined",
        classification_kwds={"bins": jenks_bins},
        ax=ax
    )
    ax.set_title(title, fontsize=14)

    # ✅ add scalebar + north arrow
    add_scalebar_meters(ax, length_km=10, x=0.8, y=0.3)
    add_north_arrow(ax, x=0.85, y=0.50, size=0.08)

    ax.axis("off")

    # 自定义 legend
    n_classes = len(jenks_bins)
    cmap = get_colormap(cmap_name, n_classes)
    labels = format_interval_labels(jenks_bins, min_edge=0.0,
                                    as_percent=legend_as_percent, decimals=3)
    handles = [mpatches.Patch(color=cmap(i), label=labels[i]) for i in range(n_classes)]

    # === 图例位置就是这里可以调 ===
    # loc 负责停靠角；bbox_to_anchor=(x,y) 负责精确坐标（相对轴：0~1）。
    # 想继续上移：把 legend_bbox 的第二个值 y 往大调（如 0.18/0.25）
    ax.legend(
        handles=handles,
        title="SIP Share (Jenks)",
        loc=legend_loc,
        bbox_to_anchor=legend_bbox,
        frameon=True,
        framealpha=0.9,
        borderpad=0.6,
        labelspacing=0.4
    )

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)

# ============== 主流程 ==============

def main():
    ensure_dir(OUTPUT_DIR)

    # 1) 读 sip_by_home.csv
    sip = pd.read_csv(PATH_SIP_HOME)
    required_cols = {"home_zone", "sip_home", "share"}
    if not required_cols.issubset(sip.columns):
        raise ValueError(f"sip_by_home.csv 需包含列 {required_cols}，当前列：{list(sip.columns)}")

    sip["home_zone"] = sip["home_zone"].astype(str)
    sip["sip_home"]  = pd.to_numeric(sip["sip_home"], errors="coerce")
    sip["share"]     = clamp_share(sip["share"])

    # 2) 读区划 + 识别/指定 ID
    zones = load_zones(PATH_ZONES)
    id_col = ZONES_ID_FIELD.strip() or detect_zone_id_column(zones)
    zones[id_col] = zones[id_col].astype(str)
    print(f"[INFO] 使用区划ID字段：{id_col}")

    # 3) 合并
    merged = zones.merge(sip[["home_zone", "sip_home", "share"]],
                         left_on=id_col, right_on="home_zone", how="left")

    n_total, n_missing = len(merged), merged["share"].isna().sum()
    print(f"[INFO] 合并完成：{n_total} 个区；缺失 share 的区数 = {n_missing}")

    # 4) 统计描述
    stats = []
    stats.append({"metric": "sip_home", **describe_series(merged["sip_home"])})
    stats.append({"metric": "share",    **describe_series(merged["share"])})
    stats_df = pd.DataFrame(stats)
    stats_csv = os.path.join(OUTPUT_DIR, "sip_zone_stats.csv")
    stats_df.to_csv(stats_csv, index=False, encoding="utf-8-sig")

    # 5) Top / Bottom 拆分导出
    nonnull = merged.dropna(subset=["share"]).copy()
    show_cols = [id_col, "share", "sip_home"] if "sip_home" in merged.columns else [id_col, "share"]
    top10 = nonnull[show_cols].sort_values("share", ascending=False).head(10)
    bottom_nonzero = nonnull[nonnull["share"] > 0][show_cols].sort_values("share", ascending=True).head(10)
    bottom_all = nonnull[show_cols].sort_values("share", ascending=True).head(10)

    top10.to_csv(os.path.join(OUTPUT_DIR, "top10_by_share.csv"), index=False, encoding="utf-8-sig")
    (bottom_nonzero if not bottom_nonzero.empty else pd.DataFrame(columns=show_cols))\
        .to_csv(os.path.join(OUTPUT_DIR, "bottom10_by_share_nonzero.csv"), index=False, encoding="utf-8-sig")
    bottom_all.to_csv(os.path.join(OUTPUT_DIR, "bottom10_by_share_all.csv"), index=False, encoding="utf-8-sig")

    # 6) 连续色地图（保持现状）
    fig, ax = plt.subplots(1, 1, figsize=FIGSIZE)
    base_color = "#f0f0f0"
    merged.plot(ax=ax, color=base_color, linewidth=0.2, edgecolor="white")
    merged.plot(column="share", cmap=CMAP, linewidth=0.3, edgecolor="grey", legend=True, ax=ax)
    ax.set_title(TITLE_CONT, fontsize=14)
    ax.axis("off")
    png_cont = os.path.join(OUTPUT_DIR, "sip_share_by_home_zone.png")
    plt.tight_layout()
    plt.savefig(png_cont, dpi=300)
    plt.close(fig)

    # 7) Jenks 自然断点地图（离散分级 + 区间文本图例 + 右下角上移）
    try:
        import mapclassify as mc
        nb = mc.NaturalBreaks(y=nonnull["share"].values, k=N_CLASSES)
        jenks_bins = nb.bins.tolist()  # 上界列表

        png_jenks = os.path.join(OUTPUT_DIR, "sip_share_by_home_zone_jenks.png")
        plot_jenks_with_custom_legend(
            merged,
            value_col="share",
            jenks_bins=jenks_bins,
            out_png=png_jenks,
            cmap_name=CMAP,
            title=TITLE_JENKS,
            figsize=FIGSIZE,
            legend_as_percent=LEGEND_AS_PERCENT,
            legend_loc=JENKS_LEGEND_LOC,
            legend_bbox=JENKS_LEGEND_BBOX  # ←←← 在这里整体控制 Jenks 图例位置
        )
        pd.DataFrame({"jenks_bins_upper": jenks_bins}).to_csv(
            os.path.join(OUTPUT_DIR, "jenks_bins.csv"), index=False, encoding="utf-8-sig"
        )
    except Exception as e:
        print("[WARN] Jenks 地图生成失败（可能未安装 mapclassify）。提示：pip install mapclassify")
        print("       错误信息：", e)

    # 8) 分布图：组合（Histogram + ECDF）
    fig2, ax2 = plt.subplots(1, 1, figsize=(8, 5))
    vals = nonnull["share"].values
    ax2.hist(vals, bins=30, alpha=0.75, density=False)
    ax2.set_xlabel("SIP Share")
    ax2.set_ylabel("Count")
    ax2_t = ax2.twinx()
    ax2_t.plot(np.sort(vals), np.linspace(0, 1, len(vals), endpoint=True), lw=2)
    ax2_t.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax2_t.set_ylabel("Cumulative")
    ax2.set_title("Distribution of SIP Share (Histogram + Cumulative)")
    dist_png = os.path.join(OUTPUT_DIR, "sip_share_distribution.png")
    plt.tight_layout()
    plt.savefig(dist_png, dpi=300)
    plt.close(fig2)

    # 8.1) 仅直方图 & 仅 ECDF & 箱线图
    plot_hist_only(vals, os.path.join(OUTPUT_DIR, "sip_share_histogram_only.png"))
    plot_ecdf_only(vals, os.path.join(OUTPUT_DIR, "sip_share_ecdf_only.png"))

    fig3, ax3 = plt.subplots(1, 1, figsize=(6, 6))
    ax3.boxplot(vals, vert=True, showfliers=True)
    ax3.set_ylabel("SIP Share")
    ax3.set_title("Boxplot of SIP Share")
    box_png = os.path.join(OUTPUT_DIR, "sip_share_boxplot.png")
    plt.tight_layout()
    plt.savefig(box_png, dpi=300)
    plt.close(fig3)

    # 9) 保存合并后的 GPKG
    gpkg_path = os.path.join(OUTPUT_DIR, "sip_share_by_home_zone.gpkg")
    out_cols = [c for c in [id_col, "home_zone", "sip_home", "share"] if c in merged.columns]
    merged[out_cols + ["geometry"]].to_file(gpkg_path, layer="sip_share", driver="GPKG")

    # 10) 控制台摘要
    print(f"✅ 连续色地图: {png_cont}")
    print(f"✅ Jenks 地图: {os.path.join(OUTPUT_DIR, 'sip_share_by_home_zone_jenks.png')} (如安装 mapclassify)")
    print(f"✅ 分布图(组合): {dist_png}")
    print(f"✅ 分布图(直方图): {os.path.join(OUTPUT_DIR, 'sip_share_histogram_only.png')}")
    print(f"✅ 分布图(ECDF): {os.path.join(OUTPUT_DIR, 'sip_share_ecdf_only.png')}")
    print(f"✅ 箱线图: {box_png}")
    print(f"✅ 合并数据: {gpkg_path}")
    print(f"✅ 统计: {stats_csv}")
    print(f"✅ Top10: {os.path.join(OUTPUT_DIR, 'top10_by_share.csv')}")
    print(f"✅ Bottom10(>0): {os.path.join(OUTPUT_DIR, 'bottom10_by_share_nonzero.csv')}")
    print(f"✅ Bottom10(all): {os.path.join(OUTPUT_DIR, 'bottom10_by_share_all.csv')}")
    print("   想继续上移 Jenks 图例：把 JENKS_LEGEND_BBOX 的 y 值往大调（如 0.18/0.25）。")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)
