# -*- coding: utf-8 -*-
"""
SIP standardisation (per km² vs per capita) — tailored to:
- sip_by_home.csv: home_zone, sip_home, share
- table1.xlsx: Zone, Name, Population, Area (ha)

Outputs:
  maps_perkm2_vs_percapita.png
  rank_scatter.png
  summary_stats.csv
  rank_table.csv
"""

import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

try:
    from scipy.stats import spearmanr
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False
    warnings.warn("scipy not found: falling back to pandas' spearman corr.")


# =======================
# ===== CONFIG ==========
# =======================
@dataclass
class Config:
    # --- Inputs (EDIT these paths) ---
    PATH_SIP_HOME: str = r"D:\0UCL\004_new2\result\sip_60\sip_by_home.csv"    # home_zone,sip_home,share
    PATH_TABLE1:   str = r"D:\0UCL\004\result\0906_01\003\table1.xlsx"        # Zone,Name,Population,Area (ha)

    # 区划矢量：必须包含与 table1 同名的 "Zone" 字段
    PATH_ZONES_GEO: str =  r"D:\0UCL\004\data\shp\bk\SPcity_xy.shp"  # or .gpkg
    GEO_ZONE_ID:    str = "NumeroZona"   # geometry 中的区划 ID 字段名

    # --- Outputs ---
    OUT_DIR:        str = r"D:\0UCL\004_new2\result1\sip_60\km"

    # --- Mapping style ---
    MAP_CMAP:         str = "viridis"
    MAP_CLASS_METHOD: str = "quantile"   # 'quantile' or 'equal'
    N_CLASSES:        int = 5
    DPI:              int = 300

    # 注记排名变动最大的前 N 个区域
    TOP_LABEL_N:      int = 17


CFG = Config()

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
# =======================
# ===== UTILITIES =======
# =======================
def ensure_out_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def read_excel(path: str, sheet_name=0) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_excel(path, sheet_name=sheet_name)


def safe_divide(num: pd.Series, den: pd.Series) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)


def classify_values(series: pd.Series, method="quantile", n=5):
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return np.linspace(0, 1, n + 1), [f"C{k}" for k in range(1, n + 1)]
    if method == "quantile":
        q = np.linspace(0, 1, n + 1)
        bins = s.quantile(q).values
    else:
        bins = np.linspace(s.min(), s.max(), n + 1)
    bins = np.unique(bins)
    if len(bins) <= 2:
        eps = 1e-9
        bins = np.array([s.min() - eps, s.max() + eps])
    labels = [f"{bins[i]:.3g} – {bins[i+1]:.3g}" for i in range(len(bins) - 1)]
    return bins, labels


def compute_ranks(values: pd.Series, desc=True) -> pd.Series:
    # rank 1 = highest
    return values.rank(method="min", ascending=not desc).astype(int)


def spearman_corr(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    if _HAS_SCIPY:
        rho, _ = spearmanr(x, y, nan_policy="omit")
        return float(rho)
    return float(x.corr(y, method="spearman"))


# =======================
# ===== MAIN ============
# =======================
def main():
    print("=== SIP standardisation: per km² vs per capita (home-based) ===")
    ensure_out_dir(CFG.OUT_DIR)

    # 1) Load inputs
    sip = read_csv(CFG.PATH_SIP_HOME)
    # Expected columns: home_zone, sip_home, share
    expected = {"home_zone", "sip_home", "share"}
    if not expected.issubset(sip.columns):
        raise ValueError(f"{CFG.PATH_SIP_HOME} must contain {expected}, got {sip.columns.tolist()}")

    table1 = read_excel(CFG.PATH_TABLE1)
    # Expected: Zone, Name, Population, Area (ha)
    cols_needed = {"Zone", "Name", "Population", "Area (ha)"}
    if not cols_needed.issubset(table1.columns):
        raise ValueError(f"{CFG.PATH_TABLE1} must contain {cols_needed}, got {table1.columns.tolist()}")

    # 2) Prepare attributes: convert ha -> km²
    attrs = table1.copy()
    # 强制数值化：兼容千分位与文本
    attrs["Population"] = pd.to_numeric(attrs["Population"], errors="coerce")
    attrs["Area (ha)"]  = pd.to_numeric(attrs["Area (ha)"], errors="coerce")
    attrs["area_km2"]   = attrs["Area (ha)"] / 100.0

    # 3) Merge by Zone/home_zone
    # 统一 ID 类型，避免字符串/数字混合导致合并失败
    sip["home_zone"] = pd.to_numeric(sip["home_zone"], errors="coerce")
    attrs["Zone"]    = pd.to_numeric(attrs["Zone"], errors="coerce")

    df = pd.merge(
        sip[["home_zone", "sip_home", "share"]],
        attrs[["Zone", "Name", "Population", "area_km2"]],
        left_on="home_zone", right_on="Zone", how="inner"
    )
    if df.empty:
        raise ValueError("Merge produced empty DataFrame. Check that home_zone matches Zone.")

    # 4) Compute per-capita & per-km² indicators
    df["sip_per_capita"] = safe_divide(df["sip_home"], df["Population"])
    df["sip_per_km2"]    = safe_divide(df["sip_home"], df["area_km2"])

    # 5) Ranks & movement
    df["rank_capita"] = compute_ranks(df["sip_per_capita"], desc=True)
    df["rank_km2"]    = compute_ranks(df["sip_per_km2"], desc=True)
    df["rank_diff"]   = (df["rank_capita"] - df["rank_km2"]).astype(int)  # positive => better under per capita

    rho = spearman_corr(df["sip_per_capita"], df["sip_per_km2"])

    # Save tables
    df_out = df.copy()
    df_out.rename(columns={
        "home_zone": "zone_id",
        "Name": "zone_name"
    }, inplace=True)
    df_out.sort_values("rank_capita").to_csv(os.path.join(CFG.OUT_DIR, "rank_table.csv"), index=False)

    pd.DataFrame({
        "n_zones": [len(df_out)],
        "spearman_rho_percapita_vs_perkm2": [rho],
        "sip_home_sum": [float(df_out["sip_home"].sum())],
        "sip_per_capita_mean": [float(df_out["sip_per_capita"].mean())],
        "sip_per_km2_mean": [float(df_out["sip_per_km2"].mean())]
    }).to_csv(os.path.join(CFG.OUT_DIR, "summary_stats.csv"), index=False)

    # 6) Load geometry and map join
    gdf = gpd.read_file(CFG.PATH_ZONES_GEO)
    if CFG.GEO_ZONE_ID not in gdf.columns:
        # try common alternatives
        alt = None
        for cand in ["zone", "ZONE", "Zone_ID", "id", "ID"]:
            if cand in gdf.columns:
                alt = cand
                break
        if alt is None:
            raise ValueError(f"Column '{CFG.GEO_ZONE_ID}' not found in geometry. Available: {gdf.columns.tolist()}")
        warnings.warn(f"Using '{alt}' in geometry as Zone id.")
        gdf = gdf.rename(columns={alt: CFG.GEO_ZONE_ID})

    # 保证 ID 类型一致
    gdf[CFG.GEO_ZONE_ID] = pd.to_numeric(gdf[CFG.GEO_ZONE_ID], errors="coerce")

    gdf = gdf.merge(
        df_out,
        left_on=CFG.GEO_ZONE_ID, right_on="zone_id",
        how="inner"
    )
    if gdf.empty:
        raise ValueError("Geometry merge empty. Check Zone id consistency between geometry and table1/home.")

    # 7) Side-by-side choropleths
    bins_km2, labels_km2 = classify_values(gdf["sip_per_km2"], method=CFG.MAP_CLASS_METHOD, n=CFG.N_CLASSES)
    bins_cap, labels_cap = classify_values(gdf["sip_per_capita"], method=CFG.MAP_CLASS_METHOD, n=CFG.N_CLASSES)

    gdf["_class_km2"] = pd.cut(
        gdf["sip_per_km2"], bins=bins_km2, labels=labels_km2,
        include_lowest=True, duplicates="drop"
    )
    gdf["_class_cap"] = pd.cut(
        gdf["sip_per_capita"], bins=bins_cap, labels=labels_cap,
        include_lowest=True, duplicates="drop"
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    plt.subplots_adjust(left=0.2, right=0.8, wspace=0)

    # plot per km²
    gdf.plot(column="_class_km2", categorical=True, legend=True, cmap=CFG.MAP_CMAP, ax=axes[0])
    axes[0].set_title("SIP per km² (place-centric)", fontsize=11)
    axes[0].axis("off")
    # ✅ add scalebar + north arrow
    add_scalebar_meters(axes[0], length_km=10, x=0.6, y=0.35)
    add_north_arrow(axes[0], x=0.7, y=0.5, size=0.08)

    leg0 = axes[0].get_legend()
    if leg0 is not None:
        leg0.set_bbox_to_anchor((1.1, 0.3), transform=axes[0].transAxes)  # 右下角
        leg0.set_frame_on(True)

    # plot per capita
    gdf.plot(column="_class_cap", categorical=True, legend=True, cmap=CFG.MAP_CMAP, ax=axes[1])
    axes[1].set_title("SIP per capita (people-centric)", fontsize=11)
    axes[1].axis("off")
    add_scalebar_meters(axes[1], length_km=10, x=0.6, y=0.35)
    add_north_arrow(axes[1], x=0.7, y=0.50, size=0.08)

    leg1 = axes[1].get_legend()
    if leg1 is not None:
        leg1.set_bbox_to_anchor((1.1, 0.3), transform=axes[1].transAxes)  # 右下角
        leg1.set_frame_on(True)

    fig.suptitle("SIP Standardisation: per km² vs per capita", y=0.95)
    map_path = os.path.join(CFG.OUT_DIR, "maps_perkm2_vs_percapita.png")
    plt.savefig(map_path, dpi=CFG.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {map_path}")

    # 8) Rank comparison scatter
    fig2, ax = plt.subplots(figsize=(7, 7))
    x = df_out["rank_km2"].astype(float)
    y = df_out["rank_capita"].astype(float)
    ax.scatter(x, y, s=12, alpha=0.75)

    lim = int(max(x.max(), y.max())) + 10  # 最大排名
    ax.plot([1, lim], [1, lim], linestyle="--", linewidth=1, color="grey")

    # ✅ 限制坐标轴范围 & 保持对称
    ax.set_xlim(-10, lim)
    ax.set_ylim(-10, lim)
    ax.set_aspect("equal", adjustable="box")  # 保持正方形

    # ✅ 强制显示刻度，包括 1
    step = 50  # 可以改成 20/10 看需要
    ax.set_xticks([1] + list(range(step, lim + 1, step)))
    ax.set_yticks([1] + list(range(step, lim + 1, step)))

    ax.set_xlabel("Rank (SIP per km²) — 1 is highest")
    ax.set_ylabel("Rank (SIP per capita) — 1 is highest")
    ax.set_title(f"Rank comparison (Spearman ρ = {rho:.2f})")

    # 标注排名变动最大的区域
    df_out["_abs_move"] = df_out["rank_diff"].abs()
    movers = df_out.nlargest(CFG.TOP_LABEL_N, "_abs_move")
    for _, r in movers.iterrows():
        label = f"{int(r['zone_id'])}" if pd.notna(r["zone_id"]) else str(r["zone_id"])
        ax.annotate(
            label,
            (float(r["rank_km2"]), float(r["rank_capita"])),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            alpha=0.85
        )

    scatter_path = os.path.join(CFG.OUT_DIR, "rank_scatter.png")
    plt.savefig(scatter_path, dpi=CFG.DPI, bbox_inches="tight")
    plt.close(fig2)
    print(f"[OK] Saved: {scatter_path}")

    print("[DONE] Outputs written to:", CFG.OUT_DIR)


if __name__ == "__main__":
    main()
