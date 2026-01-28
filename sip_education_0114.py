# -*- coding: utf-8 -*-
"""
SIPSEG（教育分组 | Tabela 03: Education）— Farber et al. (2015) 无阻抗函数
PyCharm 一键跑：Excel 直读 + Total 自动剔除 + 缩写映射 + 旋转标签

输入：
  - OD_matrix.csv: ['origin','dest','trips']
  - table3.xlsx:   包含 'zone'（或等价别名） + 若干教育组“人口计数”列；其中 Total 会被自动排除

输出：
  - <OUT_DIR>/sipseg_education_by_origin.csv
  - <OUT_DIR>/sipseg_education_box.png
  - <OUT_DIR>/sipseg_education_violin.png
  - <OUT_DIR>/sipseg_education_lorenz.png
  - <OUT_DIR>/sipseg_education_summary.csv
"""

import os
import re
import unicodedata
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========= 路径配置（按需修改） =========
PATH_OD        = r"D:\0UCL\004_new2\result\Pop\transit_walk_new.csv"   # OD 长表：origin, dest, trips
PATH_EDU_XLSX  = r"D:\0UCL\004\result\0906_01\edu\table3.xlsx"    # 教育分布 Excel
SHEET_NAME     = None   # 指定表名/索引（如 0/1/2 或 "Tabela 03"），None=自动选
OUT_DIR        = r"D:\0UCL\004_new2\result\sip_60\education"
MAX_ZONE       = 343     # 仅保留 <=343；不筛选设为 None
# ======================================

# —— 图注（英文，避免中文字体问题）
TITLE_BOX     = "SIP distribution by education group — Boxplot (no impedance)"
TITLE_VIOLIN  = "SIP distribution by education group — Violin (no impedance)"
TITLE_LORENZ  = "Lorenz curves of SIP by education group (no impedance)"
XLABEL_GROUP  = "Education group"
YLABEL_SIP    = "SIP by origin (group-weighted)"
XLABEL_LORENZ = "Cumulative share of origins"
YLABEL_LORENZ = "Cumulative share of SIP"

# —— 你的英文列名的「缩写映射」：如果某列没在字典里，就用原名
GROUP_LABELS_DEFAULT = {
    # 下面是示例映射；按你Excel里的英文列名补充/修改：
    # "Illiterate / Primary I Incomplete": "Illit / Prim-I-",
    # "Primary I Complete / Primary II Incomplete": "Prim-I+ / II-",
    # "Primary II Complete / Secondary Incomplete": "Prim-II+ / Sec-",
    # "Secondary Complete / Higher Incomplete": "Sec+ / Univ-",
    # "Higher Complete": "Univ+",
}

# ========== 工具函数 ==========
def ensure_dir(d): os.makedirs(d, exist_ok=True)

def _norm(s: str) -> str:
    """去重音 + 小写 + 压缩空格，用于鲁棒匹配列名"""
    s = unicodedata.normalize('NFKD', str(s))
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r'\s+', ' ', s).strip().lower()
    return s

def _auto_pick_sheet(xls: pd.ExcelFile):
    # 优先匹配含 “tabela 03” 的 sheet；否则第一个
    for name in xls.sheet_names:
        if "tabela" in name.lower() and "03" in name.lower():
            return name
    return xls.sheet_names[0]

def load_od(path_od: str) -> pd.DataFrame:
    df = pd.read_csv(path_od)
    cols_lower = {c.lower(): c for c in df.columns}
    need = {"origin", "dest", "trips"}
    if not need.issubset(set(cols_lower)):
        raise ValueError(f"OD_matrix 缺少字段，至少需要：{need}；现有列：{list(df.columns)}")
    df = df.rename(columns={
        cols_lower["origin"]: "origin",
        cols_lower["dest"]: "dest",
        cols_lower["trips"]: "trips"
    })
    df["origin"] = pd.to_numeric(df["origin"], errors="coerce").astype("Int64")
    df["dest"]   = pd.to_numeric(df["dest"], errors="coerce").astype("Int64")
    df["trips"]  = pd.to_numeric(df["trips"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["origin", "dest"]).copy()
    df["origin"] = df["origin"].astype(int)
    df["dest"]   = df["dest"].astype(int)
    df = df[df["trips"] > 0].copy()
    return df

def load_education_from_excel(path_xlsx: str, sheet=None):
    """
    读取教育分布表，识别 zone 列，剔除 Total/疑似总计列，输出：
      - prop_df（比例表，含 zone + 各教育组比例）
      - group_cols（教育组列名列表）
      - counts_df（原始计数表，含 zone + 各教育组计数）
    """
    xls = pd.ExcelFile(path_xlsx)
    use_sheet = sheet if sheet is not None else _auto_pick_sheet(xls)
    df = pd.read_excel(xls, use_sheet)
    df.columns = [str(c).strip() for c in df.columns]

    # 找 zone 列：支持你已改名为 "zone"，也兼容常见别名／含重音
    alias = {"zone", "zona", "id", "cod", "codigo", "codigo da zona", "zona de residencia"}
    zone_col = None
    for c in df.columns:
        if _norm(c) in alias:
            zone_col = c
            break
    if zone_col is None:
        raise ValueError(f"未找到 zone 列；现有列：{list(df.columns)}")

    df[zone_col] = pd.to_numeric(df[zone_col], errors="coerce").astype("Int64")
    df = df.dropna(subset=[zone_col]).copy()
    df[zone_col] = df[zone_col].astype(int)

    # 候选群体列：除 zone 外
    prelim_cols = [c for c in df.columns if c != zone_col]

    # 1) 名称黑名单：包含 "total" / "totais" / "tot" 的列剔除
    def _is_total_name(colname: str) -> bool:
        n = _norm(colname)
        return ("total" in n) or (n in {"totais", "tot", "total pessoas", "total_pessoas", "total pop", "total_pop"})

    prelim_cols = [c for c in prelim_cols if not _is_total_name(c)]

    # 转数值（非数值→0），丢弃全零列
    for c in prelim_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    prelim_cols = [c for c in prelim_cols if float(df[c].sum()) > 0.0]

    # 2) 数值黑名单：若某列≈其余列之和（疑似总计），剔除
    def looks_like_total(col: str, cols: list, tol_abs=1e-6, tol_rel=1e-3, min_frac=0.95) -> bool:
        if len(cols) <= 1:
            return False
        others = [k for k in cols if k != col]
        others_sum = df[others].sum(axis=1)
        col_vals = df[col]
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_err = np.abs(col_vals - others_sum) / np.where(others_sum != 0, others_sum, 1.0)
        abs_err = np.abs(col_vals - others_sum)
        ok = ((rel_err <= tol_rel) | (abs_err <= tol_abs))
        return ok.mean() >= min_frac

    changed = True
    while changed:
        changed = False
        for c in list(prelim_cols):
            if looks_like_total(c, prelim_cols):
                prelim_cols.remove(c)
                changed = True

    if not prelim_cols:
        raise ValueError("剔除总计列后未检测到有效教育组列。请检查 Excel 内容。")

    # 计算比例（行归一化）
    total = df[prelim_cols].sum(axis=1).replace(0, np.nan)
    prop  = df[prelim_cols].div(total, axis=0).fillna(0.0)
    prop_df   = pd.concat([df[[zone_col]].rename(columns={zone_col: "zone"}), prop], axis=1)
    counts_df = pd.concat([df[[zone_col]].rename(columns={zone_col: "zone"}), df[prelim_cols]], axis=1)
    return prop_df, prelim_cols, counts_df

def compute_sipseg_grouped(od: pd.DataFrame, prop_df: pd.DataFrame, group_cols) -> pd.DataFrame:
    m = od.merge(prop_df, left_on="origin", right_on="zone", how="left")
    if m[group_cols].isna().any().any():
        n_bad = m[group_cols].isna().any(axis=1).sum()
        samp = m.loc[m[group_cols].isna().any(axis=1), "origin"].unique()[:10]
        raise ValueError(f"{n_bad} 条 OD 无法匹配到教育表（origin→zone）。示例 origin: {list(samp)}")

    sip_list = []
    for g in group_cols:
        pij_g = m["trips"] * m[g]
        sip_i_g = pij_g.groupby(m["origin"]).sum().reset_index()
        sip_i_g.columns = ["origin", "SIP"]
        sip_i_g["group"] = g
        sip_list.append(sip_i_g)

    sip_df = pd.concat(sip_list, ignore_index=True)
    return sip_df[["origin", "group", "SIP"]]

def save_csv(df: pd.DataFrame, out_dir: str, name: str):
    ensure_dir(out_dir)
    p = os.path.join(out_dir, name)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"✅ Saved: {p}")

def lorenz_curve(values: np.ndarray):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x >= 0)]
    if x.size == 0 or x.sum() == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    x = np.sort(x); cum = np.cumsum(x); L = cum / cum[-1]
    L = np.concatenate([[0.0], L]); p = np.linspace(0, 1, len(L))
    return p, L

def gini(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x >= 0)]
    n = x.size
    if n == 0: return float("nan")
    s = x.sum()
    if s == 0: return 0.0
    x = np.sort(x); cumx = np.cumsum(x)
    return (n + 1 - 2.0 * np.sum(cumx) / cumx[-1]) / n

# ========== 可视化（缩写映射 + 旋转） ==========
def _labels_from_mapping(group_order, mapping):
    # 对当前列名逐一取缩写映射，若无则回退原名
    return [mapping.get(g, g) for g in group_order]

def plot_box_violin(sip_df: pd.DataFrame, group_order: list, group_labels_map: dict, out_dir: str):
    data_by_group = [sip_df.loc[sip_df["group"] == g, "SIP"].values for g in group_order]
    labels = _labels_from_mapping(group_order, group_labels_map)

    plt.figure(figsize=(12, 7))
    plt.boxplot(data_by_group, tick_labels=labels, showfliers=False)
    plt.title(TITLE_BOX); plt.xlabel(XLABEL_GROUP); plt.ylabel(YLABEL_SIP)
    plt.xticks(rotation=10, ha="center")
    plt.tight_layout(); p1 = os.path.join(out_dir, "sipseg_education_box.png")
    plt.savefig(p1, dpi=180); plt.close(); print(f"✅ Saved: {p1}")

    plt.figure(figsize=(12, 7))
    plt.violinplot(data_by_group, showmeans=True, showextrema=True, showmedians=False)
    plt.xticks(ticks=range(1, len(labels)+1), labels=labels, rotation=10, ha="center")
    plt.title(TITLE_VIOLIN); plt.xlabel(XLABEL_GROUP); plt.ylabel(YLABEL_SIP)
    plt.tight_layout(); p2 = os.path.join(out_dir, "sipseg_education_violin.png")
    plt.savefig(p2, dpi=180); plt.close(); print(f"✅ Saved: {p2}")

def plot_lorenz_gini(sip_df: pd.DataFrame, group_order: list, group_labels_map: dict, out_dir: str):
    plt.figure(figsize=(8, 8))
    for g in group_order:
        label = group_labels_map.get(g, g)
        vals = sip_df.loc[sip_df["group"] == g, "SIP"].values
        p, L = lorenz_curve(vals); G = gini(vals)
        plt.plot(p, L, label=f"{label} (Gini={G:.2f})")
    plt.plot([0,1],[0,1], linestyle="--", linewidth=1)
    plt.title(TITLE_LORENZ); plt.xlabel(XLABEL_LORENZ); plt.ylabel(YLABEL_LORENZ)
    plt.legend(); plt.tight_layout()
    p3 = os.path.join(out_dir, "sipseg_education_lorenz.png")
    plt.savefig(p3, dpi=180); plt.close(); print(f"✅ Saved: {p3}")

# ========== Summary（谁更受限） ==========
def add_summary_tables(sip_df: pd.DataFrame, edu_counts_df: pd.DataFrame, group_cols: list, group_labels_map: dict, out_dir: str):
    pop_per_group = edu_counts_df[group_cols].sum(axis=0)
    pop_share = pop_per_group / pop_per_group.sum()

    sip_total = sip_df.groupby("group")["SIP"].sum().reindex(group_cols)
    sip_share = sip_total / sip_total.sum()

    desc = (sip_df.groupby("group")["SIP"]
            .describe(percentiles=[0.25, 0.5, 0.75])
            .rename(columns={"25%": "q1", "50%": "median", "75%": "q3"}))
    desc["iqr"] = desc["q3"] - desc["q1"]

    gini_by_group = sip_df.groupby("group")["SIP"].apply(gini)

    summary = pd.DataFrame({
        "label": [group_labels_map.get(g, g) for g in group_cols],
        "pop_share": pop_share.values,
        "sip_share": sip_share.values,
        "share_gap": (sip_share - pop_share).values,
        "median": desc.reindex(group_cols)["median"].values,
        "iqr": desc.reindex(group_cols)["iqr"].values,
        "gini": gini_by_group.reindex(group_cols).values
    }, index=group_cols)

    p = os.path.join(out_dir, "sipseg_education_summary.csv")
    ensure_dir(out_dir); summary.to_csv(p, encoding="utf-8-sig")
    print(f"✅ Saved: {p}")

    most_under = summary.sort_values(["share_gap","median"], ascending=[True, True]).head(1)
    print("📉 Most constrained education group (by share_gap then median):")
    print(most_under[["label","share_gap","median","gini"]])

# ========== 主流程 ==========
def main():
    print("=== SIPSEG（教育）— Farber 2015 无阻抗函数 | Excel 直读 — PyCharm 直跑版 ===")
    print(">> 读取 OD 矩阵 ...")
    od = load_od(PATH_OD)
    if MAX_ZONE is not None:
        od = od[(od["origin"] <= MAX_ZONE) & (od["dest"] <= MAX_ZONE)].copy()
        print(f"   已筛选 <= {MAX_ZONE} 的 OD：{len(od):,} 行")

    print(">> 读取 Tabela 03（教育 | Excel） ...")
    edu_prop_df, group_cols, edu_counts_df = load_education_from_excel(PATH_EDU_XLSX, sheet=SHEET_NAME)

    # 基于当前列名构造缩写映射：默认用你上面的 GROUP_LABELS_DEFAULT，没有的回退原名
    group_labels_map = {g: GROUP_LABELS_DEFAULT.get(g, g) for g in group_cols}

    print(">> 计算 SIPSEG（教育组） ...")
    sip_df = compute_sipseg_grouped(od, edu_prop_df, group_cols)

    ensure_dir(OUT_DIR)
    save_csv(sip_df, OUT_DIR, "sipseg_education_by_origin.csv")

    print(">> 绘制箱线图 / 小提琴图 ...")
    plot_box_violin(sip_df, group_cols, group_labels_map, OUT_DIR)

    print(">> 绘制 Lorenz 曲线 + Gini ...")
    plot_lorenz_gini(sip_df, group_cols, group_labels_map, OUT_DIR)

    print(">> 生成 summary（SIP份额 vs 人口份额 + median/IQR + Gini） ...")
    add_summary_tables(sip_df, edu_counts_df, group_cols, group_labels_map, OUT_DIR)

    print("🎉 全部完成。输出目录：", OUT_DIR)

if __name__ == "__main__":
    main()
