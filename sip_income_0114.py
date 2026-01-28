# -*- coding: utf-8 -*-
"""
SIPSEG（收入分组）— Farber et al. (2015) 版本（无阻抗函数）
PyCharm 直接运行版：修改顶部路径即可

输入：
  - OD_matrix.csv: 至少含 ['origin','dest','trips']
  - Tabela05_renda.csv: 至少含 ['zone','faixa1','faixa2','faixa3','faixa4','faixa5']（人口数）

输出：
  - <OUT_DIR>/sipseg_income_by_origin.csv
  - <OUT_DIR>/sipseg_income_box.png
  - <OUT_DIR>/sipseg_income_violin.png
  - <OUT_DIR>/sipseg_income_lorenz.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========= 配置（按需修改） =========
PATH_OD = r"D:\0UCL\004_new2\result\Pop\transit_walk_new.csv"            # OD 长表：origin, dest, trips
PATH_RENDA = r"D:\0UCL\004\result\0905_01\table5_clean.csv"      # Tabela 05 收入：zone, faixa1..faixa5（人口数）
OUT_DIR = r"D:\0UCL\004_new2\result\sip_60\income"            # 输出目录
MAX_ZONE = 343  # 仅保留 <= 343 的市域可设为 343，否则用 None

# 收入组显示标签（可按你的报告习惯调整）
GROUP_LABELS = {
    "faixa1": "level 1: ≤ 2,640",
    "faixa2": "level 2: 2,640–5,280",
    "faixa3": "level 3: 5,280–10,580",
    "faixa4": "level 4: 10,580–15,840",
    "faixa5": "level 5: > 15,840",
}
GROUP_COLS = list(GROUP_LABELS.keys())
# ==================================


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def load_od(path_od: str) -> pd.DataFrame:
    df = pd.read_csv(path_od)
    # 宽松字段名匹配
    cols_lower = {c.lower(): c for c in df.columns}
    need_lower = {"origin", "dest", "trips"}
    if not need_lower.issubset(set(cols_lower)):
        raise ValueError(f"OD_matrix 缺少字段，至少需要：{need_lower}；现有列：{list(df.columns)}")

    df = df.rename(columns={
        cols_lower["origin"]: "origin",
        cols_lower["dest"]: "dest",
        cols_lower["trips"]: "trips"
    })
    df["origin"] = pd.to_numeric(df["origin"], errors="coerce").astype("Int64")
    df["dest"] = pd.to_numeric(df["dest"], errors="coerce").astype("Int64")
    df["trips"] = pd.to_numeric(df["trips"], errors="coerce").fillna(0.0)

    df = df.dropna(subset=["origin", "dest"]).copy()
    df["origin"] = df["origin"].astype(int)
    df["dest"] = df["dest"].astype(int)
    # 仅保留正向 trips
    df = df[df["trips"] > 0].copy()
    return df


def load_income_table(path_renda: str, group_cols=None) -> pd.DataFrame:
    if group_cols is None:
        group_cols = ["faixa1", "faixa2", "faixa3", "faixa4", "faixa5"]
    df = pd.read_csv(path_renda)
    need = {"zone", *group_cols}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"Tabela05_renda 缺少字段，至少需要：{need}；现有列：{list(df.columns)}")

    df["zone"] = pd.to_numeric(df["zone"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["zone"]).copy()
    df["zone"] = df["zone"].astype(int)

    for c in group_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # 转为比例 w_{i,g}
    total = df[group_cols].sum(axis=1)
    total = total.replace(0, np.nan)
    w = df[group_cols].div(total, axis=0).fillna(0.0)

    out = pd.concat([df[["zone"]], w], axis=1)
    return out


def compute_sipseg_income(od: pd.DataFrame, renda_prop: pd.DataFrame, group_cols) -> pd.DataFrame:
    m = od.merge(renda_prop, left_on="origin", right_on="zone", how="left")
    # 检查未匹配 origin
    missing_mask = m[group_cols].isna().any(axis=1)
    if missing_mask.any():
        bad_origins = m.loc[missing_mask, "origin"].unique()
        raise ValueError(
            f"有 {missing_mask.sum()} 条 OD 记录无法匹配到收入表（origin→zone）。"
            f"\n示例 origin：{bad_origins[:10]}（请检查 zone 编码是否一致）"
        )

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
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"✅ Saved: {path}")


def plot_box_violin(sip_df: pd.DataFrame, group_labels: dict, out_dir: str):
    ensure_dir(out_dir)
    groups = list(group_labels.keys())
    data_by_group = [sip_df.loc[sip_df["group"] == g, "SIP"].values for g in groups]
    labels = [group_labels[g] for g in groups]

    # 箱线图（不显示极端点，便于比较主体分布）
    plt.figure(figsize=(9, 6))
    # plt.boxplot(data_by_group, labels=labels, showfliers=False)
    plt.boxplot(data_by_group, tick_labels=labels, showfliers=False)
    # plt.title("SIP 分布对比（收入组）— 箱线图（无阻抗函数）")
    plt.title("SIP distribution by income group — Boxplot")
    # plt.xlabel("收入组")
    # plt.ylabel("SIP（按组权重分解后，对 origin 聚合）")
    plt.xlabel("Income group")
    plt.ylabel("SIP by origin (group-weighted)")
    plt.tight_layout()
    p1 = os.path.join(out_dir, "sipseg_income_box.png")
    plt.savefig(p1, dpi=180)
    plt.close()
    print(f"✅ Saved: {p1}")

    # 小提琴图（显示均值与极值）
    plt.figure(figsize=(9, 6))
    parts = plt.violinplot(
        data_by_group, showmeans=True, showextrema=True, showmedians=False
    )
    plt.xticks(ticks=range(1, len(labels) + 1), labels=labels)
    # plt.title("SIP 分布对比（收入组）— 小提琴图（无阻抗函数）")
    plt.title("SIP distribution by income group — Violin")
    # plt.xlabel("收入组")
    # plt.ylabel("SIP（按组权重分解后，对 origin 聚合）")
    plt.xlabel("Income group")
    plt.ylabel("SIP by origin (group-weighted)")
    plt.tight_layout()
    p2 = os.path.join(out_dir, "sipseg_income_violin.png")
    plt.savefig(p2, dpi=180)
    plt.close()
    print(f"✅ Saved: {p2}")


def lorenz_curve(values: np.ndarray):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x >= 0]
    if x.size == 0 or x.sum() == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    x = np.sort(x)
    cum = np.cumsum(x)
    L = cum / cum[-1]
    L = np.concatenate([[0.0], L])  # 从 (0,0) 起
    p = np.linspace(0, 1, len(L))
    return p, L


def gini(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x >= 0]
    n = x.size
    if n == 0:
        return float("nan")
    s = x.sum()
    if s == 0:
        return 0.0
    x = np.sort(x)
    cumx = np.cumsum(x)
    # G = (n+1 - 2 * sum(cumx)/cumx[-1]) / n
    return (n + 1 - 2.0 * np.sum(cumx) / cumx[-1]) / n


def plot_lorenz_gini(sip_df: pd.DataFrame, group_labels: dict, out_dir: str):
    ensure_dir(out_dir)
    P = np.linspace(0,1,1000)  # 固定 101 个百分位点###新增
    plt.figure(figsize=(7, 7))
    for g, label in group_labels.items():
        vals = sip_df.loc[sip_df["group"] == g, "SIP"].values
        # p, L = lorenz_curve(vals)
        p, L = lorenz_curve_fixed(vals, p_grid=P)
        G = gini(vals)
        plt.plot(p, L, label=f"{label} (Gini={G:.2f})")
    # 完全平等线
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    # plt.title("Lorenz 曲线（SIP，按收入组）— 无阻抗函数")
    # plt.xlabel("累计 origin 比例")
    # plt.ylabel("累计 SIP 比例")
    plt.title("Lorenz curves of SIP by income group")
    plt.xlabel("Cumulative share of origins")
    plt.ylabel("Cumulative share of SIP")
    plt.legend()
    plt.tight_layout()
    p3 = os.path.join(out_dir, "sipseg_income_lorenz.png")
    plt.savefig(p3, dpi=180)
    plt.close()
    print(f"✅ Saved: {p3}")

def lorenz_curve_fixed(values, p_grid=None):
    """
    将各组的 Lorenz 曲线插值到同一 p_grid（默认 0..1 每 1%）。
    返回 (p_grid, L_interp)
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x >= 0)]
    if x.size == 0 or x.sum() == 0:
        if p_grid is None:
            p_grid = np.linspace(0, 1, 101)
        return p_grid, np.linspace(0, 1, len(p_grid))  # 退化为对角线
    x = np.sort(x)
    cum = np.cumsum(x)
    L = cum / cum[-1]
    # 原始折点：p_raw 有 n+1 个点（含 0）
    p_raw = np.linspace(0, 1, len(L) + 1)  # 0,1/n,...,1
    L_raw = np.concatenate([[0.0], L])     # 从 (0,0) 起

    if p_grid is None:
        p_grid = np.linspace(0, 1, 101)    # 0..1 每 1%
    L_interp = np.interp(p_grid, p_raw, L_raw)
    return p_grid, L_interp


def compute_summary_tables(path_renda_counts: str,
                           sip_df: pd.DataFrame,
                           group_cols,
                           group_labels: dict,
                           out_dir: str):
    """
    生成“谁更受限”的量化依据：
      - 人口份额 vs SIP 份额 -> share_gap（负值=被低配）
      - median / IQR
      - Gini
    """
    renda_counts = pd.read_csv(path_renda_counts)
    assert set(group_cols).issubset(renda_counts.columns), "收入表需包含 faixa1..faixa5 计数列"

    pop_per_group = renda_counts[group_cols].sum(axis=0)
    pop_share = pop_per_group / pop_per_group.sum()

    sip_total = sip_df.groupby("group")["SIP"].sum().reindex(group_cols)
    sip_share = sip_total / sip_total.sum()

    desc = (sip_df.groupby("group")["SIP"]
            .describe(percentiles=[0.25, 0.5, 0.75])
            .rename(columns={"25%": "q1", "50%": "median", "75%": "q3"}))
    desc["iqr"] = desc["q3"] - desc["q1"]

    gini_by_group = sip_df.groupby("group")["SIP"].apply(gini)

    summary = pd.DataFrame({
        "label": [group_labels[g] for g in group_cols],
        "pop_share": pop_share.values,
        "sip_share": sip_share.values,
        "share_gap": (sip_share - pop_share).values,
        "median": desc.reindex(group_cols)["median"].values,
        "iqr": desc.reindex(group_cols)["iqr"].values,
        "gini": gini_by_group.reindex(group_cols).values
    }, index=group_cols)

    summary_path = os.path.join(out_dir, "sipseg_income_summary.csv")
    summary.to_csv(summary_path, encoding="utf-8-sig")
    print(f"✅ Saved: {summary_path}")

    # 控制台快速提示最受限群体（按 share_gap、median 升序）
    most_under = summary.sort_values(["share_gap", "median"], ascending=[True, True]).head(1)
    print("📉 Most constrained (by share_gap then median):")
    print(most_under[["label", "share_gap", "median", "gini"]])

    return summary


def plot_share_vs_pop(summary: pd.DataFrame, group_cols, group_labels: dict, out_dir: str):
    """SIP份额 vs 人口份额 对比条形图（可直接写进论文图版）"""
    labels = [group_labels[g] for g in group_cols]
    x = np.arange(len(group_cols))
    width = 0.36

    plt.figure(figsize=(9, 5.2))
    plt.bar(x - width/2, summary.loc[group_cols, "pop_share"].values, width, label="Population share")
    plt.bar(x + width/2, summary.loc[group_cols, "sip_share"].values, width, label="SIP share")
    plt.xticks(x, labels, rotation=0)
    plt.ylabel("Share")
    plt.title("Population vs SIP shares by income group")
    plt.legend()
    plt.tight_layout()
    p = os.path.join(out_dir, "sipseg_income_share_vs_pop.png")
    plt.savefig(p, dpi=180)
    plt.close()
    print(f"✅ Saved: {p}")


def main():
    print("=== SIPSEG（收入）— Farber 2015 无阻抗函数 | PyCharm 直跑版 ===")
    print(">> 读取 OD 矩阵 ...")
    od = load_od(PATH_OD)
    if MAX_ZONE is not None:
        od = od[(od["origin"] <= MAX_ZONE) & (od["dest"] <= MAX_ZONE)].copy()
        print(f"   已筛选 <= {MAX_ZONE} 的 OD：{len(od):,} 行")

    print(">> 读取 Tabela 05（收入） ...")
    renda_prop = load_income_table(PATH_RENDA, group_cols=GROUP_COLS)

    print(">> 计算 SIPSEG（收入组） ...")
    sip_df = compute_sipseg_income(od, renda_prop, GROUP_COLS)

    ensure_dir(OUT_DIR)
    save_csv(sip_df, OUT_DIR, "sipseg_income_by_origin.csv")

    print(">> 绘制箱线图 / 小提琴图 ...")
    plot_box_violin(sip_df, GROUP_LABELS, OUT_DIR)

    print(">> 绘制 Lorenz 曲线 + Gini ...")
    plot_lorenz_gini(sip_df, GROUP_LABELS, OUT_DIR)

    print(">> 生成“受限程度”总结表 ...")
    summary = compute_summary_tables(PATH_RENDA, sip_df, GROUP_COLS, GROUP_LABELS, OUT_DIR)

    print(">> 绘制 SIP份额 vs 人口份额 对比图 ...")
    plot_share_vs_pop(summary, GROUP_COLS, GROUP_LABELS, OUT_DIR)

    print("🎉 全部完成。输出目录：", OUT_DIR)


if __name__ == "__main__":
    main()
