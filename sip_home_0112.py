# -*- coding: utf-8 -*-
import os
import math
import numpy as np
import pandas as pd

# ========= 你的参数 =========
# PATH_OD  = r"D:\0UCL\004\result\0903\transit_walk.csv"          # 区->区，含 Pij 或 trips
# PATH_Z2G = r"D:\0UCL\004\result\0903\new_zone2grid.csv"   # 区->格，对应 t_jk (travel_time)
# PATH_G2Z = r"D:\0UCL\004\result\0903\new_grid2zone.csv"   # 格->区，对应 t_ki (travel_time)
PATH_OD  = r"D:\0UCL\004_new\result\Pop\transit_walk.csv"          # 区->区，含 Pij 或 trips
PATH_Z2G = r"D:\0UCL\004_new2\result\sip_60\new_zone2grid.csv"   # 区->格，对应 t_jk (travel_time)
PATH_G2Z = r"D:\0UCL\004_new2\result\sip_60\new_grid2zone.csv"   # 格->区，对应 t_ki (travel_time)

BUDGET_MIN = 120     # 硬阈值 b（分钟，ExactDiscrete 将以“分钟”为离散单位）
CELL_AREA  = 6.25   # 每个格子的面积 (km²)

# 输出
OUT_GLOBAL = r"D:\0UCL\004_new2\result\sip_120\sip_result.csv"
OUT_DIR    = os.path.dirname(OUT_GLOBAL) or "."

# 计算设置
USE_MONTE_CARLO = True         # True=Monte Carlo, False=ExactDiscrete
N_SAMPLES       = 10_000_000
RANDOM_SEED     = 0
GRID_CHUNK      = 64           # Monte Carlo 时每批处理多少个 grid



# ========= 工具函数 =========
def _ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def _read_inputs():
    # ====== 读 OD ======
    od = pd.read_csv(PATH_OD)
    col_from = 'from_id' if 'from_id' in od.columns else ('from' if 'from' in od.columns else None)
    col_to   = 'to_id'   if 'to_id'   in od.columns else ('to'   if 'to'   in od.columns else None)
    if col_from is None or col_to is None:
        raise ValueError("transit_walk.csv 需要列: from_id/to_id（或 from/to）")

    od = od.rename(columns={col_from:'from_id', col_to:'to_id'})
    n0 = len(od)

    if 'Pij' in od.columns:
        before = len(od)
        od = od[pd.notna(od['Pij']) & (od['Pij'] > 0)]
        after = len(od)
        print(f"[OD] drop zero/NaN Pij: {before-after} rows removed; kept {after}/{n0}.")
        s = od['Pij'].sum()
        od['Pij'] = od['Pij'] / s
    elif 'trips' in od.columns:
        before = len(od)
        od = od[pd.notna(od['trips']) & (od['trips'] > 0)]
        after = len(od)
        print(f"[OD] drop zero/NaN trips: {before-after} rows removed; kept {after}/{n0}.")
        s = od['trips'].sum()
        od['Pij'] = od['trips'] / s
        od = od.drop(columns=['trips'])
    else:
        raise ValueError("transit_walk.csv 需要列 Pij 或 trips（至少其一）")

    # ====== z2g ======
    z2g = pd.read_csv(PATH_Z2G)
    z2g = z2g.rename(columns={'from_id':'zone', 'to_id':'grid', 'travel_time':'t_zg'})
    before = len(z2g)
    z2g = z2g[pd.notna(z2g['t_zg']) & (z2g['t_zg'] >= 0)]
    print(f"[z2g] drop NaN/negative: {before-len(z2g)} removed; kept {len(z2g)}.")
    z2g['t_zg'] = z2g['t_zg'].astype('float32')

    # ====== g2z ======
    g2z = pd.read_csv(PATH_G2Z)
    g2z = g2z.rename(columns={'from_id':'grid', 'to_id':'zone', 'travel_time':'t_gz'})
    before = len(g2z)
    g2z = g2z[pd.notna(g2z['t_gz']) & (g2z['t_gz'] >= 0)]
    print(f"[g2z] drop NaN/negative: {before-len(g2z)} removed; kept {len(g2z)}.")
    g2z['t_gz'] = g2z['t_gz'].astype('float32')

    return od[['from_id','to_id','Pij']], z2g[['zone','grid','t_zg']], g2z[['grid','zone','t_gz']]

def _build_indices(od, z2g, g2z):
    zones = np.sort(np.unique(np.concatenate([
        od['from_id'].unique(), od['to_id'].unique(),
        z2g['zone'].unique(), g2z['zone'].unique()
    ])))
    grids = np.sort(np.unique(np.concatenate([z2g['grid'].unique(), g2z['grid'].unique()])))
    z_index = {z:i for i,z in enumerate(zones)}
    g_index = {g:i for i,g in enumerate(grids)}
    return zones, grids, z_index, g_index

def _build_time_mats(z2g, g2z, zones, grids, z_index, g_index):
    Z = len(zones); G = len(grids)
    T_zg = np.full((Z, G), np.inf, dtype=np.float32)
    T_gz = np.full((G, Z), np.inf, dtype=np.float32)
    for row in z2g.itertuples(index=False):
        T_zg[z_index[row.zone], g_index[row.grid]] = float(row.t_zg)
    for row in g2z.itertuples(index=False):
        T_gz[g_index[row.grid], z_index[row.zone]] = float(row.t_gz)
    return T_zg, T_gz

def _build_P_pairs(od, z_index):
    df = od.assign(
        j_idx = od['from_id'].map(z_index),
        i_idx = od['to_id'].map(z_index)
    ).dropna(subset=['j_idx','i_idx']).astype({'j_idx':int,'i_idx':int})
    weights = df['Pij'].to_numpy(dtype=np.float64)
    weights = weights / weights.sum()
    cdf = np.cumsum(weights)
    return df[['j_idx','i_idx']].to_numpy(dtype=int), weights, cdf, df

def _marginals_from_weights(df_weights, zones, z_index):
    p_orig = np.zeros(len(zones)); p_dest = np.zeros(len(zones))
    for row in df_weights.itertuples(index=False):
        j = z_index[row.from_id]; i = z_index[row.to_id]; w = float(row.Pij)
        p_orig[j] += w; p_dest[i] += w
    p_orig /= p_orig.sum(); p_dest /= p_dest.sum()
    return p_orig, p_dest

def _sample_pairs(pairs_ji, cdf, n, rng):
    u = rng.random(size=n)
    idx = np.searchsorted(cdf, u, side="right")
    sel = pairs_ji[idx]
    return sel[:,0], sel[:,1]

# ========= Monte Carlo =========
def sip_monte_carlo_fast(T_zg, T_gz, zones, grids, pairs_ji, cdf,
                         n_samples=100_000, seed=0, b_minutes=60.0, cell_area=1.0,
                         grid_chunk=64):
    rng = np.random.default_rng(seed)
    js, is_ = _sample_pairs(pairs_ji, cdf, n_samples, rng)
    rs, qs  = _sample_pairs(pairs_ji, cdf, n_samples, rng)
    Z, G, B = len(zones), len(grids), float(b_minutes)
    total_sum = 0.0
    per_grid_sum = np.zeros(G); per_home_sum = np.zeros(Z)
    T_zg_js = T_zg[js, :]; T_zg_rs = T_zg[rs, :]
    for a0 in range(0, G, grid_chunk):
        a1 = min(a0+grid_chunk, G)
        tjk = T_zg_js[:, a0:a1]; trk = T_zg_rs[:, a0:a1]
        T_gz_chunk = T_gz[a0:a1, :]
        tki = T_gz_chunk[:, is_].T; tkq = T_gz_chunk[:, qs].T
        ok = np.maximum(0.0, B - np.maximum(tjk, trk))
        dk = np.maximum(0.0, np.minimum(B - tki, B - tkq))
        ak = np.maximum(0.0, ok + dk - B)
        mask = np.isfinite(tjk)&np.isfinite(trk)&np.isfinite(tki)&np.isfinite(tkq)
        ak *= mask
        s_by_grid = ak.sum(axis=0)
        per_grid_sum[a0:a1] += s_by_grid
        total_sum += s_by_grid.sum()
        s_by_sample = ak.sum(axis=1)
        per_home_sum += np.bincount(is_, weights=s_by_sample, minlength=Z)
    total_sip = (total_sum/n_samples)*cell_area
    per_grid  = (per_grid_sum/n_samples)*cell_area
    per_home  = (per_home_sum/n_samples)*cell_area
    df_global = pd.DataFrame([{"mode":"transit+walk","b_minutes":B,"cell_area_km2":cell_area,
                               "method":"MonteCarlo","samples":n_samples,"sip_total":float(total_sip)}])
    df_grid = pd.DataFrame({"grid_id":grids,"sip_grid":per_grid})
    df_grid["share"] = df_grid.sip_grid/df_grid.sip_grid.sum() if df_grid.sip_grid.sum()>0 else 0
    df_home = pd.DataFrame({"home_zone":zones,"sip_home":per_home})
    df_home["share"] = df_home.sip_home/df_home.sip_home.sum() if df_home.sip_home.sum()>0 else 0
    return df_global, df_grid, df_home

# ========= ExactDiscrete =========
def _hist_times_weighted(times, weights, B):
    """
    times: (Z,) 実数或 inf/NaN；weights: (Z,) 非负且和为1
    返回：hist_T[0..B], tail_gtB（>B 的权重）
    关键点：先 isfinite，再 floor/astype，避免 NaN/inf cast 溢出。
    """
    times = np.asarray(times, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    mask = np.isfinite(times) & np.isfinite(weights) & (weights >= 0)
    if not mask.any():
        # 全部不可用：返回全零
        return np.zeros(B+1, dtype=np.float64), 0.0

    t_sel = np.floor(times[mask]).astype(np.int64, copy=False)
    w_sel = weights[mask]

    hist = np.zeros(B+1, dtype=np.float64)
    tail = 0.0

    # 只计入 t>=0 的（负值视为异常，忽略）
    nonneg = t_sel >= 0
    if nonneg.any():
        t_nn = t_sel[nonneg]
        w_nn = w_sel[nonneg]

        # <=B 的进直方图；>B 的进 tail
        in_range = t_nn <= B
        if in_range.any():
            # 这里用 bincount 更快
            counts = np.bincount(t_nn[in_range], weights=w_nn[in_range], minlength=B+1)
            hist[:len(counts)] += counts

        if (~in_range).any():
            tail += float(w_nn[~in_range].sum())

    # 归一到 (hist.sum()+tail)==1（以防浮点累计误差）
    s = hist.sum() + tail
    if s > 0:
        hist /= s
        tail /= s

    return hist, tail


def sip_exact_discrete(T_zg, T_gz, zones, grids, p_orig, p_dest,
                       b_minutes=60, cell_area=1.0):
    B=int(round(b_minutes)); G=T_zg.shape[1]
    per_grid=np.zeros(G)
    fx=np.zeros(B+1); fU=np.zeros(B+1); fY=np.zeros(B+1)
    for k in range(G):
        hist_T,_=_hist_times_weighted(T_zg[:,k], p_orig, B)
        F=np.cumsum(hist_T); Pmax_le=F**2
        p_max=np.empty(B+1); p_max[0]=Pmax_le[0]; p_max[1:]=Pmax_le[1:]-Pmax_le[:-1]
        fx[:]=p_max[::-1]
        t_ki=T_gz[k,:]; u_i=np.maximum(0,B-np.floor(t_ki)).astype(int)
        fU[:]=0.0
        for ui,w in zip(u_i,p_dest):
            if not np.isfinite(ui): continue
            if ui<0: continue
            if ui>B: ui=B
            fU[ui]+=w
        if fU.sum()>0: fU/=fU.sum()
        GU=np.cumsum(fU); FY=1-(1-GU)**2
        fY[0]=FY[0]; fY[1:]=FY[1:]-FY[:-1]
        fS=np.convolve(fx,fY)
        s_idx=np.arange(B+1,2*B+1)
        contrib=((s_idx-B)*fS[B+1:]).sum()
        per_grid[k]=contrib*cell_area
    total=float(per_grid.sum())
    df_global=pd.DataFrame([{"mode":"transit+walk","b_minutes":B,
                              "cell_area_km2":cell_area,"method":"ExactDiscrete",
                              "sip_total":total}])
    df_grid=pd.DataFrame({"grid_id":grids,"sip_grid":per_grid})
    df_grid["share"]=df_grid.sip_grid/df_grid.sip_grid.sum() if df_grid.sip_grid.sum()>0 else 0
    return df_global, df_grid

# ========= 主流程 =========
def main():
    _ensure_dir(OUT_GLOBAL)
    print(">> 读取数据 ...")
    od, z2g, g2z = _read_inputs()
    print(">> 构建索引与时间矩阵 ...")
    zones, grids, z_index, g_index = _build_indices(od, z2g, g2z)
    T_zg, T_gz = _build_time_mats(z2g, g2z, zones, grids, z_index, g_index)
    print(">> 构建 P_ji 分布 ...")
    pairs_ji, weights, cdf, dfw = _build_P_pairs(od, z_index)
    p_orig, p_dest = _marginals_from_weights(dfw, zones, z_index)
    if USE_MONTE_CARLO:
        print(f">> Monte Carlo n={N_SAMPLES}, b={BUDGET_MIN} ...")
        df_global, df_grid, df_home = sip_monte_carlo_fast(
            T_zg,T_gz,zones,grids,pairs_ji,cdf,
            n_samples=N_SAMPLES,seed=RANDOM_SEED,
            b_minutes=BUDGET_MIN,cell_area=CELL_AREA,
            grid_chunk=GRID_CHUNK)
        df_global.to_csv(OUT_GLOBAL,index=False)
        df_grid.to_csv(os.path.join(OUT_DIR,"sip_by_grid.csv"),index=False)
        df_home.to_csv(os.path.join(OUT_DIR,"sip_by_home.csv"),index=False)
        print("✅ Monte Carlo 已完成")
        print(df_global)
    else:
        print(f">> ExactDiscrete b={BUDGET_MIN} ...")
        df_global, df_grid = sip_exact_discrete(
            T_zg,T_gz,zones,grids,p_orig,p_dest,
            b_minutes=BUDGET_MIN,cell_area=CELL_AREA)
        df_global.to_csv(OUT_GLOBAL,index=False)
        df_grid.to_csv(os.path.join(OUT_DIR,"sip_by_grid_exact.csv"),index=False)
        print("✅ ExactDiscrete 已完成")
        print(df_global)

if __name__=="__main__":
    main()
