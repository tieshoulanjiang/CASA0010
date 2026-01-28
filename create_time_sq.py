import r5py
from datetime import datetime, timedelta
import os
import geopandas as gpd
from zoneinfo import ZoneInfo
from functools import reduce
import pandas as pd

def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pass


def build_network(osm_file, gtfs_file):
    net = r5py.TransportNetwork(osm_file, [gtfs_file])
    return net
    pass


def load_points(file_path) -> gpd.GeoDataFrame:
    """读入任意矢量文件为 GeoDataFrame。如果无几何，尝试从 lon/lat 自动构造。"""
    gdf = gpd.read_file(file_path)
    if "geometry" not in gdf.columns or gdf.geometry.isna().all():
        # 若没有 geometry，尝试 lon/lat
        lon_candidates = [c for c in gdf.columns if c.lower() in ("lon", "lng", "longitude", "x")]
        lat_candidates = [c for c in gdf.columns if c.lower() in ("lat", "latitude", "y")]
        if lon_candidates and lat_candidates:
            lon_col, lat_col = lon_candidates[0], lat_candidates[0]
            gdf = gdf.copy()
            gdf["geometry"] = gpd.points_from_xy(gdf[lon_col], gdf[lat_col], crs="EPSG:4326")
        else:
            raise ValueError(f"{file_path} 缺少 geometry 且未找到 lon/lat 列。")
    return gdf
    pass


def ensure_gdf_points(gdf: gpd.GeoDataFrame, name: str) -> gpd.GeoDataFrame:
    """确保是点、EPSG:4326、有字符串 id 列，剔除空几何。若不是点则取质心。"""
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError(f"{name} 必须是 GeoDataFrame，而不是 {type(gdf)}")

    # 剔除空几何
    gdf = gdf[~gdf.geometry.is_empty & ~gdf.geometry.isna()].copy()

    # 坐标系统一
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)

    # 几何统一为点
    if not all(gdf.geometry.geom_type == "Point"):
        gdf = gdf.copy()
        gdf["geometry"] = gdf.geometry.centroid

    # id 列
    if "id" not in gdf.columns:
        print(f'{name}没有id属性')
        gdf["id"] = gdf.index.astype(str)
    else:
        gdf["id"] = gdf["id"].astype(str)

    # lon/lat 方便诊断
    gdf["lon"] = gdf.geometry.x
    gdf["lat"] = gdf.geometry.y
    return gdf


def snap_to_network_if_needed(network, gdf, label, out_dir) -> gpd.GeoDataFrame:
    """把点 snap 到最近的 R5 路网位置，并输出 snap 失败的点列表。"""
    gdf2 = gdf.copy()
    try:
        snapped_geom = network.snap_to_network(gdf2["geometry"])
        gdf2["geometry"] = snapped_geom

        failed_mask = gdf2.geometry.is_empty | gdf2.geometry.isna()
        if failed_mask.any():
            failed_points = gdf2.loc[failed_mask, ["id", "lon", "lat"]]
            fail_path = os.path.join(out_dir, f"{label}_snap_failed.csv")
            failed_points.to_csv(fail_path, index=False, encoding="utf-8-sig")
            print(f"  ⚠ {label} snap 失败 {failed_mask.sum()} 个点，已保存：{fail_path}")

        gdf2 = gdf2[~failed_mask].copy()
        print(f"  ✓ {label} 已 snap 到路网（保留 {len(gdf2)} 个点）")
        return gdf2
    except Exception as e:
        print(f"  ⚠ {label} snap_to_network 失败：{e}")
        return gdf  # 回退：用原始点（不建议长用）
    pass

def _run_ttm(network, origins, destinations, departure, label, cap,
             modes, walk_cap=0, bike_cap=0, drive_cap=0):
    """
    运行一套场景并返回 DataFrame（travel_time 列重命名为 tt_<label>）。
    cap/xxx_cap 均用 timedelta；0 表示禁用该模式上限（即不允许该模式时长）。
    """
    params = dict(
        transport_network=network,
        origins=origins,
        destinations=destinations,
        departure=departure,
        transport_modes=modes,
        snap_to_network=True,
        max_time=cap,
        max_time_walking=walk_cap,
        max_time_cycling=bike_cap,
        max_time_driving=drive_cap,
    )
    df = r5py.TravelTimeMatrix(**params)
    return df.rename(columns={"travel_time": f"tt_{label}"})


def _min_any_mode(dfs, time_budget):
    """
    将若干场景结果按 (from_id,to_id) 合并，取行内最小值，并记录来源场景。
    """
    merged = reduce(lambda l, r: pd.merge(l, r, on=["from_id", "to_id"], how="outer"), dfs)
    tt_cols = [c for c in merged.columns if c.startswith("tt_")]
    merged["travel_time"] = merged[tt_cols].min(axis=1, skipna=True)
    # 最优场景名（若全 NaN，则为 NaN）
    best_col = merged[tt_cols].idxmin(axis=1, skipna=True)
    merged["mode_best"] = best_col.str.replace("^tt_", "", regex=True)
    # 只保留预算内
    merged = merged.loc[merged["travel_time"] <= time_budget].copy()
    return merged


def time_matrix_computer(network, zones, grids, time_budget, departure, out_dir,
                         any_mode: bool = False, include_car: bool = True, include_bike: bool = True):
    """
    两次矩阵：zones→grids、grids→zones，并保存 CSV。
    any_mode=True 时：同时计算 [WALK+TRANSIT]、[CAR]、[BICYCLE] 三套场景并取最短时间。
    """
    print('time_matrix_computer：', f"{_now()}")
    os.makedirs(out_dir, exist_ok=True)
    cap = timedelta(minutes=int(time_budget))

    def _compute_and_save(origins, destinations, fname_prefix):
        if not any_mode:
            print('just WALK_TRANSIT ')
            # 单场景（与你原逻辑一致）：步行+公交；并收紧各模式上限避免超预算
            df = r5py.TravelTimeMatrix(
                transport_network=network,
                origins=origins,
                destinations=destinations,
                departure=departure,
                transport_modes=[r5py.TransportMode.WALK, r5py.TransportMode.TRANSIT],
                snap_to_network=True,
                max_time=cap,
                max_time_walking=cap,
                max_time_cycling=timedelta(0),
                max_time_driving=timedelta(0),
            )
            # 保险起见再筛一次
            if "travel_time" in df.columns:
                df = df.loc[df["travel_time"] <= time_budget].copy()
            out_csv = os.path.join(out_dir, f"{fname_prefix}.csv")
            print(f"  ➤ {fname_prefix} 样例：\n", df.head())
            df.to_csv(out_csv, index=False, encoding="utf-8-sig")
            print(f"  ✓ 已保存：{out_csv}")
            return df

        # any_mode=True：多场景取最优
        dfs = []
        # 场景1：步行 + 公交（也覆盖“纯步行直达”）
        print(f"=== WALK_TRANSIT === {_now()}")
        dfs.append(_run_ttm(
            network, origins, destinations, departure, "WALK_TRANSIT",
            cap=cap, modes=[r5py.TransportMode.WALK, r5py.TransportMode.TRANSIT],
            walk_cap=cap, bike_cap=timedelta(0), drive_cap=timedelta(0)
        ))
        # 场景2：驾车直达（可按需关闭 include_car）
        if include_car:
            print(f"=== CAR === {_now()}")
            dfs.append(_run_ttm(
                network, origins, destinations, departure, "CAR",
                cap=cap, modes=[r5py.TransportMode.CAR],
                walk_cap=timedelta(0), bike_cap=timedelta(0), drive_cap=cap
            ))
        # 场景3：骑行直达（可按需关闭 include_bike）
        if include_bike:
            print(f"=== BIKE === {_now()}")
            dfs.append(_run_ttm(
                network, origins, destinations, departure, "BIKE",
                cap=cap, modes=[r5py.TransportMode.BICYCLE],
                walk_cap=timedelta(0), bike_cap=cap, drive_cap=timedelta(0)
            ))

        merged = _min_any_mode(dfs, time_budget)
        out_csv = os.path.join(out_dir, f"{fname_prefix}.csv")  # 沿用原文件名，新增一列 mode_best
        print(f"  ➤ {fname_prefix}（ANY MODE 最短）样例：\n", merged.head())
        merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"  ✓ 已保存（含 mode_best）：{out_csv}")
        return merged

    print(f"=== 计算：工作地 → grid === {_now()}")
    _compute_and_save(zones, grids, "travel_times_wk")

    print(f"=== 计算：grid → 居住地 === {_now()}")
    _compute_and_save(grids, zones, "travel_times_kh")

# def time_matrix_computer(network, zones, grids, time_budget, departure, out_dir):
#     """两次矩阵：工作地→grid、grid→居住地，并保存 CSV。"""
#     print(f"=== 计算：工作地 → grid === {_now()}")
#     tt_wk = r5py.TravelTimeMatrix(
#         transport_network=network,
#         origins=zones,
#         destinations=grids,
#         departure=departure,
#         transport_modes=[r5py.TransportMode.WALK, r5py.TransportMode.TRANSIT],  # 交通方式
#         # transport_modes=[r5py.TransportMode.WALK],
#         max_time=timedelta(minutes=time_budget),
#         snap_to_network=True,
#     )
#     print("  ➤ 工作地→grid 样例：\n", tt_wk.head())
#     tt_wk.to_csv(os.path.join(out_dir, "travel_times_wk.csv"), index=False, encoding="utf-8-sig")
#
#     print(f"=== 计算：grid → 居住地 === {_now()}")
#     tt_kh = r5py.TravelTimeMatrix(
#         transport_network=network,
#         origins=grids,
#         destinations=zones,
#         departure=departure,
#         transport_modes=[r5py.TransportMode.WALK, r5py.TransportMode.TRANSIT],  # 交通方式
#         # transport_modes=[r5py.TransportMode.WALK],
#         max_time=timedelta(minutes=time_budget),
#         snap_to_network=True,
#     )
#     print("  ➤ grid→居住地 样例：\n", tt_kh.head())
#     tt_kh.to_csv(os.path.join(out_dir, "travel_times_kh.csv"), index=False, encoding="utf-8-sig")
#     pass


def main(out_dir, osm_file, gtfs_file, grid_file, zones_file, time_budget, departure, do_snap = False):
    print('开始：', f"{_now()}", time_budget)
    os.makedirs(out_dir, exist_ok=True)

    # 网络
    network = build_network(osm_file,gtfs_file)

    # 数据
    print('数据：', f"{_now()}")
    zones_raw = load_points(zones_file)
    grids_raw = load_points(grid_file)
    zones = ensure_gdf_points(zones_raw, "zones")
    grids = ensure_gdf_points(grids_raw, "grids")

    # 可选 snap
    if do_snap:
        print('snap：', f"{_now()}")
        zones = snap_to_network_if_needed(network, zones, "zones", out_dir)
        grids = snap_to_network_if_needed(network, grids, "grids", out_dir)


    time_matrix_computer(network,
                         zones,
                         grids,
                         time_budget,
                         departure,
                         out_dir)
    pass


if __name__ == '__main__':
    time_budget = 120
    out_dir = r"D:\0UCL\004_new2\result\sip_60"
    osm_file = r"D:\0UCL\004\data\OSM\SP_0808.osm.pbf"
    gtfs_file = r"D:\0UCL\004\data\SP_GTFS.zip"
    grid_file = r"D:\0UCL\004\data\grid\id_SP_grid_2.5km_centroid_point.shp"
    zones_file = r"D:\0UCL\004\data\shp\id_SPcity_centroid_point.shp"
    departure = datetime(2023, 11, 8, 17, 0,
                         tzinfo=ZoneInfo("America/Sao_Paulo"))
    main(out_dir, osm_file, gtfs_file, grid_file,
         zones_file, time_budget, departure,
         do_snap = True
         )