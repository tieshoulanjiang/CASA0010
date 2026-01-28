# od_matrix_to_long_pycharm.py
# 将“ZONA DE ORIGEM × ZONA DE DESTINO”矩阵式 Excel 转成长表 CSV（from_id,to_id,trips:int）
# 适合 PyCharm 直接运行，不用命令行参数。

import pandas as pd
import numpy as np


def _find_header_row(raw: pd.DataFrame) -> int:
    """自动定位目的地列头所在行"""
    for idx in range(min(20, len(raw))):
        row = pd.to_numeric(raw.iloc[idx, 1:], errors="coerce")
        nz = row.dropna()
        if len(nz) >= 2:
            first_two = nz.astype(float).values[:2]
            if int(first_two[0]) == 1 and int(first_two[1]) == 2:
                return idx
    return 1  # fallback


def _parse_dest_ids(raw: pd.DataFrame, header_idx: int):
    """解析目的地 ID"""
    dest_row = pd.to_numeric(raw.iloc[header_idx, 1:], errors="coerce")
    valid_mask = dest_row.notna()
    dest_ids = dest_row.loc[valid_mask].astype(float).astype(int)
    valid_cols_idx = 1 + np.where(valid_mask.values)[0]
    return dest_ids, valid_cols_idx


def _parse_block_as_int(values: pd.DataFrame) -> pd.DataFrame:
    """把 trips 区域解析为整数"""
    cleaned = values.copy()
    for c in cleaned.columns:
        cleaned[c] = (
            cleaned[c]
            .astype(str)
            .str.replace(r"[,\.\s \u00A0]", "", regex=True)  # 去掉千分位符、点、空格
            .replace({"": "0", "-": "0"})
        )
        cleaned[c] = pd.to_numeric(cleaned[c], errors="coerce").fillna(0).astype(int)
    return cleaned


def matrix_excel_to_long(df_raw: pd.DataFrame) -> pd.DataFrame:
    """核心转换函数：矩阵转长表"""
    header_idx = _find_header_row(df_raw)
    dest_ids, valid_cols_idx = _parse_dest_ids(df_raw, header_idx)

    data_block = df_raw.iloc[header_idx + 1:, :]
    origins = pd.to_numeric(data_block.iloc[:, 0], errors="coerce").astype("Int64")
    max_id = int(dest_ids.max()) if len(dest_ids) else 10**9
    valid_rows = origins.notna() & (origins >= 1) & (origins <= max_id)

    data_block = data_block.loc[valid_rows, :]
    origins = origins.loc[valid_rows].astype(int)

    trips_wide = data_block.iloc[:, list(valid_cols_idx)].copy()
    # trips_wide = _parse_block_as_int(trips_wide)
    trips_wide.columns = dest_ids.astype(int).astype(str).tolist()

    trips_wide = trips_wide.assign(from_id=origins.values)
    long_df = trips_wide.melt(id_vars="from_id", var_name="to_id", value_name="trips")
    long_df["to_id"] = long_df["to_id"].astype(int)

    # === 新增过滤规则：只保留 from_id 和 to_id ≤ 343 ===
    long_df = long_df[(long_df["from_id"] <= 343) & (long_df["to_id"] <= 343)]
    long_df = long_df[long_df["from_id"] != long_df["to_id"]]


    long_df = long_df.sort_values(["from_id", "to_id"]).reset_index(drop=True)
    return long_df


def main():
    # ===== 手动设置路径和表名 =====
    in_file = r"D:\0UCL\004\data\Site_190225_PesquisaOD2023\Site_190225\Tabelas_Site_OD2023_REV_190225.xlsx"         # 输入 Excel
    out_file = r"D:\0UCL\004_new\result\Pop\Tabela_30_long.csv"  # 输出 CSV
    sheet_name = "Tab30"  # 或 None 表示默认第一个工作表

    # ===== 读取并转换 =====
    raw = pd.read_excel(in_file, sheet_name=sheet_name, header=None, engine="openpyxl")
    df_long = matrix_excel_to_long(raw)

    # ===== 写出 =====
    df_long.to_csv(out_file, index=False, encoding="utf-8")
    print("✔ 转换完成，输出文件：", out_file)
    print("行数:", len(df_long), "| 唯一 from_id:", df_long["from_id"].nunique(),
          "| 唯一 to_id:", df_long["to_id"].nunique())
    print(df_long.head(10))


if __name__ == "__main__":
    main()
