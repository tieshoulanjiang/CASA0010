

def merge_csv():
    import pandas as pd

    # 输入文件
    f1 = r"D:\0UCL\004_new\result\Pop/Tabela_24_long.csv"
    f2 = r"D:\0UCL\004_new\result\Pop/Tabela_27_long.csv"
    out_path = r"D:\0UCL\004_new\result\Pop/transit_walk.csv"

    # 读入两个长表
    df1 = pd.read_csv(f1)
    df2 = pd.read_csv(f2)

    # 确保字段一致
    assert set(["from_id", "to_id", "trips"]).issubset(df1.columns)
    assert set(["from_id", "to_id", "trips"]).issubset(df2.columns)

    # 合并并相加
    merged = pd.merge(df1, df2, on=["from_id", "to_id"], how="outer", suffixes=("_24", "_27"))
    merged["trips_24"] = merged["trips_24"].fillna(0)
    merged["trips_27"] = merged["trips_27"].fillna(0)
    merged["trips"] = merged["trips_24"] + merged["trips_27"]

    # 计算总和并归一化
    total_trips = merged["trips"].sum()
    merged["Pij"] = merged["trips"] / total_trips if total_trips > 0 else 0

    # 导出
    result = merged[["from_id", "to_id", "trips", "Pij"]]
    result.to_csv(out_path, index=False, encoding="utf-8")

    print("✔ 已输出:", out_path)
    print(result.head(10))

def new_grid_name():
    inpath = r'D:\0UCL\004_new2\result\sip_60\travel_times_kh.csv'
    import csv

    list1 = []
    with open(inpath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            list1.append(row)

    print(list1[0:2])
    new_list = []
    for i in list1:
        fromid = i['from_id']
        i["from_id"] = "grid_" + str(int(float(fromid)))
        new_list.append(i)

    with open(r'D:\0UCL\004_new2\result\sip_60\new_grid2zone.csv', "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(new_list[0].keys()))
        writer.writeheader()
        writer.writerows(new_list)

    inpath = r'D:\0UCL\004_new2\result\sip_60\travel_times_wk.csv'
    import csv

    list1 = []
    with open(inpath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            list1.append(row)

    print(list1[0:2])
    new_list = []
    for i in list1:
        fromid = i['to_id']
        i["to_id"] = "grid_" + str(int(float(fromid)))
        new_list.append(i)

    with open(r'D:\0UCL\004_new2\result\sip_60\new_zone2grid.csv', "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(new_list[0].keys()))
        writer.writeheader()
        writer.writerows(new_list)

    pass

if __name__ == "__main__":
    # merge_csv()
    new_grid_name()