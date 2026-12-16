from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

PALMPRINT_DIR = Path("dataset/PalmPrint")

PROTOCOLS = {
    "Protocol_4_6_Print_Cross_Type": {
        "description": "打印数据集跨攻击类型评估 (bend <-> flatten)",
        "real_trainval_ratio": 0.5,
        "real_split_ratio": 7/8,
        "train_spoof_type": "print_bend",
        "test_spoof_type": "print_flatten",
        "out_dir": "manifests/P6_bend_flatten"
    }
}

def parse_all_datasets() -> list[dict]:
    all_data = []

    if PALMPRINT_DIR.exists():
        for f in PALMPRINT_DIR.rglob("*"):
            if f.suffix.lower() in EXTS:
                parts = f.parts
                if len(parts) >= 4:
                    pid = parts[-3]
                    attack_folder = parts[-2].lower()

                    if attack_folder == "real":
                        attack_type = "real"
                        label = 0
                    elif attack_folder == "bend":
                        attack_type = "print_bend"
                        label = 1
                    elif attack_folder == "flatten":
                        attack_type = "print_flatten"
                        label = 1
                    else:
                        continue

                    all_data.append({
                        "image_path": str(f),
                        "id": f"PPrint_{pid}",
                        "attack_type": attack_type,
                        "label": label,
                        "dataset": "PalmPrint"
                    })

    return all_data

def generate_protocol(protocol_name: str, config: dict, database: list[dict]):
    print(f"\n" + "="*50)
    print(f"🚀 开始生成协议: {protocol_name}")
    print(f"📝 描述: {config.get('description', '')}")

    if "test_dataset" in config:
        generate_cross_dataset_protocol(protocol_name, config, database)
        return

    if protocol_name == "Protocol_OC_Cross_Domain":
        generate_oc_cross_domain_wrapper(protocol_name, config, database)
        return

    if "train_spoof_domain" in config and "test_spoof_domain" in config:
        generate_cross_domain_protocol(protocol_name, config, database)
        return
    if protocol_name == "Protocol_4_6_Print_Cross_Type":
        generate_print_cross_type_protocol(protocol_name, config, database)
        return
    real_ids_set = set(item["id"] for item in database if item["attack_type"] == "real")
    real_ids_list = sorted(list(real_ids_set))

    random.seed(2026)
    random.shuffle(real_ids_list)

    r_split = config["real_split"]
    num_real_ids = len(real_ids_list)
    r_train_end = int(num_real_ids * r_split[0])
    r_val_end = r_train_end + int(num_real_ids * r_split[1])

    train_ids = set(real_ids_list[:r_train_end])
    val_ids = set(real_ids_list[r_train_end:r_val_end])
    test_ids = set(real_ids_list[r_val_end:])

    train_data, val_data, test_data = [], [], []

    orphan_spoof_count = 0
    orphan_spoof_paths = []

    for item in database:
        pid = item["id"]
        atype = item["attack_type"]

        if atype == "real":
            if pid in train_ids:
                train_data.append(item)
            elif pid in val_ids:
                val_data.append(item)
            elif pid in test_ids:
                test_data.append(item)

        elif atype in config["spoof_attack_types"]:
            if pid in train_ids:
                continue

            elif pid in val_ids:
                val_data.append(item)

            elif pid in test_ids:
                test_data.append(item)

            else:
                orphan_spoof_count += 1
                orphan_spoof_paths.append(item["image_path"])
                if random.random() < config["spoof_val_ratio"]:
                    val_data.append(item)
                else:
                    test_data.append(item)

    random.seed(2026)
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    df_train = pd.DataFrame(train_data)
    df_val = pd.DataFrame(val_data)
    df_test = pd.DataFrame(test_data)

    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(out_dir / "train.csv", index=False)
    df_val.to_csv(out_dir / "val.csv", index=False)
    df_test.to_csv(out_dir / "test.csv", index=False)

    print(f"✅ 生成路径: {out_dir}/ [train.csv, val.csv, test.csv]")
    print(f"  - Train: {len(df_train)} 张 (Real: {len(df_train)}, Spoof: 0)")

    spoof_val_cnt = len(df_val[df_val['label'] == 1]) if not df_val.empty else 0
    print(f"  - Val  : {len(df_val)} 张 (Real: {len(df_val) - spoof_val_cnt}, Spoof: {spoof_val_cnt})")

    spoof_test_cnt = len(df_test[df_test['label'] == 1]) if not df_test.empty else 0
    print(f"  - Test : {len(df_test)} 张 (Real: {len(df_test) - spoof_test_cnt}, Spoof: {spoof_test_cnt})")

    print(f"  - 👻 无主游魂 (Orphan Spoof) 数据量: {orphan_spoof_count} 张")
    if orphan_spoof_count > 0:
        print("  - 前 5 张游魂图片路径展示:")
        for op in orphan_spoof_paths[:5]:
            print(f"      {op}")

def generate_cross_domain_protocol(protocol_name: str, config: dict, database: list[dict]):
    train_spoof_domain = config["train_spoof_domain"]
    test_spoof_domain = config["test_spoof_domain"]
    real_trainval_ratio = config.get("real_trainval_ratio", 0.5)
    real_split_ratio = config["real_split_ratio"]

    train_spoof_domains = [train_spoof_domain] if isinstance(train_spoof_domain, str) else list(train_spoof_domain)
    test_spoof_domains = [test_spoof_domain] if isinstance(test_spoof_domain, str) else list(test_spoof_domain)

    if set(train_spoof_domains) == set(test_spoof_domains):
        raise ValueError("train_spoof_domain 和 test_spoof_domain 不能相同")

    real_items: list[dict] = []
    train_spoof_items: list[dict] = []
    test_spoof_items: list[dict] = []

    for item in database:
        atype = item["attack_type"]

        if atype == "real":
            real_items.append(item)
        elif atype in train_spoof_domains:
            train_spoof_items.append(item)
        elif atype in test_spoof_domains:
            test_spoof_items.append(item)

    random.seed(2026)
    random.shuffle(real_items)

    real_trainval_end = int(len(real_items) * real_trainval_ratio)
    trainval_real = real_items[:real_trainval_end]
    test_real = real_items[real_trainval_end:]

    train_end = int(len(trainval_real) * real_split_ratio)
    train_real = trainval_real[:train_end]
    val_real = trainval_real[train_end:]

    random.seed(2026)
    random.shuffle(train_spoof_items)

    train_spoof_val_end = int(len(train_spoof_items) * (1 - real_split_ratio))
    val_spoof = train_spoof_items[:train_spoof_val_end]

    train_data: list[dict] = list(train_real)
    val_data: list[dict] = list(val_real) + list(val_spoof)
    test_data: list[dict] = list(test_real) + list(test_spoof_items)

    random.seed(2026)
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    df_train = pd.DataFrame(train_data)
    df_val = pd.DataFrame(val_data)
    df_test = pd.DataFrame(test_data)

    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(out_dir / "train.csv", index=False)
    df_val.to_csv(out_dir / "val.csv", index=False)
    df_test.to_csv(out_dir / "test.csv", index=False)

    train_spoof_cnt = len(df_train[df_train["label"] == 1]) if not df_train.empty else 0
    val_spoof_cnt = len(df_val[df_val["label"] == 1]) if not df_val.empty else 0
    test_spoof_cnt = len(df_test[df_test["label"] == 1]) if not df_test.empty else 0

    print(f"✅ 生成路径: {out_dir}/ [train.csv, val.csv, test.csv]")
    print(f"  - Train: {len(df_train)} 张 (Real: {len(df_train) - train_spoof_cnt}, Spoof: {train_spoof_cnt})")
    print(f"  - Val  : {len(df_val)} 张 (Real: {len(df_val) - val_spoof_cnt}, Spoof: {val_spoof_cnt})")
    print(f"  - Test : {len(df_test)} 张 (Real: {len(df_test) - test_spoof_cnt}, Spoof: {test_spoof_cnt})")

    if not train_real:
        print("⚠️ 警告：训练集真实样本为空，请检查 real_trainval_ratio 与 real_split_ratio。")

def generate_cross_dataset_protocol(protocol_name: str, config: dict, database: list[dict]):
    train_dataset = config["train_dataset"]
    test_dataset = config["test_dataset"]
    train_spoof_domain = config["train_spoof_domain"]
    test_spoof_domain = config["test_spoof_domain"]
    real_train_ratio = config.get("real_train_ratio", 0.8)
    val_spoof_ratio = config.get("val_spoof_ratio", 0.2)

    train_spoof_domains = [train_spoof_domain] if isinstance(train_spoof_domain, str) else list(train_spoof_domain)
    test_spoof_domains = [test_spoof_domain] if isinstance(test_spoof_domain, str) else list(test_spoof_domain)

    train_real: list[dict] = []
    train_spoof: list[dict] = []
    test_real: list[dict] = []
    test_spoof: list[dict] = []

    for item in database:
        atype = item["attack_type"]
        dataset = item.get("dataset", "")

        if dataset == train_dataset:
            if atype == "real":
                train_real.append(item)
            elif atype in train_spoof_domains:
                train_spoof.append(item)
        elif dataset == test_dataset:
            if atype == "real":
                test_real.append(item)
            elif atype in test_spoof_domains:
                test_spoof.append(item)

    random.seed(2026)
    random.shuffle(train_real)
    random.shuffle(train_spoof)

    train_real_end = int(len(train_real) * real_train_ratio)
    train_data = train_real[:train_real_end]
    val_real = train_real[train_real_end:]

    val_spoof_end = int(len(train_spoof) * val_spoof_ratio)
    val_spoof = train_spoof[:val_spoof_end]

    val_data = val_real + val_spoof
    test_data = test_real + test_spoof

    random.seed(2026)
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    df_train = pd.DataFrame(train_data)
    df_val = pd.DataFrame(val_data)
    df_test = pd.DataFrame(test_data)

    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(out_dir / "train.csv", index=False)
    df_val.to_csv(out_dir / "val.csv", index=False)
    df_test.to_csv(out_dir / "test.csv", index=False)

    train_spoof_cnt = len(df_train[df_train["label"] == 1]) if not df_train.empty else 0
    val_spoof_cnt = len(df_val[df_val["label"] == 1]) if not df_val.empty else 0
    test_spoof_cnt = len(df_test[df_test["label"] == 1]) if not df_test.empty else 0

    print(f"✅ 生成路径: {out_dir}/ [train.csv, val.csv, test.csv]")
    print(f"  - Train: {len(df_train)} 张 (Real: {len(df_train) - train_spoof_cnt}, Spoof: {train_spoof_cnt})")
    print(f"  - Val  : {len(df_val)} 张 (Real: {len(df_val) - val_spoof_cnt}, Spoof: {val_spoof_cnt})")
    print(f"  - Test : {len(df_test)} 张 (Real: {len(df_test) - test_spoof_cnt}, Spoof: {test_spoof_cnt})")

    if not train_data:
        print("⚠️ 警告：训练集为空，请检查 train_dataset 与 real_train_ratio。")

def generate_oc_cross_domain_wrapper(protocol_name: str, config: dict, database: list[dict]):
    print(f"\n" + "="*50)
    print(f"🚀 开始生成专属协议: {protocol_name}")
    print(f"📝 描述: {config.get('description', '')}")

    out_dir_base = Path(config["out_dir"])
    out_dir_base.mkdir(parents=True, exist_ok=True)

    real_items = [x for x in database if x["attack_type"] == "real" and x["dataset"] == "PalmRepaly"]
    spoof_items = {
        f"screen_f{i}": [x for x in database if x["attack_type"] == f"screen_f{i}" and x["dataset"] == "PalmRepaly"]
        for i in range(1, 6)
    }

    random.seed(2026)
    random.shuffle(real_items)
    num_real = len(real_items)

    r_train_end = int(num_real * (7/16))
    r_val_end = r_train_end + int(num_real * (1/16))

    train_real = real_items[:r_train_end]
    val_real = real_items[r_train_end:r_val_end]
    test_real = real_items[r_val_end:]

    for val_domain in [f"screen_f{i}" for i in range(1, 6)]:
        work_dir = out_dir_base / f"Model_Validated_on_{val_domain}"
        work_dir.mkdir(parents=True, exist_ok=True)

        val_spoof_pool = spoof_items[val_domain].copy()
        random.seed(2026)
        random.shuffle(val_spoof_pool)
        val_spoof = val_spoof_pool[:2000]

        df_train = pd.DataFrame(train_real)
        df_val = pd.DataFrame(val_real + val_spoof)

        df_train.sample(frac=1, random_state=2026).to_csv(work_dir / "train.csv", index=False)
        df_val.sample(frac=1, random_state=2026).to_csv(work_dir / "val.csv", index=False)

        print(f"✅ 生成子任务文件夹: {work_dir.name}")
        print(f"    Train 集 : {len(df_train)} 张 (全是真手，模型未见过任何异常)")
        print(f"    Val 集   : {len(df_val)} 张 (包含验证先验异常 {val_domain} 2000张)")

        for test_domain in [f"screen_f{i}" for i in range(1, 6)]:
            if test_domain == val_domain:
                cur_test_spoof = val_spoof_pool[2000:]
            else:
                cur_test_spoof = spoof_items[test_domain]

            df_test = pd.DataFrame(test_real + cur_test_spoof)
            df_test.sample(frac=1, random_state=2026).to_csv(work_dir / f"test_on_{test_domain}.csv", index=False)

def generate_print_cross_type_protocol(protocol_name: str, config: dict, database: list[dict]):

    print(f"\n" + "="*50)
    print(f"🚀 Print Cross-Type Protocol: {protocol_name}")

    real_items = [x for x in database if x["attack_type"] == "real" and x["dataset"] == "PalmPrint"]

    train_spoof_type = config["train_spoof_type"]
    test_spoof_type = config["test_spoof_type"]

    train_spoof_items = [x for x in database if x["attack_type"] == train_spoof_type]
    test_spoof_items = [x for x in database if x["attack_type"] == test_spoof_type]

    random.seed(2026)
    random.shuffle(real_items)

    real_half = int(len(real_items) * config["real_trainval_ratio"])
    real_trainval = real_items[:real_half]
    real_test = real_items[real_half:]

    random.shuffle(real_trainval)

    train_end = int(len(real_trainval) * config["real_split_ratio"])
    val_end = train_end + int(len(real_trainval) * (1 - config["real_split_ratio"]))

    train_real = real_trainval[:train_end]
    val_real = real_trainval[train_end:val_end]

    random.seed(2026)
    random.shuffle(train_spoof_items)
    random.shuffle(test_spoof_items)

    val_spoof = train_spoof_items[:int(0.2 * len(train_spoof_items))]
    train_spoof = train_spoof_items[int(0.2 * len(train_spoof_items)):]

    train_data = train_real
    val_data = val_real + val_spoof
    test_data = real_test + test_spoof_items

    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)

    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(train_data).to_csv(out_dir / "train.csv", index=False)
    pd.DataFrame(val_data).to_csv(out_dir / "val.csv", index=False)
    pd.DataFrame(test_data).to_csv(out_dir / "test.csv", index=False)

    print(f"Train: {len(train_data)}")
    print(f"Val  : {len(val_data)}")
    print(f"Test : {len(test_data)}")

    print("\n✔ Split detail:")
    print(f"Train real: {len(train_real)} | spoof: {len(train_spoof)}")
    print(f"Val   real: {len(val_real)} | spoof: {len(val_spoof)}")
    print(f"Test  real: {len(real_test)} | spoof: {len(test_spoof_items)}")

def main():
    print("开始全局扫描本地两个数据集的所有层级拓扑...")
    database = parse_all_datasets()

    if not database:
        print("❗ 严重错误：在 dataset/PalmPrint 和 dataset/PalmRepaly 均未发现图片！请核实目录名与存放位置。")
        return

    real_cnt = sum(1 for x in database if x['attack_type'] == 'real')
    spoof_cnt = len(database) - real_cnt
    print(f"扫描完毕！找到总记录 {len(database)} 条 (真手 Real: {real_cnt}, 假手 Spoof: {spoof_cnt})\n")

    for proto_name, config in PROTOCOLS.items():
        generate_protocol(proto_name, config, database)

if __name__ == "__main__":
    main()
