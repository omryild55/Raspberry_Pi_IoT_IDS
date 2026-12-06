import gc
import json
import math
import os
import random
import time
from collections import Counter
from typing import Dict, List

import numpy as np

ANA_KLASOR = os.path.dirname(os.path.abspath(__file__))
DEV_CSV_YOLU = os.path.join(ANA_KLASOR, "DEV_Veri_Seti.csv")
TEST_100K_YOLU = os.path.join(ANA_KLASOR, "test_100k_oransal.csv")
ARTIFACTS_DIR = os.path.join(ANA_KLASOR, "artifacts")

TEST_HEDEF = 100_000
VAL_HEDEF = 100_000
TRAIN_PROP_BASE = 1_800_000
TRAIN_CLASS_FLOOR = 30_000
CHUNK_BYTES = 32 * 1024 * 1024
RANDOM_SEED = 42


def _hamilton_quotas(counts: List[int], total_target: int, class_names: List[str]) -> List[int]:
    """Allocate exact integer quotas summing to total_target via Largest Remainder method."""
    total_count = sum(counts)
    exact = [(total_target * c) / total_count for c in counts]
    base = [int(math.floor(x)) for x in exact]
    remainder = total_target - sum(base)
    if remainder > 0:
        order = sorted(
            range(len(counts)),
            key=lambda i: (exact[i] - base[i], counts[i], class_names[i]),
            reverse=True,
        )
        for i in order[:remainder]:
            base[i] += 1
    return base


def main() -> None:
    if not os.path.exists(DEV_CSV_YOLU):
        raise FileNotFoundError(f"DEV_Veri_Seti.csv bulunamadi: {DEV_CSV_YOLU}")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    t_start = time.time()

    print("=" * 72, flush=True)
    print("ADIM 1: DEV_Veri_Seti.csv -> 100K Oransal Test + Train/Val Olusturma", flush=True)
    print("=" * 72, flush=True)

    # --- PASS 1: Exact valid row counts per class (inlined hot loop) ---
    t_p1 = time.time()
    counts_bytes: Counter = Counter()
    total_lines_seen = 0
    skipped_corrupt = 0

    gc.disable()
    try:
        with open(DEV_CSV_YOLU, "rb") as f:
            header_bytes = f.readline().rstrip(b"\r\n")
            buf = b""
            while True:
                chunk = f.read(CHUNK_BYTES)
                if not chunk:
                    lines = [buf] if buf else []
                else:
                    data = buf + chunk
                    lines = data.split(b"\n")
                    buf = lines.pop()

                for raw_line in lines:
                    clean = raw_line.rstrip(b"\r")
                    if not clean:
                        continue
                    total_lines_seen += 1
                    if clean.startswith(b"Header_Length,") or clean.count(b",") != 39:
                        skipped_corrupt += 1
                        continue
                    last_comma = clean.rfind(b",")
                    feat_b = clean[:last_comma]
                    label_b = clean[last_comma + 1 :].strip()
                    if (
                        not label_b
                        or b",," in feat_b
                        or feat_b.startswith(b",")
                        or feat_b.endswith(b",")
                        or b"n" in feat_b
                        or b"N" in feat_b
                        or b"i" in feat_b
                        or b"I" in feat_b
                    ):
                        skipped_corrupt += 1
                        continue
                    counts_bytes[label_b] += 1

                if not chunk:
                    break
    finally:
        gc.enable()

    header_str = header_bytes.decode("utf-8")
    feature_names = header_str.split(",")[:-1]
    if len(feature_names) != 39 or header_str.split(",")[-1] != "Label":
        raise ValueError(f"Beklenmeyen CSV basligi: {header_str}")

    class_names = sorted(k.decode("utf-8") for k in counts_bytes.keys())
    num_classes = len(class_names)
    class_to_idx: Dict[bytes, int] = {name.encode("utf-8"): idx for idx, name in enumerate(class_names)}
    dev_counts = [counts_bytes[name.encode("utf-8")] for name in class_names]
    total_valid = sum(dev_counts)

    print(
        f"[Pass 1] Tamamlandi ({time.time() - t_p1:.2f} sn) | "
        f"Gecerli satir: {total_valid:,} | Atlanan bozuk/bos etiket: {skipped_corrupt:,} | "
        f"Sinif sayisi: {num_classes}",
        flush=True,
    )

    if num_classes != 34:
        raise ValueError(f"Beklenen 34 sinif yerine {num_classes} sinif bulundu: {class_names}")

    # --- QUOTAS ---
    test_quotas = _hamilton_quotas(dev_counts, TEST_HEDEF, class_names)
    val_quotas = _hamilton_quotas(dev_counts, VAL_HEDEF, class_names)

    train_quotas: List[int] = []
    for i, n_c in enumerate(dev_counts):
        rem_c = n_c - test_quotas[i] - val_quotas[i]
        if rem_c <= 0:
            raise ValueError(f"Sinif {class_names[i]} icin egitim satiri kalmadi!")
        prop_c = int(round((TRAIN_PROP_BASE * n_c) / total_valid))
        train_quotas.append(min(rem_c, max(prop_c, TRAIN_CLASS_FLOOR)))

    total_test = sum(test_quotas)
    total_val = sum(val_quotas)
    total_train = sum(train_quotas)

    print(
        f"[Kotalar] Test={total_test:,} | Val={total_val:,} | Train={total_train:,} "
        f"(Toplam secilen: {total_test + total_val + total_train:,} / {total_valid:,})",
        flush=True,
    )

    # --- PASS 2: Generalized Knuth Algorithm S (exact disjoint without replacement) ---
    t_p2 = time.time()
    rng_py = random.Random(RANDOM_SEED)
    randrange = rng_py.randrange

    rem_avail = dev_counts[:]
    rem_test = test_quotas[:]
    rem_val = val_quotas[:]
    rem_train = train_quotas[:]
    rem_needed = [rem_test[i] + rem_val[i] + rem_train[i] for i in range(num_classes)]

    test_lines: List[bytes] = []
    X_val = np.empty((total_val, 39), dtype=np.float32)
    y_val = np.empty((total_val,), dtype=np.int32)
    X_train = np.empty((total_train, 39), dtype=np.float32)
    y_train = np.empty((total_train,), dtype=np.int32)

    val_pos = 0
    train_pos = 0
    nan_parse_skipped = 0
    processed_valid = 0
    next_log_at = 10_000_000

    gc.disable()
    try:
        with open(DEV_CSV_YOLU, "rb") as f:
            _ = f.readline()
            buf = b""
            while True:
                chunk = f.read(CHUNK_BYTES)
                if not chunk:
                    lines = [buf] if buf else []
                else:
                    data = buf + chunk
                    lines = data.split(b"\n")
                    buf = lines.pop()

                for raw_line in lines:
                    clean = raw_line.rstrip(b"\r")
                    if not clean or clean.startswith(b"Header_Length,") or clean.count(b",") != 39:
                        continue
                    last_comma = clean.rfind(b",")
                    feat_b = clean[:last_comma]
                    label_b = clean[last_comma + 1 :].strip()
                    if (
                        not label_b
                        or b",," in feat_b
                        or feat_b.startswith(b",")
                        or feat_b.endswith(b",")
                        or b"n" in feat_b
                        or b"N" in feat_b
                        or b"i" in feat_b
                        or b"I" in feat_b
                    ):
                        continue

                    processed_valid += 1
                    c = class_to_idx[label_b]
                    avail = rem_avail[c]
                    rem_avail[c] = avail - 1

                    needed = rem_needed[c]
                    if needed <= 0:
                        continue

                    u = randrange(avail)
                    if u >= needed:
                        continue

                    rt = rem_test[c]
                    if u < rt:
                        test_lines.append(clean)
                        rem_test[c] = rt - 1
                        rem_needed[c] = needed - 1
                    elif u < rt + rem_val[c]:
                        arr = np.fromiter((float(x) for x in feat_b.split(b",")), dtype=np.float32, count=39)
                        if not np.all(np.isfinite(arr)):
                            nan_parse_skipped += 1
                        X_val[val_pos] = arr
                        y_val[val_pos] = c
                        val_pos += 1
                        rem_val[c] -= 1
                        rem_needed[c] = needed - 1
                    else:
                        arr = np.fromiter((float(x) for x in feat_b.split(b",")), dtype=np.float32, count=39)
                        if not np.all(np.isfinite(arr)):
                            nan_parse_skipped += 1
                        X_train[train_pos] = arr
                        y_train[train_pos] = c
                        train_pos += 1
                        rem_train[c] -= 1
                        rem_needed[c] = needed - 1

                if processed_valid >= next_log_at:
                    print(
                        f"  [Pass 2 ilerleme] {processed_valid:,} / {total_valid:,} ({time.time() - t_p2:.1f} sn)",
                        flush=True,
                    )
                    next_log_at += 10_000_000

                if not chunk:
                    break
    finally:
        gc.enable()

    print(
        f"[Pass 2] Tamamlandi ({time.time() - t_p2:.2f} sn) | "
        f"Test={len(test_lines):,} | Val={val_pos:,} | Train={train_pos:,} | NonFinite={nan_parse_skipped}",
        flush=True,
    )

    if len(test_lines) != TEST_HEDEF or val_pos != VAL_HEDEF or train_pos != total_train:
        raise RuntimeError(
            f"Ornekleme sayilari uyusmuyor: test={len(test_lines)}, val={val_pos}, train={train_pos}"
        )
    if nan_parse_skipped > 0:
        raise RuntimeError(f"Beklenmeyen non-finite deger tespit edildi: {nan_parse_skipped}")

    # Deterministic shuffling
    rng_np = np.random.default_rng(RANDOM_SEED)

    test_perm = rng_np.permutation(len(test_lines))
    with open(TEST_100K_YOLU, "wb") as f_out:
        f_out.write(header_bytes + b"\n")
        for idx in test_perm:
            f_out.write(test_lines[int(idx)] + b"\n")

    val_perm = rng_np.permutation(total_val)
    X_val = X_val[val_perm]
    y_val = y_val[val_perm]

    train_perm = rng_np.permutation(total_train)
    X_train = X_train[train_perm]
    y_train = y_train[train_perm]

    np.save(os.path.join(ARTIFACTS_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(ARTIFACTS_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(ARTIFACTS_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(ARTIFACTS_DIR, "y_train.npy"), y_train)

    classes_payload = {
        "classes": class_names,
        "feature_names": feature_names,
        "benign_index": class_names.index("BENIGN"),
    }
    with open(os.path.join(ARTIFACTS_DIR, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(classes_payload, f, ensure_ascii=False, indent=2)

    class_report = []
    max_pct_diff = 0.0
    for i, name in enumerate(class_names):
        dev_pct = (dev_counts[i] / total_valid) * 100.0
        test_pct = (test_quotas[i] / total_test) * 100.0
        diff = abs(test_pct - dev_pct)
        if diff > max_pct_diff:
            max_pct_diff = diff
        class_report.append(
            {
                "index": i,
                "class_name": name,
                "dev_count": dev_counts[i],
                "dev_pct": round(dev_pct, 6),
                "test_count": test_quotas[i],
                "test_pct": round(test_pct, 6),
                "pct_diff": round(diff, 6),
                "val_count": val_quotas[i],
                "train_count": train_quotas[i],
            }
        )

    dist_report = {
        "source_file": "DEV_Veri_Seti.csv",
        "test_file": "test_100k_oransal.csv",
        "total_lines_scanned": total_lines_seen,
        "total_dev_rows": total_valid,
        "skipped_corrupt_rows": skipped_corrupt,
        "num_classes": num_classes,
        "test_total": total_test,
        "val_total": total_val,
        "train_total": total_train,
        "max_pct_diff": round(max_pct_diff, 6),
        "seed": RANDOM_SEED,
        "classes": sorted(class_report, key=lambda x: x["dev_count"], reverse=True),
    }
    with open(os.path.join(ARTIFACTS_DIR, "veri_dagilim_raporu.json"), "w", encoding="utf-8") as f:
        json.dump(dist_report, f, ensure_ascii=False, indent=2)

    print("-" * 72, flush=True)
    print(f"test_100k_oransal.csv yazildi ({os.path.getsize(TEST_100K_YOLU) / (1024*1024):.2f} MB)", flush=True)
    print(f"Maksimum oransal sapma (DEV vs 100K): {max_pct_diff:.6f}%", flush=True)
    print(f"Toplam sure: {time.time() - t_start:.2f} sn", flush=True)


if __name__ == "__main__":
    main()
