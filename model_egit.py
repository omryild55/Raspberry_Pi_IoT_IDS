import os

os.environ.setdefault("KERAS_HOME", r"D:\ag_proje\.keras_tmp")

import json
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import psutil
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ANA_KLASOR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(ANA_KLASOR, "artifacts")
MODELS_DIR = os.path.join(ANA_KLASOR, "models")
TEST_100K_YOLU = os.path.join(ANA_KLASOR, "test_100k_oransal.csv")

SEED = 42
LOG10_EPS = 1e-7
CLIP_MIN = -15.0
CLIP_MAX = 15.0
TEMPER_ALPHA = 0.80
TRAIN_CAP_THRESHOLD = 35_000
TRAIN_MAJORITY_KEEP_FRAC = 0.50

LOG10_COL_NAMES = ["IAT"]
SIGNED_LOG1P_COL_NAMES = ["Rate", "Variance"]


def resolve_feature_indices(feature_names: List[str]) -> Tuple[List[int], List[int]]:
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    log10_cols = [name_to_idx[n] for n in LOG10_COL_NAMES]
    signed_log1p_cols = [name_to_idx[n] for n in SIGNED_LOG1P_COL_NAMES]
    if log10_cols != [36] or signed_log1p_cols != [3, 38]:
        raise ValueError(f"Beklenmeyen sutun indeksleri: log10={log10_cols}, log1p={signed_log1p_cols}")
    return log10_cols, signed_log1p_cols


def apply_nonlinear_transforms(
    X: np.ndarray,
    log10_cols: List[int],
    signed_log1p_cols: List[int],
) -> np.ndarray:
    out = np.array(X, dtype=np.float32, copy=True)
    for col in log10_cols:
        out[:, col] = np.log10(np.maximum(out[:, col], 0.0) + LOG10_EPS)
    for col in signed_log1p_cols:
        v = out[:, col]
        out[:, col] = np.sign(v) * np.log1p(np.abs(v))
    return out


def standardize_and_clip(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    out = (X - mean) / std
    np.clip(out, CLIP_MIN, CLIP_MAX, out=out)
    return out.astype(np.float32, copy=False)


def build_stratified_train_subset(
    X_full: np.ndarray,
    y_full: np.ndarray,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Keep 100% of rare classes (<= 35k rows) and 50% of majority classes (> 35k rows)
    so CPU training converges rapidly while preserving complete rare-class coverage.
    """
    rng = np.random.default_rng(SEED)
    selected_indices: List[np.ndarray] = []
    for c in range(num_classes):
        idxs = np.where(y_full == c)[0]
        if len(idxs) <= TRAIN_CAP_THRESHOLD:
            selected_indices.append(idxs)
        else:
            keep_n = int(round(len(idxs) * TRAIN_MAJORITY_KEEP_FRAC))
            chosen = rng.choice(idxs, size=keep_n, replace=False)
            selected_indices.append(chosen)

    all_idx = np.concatenate(selected_indices)
    rng.shuffle(all_idx)
    X_sub = np.array(X_full[all_idx], dtype=np.float32, copy=True)
    y_sub = np.array(y_full[all_idx], dtype=np.int32, copy=True)
    counts_used = np.bincount(y_sub, minlength=num_classes)
    return X_sub, y_sub, counts_used


def build_lightweight_cnn(num_features: int, num_classes: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(num_features, 1), name="flow_features")

    x = tf.keras.layers.Conv1D(32, 3, padding="same", use_bias=False, name="conv1")(inputs)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)

    x = tf.keras.layers.Conv1D(48, 3, padding="same", use_bias=False, name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)

    x = tf.keras.layers.MaxPooling1D(2, name="pool1")(x)

    x = tf.keras.layers.SeparableConv1D(64, 3, padding="same", use_bias=False, name="sepconv1")(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, name="bn3")(x)
    x = tf.keras.layers.ReLU(name="relu3")(x)

    x = tf.keras.layers.SeparableConv1D(64, 3, padding="same", use_bias=False, name="sepconv2")(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, name="bn4")(x)
    x = tf.keras.layers.ReLU(name="relu4")(x)

    x = tf.keras.layers.Conv1D(24, 1, padding="same", use_bias=False, name="proj_conv")(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, name="bn5")(x)
    x = tf.keras.layers.ReLU(name="relu5")(x)

    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(128, use_bias=False, name="dense_head")(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, name="bn6")(x)
    x = tf.keras.layers.ReLU(name="relu6")(x)
    x = tf.keras.layers.Dropout(0.10, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="Hafif_IoT_1D_CNN")


def compute_tempered_sample_weights(
    y_train: np.ndarray,
    counts_used: np.ndarray,
    class_names: List[str],
    dist_report: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, float]]:
    row_by_name = {r["class_name"]: r for r in dist_report["classes"]}
    total_dev = float(dist_report["total_dev_rows"])
    total_train_used = float(len(y_train))

    class_weights = np.ones(len(class_names), dtype=np.float64)
    class_weight_map: Dict[str, float] = {}
    for idx, cname in enumerate(class_names):
        r = row_by_name[cname]
        p_nat = r["dev_count"] / total_dev
        p_train = float(counts_used[idx]) / total_train_used
        w = (p_nat / p_train) ** TEMPER_ALPHA
        class_weights[idx] = w

    sample_weights = class_weights[y_train]
    mean_w = float(sample_weights.mean())
    class_weights = class_weights / mean_w
    sample_weights = (sample_weights / mean_w).astype(np.float32)

    for idx, cname in enumerate(class_names):
        class_weight_map[cname] = round(float(class_weights[idx]), 6)

    return sample_weights, class_weight_map


def _stratified_representative_samples(X_val_cnn: np.ndarray, y_val: np.ndarray, total_samples: int = 2000) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    num_classes = int(y_val.max()) + 1
    chosen: List[int] = []
    for c in range(num_classes):
        idxs = np.where(y_val == c)[0]
        if len(idxs) > 0:
            take = min(len(idxs), max(3, int(round(total_samples * (len(idxs) / len(y_val))))))
            sel = rng.choice(idxs, size=take, replace=False)
            chosen.extend(int(i) for i in sel)
    if len(chosen) < total_samples:
        remaining_pool = np.setdiff1d(np.arange(len(y_val)), np.array(chosen, dtype=np.int64))
        extra = rng.choice(remaining_pool, size=min(total_samples - len(chosen), len(remaining_pool)), replace=False)
        chosen.extend(int(i) for i in extra)
    chosen = chosen[:total_samples]
    rng.shuffle(chosen)
    return X_val_cnn[np.array(chosen, dtype=np.int64)]


def _tflite_predict(tflite_bytes_or_path: Any, X_cnn: np.ndarray) -> np.ndarray:
    if isinstance(tflite_bytes_or_path, (bytes, bytearray)):
        interp = tf.lite.Interpreter(model_content=bytes(tflite_bytes_or_path), num_threads=4)
    else:
        interp = tf.lite.Interpreter(model_path=str(tflite_bytes_or_path), num_threads=4)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    n = len(X_cnn)
    preds = np.empty(n, dtype=np.int32)

    can_batch = False
    probe_n = min(128, n)
    single_probe = np.empty(probe_n, dtype=np.int32)
    for i in range(probe_n):
        interp.set_tensor(inp["index"], X_cnn[i : i + 1])
        interp.invoke()
        single_probe[i] = int(np.argmax(interp.get_tensor(out["index"])[0]))

    try:
        batch_size = 256
        interp.resize_tensor_input(inp["index"], [probe_n, X_cnn.shape[1], 1])
        interp.allocate_tensors()
        inp_b = interp.get_input_details()[0]
        out_b = interp.get_output_details()[0]
        interp.set_tensor(inp_b["index"], X_cnn[:probe_n])
        interp.invoke()
        batch_probe = np.argmax(interp.get_tensor(out_b["index"]), axis=1).astype(np.int32)
        if np.array_equal(single_probe, batch_probe):
            can_batch = True
    except Exception:
        can_batch = False

    if can_batch:
        preds[:probe_n] = single_probe
        pos = probe_n
        while pos < n:
            end = min(n, pos + batch_size)
            cur_bs = end - pos
            interp.resize_tensor_input(inp["index"], [cur_bs, X_cnn.shape[1], 1])
            interp.allocate_tensors()
            inp_b = interp.get_input_details()[0]
            out_b = interp.get_output_details()[0]
            interp.set_tensor(inp_b["index"], X_cnn[pos:end])
            interp.invoke()
            preds[pos:end] = np.argmax(interp.get_tensor(out_b["index"]), axis=1).astype(np.int32)
            pos = end
        return preds

    if isinstance(tflite_bytes_or_path, (bytes, bytearray)):
        interp = tf.lite.Interpreter(model_content=bytes(tflite_bytes_or_path), num_threads=4)
    else:
        interp = tf.lite.Interpreter(model_path=str(tflite_bytes_or_path), num_threads=4)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    for i in range(n):
        interp.set_tensor(inp["index"], X_cnn[i : i + 1])
        interp.invoke()
        preds[i] = int(np.argmax(interp.get_tensor(out["index"])[0]))
    return preds


def _benchmark_single_sample_latency(
    model_path: str,
    X_cnn: np.ndarray,
    warmup: int = 200,
    num_samples: int = 5000,
) -> Dict[str, Any]:
    interp = tf.lite.Interpreter(model_path=model_path, num_threads=4)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    inp_idx = inp["index"]
    out_idx = out["index"]

    n = len(X_cnn)
    for i in range(warmup):
        interp.set_tensor(inp_idx, X_cnn[i % n : (i % n) + 1])
        interp.invoke()
        _ = interp.get_tensor(out_idx)

    proc = psutil.Process(os.getpid())
    psutil.cpu_percent(interval=None)
    latencies_ms = np.empty(num_samples, dtype=np.float64)

    t_wall0 = time.perf_counter()
    for i in range(num_samples):
        sample = X_cnn[i % n : (i % n) + 1]
        t0 = time.perf_counter()
        interp.set_tensor(inp_idx, sample)
        interp.invoke()
        _ = interp.get_tensor(out_idx)[0]
        t1 = time.perf_counter()
        latencies_ms[i] = (t1 - t0) * 1000.0
    t_wall1 = time.perf_counter()

    cpu_pct = float(psutil.cpu_percent(interval=None))
    pi_active_cpu_norm = min(100.0, max(15.0, cpu_pct * (psutil.cpu_count() or 4) / 4.0))
    est_watt = 2.7 + (pi_active_cpu_norm / 100.0) * 3.7

    avg_ms = float(latencies_ms.mean())
    wall_pps = num_samples / max(1e-9, t_wall1 - t_wall0)
    energy_uj_per_pkt = est_watt * (avg_ms / 1000.0) * 1e6
    energy_100k_joules = energy_uj_per_pkt * 100_000 / 1e6
    rss_mb = proc.memory_info().rss / (1024 * 1024)

    return {
        "samples_timed": num_samples,
        "min_ms": round(float(latencies_ms.min()), 4),
        "avg_ms": round(avg_ms, 4),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 4),
        "p90_ms": round(float(np.percentile(latencies_ms, 90)), 4),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 4),
        "max_ms": round(float(latencies_ms.max()), 4),
        "throughput_pps": round(wall_pps, 2),
        "est_pi4b_power_watt": round(est_watt, 2),
        "energy_per_packet_uj": round(energy_uj_per_pkt, 2),
        "energy_100k_joules": round(energy_100k_joules, 4),
        "benchmark_process_ram_mb": round(rss_mb, 1),
    }


def _compute_full_metrics(y_true: np.ndarray, y_pred: np.ndarray, benign_idx: int) -> Dict[str, Any]:
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    weighted_p = precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
    weighted_r = recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0

    true_attack = y_true != benign_idx
    pred_attack = y_pred != benign_idx

    tp = int(np.sum(true_attack & pred_attack))
    tn = int(np.sum((~true_attack) & (~pred_attack)))
    fp = int(np.sum((~true_attack) & pred_attack))
    fn = int(np.sum(true_attack & (~pred_attack)))
    subtype_err = int(np.sum(true_attack & pred_attack & (y_true != y_pred)))

    bin_acc = ((tp + tn) / len(y_true)) * 100.0
    bin_prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    bin_rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    bin_f1 = ((2 * tp) / (2 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) > 0 else 0.0
    bin_spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "binary_accuracy": round(float(bin_acc), 4),
        "binary_precision": round(float(bin_prec), 4),
        "binary_recall": round(float(bin_rec), 4),
        "binary_f1": round(float(bin_f1), 4),
        "specificity": round(float(bin_spec), 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "subtype_error": subtype_err,
    }


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    t_total0 = time.time()

    with open(os.path.join(ARTIFACTS_DIR, "classes.json"), "r", encoding="utf-8") as f:
        classes_meta = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "veri_dagilim_raporu.json"), "r", encoding="utf-8") as f:
        dist_report = json.load(f)

    class_names: List[str] = classes_meta["classes"]
    feature_names: List[str] = classes_meta["feature_names"]
    benign_idx: int = int(classes_meta["benign_index"])
    num_classes = len(class_names)
    log10_cols, signed_log1p_cols = resolve_feature_indices(feature_names)

    print("=" * 72, flush=True)
    print("ADIM 2: On Isleme, Fast 1D-CNN Egitimi ve Multi-Precision TFLite", flush=True)
    print("=" * 72, flush=True)

    X_train_full = np.load(os.path.join(ARTIFACTS_DIR, "X_train.npy"), mmap_mode="r")
    y_train_full = np.load(os.path.join(ARTIFACTS_DIR, "y_train.npy"), mmap_mode="r")
    X_train_raw, y_train, counts_used = build_stratified_train_subset(X_train_full, y_train_full, num_classes)
    del X_train_full, y_train_full

    X_val_raw = np.load(os.path.join(ARTIFACTS_DIR, "X_val.npy"))
    y_val = np.load(os.path.join(ARTIFACTS_DIR, "y_val.npy"))

    actual_train_rows = int(len(y_train))
    print(f"Yuklendi -> X_train (stratified): {X_train_raw.shape} | X_val: {X_val_raw.shape}", flush=True)

    # Leak-free preprocessing fitted ONLY on actual training subset
    X_train_t = apply_nonlinear_transforms(X_train_raw, log10_cols, signed_log1p_cols)
    del X_train_raw
    mean = X_train_t.mean(axis=0, dtype=np.float64)
    std = np.maximum(X_train_t.std(axis=0, dtype=np.float64), 1e-6)
    mean_f32 = mean.astype(np.float32)
    std_f32 = std.astype(np.float32)

    X_train_scaled = standardize_and_clip(X_train_t, mean_f32, std_f32)
    del X_train_t
    X_val_t = apply_nonlinear_transforms(X_val_raw, log10_cols, signed_log1p_cols)
    del X_val_raw
    X_val_scaled = standardize_and_clip(X_val_t, mean_f32, std_f32)
    del X_val_t

    X_train_cnn = np.expand_dims(X_train_scaled, axis=-1)
    X_val_cnn = np.expand_dims(X_val_scaled, axis=-1)

    sample_weights, class_weight_map = compute_tempered_sample_weights(
        y_train, counts_used, class_names, dist_report
    )

    model = build_lightweight_cnn(len(feature_names), num_classes)
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-3, clipnorm=1.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    keras_path = os.path.join(MODELS_DIR, "hafif_cnn_ids.keras")
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            keras_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    t_train0 = time.time()
    history = model.fit(
        X_train_cnn,
        y_train,
        sample_weight=sample_weights,
        validation_data=(X_val_cnn, y_val),
        epochs=14,
        batch_size=2048,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.time() - t_train0
    print(f"Egitim suresi: {train_seconds:.2f} sn", flush=True)

    del X_train_cnn, X_train_scaled, sample_weights

    best_model = tf.keras.models.load_model(keras_path)
    total_params = int(best_model.count_params())
    trainable_params = int(sum(int(np.prod(w.shape)) for w in best_model.trainable_weights))
    keras_size_bytes = os.path.getsize(keras_path)

    # --- TFLite Conversions ---
    fp32_path = os.path.join(MODELS_DIR, "hafif_cnn_fp32.tflite")
    fp16_path = os.path.join(MODELS_DIR, "hafif_cnn_fp16.tflite")
    int8_path = os.path.join(MODELS_DIR, "hafif_cnn_int8.tflite")

    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(best_model)
    fp32_bytes = conv_fp32.convert()
    with open(fp32_path, "wb") as f:
        f.write(fp32_bytes)

    conv_fp16 = tf.lite.TFLiteConverter.from_keras_model(best_model)
    conv_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_fp16.target_spec.supported_types = [tf.float16]
    fp16_bytes = conv_fp16.convert()
    with open(fp16_path, "wb") as f:
        f.write(fp16_bytes)

    conv_dyn = tf.lite.TFLiteConverter.from_keras_model(best_model)
    conv_dyn.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_dyn_bytes = conv_dyn.convert()

    rep_samples = _stratified_representative_samples(X_val_cnn, y_val, total_samples=2000)

    def rep_dataset():
        for i in range(len(rep_samples)):
            yield [rep_samples[i : i + 1]]

    int8_full_bytes = None
    int8_full_err = None
    try:
        conv_full = tf.lite.TFLiteConverter.from_keras_model(best_model)
        conv_full.optimizations = [tf.lite.Optimize.DEFAULT]
        conv_full.representative_dataset = rep_dataset
        conv_full.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        int8_full_bytes = conv_full.convert()
    except Exception as exc:
        int8_full_err = str(exc)

    val_slice_n = min(20_000, len(X_val_cnn))
    val_slice_y = y_val[:val_slice_n]
    val_fp32_acc = accuracy_score(val_slice_y, _tflite_predict(fp32_bytes, X_val_cnn[:val_slice_n])) * 100.0
    val_dyn_acc = accuracy_score(val_slice_y, _tflite_predict(int8_dyn_bytes, X_val_cnn[:val_slice_n])) * 100.0
    val_full_acc = None
    if int8_full_bytes is not None:
        try:
            val_full_acc = accuracy_score(val_slice_y, _tflite_predict(int8_full_bytes, X_val_cnn[:val_slice_n])) * 100.0
        except Exception as exc:
            int8_full_err = str(exc)
            int8_full_bytes = None

    if int8_full_bytes is not None and val_full_acc is not None and (val_fp32_acc - val_full_acc) <= 1.0:
        selected_int8_bytes = int8_full_bytes
        int8_quant_mode = "full_int8_rep"
    else:
        selected_int8_bytes = int8_dyn_bytes
        int8_quant_mode = "dynamic_range_int8"

    with open(int8_path, "wb") as f:
        f.write(selected_int8_bytes)

    print(
        f"[INT8 Secimi] Val20k FP32={val_fp32_acc:.2f}% | DynINT8={val_dyn_acc:.2f}% | "
        f"FullINT8={val_full_acc if val_full_acc is not None else 'N/A'} -> Secilen: {int8_quant_mode}",
        flush=True,
    )

    # --- FINAL HELD-OUT EVALUATION ON test_100k_oransal.csv ---
    print("-" * 72, flush=True)
    print("test_100k_oransal.csv uzerinde nihai degerlendirme baslatiliyor...", flush=True)
    df_test = pd.read_csv(TEST_100K_YOLU, low_memory=False)
    if len(df_test) != 100_000:
        raise RuntimeError(f"test_100k_oransal.csv beklenmedik satir sayisi: {len(df_test)}")

    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    y_test = df_test["Label"].astype(str).map(label_to_idx).to_numpy(dtype=np.int32)
    X_test_raw = df_test[feature_names].to_numpy(dtype=np.float32)
    del df_test

    X_test_t = apply_nonlinear_transforms(X_test_raw, log10_cols, signed_log1p_cols)
    X_test_scaled = standardize_and_clip(X_test_t, mean_f32, std_f32)
    X_test_cnn = np.expand_dims(X_test_scaled, axis=-1)
    del X_test_raw, X_test_t, X_test_scaled

    variant_specs = [
        ("fp32", "FP32 (Tam Hassasiyet)", fp32_path, "float32"),
        ("fp16", "FP16 (Yari Hassasiyet)", fp16_path, "float16"),
        ("int8", "INT8 (Kuantize)", int8_path, int8_quant_mode),
    ]

    variants_meta: Dict[str, Any] = {}
    fp32_preds = None

    for key, label, mpath, qmode in variant_specs:
        size_bytes = os.path.getsize(mpath)
        preds = _tflite_predict(mpath, X_test_cnn)
        if key == "fp32":
            fp32_preds = preds
        metrics = _compute_full_metrics(y_test, preds, benign_idx)
        bench = _benchmark_single_sample_latency(mpath, X_test_cnn, warmup=200, num_samples=5000)

        variants_meta[key] = {
            "key": key,
            "label": label,
            "filename": os.path.basename(mpath),
            "rel_path": os.path.join("models", os.path.basename(mpath)).replace("\\", "/"),
            "quantization_mode": qmode,
            "size_bytes": size_bytes,
            "size_kb": round(size_bytes / 1024.0, 2),
            "compression_vs_keras": round(keras_size_bytes / size_bytes, 2),
            "test_100k_metrics": metrics,
            "benchmark": bench,
        }
        print(
            f"  [{key.upper()}] Size={size_bytes/1024:.2f} KB ({keras_size_bytes/size_bytes:.2f}x) | "
            f"Acc={metrics['accuracy']:.2f}% | MacroF1={metrics['macro_f1']:.2f}% | "
            f"BinRec={metrics['binary_recall']:.2f}% | AvgLat={bench['avg_ms']:.4f} ms | "
            f"P95={bench['p95_ms']:.4f} ms | Energy={bench['energy_per_packet_uj']:.2f} uJ/pkt",
            flush=True,
        )

    assert fp32_preds is not None
    cm_fp32 = confusion_matrix(y_test, fp32_preds, labels=list(range(num_classes)))
    per_class_test_report = []
    for i, cname in enumerate(class_names):
        sup = int(cm_fp32[i, :].sum())
        pred_c = int(cm_fp32[:, i].sum())
        tp_c = int(cm_fp32[i, i])
        fp_c = pred_c - tp_c
        fn_c = sup - tp_c
        prec_c = round((tp_c / (tp_c + fp_c) * 100.0), 4) if (tp_c + fp_c) > 0 else 0.0
        rec_c = round((tp_c / (tp_c + fn_c) * 100.0), 4) if (tp_c + fn_c) > 0 else 0.0
        f1_c = round(((2.0 * tp_c) / (2 * tp_c + fp_c + fn_c) * 100.0), 4) if (2 * tp_c + fp_c + fn_c) > 0 else 0.0
        per_class_test_report.append(
            {
                "index": i,
                "class_name": cname,
                "support": sup,
                "predicted": pred_c,
                "tp": tp_c,
                "fp": fp_c,
                "fn": fn_c,
                "precision": prec_c,
                "recall": rec_c,
                "f1": f1_c,
            }
        )

    layer_summary = [
        {
            "name": lyr.name,
            "type": lyr.__class__.__name__,
            "output_shape": str(lyr.output.shape),
            "params": int(lyr.count_params()),
        }
        for lyr in best_model.layers
    ]

    history_clean = {
        k: [round(float(v), 6) for v in vals] for k, vals in history.history.items()
    }

    model_meta = {
        "model_name": "Hafif_IoT_1D_CNN",
        "dataset": "CIC-IoT2023 (DEV_Veri_Seti.csv -> 100K Oransal)",
        "classes": class_names,
        "num_classes": num_classes,
        "benign_index": benign_idx,
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "preprocessing": {
            "log10_eps_cols": log10_cols,
            "log10_eps": LOG10_EPS,
            "signed_log1p_cols": signed_log1p_cols,
            "mean": [float(x) for x in mean],
            "std": [float(x) for x in std],
            "clip_min": CLIP_MIN,
            "clip_max": CLIP_MAX,
        },
        "architecture": {
            "input_shape": [1, len(feature_names), 1],
            "output_shape": [1, num_classes],
            "total_params": total_params,
            "trainable_params": trainable_params,
            "keras_filename": "hafif_cnn_ids.keras",
            "keras_size_bytes": keras_size_bytes,
            "keras_size_kb": round(keras_size_bytes / 1024.0, 2),
            "layers": layer_summary,
        },
        "training": {
            "seed": SEED,
            "train_rows": actual_train_rows,
            "train_rows_available": int(dist_report["train_total"]),
            "val_rows": int(dist_report["val_total"]),
            "test_rows": 100_000,
            "temper_alpha": TEMPER_ALPHA,
            "epochs_run": len(history_clean.get("loss", [])),
            "train_seconds": round(train_seconds, 2),
            "best_val_loss": min(history_clean.get("val_loss", [0.0])),
            "best_val_accuracy": round(max(history_clean.get("val_accuracy", [0.0])) * 100.0, 4),
            "history": history_clean,
            "int8_probe": {
                "val20k_fp32_acc": round(float(val_fp32_acc), 4),
                "val20k_dyn_int8_acc": round(float(val_dyn_acc), 4),
                "val20k_full_int8_acc": round(float(val_full_acc), 4) if val_full_acc is not None else None,
                "full_int8_error": int8_full_err,
                "selected_mode": int8_quant_mode,
            },
        },
        "default_variant": "fp32",
        "variants": variants_meta,
    }

    with open(os.path.join(MODELS_DIR, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(model_meta, f, ensure_ascii=False, indent=2)

    egitim_raporu = {
        "model_name": model_meta["model_name"],
        "test_file": "test_100k_oransal.csv",
        "test_rows": 100_000,
        "total_pipeline_seconds": round(time.time() - t_total0, 2),
        "architecture": model_meta["architecture"],
        "training": model_meta["training"],
        "class_weights": class_weight_map,
        "variants_comparison": variants_meta,
        "fp32_per_class_test_100k": per_class_test_report,
    }
    with open(os.path.join(MODELS_DIR, "egitim_raporu.json"), "w", encoding="utf-8") as f:
        json.dump(egitim_raporu, f, ensure_ascii=False, indent=2)

    print("-" * 72, flush=True)
    print(f"model_meta.json ve egitim_raporu.json kaydedildi ({time.time() - t_total0:.2f} sn)", flush=True)


if __name__ == "__main__":
    main()
