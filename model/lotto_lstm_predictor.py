# -*- coding: utf-8 -*-
"""
lotto_lstm_predictor.py — نسخه کامل اصلاح‌شده
- Ensemble weighted
- Selector v2
- Confidence adjustment
- Callbacks فعال
- Dropout کمتر
- UniformKL ضعیف‌تر
- seq_len پیش‌فرض = 40
- خواندن تاریخ‌ها از tuple یا از کامنت‌های فایل دیتاست
"""

import os
import re
import csv
import json
import random
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    BatchNormalization,
    Input,
    Concatenate,
    SpatialDropout1D,
    Bidirectional,
    LayerNormalization,
    MultiHeadAttention,
    GlobalAveragePooling1D,
    Lambda,
    Conv1D,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import Sequence as KSequence

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

from model import past_draws_lotto_6aus45_2024_2025 as draws_module

past_draws = draws_module.past_draws
PAST_DRAWS_SOURCE_PATH = getattr(draws_module, "__file__", None)

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "saved_models")
OUTPUT_DIR = os.path.join(ROOT, "outputs")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")
HISTORY_CSV = os.path.join(PRED_DIR, "predictions_history.csv")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

N = 45
USE_PERMUTATION_AUG = True
ENABLE_TCN_BRANCH = True
ENABLE_ATTENTION_HEATMAP = True
ENABLE_AUTO_FEATURE_SELECTION = True
ENABLE_XGBOOST_META = True

# Feature names must exactly match extract_feature_rows().
FEATURE_NAMES = [
    "sum", "even", "odd", "span", "avg_gap", "max_gap", "min_gap", "gap_variance",
    "low", "mid", "high", "consecutive_pairs",
    "d_sum", "d_even", "d_span", "d_gap1", "d_gap2", "d_gap3", "d_gap4", "d_gap5",
    "overlap", "jaccard", "add_cnt", "rem_cnt", "recency",
    "dow_sin", "dow_cos", "week_norm", "doy_norm",
    "month_sin", "month_cos", "quarter_sin", "quarter_cos",
    "mean_prev_sum", "diff_mean_sum", "entropy", "roll_entropy_mean", "roll_entropy_std",
]


np.set_printoptions(edgeitems=6, linewidth=120, suppress=True)


def set_seed_all(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def to_binary_vector(draw):
    v = np.zeros(N, dtype=np.float32)
    for n in draw:
        if 1 <= n <= N:
            v[n - 1] = 1.0
    return v


def clean_draws(draws):
    out = []
    for d in draws:
        s = sorted(set(d))
        if len(s) == 6:
            out.append(s)
    return out


def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if (A or B) else 0.0


def calc_draw_entropy(draw):
    s = sorted(draw)
    if len(s) <= 1:
        return 0.0
    diffs = np.diff(s)
    total = float(np.sum(diffs))
    if total <= 0:
        return 0.0
    p = diffs / total
    return float(-np.sum(p * np.log(p + 1e-12)))


def consecutive_pairs_count(draw):
    s = sorted(draw)
    return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)


_STATS_MINMAX = {
    "sum": (21, 255),
    "even": (0, 6),
    "odd": (0, 6),
    "span": (5, 44),
    "avg_gap": (1.0, 9.0),
    "low": (0, 6),
    "mid": (0, 6),
    "high": (0, 6),
    "consecutive_pairs": (0, 5),
}

_STATS_KEYS = [
    "sum",
    "even",
    "odd",
    "span",
    "avg_gap",
    "low",
    "mid",
    "high",
    "consecutive_pairs",
]


def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def _norm_stat(key, val):
    lo, hi = _STATS_MINMAX[key]
    return _clip01((val - lo) / (hi - lo + 1e-8))


def _denorm_stat(key, val01):
    lo, hi = _STATS_MINMAX[key]
    return lo + val01 * (hi - lo)


def stats_vector_raw(draw):
    s = sorted(draw)
    total = sum(s)
    even = sum(1 for x in s if x % 2 == 0)
    odd = 6 - even
    span = max(s) - min(s)
    gaps = [s[i + 1] - s[i] for i in range(5)]
    avg_gap = float(np.mean(gaps))
    low = sum(1 for x in s if x <= 15)
    mid = sum(1 for x in s if 16 <= x <= 30)
    high = 6 - low - mid
    consec = consecutive_pairs_count(s)

    return {
        "sum": total,
        "even": even,
        "odd": odd,
        "span": span,
        "avg_gap": avg_gap,
        "low": low,
        "mid": mid,
        "high": high,
        "consecutive_pairs": consec,
    }


def stats_vector_norm(draw):
    raw = stats_vector_raw(draw)
    return np.array([_norm_stat(k, raw[k]) for k in _STATS_KEYS], dtype=np.float32)


def upper_tri_indices(n):
    r, c = np.triu_indices(n, k=1)
    return r, c


_UP_R, _UP_C = upper_tri_indices(N)
_UP_M = len(_UP_R)


def pair_upper_label(draw, n=N):
    mat = np.zeros((n, n), dtype=np.float32)
    s = sorted(set(draw))

    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            a, b = s[i] - 1, s[j] - 1
            mat[a, b] = 1.0
            mat[b, a] = 1.0

    return mat[_UP_R, _UP_C]


def _extract_dates_from_source_file(expected_len):
    if not PAST_DRAWS_SOURCE_PATH or not os.path.exists(PAST_DRAWS_SOURCE_PATH):
        return [None] * expected_len

    try:
        with open(PAST_DRAWS_SOURCE_PATH, "r", encoding="utf-8") as f:
            text = f.read()

        pattern = re.compile(
            r"#\s*(\d{2}\.\d{2}\.\d{4})\s*\n\s*\[[^\]]+\]\s*,",
            re.MULTILINE,
        )
        dates = pattern.findall(text)

        if len(dates) == expected_len:
            print(f"📅 تاریخ‌ها از کامنت‌های دیتاست خوانده شد: {len(dates)} تاریخ")
            return dates

        print(
            f"⚠️ تعداد تاریخ‌ها با تعداد قرعه‌ها برابر نیست: "
            f"dates={len(dates)} draws={expected_len}"
        )
        return [None] * expected_len

    except Exception as e:
        print(f"⚠️ خطا در خواندن تاریخ‌ها از فایل دیتاست: {e}")
        return [None] * expected_len


def split_past_draws(raw_draws):
    dates = []
    draws = []
    has_tuple_dates = False

    for item in raw_draws:
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and isinstance(item[0], str)
            and isinstance(item[1], (list, tuple))
        ):
            has_tuple_dates = True
            dates.append(item[0])
            draws.append(list(item[1]))
        else:
            dates.append(None)
            draws.append(list(item))

    if not has_tuple_dates:
        dates = _extract_dates_from_source_file(len(draws))

    return dates, draws


def extract_feature_rows(draws, dates=None, trend_window=5, entropy_window=10):
    feats = []
    cleaned = []
    T = len(draws)

    if dates is None:
        dates = [None] * T

    ent_history = []

    for i, (d_raw, date_str) in enumerate(zip(draws, dates)):
        s = sorted(set(d_raw))
        if len(s) != 6:
            continue

        cleaned.append(s)

        total = sum(s)
        even = sum(1 for x in s if x % 2 == 0)
        odd = 6 - even
        span = max(s) - min(s)
        gaps = [s[j + 1] - s[j] for j in range(5)]
        avg_gap = float(np.mean(gaps))
        max_gap = float(np.max(gaps)) if gaps else 0.0
        min_gap = float(np.min(gaps)) if gaps else 0.0
        gap_variance = float(np.var(gaps)) if gaps else 0.0
        low = sum(1 for x in s if x <= 15)
        mid = sum(1 for x in s if 16 <= x <= 30)
        high = 6 - low - mid
        consec = consecutive_pairs_count(s)

        ent = calc_draw_entropy(s)
        ent_history.append(ent)

        if i > 0:
            prev = sorted(set(draws[i - 1]))
            prev_even = sum(1 for x in prev if x % 2 == 0)
            prev_span = max(prev) - min(prev)
            prev_gaps = [prev[j + 1] - prev[j] for j in range(5)]

            d_sum = total - sum(prev)
            d_even = even - prev_even
            d_span = span - prev_span
            d_gaps = [gaps[k] - prev_gaps[k] for k in range(5)]
            overlp = len(set(s) & set(prev))
            jac = jaccard(s, prev)
            add_cnt = len(set(s) - set(prev))
            rem_cnt = len(set(prev) - set(s))
        else:
            d_sum = d_even = d_span = 0.0
            d_gaps = [0.0] * 5
            overlp = jac = add_cnt = rem_cnt = 0.0

        mean_prev_sum = 0.0
        diff_mean_sum = 0.0

        if trend_window > 0 and i >= 1:
            sums = []
            start_idx = max(0, i - trend_window)
            for j in range(start_idx, i):
                pj = sorted(set(draws[j]))
                if len(pj) == 6:
                    sums.append(sum(pj))

            if sums:
                mean_prev_sum = float(np.mean(sums))
                diff_mean_sum = float(total - mean_prev_sum)

        roll_ent_mean = 0.0
        roll_ent_std = 0.0

        if entropy_window > 0:
            start_e = max(0, len(ent_history) - entropy_window)
            e_slice = ent_history[start_e:]
            if e_slice:
                roll_ent_mean = float(np.mean(e_slice))
                roll_ent_std = float(np.std(e_slice)) if len(e_slice) > 1 else 0.0

        recency = (i + 1) / T

        dow = 0
        week_of_year = 0
        day_of_year = 0
        month = 0
        quarter = 0

        if date_str:
            try:
                dt = datetime.strptime(date_str, "%d.%m.%Y")
                dow = dt.weekday()
                week_of_year = int(dt.strftime("%V"))
                day_of_year = dt.timetuple().tm_yday
                month = dt.month
                quarter = (dt.month - 1) // 3 + 1
            except Exception:
                pass

        dow_sin = np.sin(2 * np.pi * dow / 7.0)
        dow_cos = np.cos(2 * np.pi * dow / 7.0)
        week_norm = week_of_year / 53.0 if week_of_year > 0 else 0.0
        doy_norm = day_of_year / 366.0 if day_of_year > 0 else 0.0
        month_sin = np.sin(2 * np.pi * month / 12.0)
        month_cos = np.cos(2 * np.pi * month / 12.0)
        quarter_sin = np.sin(2 * np.pi * quarter / 4.0)
        quarter_cos = np.cos(2 * np.pi * quarter / 4.0)

        feats.append(
            [
                total,
                even,
                odd,
                span,
                avg_gap,
                max_gap,
                min_gap,
                gap_variance,
                low,
                mid,
                high,
                consec,
                d_sum,
                d_even,
                d_span,
                *d_gaps,
                overlp,
                jac,
                add_cnt,
                rem_cnt,
                recency,
                dow_sin,
                dow_cos,
                week_norm,
                doy_norm,
                month_sin,
                month_cos,
                quarter_sin,
                quarter_cos,
                mean_prev_sum,
                diff_mean_sum,
                ent,
                roll_ent_mean,
                roll_ent_std,
            ]
        )

    return np.array(feats, dtype=np.float32), cleaned


def build_sequences(raw_draws, seq_len=40):
    dates, draws = split_past_draws(raw_draws)
    feats, cleaned = extract_feature_rows(draws, dates)

    scaler = MinMaxScaler()
    feats_scaled = scaler.fit_transform(feats)

    X_num, X_feat = [], []
    y_next, y_add, y_remove = [], [], []
    y_stats, y_pair = [], []

    for i in range(seq_len, len(cleaned)):
        prev = cleaned[i - 1]
        curr = cleaned[i]

        X_num.append([to_binary_vector(d) for d in cleaned[i - seq_len:i]])
        X_feat.append(feats_scaled[i - seq_len:i])

        y_next.append(to_binary_vector(curr))

        add_vec = np.zeros(N, dtype=np.float32)
        rem_vec = np.zeros(N, dtype=np.float32)

        for n in set(curr) - set(prev):
            add_vec[n - 1] = 1.0

        for n in set(prev) - set(curr):
            rem_vec[n - 1] = 1.0

        y_add.append(add_vec)
        y_remove.append(rem_vec)

        y_stats.append(stats_vector_norm(curr))
        y_pair.append(pair_upper_label(curr, n=N))

    return (
        np.array(X_num),
        np.array(X_feat),
        np.array(y_next),
        np.array(y_add),
        np.array(y_remove),
        np.array(y_stats),
        np.array(y_pair),
        scaler,
        cleaned,
    )


def focal_loss(gamma=2.0, alpha=0.35):
    def fl(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1 - eps)
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        w = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
        return -tf.reduce_mean(w * tf.pow(1 - pt, gamma) * tf.math.log(pt))

    return fl


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    eps = 1e-7
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_temperature_on_val(y_true, y_prob, t_min=0.5, t_max=1.5, steps=50):
    def bce(y, p):
        eps = 1e-7
        p = np.clip(p, eps, 1 - eps)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    logits = _logit(y_prob)
    best_T, best_loss = 1.0, bce(y_true, y_prob)

    for T in np.linspace(t_min, t_max, steps):
        pT = _sigmoid(logits / T)
        loss = bce(y_true, pT)

        if loss < best_loss:
            best_loss, best_T = loss, T

    return float(best_T)


class UniformKL(layers.Layer):
    def __init__(self, weight=0.002, **kwargs):
        super().__init__(**kwargs)
        self.weight = weight

    def call(self, p):
        eps = 1e-6
        p = tf.clip_by_value(p, eps, 1.0 - eps)
        mean_p = tf.reduce_mean(p, axis=0)
        num = tf.cast(tf.shape(mean_p)[-1], tf.float32)
        u = tf.fill(tf.shape(mean_p), 1.0 / num)
        kl = tf.reduce_sum(mean_p * (tf.math.log(mean_p) - tf.math.log(u)))
        self.add_loss(self.weight * kl)
        return p


def transformer_encoder_block(x, num_heads=4, key_dim=64, ff_dim=128, rate=0.15, name=None):
    attn_output = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        name=None if name is None else name + "_mha",
    )(x, x)

    attn_output = Dropout(rate)(attn_output)

    out1 = LayerNormalization(
        epsilon=1e-6,
        name=None if name is None else name + "_ln1",
    )(x + attn_output)

    ffn = Dense(ff_dim, activation="relu")(out1)
    ffn = Dense(out1.shape[-1], activation="linear")(ffn)
    ffn = Dropout(rate)(ffn)

    out2 = LayerNormalization(
        epsilon=1e-6,
        name=None if name is None else name + "_ln2",
    )(out1 + ffn)

    return out2


class GraphRelationalBlock(layers.Layer):
    def __init__(self, embed_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            shape=(N, self.embed_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="num_embeddings",
        )
        super().build(input_shape)

    def call(self, x):
        mean_act = tf.reduce_mean(x, axis=1)
        weights = tf.nn.softmax(mean_act, axis=-1)
        gc = tf.matmul(weights, self.embeddings)
        return gc



def temporal_convolution_block(x, filters=96, kernel_size=3, rate=0.12, name="tcn"):
    """Causal Conv1D block for time-series patterns. It is lighter than adding more LSTM layers."""
    y = Conv1D(filters, kernel_size, padding="causal", activation="relu", name=f"{name}_conv1")(x)
    y = BatchNormalization(name=f"{name}_bn1")(y)
    y = Dropout(rate, name=f"{name}_drop1")(y)
    y = Conv1D(filters, kernel_size, padding="causal", activation="relu", dilation_rate=2, name=f"{name}_conv2")(y)
    y = BatchNormalization(name=f"{name}_bn2")(y)
    y = Dropout(rate, name=f"{name}_drop2")(y)
    return y

def build_model_level3(seq_len, feat_dim, lr=8e-4):
    inp_num = Input(shape=(seq_len, N), name="inp_numbers")
    inp_feat = Input(shape=(seq_len, feat_dim), name="inp_features")

    x_num = LayerNormalization()(inp_num)
    x_feat = LayerNormalization()(inp_feat)

    x_num_sd = SpatialDropout1D(0.08)(x_num)

    t1 = Bidirectional(LSTM(128, return_sequences=True, dropout=0.20))(x_num_sd)
    t1 = BatchNormalization()(t1)
    t2 = Bidirectional(LSTM(64, return_sequences=True, dropout=0.20))(t1)

    f1 = Bidirectional(LSTM(64, return_sequences=True, dropout=0.20))(x_feat)

    # Temporal Convolution branch: catches short/medium temporal patterns in parallel with LSTM.
    if ENABLE_TCN_BRANCH:
        tcn_num = temporal_convolution_block(x_num, filters=96, kernel_size=3, rate=0.12, name="tcn_num")
        concat_seq = Concatenate(axis=-1)([t2, f1, tcn_num])
    else:
        concat_seq = Concatenate(axis=-1)([t2, f1])
    tr = transformer_encoder_block(concat_seq, num_heads=4, key_dim=64, ff_dim=128, rate=0.15, name="tr1")
    tr = transformer_encoder_block(tr, num_heads=4, key_dim=64, ff_dim=128, rate=0.15, name="tr2")

    temporal_vec = GlobalAveragePooling1D()(tr)

    graph_block = GraphRelationalBlock(embed_dim=32, name="graph_block")
    graph_vec = graph_block(inp_num)

    last_feat = Lambda(lambda z: z[:, -1, :], name="last_feat")(x_feat)

    x = Concatenate()([temporal_vec, graph_vec, last_feat])
    x = Dense(256, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.20)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.10)(x)
    x = Dense(128, activation="relu")(x)

    out_next_raw = Dense(N, activation="sigmoid", name="pre_out_next")(x)
    out_next_reg = UniformKL(weight=0.002, name="uniform_kl")(out_next_raw)
    out_next = layers.Activation("linear", name="out_next")(out_next_reg)

    out_add = Dense(N, activation="sigmoid", name="out_add")(x)
    out_remove = Dense(N, activation="sigmoid", name="out_remove")(x)
    out_stats = Dense(len(_STATS_KEYS), activation="sigmoid", name="out_stats")(x)
    out_pair = Dense(_UP_M, activation="sigmoid", name="out_pair")(x)

    model = Model(
        inputs=[inp_num, inp_feat],
        outputs=[out_next, out_add, out_remove, out_stats, out_pair],
        name="LottoLevel3Hybrid",
    )

    fl = focal_loss(gamma=2.0, alpha=0.35)

    losses = {
        "out_next": fl,
        "out_add": fl,
        "out_remove": fl,
        "out_stats": "mse",
        "out_pair": "binary_crossentropy",
    }

    weights = {
        "out_next": 0.40,
        "out_add": 0.15,
        "out_remove": 0.10,
        "out_stats": 0.15,
        "out_pair": 0.20,
    }

    model.compile(optimizer=Adam(learning_rate=lr), loss=losses, loss_weights=weights)
    return model


def save_probs_csv(prob_vector, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["number", "probability"])

        for i, p in enumerate(prob_vector, start=1):
            w.writerow([i, float(p)])

    print(f"📄 CSV احتمال‌ها: {path}")


def plot_top_probs(prob_vector, top_k, path):
    idx = np.argsort(-prob_vector)[:top_k]
    nums = (idx + 1).tolist()
    vals = prob_vector[idx]

    plt.figure(figsize=(8, 4.5))
    plt.bar(range(len(nums)), vals)
    plt.xticks(range(len(nums)), nums)
    plt.xlabel("Number")
    plt.ylabel("Predicted Probability")
    plt.title(f"Top-{top_k} Probabilities")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()

    print(f"🖼️ نمودار Top-{top_k}: {path}")


def apply_permutation(Xn, ynext, yadd, yrem, ypair):
    if not USE_PERMUTATION_AUG:
        return Xn, ynext, yadd, yrem, ypair

    B = Xn.shape[0]

    Xn_p = np.empty_like(Xn)
    yn_p = np.empty_like(ynext)
    ya_p = np.empty_like(yadd)
    yr_p = np.empty_like(yrem)
    yp_p = np.empty_like(ypair)

    for i in range(B):
        perm = np.random.permutation(N)

        Xn_p[i] = Xn[i][:, perm]
        yn_p[i] = ynext[i][perm]
        ya_p[i] = yadd[i][perm]
        yr_p[i] = yrem[i][perm]

        mat = np.zeros((N, N), dtype=np.float32)
        mat[_UP_R, _UP_C] = ypair[i]
        mat[_UP_C, _UP_R] = ypair[i]

        mat_perm = mat[perm][:, perm]
        yp_p[i] = mat_perm[_UP_R, _UP_C]

    return Xn_p, yn_p, ya_p, yr_p, yp_p


def _pair_vec_to_mat(vec):
    mat = np.zeros((N, N), dtype=np.float32)
    mat[_UP_R, _UP_C] = vec
    mat[_UP_C, _UP_R] = vec
    np.fill_diagonal(mat, 0.0)
    return mat


def calc_entropy(nums):
    if len(nums) <= 1:
        return 0.0

    s = sorted(nums)
    diffs = np.diff(s)
    total = float(np.sum(diffs))

    if total <= 0:
        return 0.0

    p = diffs / total
    return float(-np.sum(p * np.log(p + 1e-12)))


def select_six_relational_v2(
    p_next,
    pair_vec,
    stats_pred01,
    prev_draw,
    *,
    w_next=0.52,
    w_pair=0.22,
    w_stats=0.14,
    w_entropy=0.12,
    beta=0.25,
    gamma=0.40,
    max_overlap_with_prev=2,
    epsilon=0.0,
    rng=None,
):
    prev_vec = to_binary_vector(prev_draw)
    not_prev = 1.0 - prev_vec

    p_base = np.clip(
        p_next * (1.0 + beta * not_prev) * (1.0 - gamma * prev_vec),
        1e-6,
        1.0 - 1e-6,
    )

    P = _pair_vec_to_mat(pair_vec)

    even_t = int(round(_denorm_stat("even", stats_pred01[_STATS_KEYS.index("even")])))
    low_t = int(round(_denorm_stat("low", stats_pred01[_STATS_KEYS.index("low")])))
    mid_t = int(round(_denorm_stat("mid", stats_pred01[_STATS_KEYS.index("mid")])))
    high_t = max(0, 6 - low_t - mid_t)
    odd_t = 6 - even_t

    target_sum = float(_denorm_stat("sum", stats_pred01[_STATS_KEYS.index("sum")]))
    target_span = float(_denorm_stat("span", stats_pred01[_STATS_KEYS.index("span")]))
    target_entropy = 1.20

    picked = []
    pool = set(range(N))
    prev_set = set(n - 1 for n in prev_draw)

    if epsilon > 0.0 and rng is None:
        rng = np.random.default_rng()

    def count_buckets(nums):
        low = sum(1 for x in nums if x <= 15)
        mid = sum(1 for x in nums if 16 <= x <= 30)
        high = len(nums) - low - mid
        even = sum(1 for x in nums if x % 2 == 0)
        odd = len(nums) - even
        return low, mid, high, even, odd

    def soft_stat_penalty(nums):
        low, mid, high, even, odd = count_buckets(nums)

        p = (
            abs(low - low_t)
            + abs(mid - mid_t)
            + abs(high - high_t)
            + abs(even - even_t)
            + abs(odd - odd_t)
        )

        if len(nums) >= 2:
            s = sorted(nums)
            span = s[-1] - s[0]
            p += 0.08 * abs(span - target_span)

        total = sum(nums)
        p += 0.03 * abs(total - target_sum)

        return float(p)

    def hard_invalid(nums):
        s = sorted(nums)

        if len(s) < 6:
            return False

        total = sum(s)
        span = s[-1] - s[0]
        consec = sum(1 for i in range(5) if s[i + 1] - s[i] == 1)
        low = sum(1 for x in s if x <= 15)
        high = sum(1 for x in s if x >= 31)

        if total < 60 or total > 220:
            return True
        if span < 10 or span > 38:
            return True
        if consec >= 4:
            return True
        if low == 0 or high == 0:
            return True

        return False

    for _ in range(6):
        best = None
        best_score = -1e18
        picked_overlap = len(prev_set & set(picked)) if picked else 0

        for c in list(pool):
            will_overlap = picked_overlap + (1 if c in prev_set else 0)

            if will_overlap > max_overlap_with_prev:
                continue

            nums_tmp = sorted([x + 1 for x in picked] + [c + 1])

            ent = calc_entropy(nums_tmp)
            ent_pen = abs(ent - target_entropy)

            sc_next = float(p_base[c])
            sc_pair = (
                float(np.mean([P[c, j] for j in picked]))
                if picked
                else float(np.mean(P[c])) * 0.5
            )
            sc_stat = soft_stat_penalty(nums_tmp)

            cluster_pen = 0.0
            if len(nums_tmp) >= 2:
                diffs = np.diff(nums_tmp)
                cluster_pen = float(np.sum(diffs <= 2)) * 0.12

            noise = rng.normal(0.0, epsilon) if (epsilon > 0.0 and rng is not None) else 0.0

            score = (
                w_next * sc_next
                + w_pair * sc_pair
                - w_stats * sc_stat
                - w_entropy * ent_pen
                - cluster_pen
                + noise
            )

            if score > best_score:
                best_score = score
                best = c

        if best is None:
            best = max(pool, key=lambda c: p_base[c])

        picked.append(best)
        pool.remove(best)

    nums_final = sorted([x + 1 for x in picked])

    if hard_invalid(nums_final):
        order = np.argsort(-p_base)
        fallback = []

        for idx in order:
            n = idx + 1

            if n in fallback:
                continue

            fallback.append(n)

            if len(fallback) == 6:
                if not hard_invalid(sorted(fallback)):
                    nums_final = sorted(fallback)
                    break
                fallback.pop()

    return nums_final


def top6_from_probs(prob_vector):
    return sorted((np.argsort(-prob_vector)[:6] + 1).tolist())


class PermutedSequence(KSequence):
    def __init__(self, Xn, Xf, y, batch_size=16, **kwargs):
        super().__init__(**kwargs)

        self.Xn = Xn.astype(np.float32)
        self.Xf = Xf.astype(np.float32)
        self.y_next = y["out_next"].astype(np.float32)
        self.y_add = y["out_add"].astype(np.float32)
        self.y_remove = y["out_remove"].astype(np.float32)
        self.y_stats = y["out_stats"].astype(np.float32)
        self.y_pair = y["out_pair"].astype(np.float32)

        self.batch_size = int(batch_size)
        self.idx = np.arange(len(self.Xn))

    def __len__(self):
        return int(np.ceil(len(self.Xn) / self.batch_size))

    def on_epoch_end(self):
        if USE_PERMUTATION_AUG:
            np.random.shuffle(self.idx)
        else:
            self.idx = np.arange(len(self.Xn))

    def __getitem__(self, i):
        sl = slice(i * self.batch_size, (i + 1) * self.batch_size)
        ids = self.idx[sl]

        Xn_b = self.Xn[ids].copy()
        Xf_b = self.Xf[ids]

        yn_b = self.y_next[ids].copy()
        ya_b = self.y_add[ids].copy()
        yr_b = self.y_remove[ids].copy()
        ys_b = self.y_stats[ids]
        yp_b = self.y_pair[ids].copy()

        Xn_b, yn_b, ya_b, yr_b, yp_b = apply_permutation(
            Xn_b, yn_b, ya_b, yr_b, yp_b
        )

        inputs = (Xn_b, Xf_b)

        targets = {
            "out_next": yn_b,
            "out_add": ya_b,
            "out_remove": yr_b,
            "out_stats": ys_b,
            "out_pair": yp_b,
        }

        return inputs, targets


_ENSEMBLE = {
    "models": [],
    "weights": [],
    "seq_len": None,
    "scaler": None,
    "temperature": 1.0,
    "cleaned": None,
}


def _ensure_history_csv():
    if not os.path.exists(HISTORY_CSV):
        with open(HISTORY_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "timestamp",
                    "pick6",
                    "raw_top6",
                    "backup6",
                    "top12",
                    "temperature",
                    "overlap_with_prev",
                    "jaccard_vs_prev",
                    "hamming_vs_prev",
                    "hits_val",
                    "hits_test",
                    "raw_hits_val",
                    "raw_hits_test",
                ]
            )


def _binary_from_set(nums):
    v = np.zeros(N, dtype=np.int32)

    for n in nums:
        if 1 <= n <= N:
            v[n - 1] = 1

    return v


def _compare_with_prev(current_pick6):
    if not os.path.exists(HISTORY_CSV):
        return None, None, None

    try:
        with open(HISTORY_CSV, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        if len(rows) <= 1:
            return None, None, None

        last = rows[-1]
        prev_pick6 = json.loads(last[1]) if last[1] and last[1].startswith("[") else []

        if not prev_pick6:
            return None, None, None

        overlap = len(set(prev_pick6) & set(current_pick6))
        jac = jaccard(prev_pick6, current_pick6)

        b_prev = _binary_from_set(prev_pick6)
        b_curr = _binary_from_set(current_pick6)
        hamming = int(np.sum(np.abs(b_prev - b_curr)))

        return overlap, float(jac), hamming

    except Exception:
        return None, None, None


def _convert_numpy(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.floating,)):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    return obj


def _convert_numpy_in_dict(d):
    if isinstance(d, dict):
        return {k: _convert_numpy_in_dict(v) for k, v in d.items()}

    if isinstance(d, list):
        return [_convert_numpy_in_dict(v) for v in d]

    return _convert_numpy(d)


def _save_run_bundle(bundle):
    bundle = _convert_numpy_in_dict(bundle)

    ts = bundle["timestamp"]
    run_dir = os.path.join(PRED_DIR, f"run_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    json_path = os.path.join(run_dir, "bundle.json")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)

    probs_csv_path = os.path.join(run_dir, "probs_next.csv")
    save_probs_csv(np.array(bundle["probs_next"], dtype=float), probs_csv_path)

    top_plot_path = os.path.join(run_dir, "next_probs_top12.png")
    plot_top_probs(np.array(bundle["probs_next"], dtype=float), top_k=12, path=top_plot_path)

    _ensure_history_csv()
    overlap, jacc, hamming = _compare_with_prev(bundle["pick6"])

    with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                ts,
                json.dumps(sorted(bundle["pick6"]), ensure_ascii=False),
                json.dumps(sorted(bundle.get("raw_top6", [])), ensure_ascii=False),
                json.dumps(sorted(bundle["backup6"]), ensure_ascii=False),
                json.dumps(sorted(bundle.get("top12_by_mean", []))[:12], ensure_ascii=False),
                f"{bundle['temperature']:.6f}",
                "" if overlap is None else overlap,
                "" if jacc is None else f"{jacc:.6f}",
                "" if hamming is None else hamming,
                f"{bundle.get('hits_val', 0.0):.6f}",
                f"{bundle.get('hits_test', 0.0):.6f}",
                f"{bundle.get('raw_hits_val', 0.0):.6f}",
                f"{bundle.get('raw_hits_test', 0.0):.6f}",
            ]
        )

    print(f"🗂️ ذخیره شد: {run_dir}")
    print(f"🧾 به‌روزرسانی لاگ: {HISTORY_CSV}")

    if overlap is None:
        print("🔍 مقایسه با قبلی: هنوز رکورد قبلی معتبر وجود ندارد.")
    else:
        print(f"🔍 مقایسه با قبلی → overlap={overlap} | jaccard={jacc:.3f} | hamming={hamming}")


def _train_single_member(
    seed,
    seq_len,
    lr,
    Xn_tr,
    Xf_tr,
    y_tr,
    Xn_va,
    Xf_va,
    y_va,
    plot_idx=None,
):
    set_seed_all(seed)

    model = build_model_level3(seq_len, Xf_tr.shape[2], lr=lr)

    train_seq = PermutedSequence(Xn_tr, Xf_tr, y_tr, batch_size=16)

    val_data = (
        [Xn_va.astype(np.float32), Xf_va.astype(np.float32)],
        y_va,
    ) if len(Xn_va) else None

    cbs = [
        EarlyStopping(
            patience=14,
            restore_best_weights=True,
            monitor="val_loss",
            min_delta=5e-4,
        ),
        ReduceLROnPlateau(
            patience=6,
            factor=0.5,
            min_lr=1e-5,
            monitor="val_loss",
        ),
    ]

    history = model.fit(
        train_seq,
        validation_data=val_data,
        epochs=120,
        verbose=1,
        shuffle=False,
        callbacks=cbs,
    )

    if plot_idx is not None:
        plt.figure(figsize=(8, 4.5))
        plt.plot(history.history.get("loss", []), label="train loss")

        if "val_loss" in history.history:
            plt.plot(history.history["val_loss"], label="val loss")

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Training Curve — Member {plot_idx + 1}")
        plt.legend()
        plt.tight_layout()

        path = os.path.join(OUTPUT_DIR, f"training_loss_m{plot_idx + 1}.png")
        plt.savefig(path, dpi=120)
        plt.close()

        print(f"🖼️ نمودار آموزش: {path}")

    return model


def _predict_member(model, Xn, Xf, training=False):
    out_next, out_add, out_remove, out_stats, out_pair = model(
        [Xn, Xf],
        training=training,
    )

    return (
        out_next.numpy(),
        out_add.numpy(),
        out_remove.numpy(),
        out_stats.numpy(),
        out_pair.numpy(),
    )


def compute_member_weight_from_val(model, Xn_va, Xf_va, y_va, seq_len, cleaned, idx_offset):
    if len(Xn_va) == 0:
        return 1.0

    out_next, _, _, out_stats, out_pair = _predict_member(
        model,
        Xn_va,
        Xf_va,
        training=False,
    )

    Tcal = fit_temperature_on_val(
        y_va["out_next"].reshape(-1, N),
        out_next.reshape(-1, N),
    )

    def apply_temperature(p):
        if Tcal == 1.0:
            return p
        logits = _logit(p)
        return _sigmoid(logits / Tcal)

    hits = []
    bces = []

    for i in range(len(out_next)):
        prev_draw = cleaned[idx_offset + i + seq_len - 1]
        pnext = apply_temperature(out_next[i])

        pick6 = select_six_relational_v2(
            pnext,
            out_pair[i],
            out_stats[i],
            prev_draw,
            w_next=0.52,
            w_pair=0.22,
            w_stats=0.14,
            w_entropy=0.12,
            epsilon=0.0,
        )

        actual = y_va["out_next"][i]
        actual_set = set(np.where(actual > 0.5)[0] + 1)

        hits.append(len(actual_set & set(pick6)))

        eps = 1e-7
        p = np.clip(pnext, eps, 1 - eps)
        bce = -np.mean(actual * np.log(p) + (1 - actual) * np.log(1 - p))
        bces.append(float(bce))

    mean_hits = float(np.mean(hits))
    mean_bce = float(np.mean(bces))

    score = (mean_hits + 1e-6) / (mean_bce + 1e-6)

    return float(score)



def save_attention_heatmap(prob_vector, pair_vec=None, path=None, title="Attention / Probability Heatmap"):
    """Saves a simple heatmap for model focus. For this model it visualizes final number probabilities."""
    if path is None:
        path = os.path.join(OUTPUT_DIR, "attention_heatmap.png")

    p = np.asarray(prob_vector, dtype=np.float32).reshape(1, -1)

    plt.figure(figsize=(12, 2.8))
    plt.imshow(p, aspect="auto")
    plt.colorbar(label="score")
    plt.yticks([])
    plt.xticks(range(N), range(1, N + 1), fontsize=7)
    plt.xlabel("Lottery number")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    print(f"🔥 Attention heatmap ذخیره شد: {path}")
    return path


def save_uncertainty_csv(mean_prob, std_prob, path=None):
    """Bayesian-style uncertainty report from MC Dropout probabilities."""
    if path is None:
        path = os.path.join(OUTPUT_DIR, "bayesian_uncertainty.csv")

    mean_prob = np.asarray(mean_prob, dtype=np.float32)
    std_prob = np.asarray(std_prob, dtype=np.float32)
    confidence = 1.0 / (std_prob + 1e-6)
    confidence = confidence / (np.max(confidence) + 1e-8)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["number", "mean_probability", "std_uncertainty", "confidence_0_1"])
        for i in range(N):
            w.writerow([i + 1, float(mean_prob[i]), float(std_prob[i]), float(confidence[i])])

    print(f"🧠 Bayesian uncertainty CSV ذخیره شد: {path}")
    return confidence


def auto_feature_selection_report(Xf, y_next, path=None, top_k=20):
    """Ranks engineered features automatically with mutual information against hit/no-hit targets."""
    if path is None:
        path = os.path.join(OUTPUT_DIR, "auto_feature_selection.csv")

    feature_names = FEATURE_NAMES
    X_last = Xf[:, -1, :]

    # Multi-label target: calculate one mutual-information vector per lottery number,
    # then average. This avoids the old bug where y_any was always 1.
    try:
        all_scores = []
        for num_idx in range(y_next.shape[1]):
            target = y_next[:, num_idx].astype(int)
            if len(np.unique(target)) < 2:
                continue
            all_scores.append(
                mutual_info_classif(
                    X_last,
                    target,
                    discrete_features=False,
                    random_state=42 + num_idx,
                )
            )

        if not all_scores:
            raise ValueError("No class variation for mutual information")

        scores = np.mean(np.vstack(all_scores), axis=0)
    except Exception:
        # Safe fallback: average absolute correlation against each number label.
        scores = []
        for j in range(X_last.shape[1]):
            vals = []
            for num_idx in range(y_next.shape[1]):
                c = np.corrcoef(X_last[:, j], y_next[:, num_idx])[0, 1]
                vals.append(0.0 if np.isnan(c) else abs(float(c)))
            scores.append(float(np.mean(vals)))
        scores = np.asarray(scores, dtype=float)

    order = np.argsort(-scores)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "feature", "score"])
        for rank, idx in enumerate(order[:top_k], start=1):
            name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
            w.writerow([rank, name, float(scores[idx])])

    print(f"🧬 Auto feature selection ذخیره شد: {path}")
    return [(feature_names[i] if i < len(feature_names) else f"feature_{i}", float(scores[i])) for i in order[:top_k]]


def train_xgboost_meta_learner(meta_X, meta_y, path=None):
    """Optional XGBoost meta learner. Trains one multi-label classifier per lottery number."""
    if not ENABLE_XGBOOST_META:
        return None, []

    if not XGBOOST_AVAILABLE:
        print("⚠️ XGBoost نصب نیست. نصب کن: py -m pip install xgboost")
        return None, []

    meta_X = np.asarray(meta_X, dtype=np.float32)
    meta_y = np.asarray(meta_y, dtype=np.int32)

    models = []
    importances = np.zeros(meta_X.shape[1], dtype=np.float32)

    used = 0
    positive_rates = []

    for num_idx in range(N):
        y_col = meta_y[:, num_idx]
        positive_rates.append(float(np.mean(y_col)))

        # XGBoost cannot train a binary classifier when validation labels contain one class only.
        if len(np.unique(y_col)) < 2:
            models.append(None)
            continue

        clf = XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=1,
            random_state=42 + num_idx,
        )
        clf.fit(meta_X, y_col)
        models.append(clf)
        used += 1
        if hasattr(clf, "feature_importances_"):
            importances += clf.feature_importances_.astype(np.float32)

    importances /= max(1, used)
    # Attach fallback base rates for labels that had only one class.
    for i, clf in enumerate(models):
        if clf is not None:
            try:
                clf._fallback_rate = positive_rates[i]
            except Exception:
                pass

    if path is None:
        path = os.path.join(OUTPUT_DIR, "xgboost_meta_feature_importance.csv")

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature_index", "importance"])
        for idx in np.argsort(-importances):
            w.writerow([int(idx), float(importances[idx])])

    print(f"🌲 XGBoost meta learner آموزش داده شد و گزارش ذخیره شد: {path}")
    return models, importances.tolist()


def predict_xgboost_meta(models, meta_x_one):
    if not models:
        return None
    meta_x_one = np.asarray(meta_x_one, dtype=np.float32).reshape(1, -1)
    probs = []
    for clf in models:
        if clf is None:
            probs.append(0.0)
        else:
            probs.append(float(clf.predict_proba(meta_x_one)[0, 1]))
    return np.asarray(probs, dtype=np.float32)


def validate_shapes(Xn, Xf, y_next, y_add, y_remove, y_stats, y_pair, seq_len):
    """Fast checks to catch feature-count and shape errors before training."""
    if Xn.ndim != 3 or Xn.shape[1:] != (seq_len, N):
        raise ValueError(f"Xn shape invalid: {Xn.shape}, expected (*, {seq_len}, {N})")
    if Xf.ndim != 3 or Xf.shape[1] != seq_len:
        raise ValueError(f"Xf shape invalid: {Xf.shape}, expected (*, {seq_len}, feature_dim)")
    if Xf.shape[2] != len(FEATURE_NAMES):
        raise ValueError(
            f"Feature count mismatch: Xf has {Xf.shape[2]} features, "
            f"FEATURE_NAMES has {len(FEATURE_NAMES)}"
        )
    for name, arr, expected_last in [
        ("y_next", y_next, N),
        ("y_add", y_add, N),
        ("y_remove", y_remove, N),
        ("y_stats", y_stats, len(_STATS_KEYS)),
        ("y_pair", y_pair, _UP_M),
    ]:
        if arr.ndim != 2 or arr.shape[0] != Xn.shape[0] or arr.shape[1] != expected_last:
            raise ValueError(f"{name} shape invalid: {arr.shape}")
    print(f"✅ Shape check OK: samples={Xn.shape[0]}, seq_len={seq_len}, features={Xf.shape[2]}")


def add_feature_noise(Xf, noise_std=0.003):
    """Small training-only feature noise. Keeps values inside [0, 1]."""
    if noise_std <= 0:
        return Xf
    noise = np.random.normal(0.0, noise_std, size=Xf.shape).astype(np.float32)
    return np.clip(Xf + noise, 0.0, 1.0)


def train_and_predict_ensemble(
    seq_len=40,
    n_models=5,
    seeds=None,
    lr=8e-4,
    plot=True,
    save_models=False,
):
    if seeds is None:
        seeds = [13, 17, 19, 23, 31][:n_models]
    else:
        seeds = seeds[:n_models]

    Xn, Xf, y_next, y_add, y_remove, y_stats, y_pair, scaler, cleaned = build_sequences(
        past_draws,
        seq_len,
    )

    validate_shapes(Xn, Xf, y_next, y_add, y_remove, y_stats, y_pair, seq_len)

    T = len(Xn)

    if T < 30:
        print("❌ داده کم است.")
        return {}

    if ENABLE_AUTO_FEATURE_SELECTION:
        auto_feature_selection_report(Xf, y_next, path=os.path.join(OUTPUT_DIR, "auto_feature_selection.csv"), top_k=20)

    t_train = int(0.70 * T)
    t_val = t_train + int(0.15 * T)

    Xn_tr, Xf_tr = Xn[:t_train], add_feature_noise(Xf[:t_train], noise_std=0.003)
    Xn_va, Xf_va = Xn[t_train:t_val], Xf[t_train:t_val]
    Xn_te, Xf_te = Xn[t_val:], Xf[t_val:]

    y_tr = {
        "out_next": y_next[:t_train],
        "out_add": y_add[:t_train],
        "out_remove": y_remove[:t_train],
        "out_stats": y_stats[:t_train],
        "out_pair": y_pair[:t_train],
    }

    y_va = {
        "out_next": y_next[t_train:t_val],
        "out_add": y_add[t_train:t_val],
        "out_remove": y_remove[t_train:t_val],
        "out_stats": y_stats[t_train:t_val],
        "out_pair": y_pair[t_train:t_val],
    }

    y_te = {
        "out_next": y_next[t_val:],
        "out_add": y_add[t_val:],
        "out_remove": y_remove[t_val:],
        "out_stats": y_stats[t_val:],
        "out_pair": y_pair[t_val:],
    }

    models = []
    member_weights = []

    for mi, seed in enumerate(seeds):
        print(f"🧪 آموزش عضو {mi + 1}/{len(seeds)} (seed={seed})")

        m = _train_single_member(
            seed,
            seq_len,
            lr,
            Xn_tr,
            Xf_tr,
            y_tr,
            Xn_va,
            Xf_va,
            y_va,
            plot_idx=(mi if plot else None),
        )

        models.append(m)

        w = compute_member_weight_from_val(
            m,
            Xn_va,
            Xf_va,
            y_va,
            seq_len=seq_len,
            cleaned=cleaned,
            idx_offset=t_train - seq_len,
        )

        member_weights.append(w)

        print(f"⭐ وزن عضو {mi + 1}: {w:.4f}")

        if save_models:
            now = datetime.now().strftime("%Y-%m-%d_%H-%M")
            path = os.path.join(MODEL_DIR, f"ensemble_m{mi + 1}_{now}.keras")
            m.save(path)
            print(f"💾 مدل عضو {mi + 1} ذخیره شد: {path}")

    member_weights = np.array(member_weights, dtype=np.float32)
    member_weights = member_weights / (np.sum(member_weights) + 1e-8)

    print("🎚️ وزن‌های نهایی ensemble:", np.round(member_weights, 4).tolist())

    def weighted_mean(items):
        arr = np.stack(items, axis=0)
        w = member_weights.reshape((-1,) + (1,) * (arr.ndim - 1))
        return np.sum(arr * w, axis=0)

    def ensemble_predict(Xn_, Xf_, training=False):
        pn, pa, pr, ps, pp = [], [], [], [], []

        for m in models:
            on, oa, or_, os_, op = _predict_member(m, Xn_, Xf_, training=training)
            pn.append(on)
            pa.append(oa)
            pr.append(or_)
            ps.append(os_)
            pp.append(op)

        return (
            weighted_mean(pn),
            weighted_mean(pa),
            weighted_mean(pr),
            weighted_mean(ps),
            weighted_mean(pp),
        )

    ypn_raw = ypa_raw = ypr_raw = yps_raw = ypp_raw = None
    ypt_raw = ypta_raw = yptr_raw = ypst_raw = yppt_raw = None

    if len(Xn_va):
        ypn_raw, ypa_raw, ypr_raw, yps_raw, ypp_raw = ensemble_predict(
            Xn_va,
            Xf_va,
            training=False,
        )

    if len(Xn_te):
        ypt_raw, ypta_raw, yptr_raw, ypst_raw, yppt_raw = ensemble_predict(
            Xn_te,
            Xf_te,
            training=False,
        )

    Tcal = 1.0

    if ypn_raw is not None and len(ypn_raw):
        Tcal = fit_temperature_on_val(
            y_va["out_next"].reshape(-1, N),
            ypn_raw.reshape(-1, N),
        )
        print(f"🌡️ Temperature (val-calibrated) = {Tcal:.3f}")

    def apply_temperature(p):
        if Tcal == 1.0:
            return p
        logits = _logit(p)
        return _sigmoid(logits / Tcal)

    def confidence_adjust(p):
        p = np.asarray(p, dtype=np.float32)
        mean_p = np.mean(p)
        std_p = np.std(p) + 1e-8
        z = (p - mean_p) / std_p
        z = np.clip(z, -2.5, 2.5)
        p2 = 0.5 * p + 0.5 * _sigmoid(z)
        return np.clip(p2, 1e-6, 1.0 - 1e-6)

    def eval_hits_rel(raw_tuple, y_true, idx_offset):
        if raw_tuple is None:
            return 0.0, 0.0

        pn, _, _, ps, pp = raw_tuple
        B = pn.shape[0]

        hits_selector = []
        hits_raw = []

        for i in range(B):
            prev_draw = cleaned[idx_offset + i + seq_len - 1]

            pnext = apply_temperature(pn[i])
            pnext = confidence_adjust(pnext)

            raw6 = top6_from_probs(pnext)

            pick6 = select_six_relational_v2(
                pnext,
                pp[i],
                ps[i],
                prev_draw,
                w_next=0.52,
                w_pair=0.22,
                w_stats=0.14,
                w_entropy=0.12,
                epsilon=0.0,
            )

            actual = set(np.where(y_true[i] > 0.5)[0] + 1)

            hits_raw.append(len(actual & set(raw6)))
            hits_selector.append(len(actual & set(pick6)))

        return float(np.mean(hits_selector)), float(np.mean(hits_raw))

    hits_val, raw_hits_val = eval_hits_rel(
        (ypn_raw, ypa_raw, ypr_raw, yps_raw, ypp_raw),
        y_va["out_next"],
        idx_offset=t_train - seq_len,
    )

    hits_test, raw_hits_test = eval_hits_rel(
        (ypt_raw, ypta_raw, yptr_raw, ypst_raw, yppt_raw),
        y_te["out_next"],
        idx_offset=t_val - seq_len,
    )

    # XGBoost Meta Learner: uses ensemble outputs + engineered last-step features as second-level input.
    xgb_models = None
    xgb_importances = []
    if ENABLE_XGBOOST_META and ypn_raw is not None and len(ypn_raw):
        meta_X = []
        meta_y = []
        for i in range(len(ypn_raw)):
            meta_X.append(np.concatenate([ypn_raw[i], yps_raw[i], Xf_va[i, -1, :]], axis=0))
            meta_y.append(y_va["out_next"][i])
        xgb_models, xgb_importances = train_xgboost_meta_learner(
            np.array(meta_X),
            np.array(meta_y),
            path=os.path.join(OUTPUT_DIR, "xgboost_meta_feature_importance.csv"),
        )

    Xn_last, Xf_last = Xn[-1:], Xf[-1:]
    pn1, pa1, pr1, ps1, pp1 = ensemble_predict(
        Xn_last,
        Xf_last,
        training=False,
    )

    prev_draw = cleaned[-1]

    p_next_final = apply_temperature(pn1[0])
    p_next_final = confidence_adjust(p_next_final)

    xgb_probs = None
    if xgb_models:
        meta_last = np.concatenate([pn1[0], ps1[0], Xf_last[0, -1, :]], axis=0)
        xgb_probs = predict_xgboost_meta(xgb_models, meta_last)
        if xgb_probs is not None:
            # Blend neural ensemble and XGBoost meta probabilities.
            p_next_final = np.clip(0.70 * p_next_final + 0.30 * xgb_probs, 1e-6, 1.0 - 1e-6)
            print("🌲 XGBoost meta probabilities با خروجی Ensemble ترکیب شد.")

    if ENABLE_ATTENTION_HEATMAP:
        save_attention_heatmap(
            p_next_final,
            pp1[0],
            path=os.path.join(OUTPUT_DIR, "attention_heatmap.png"),
            title="Final Number Probability Heatmap",
        )

    raw_top6 = top6_from_probs(p_next_final)

    pick6 = select_six_relational_v2(
        p_next_final,
        pp1[0],
        ps1[0],
        prev_draw,
        w_next=0.52,
        w_pair=0.22,
        w_stats=0.14,
        w_entropy=0.12,
        epsilon=0.0,
    )

    order = np.argsort(-p_next_final)
    backup6 = [n for n in (order + 1).tolist() if n not in set(pick6)][:6]

    save_probs_csv(p_next_final, os.path.join(OUTPUT_DIR, "probs_next.csv"))
    plot_top_probs(
        p_next_final,
        top_k=12,
        path=os.path.join(OUTPUT_DIR, "next_probs_top12.png"),
    )

    _ENSEMBLE["models"] = models
    _ENSEMBLE["weights"] = member_weights.tolist()
    _ENSEMBLE["seq_len"] = seq_len
    _ENSEMBLE["scaler"] = scaler
    _ENSEMBLE["temperature"] = Tcal
    _ENSEMBLE["cleaned"] = cleaned

    print(f"\n📈 Hits@6 selector (val/test): {hits_val:.3f} / {hits_test:.3f}")
    print(f"📈 Hits@6 raw_top6 (val/test): {raw_hits_val:.3f} / {raw_hits_test:.3f}")
    pick6_clean = [int(x) for x in pick6]
    raw_top6_clean = [int(x) for x in raw_top6]
    backup6_clean = [int(x) for x in backup6]
    
    print("🎯 Pick-6 selector:", sorted(pick6_clean))
    print("🎯 Raw Top-6:", sorted(raw_top6_clean))
    print("🧩 Backup:", sorted(backup6_clean))
    print(f"🗂️ خروجی‌ها: {OUTPUT_DIR}")

    bundle = {
        "timestamp": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "pick6": sorted(pick6_clean),
        "raw_top6": sorted(raw_top6_clean),
        "backup6": sorted(backup6_clean),
        "probs_next": p_next_final.tolist(),
        "top12_by_mean": sorted((order[:12] + 1).tolist()),
        "temperature": float(Tcal),
        "member_weights": member_weights.tolist(),
        "hits_val": float(hits_val),
        "hits_test": float(hits_test),
        "raw_hits_val": float(raw_hits_val),
        "raw_hits_test": float(raw_hits_test),
        "mc_runs_pick6": [],
        "xgboost_used": bool(xgb_models),
        "xgboost_probs": [] if xgb_probs is None else xgb_probs.tolist(),
        "xgboost_importances": xgb_importances,
    }

    _save_run_bundle(bundle)

    return {
        "pick6": sorted(pick6_clean),
        "raw_top6": sorted(raw_top6_clean),
        "backup6": sorted(backup6_clean),
        "hits_val": hits_val,
        "hits_test": hits_test,
        "raw_hits_val": raw_hits_val,
        "raw_hits_test": raw_hits_test,
        "temperature": Tcal,
        "member_weights": member_weights.tolist(),
        "probs_next": p_next_final.tolist(),
    }


def mc_dropout_on_ensemble(n_runs=5):
    if not _ENSEMBLE["models"]:
        print("⚠️ ابتدا train_and_predict_ensemble() را اجرا کن.")
        return {}

    seq_len = _ENSEMBLE["seq_len"]
    cleaned = _ENSEMBLE["cleaned"]
    Tcal = _ENSEMBLE["temperature"]
    weights = np.array(_ENSEMBLE["weights"], dtype=np.float32)

    Xn, Xf, y_next, y_add, y_remove, y_stats, y_pair, _, _ = build_sequences(
        past_draws,
        seq_len,
    )

    x_next_num, x_next_feat = Xn[-1:], Xf[-1:]
    prev_draw = cleaned[-1]

    runs_pick6 = []
    probs = []

    rng = np.random.default_rng()

    for r in range(n_runs):
        pn_members, ps_members, pp_members = [], [], []

        for m in _ENSEMBLE["models"]:
            out_next, _, _, out_stats, out_pair = m(
                [x_next_num, x_next_feat],
                training=True,
            )

            pn_members.append(out_next.numpy()[0])
            ps_members.append(out_stats.numpy()[0])
            pp_members.append(out_pair.numpy()[0])

        pn = np.average(np.stack(pn_members, axis=0), axis=0, weights=weights)
        ps = np.average(np.stack(ps_members, axis=0), axis=0, weights=weights)
        pp = np.average(np.stack(pp_members, axis=0), axis=0, weights=weights)

        logits = _logit(pn)
        pnT = _sigmoid(logits / Tcal)

        probs.append(pnT)

        pick = select_six_relational_v2(
            pnT,
            pp,
            ps,
            prev_draw,
            w_next=0.52,
            w_pair=0.22,
            w_stats=0.14,
            w_entropy=0.12,
            epsilon=0.0,
            rng=rng,
        )

        runs_pick6.append(sorted(pick))
        print(f"🔁 MC {r + 1}: {sorted(pick)}")

    arr = np.stack(probs, axis=0)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    confidence = save_uncertainty_csv(mean, std, path=os.path.join(OUTPUT_DIR, "bayesian_uncertainty.csv"))

    order = np.argsort(-mean)
    top12 = (order[:12] + 1).tolist()

    print("\n📊 MC-Dropout summary (ensemble)")
    print("Top-6 (mean probs-guided):", sorted(top12[:6]))

    for n in sorted(top12[:6]):
        print(f"  {n:2d}: std≈{std[n - 1]:.4f} | confidence≈{confidence[n - 1]:.3f}")

    try:
        runs = [d for d in os.listdir(PRED_DIR) if d.startswith("run_")]

        if runs:
            last = sorted(runs)[-1]
            bundle_path = os.path.join(PRED_DIR, last, "bundle.json")

            with open(bundle_path, "r", encoding="utf-8") as f:
                bundle = json.load(f)

            bundle["mc_runs_pick6"] = runs_pick6
            bundle["top12_by_mean"] = sorted(top12[:12])
            bundle = _convert_numpy_in_dict(bundle)

            with open(bundle_path, "w", encoding="utf-8") as f:
                json.dump(bundle, f, ensure_ascii=False, indent=2)

            print(f"🧩 MC نتایج به {bundle_path} افزوده شد.")

    except Exception as e:
        print(f"⚠️ خطا در ذخیرهٔ نتایج MC: {e}")

    return {
        "runs_pick6": runs_pick6,
        "mean_prob": mean.tolist(),
        "std_prob": std.tolist(),
        "confidence": confidence.tolist(),
        "top12_by_mean": top12,
    }


if __name__ == "__main__":
    set_seed_all(42)

    result = train_and_predict_ensemble(
        seq_len=40,
        n_models=5,
        lr=8e-4,
        plot=True,
        save_models=False,
    )

    print("\nنتیجه نهایی:", result)

    # mc = mc_dropout_on_ensemble(n_runs=5)