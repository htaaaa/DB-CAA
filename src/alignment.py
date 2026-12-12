"""Source-only preprocessing, target split, and column-level sparse transport."""
import math
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
RANKGAUSS_CLIP = 5.0
TEST_FRACTION = 0.4

def _stable_seed(*parts) -> int:
    text = '|'.join((str(part) for part in parts))
    value = 0
    for char in text:
        value = value * 131 + ord(char) & 2147483647
    return int(value)

def split_target(X_raw: np.ndarray, y_raw: np.ndarray, seed: int, target_index: int, test_fraction: float=TEST_FRACTION) -> dict:
    X = np.asarray(X_raw, dtype=float)
    y = np.asarray(y_raw, dtype=int)
    indices = np.arange(len(y))
    state = _stable_seed('aa-sada-split', seed, target_index)
    try:
        pool_idx, test_idx = train_test_split(indices, test_size=test_fraction, random_state=state, stratify=y)
    except ValueError:
        pool_idx, test_idx = train_test_split(indices, test_size=test_fraction, random_state=state)
    pool_idx, test_idx = (np.sort(pool_idx), np.sort(test_idx))
    return {'pool_idx': pool_idx, 'test_idx': test_idx, 'pool_positive_rate': float(y[pool_idx].mean()), 'test_positive_rate': float(y[test_idx].mean()), 'overlap': int(len(np.intersect1d(pool_idx, test_idx)))}

def fit_pool_scaler(X_pool: np.ndarray) -> dict:
    X = np.asarray(X_pool, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-12] = 1.0
    return {'mean': mean, 'std': std}

def apply_scaler(X: np.ndarray, scaler: dict) -> np.ndarray:
    return (np.asarray(X, dtype=float) - scaler['mean']) / scaler['std']

def random_anchors(n_pool: int, n_budget: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(_stable_seed('aa-sada-anchor', seed))
    return np.sort(rng.choice(int(n_pool), size=int(n_budget), replace=False).astype(int))

def anchor_budget(n_total: int, n_pool: int, rho: float) -> int:
    raw = int(round(rho * n_total))
    return int(max(4, min(raw, n_pool - 4)))

def draw_dual_class_anchors(y_pool, budget, seed, max_tries=50):
    y_pool = np.asarray(y_pool, dtype=int)
    offset = 0
    indices = random_anchors(len(y_pool), budget, seed + 4901)
    for _ in range(max_tries):
        indices = random_anchors(len(y_pool), budget, seed + 4901 + offset)
        labels = y_pool[indices]
        if 0 < int(labels.sum()) < len(labels):
            return (indices, int(offset), True)
        offset += 17
    return (indices, int(offset), False)

def smote_balance(X: np.ndarray, y: np.ndarray, seed: int, k: int=5):
    """Deterministic SMOTE with an explicit real-row mask.

    Returns (X_bal, y_bal, is_real).  Original rows keep their order and are
    flagged real; synthetic minority rows are appended.  No labels other than
    the source's own training labels are involved.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    pos, neg = (np.where(y == 1)[0], np.where(y == 0)[0])
    if not len(pos) or not len(neg):
        return (X.copy(), y.copy(), np.ones(len(y), dtype=bool))
    minority = pos if len(pos) < len(neg) else neg
    majority = neg if len(pos) < len(neg) else pos
    minority_label = 1 if len(pos) < len(neg) else 0
    n_synth = len(majority) - len(minority)
    real = np.ones(len(y), dtype=bool)
    if n_synth <= 0 or len(minority) < 2:
        return (X.copy(), y.copy(), real)
    rng = np.random.default_rng(seed + 1337)
    X_min = X[minority]
    kk = int(min(k, len(minority) - 1))
    d2 = np.sum((X_min[:, None, :] - X_min[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nn_idx = np.argsort(d2, axis=1)[:, :kk]
    refs = rng.integers(0, len(X_min), size=n_synth)
    choices = rng.integers(0, kk, size=n_synth)
    gaps = rng.random(n_synth)
    partners = X_min[nn_idx[refs, choices]]
    synth = X_min[refs] + gaps[:, None] * (partners - X_min[refs])
    y_synth = np.full(n_synth, minority_label, dtype=int)
    return (np.vstack([X, synth]), np.concatenate([y, y_synth]), np.concatenate([real, np.zeros(n_synth, dtype=bool)]))

def prepare_source_split(X_raw: np.ndarray, y_raw: np.ndarray, seed: int, source_index: int, val_fraction: float=0.2) -> dict:
    """Source-only split, then SMOTE -> z-score fitted on training rows."""
    X = np.asarray(X_raw, dtype=float)
    y = np.asarray(y_raw, dtype=int)
    indices = np.arange(len(y))
    train_idx, val_idx = train_test_split(indices, test_size=val_fraction, random_state=seed + 4049 * source_index, stratify=y)
    train_idx, val_idx = (np.sort(train_idx), np.sort(val_idx))
    X_bal, y_bal, real = smote_balance(X[train_idx], y[train_idx], seed)
    mean = X_bal.mean(axis=0)
    std = X_bal.std(axis=0)
    std[std < 1e-12] = 1.0
    return {'X': (X_bal - mean) / std, 'y': y_bal.astype(float), 'real': real, 'val_X': (X[val_idx] - mean) / std, 'val_y': y[val_idx], 'train_prior': float(y[train_idx].mean()), 'n_train_real': int(len(train_idx)), 'n_val': int(len(val_idx)), 'val_pos': int(y[val_idx].sum()), 'val_neg': int(len(val_idx) - y[val_idx].sum())}

def fit_rankgauss(X_fit: np.ndarray, arrays, seed: int, clip: float=RANKGAUSS_CLIP) -> dict:
    X_fit = np.asarray(X_fit, dtype=float)
    n = len(X_fit)
    n_quantiles = int(min(100, max(2, n)))
    qt = QuantileTransformer(n_quantiles=n_quantiles, output_distribution='normal', subsample=10000, random_state=int(seed))
    qt.fit(X_fit)
    transformed = [np.clip(np.asarray(qt.transform(np.asarray(a, dtype=float)), dtype=float), -clip, clip) for a in arrays]
    return {'transformer': qt, 'transformed': transformed, 'n_quantiles': n_quantiles}

def source_importance(source_z: np.ndarray, source_y: np.ndarray) -> dict:
    source_z = np.asarray(source_z, dtype=float)
    label = np.asarray(source_y, dtype=int)
    strength = np.zeros(source_z.shape[1], dtype=float)
    sign = np.ones(source_z.shape[1], dtype=float)
    for i in range(source_z.shape[1]):
        column = source_z[:, i]
        if np.std(column) < 1e-12:
            continue
        result = spearmanr(column, label)
        value = float(result.statistic) if np.isfinite(result.statistic) else 0.0
        strength[i] = abs(value)
        sign[i] = 1.0 if value >= 0 else -1.0
    denominator = float(strength.max()) + 1e-08
    return {'strength': strength, 'normalized': strength / denominator, 'sign': sign}

def sinkhorn_log(M: np.ndarray, a: np.ndarray | None=None, b: np.ndarray | None=None, eps: float=0.08, n_iter: int=50) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    n, m = M.shape
    a = np.full(n, 1.0 / n) if a is None else np.asarray(a, dtype=np.float64)
    b = np.full(m, 1.0 / m) if b is None else np.asarray(b, dtype=np.float64)
    a = a / a.sum()
    b = b / b.sum()
    K = -M / eps
    u = np.zeros(n)
    v = np.zeros(m)
    for _ in range(n_iter):
        log_b = np.log(b + 1e-300)
        v = log_b - _logsumexp(u[:, None] + K, axis=0)
        log_a = np.log(a + 1e-300)
        u = log_a - _logsumexp(K + v[None, :], axis=1)
    log_P = u[:, None] + K + v[None, :]
    P = np.exp(log_P - log_P.max())
    return P

def _logsumexp(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)

def build_ot_bridge(source_z: np.ndarray, target_all_z: np.ndarray, source_rg: np.ndarray, target_all_rg: np.ndarray, source_strength: np.ndarray, eps: float=0.08, top_k_frac: float=0.25, top_k_min: int=3, ks_threshold: float=0.05) -> dict:
    from scipy.stats import ks_2samp
    d_s = source_z.shape[1]
    d_t = target_all_z.shape[1]
    s_norm = np.asarray(source_strength, dtype=float)
    s_norm = np.clip(s_norm, 0.0, 1.0)
    D = np.zeros((d_s, d_t), dtype=float)
    for i in range(d_s):
        for j in range(d_t):
            D[i, j] = float(ks_2samp(source_z[:, i], target_all_z[:, j]).statistic)
    M_dir = D * (1.0 + 0.5 * s_norm[:, None])
    if d_t >= d_s:
        d_high, d_low = (d_t, d_s)
        M = M_dir.T
        a = np.full(d_high, 1.0 / d_high)
        b = np.full(d_low, 1.0 / d_low)
        P = sinkhorn_log(M, a=a, b=b, eps=eps)
        top_k = max(top_k_min, int(math.ceil(top_k_frac * d_high)))
        P = _sparsify_columns(P, top_k)
        xt_shared = target_all_rg @ P
        xt_shared = _rescale_std(xt_shared, target_all_rg[:, :d_low] if d_low <= d_t else target_all_rg)
        xs_shared = source_rg.copy()
        direction = 'up'
    else:
        d_high, d_low = (d_s, d_t)
        M = M_dir
        a = np.full(d_high, 1.0 / d_high)
        b = np.full(d_low, 1.0 / d_low)
        P = sinkhorn_log(M, a=a, b=b, eps=eps)
        top_k = max(top_k_min, int(math.ceil(top_k_frac * d_high)))
        P = _sparsify_columns(P, top_k)
        xs_shared = source_rg @ P
        xs_shared = _rescale_std(xs_shared, source_rg[:, :d_low])
        xt_shared = target_all_rg.copy()
        direction = 'down'
    dbar = (P * M).sum(axis=0)
    w = np.clip(1.0 - dbar, 0.25, 1.0)
    w = w / (w.mean() + 1e-12)
    sqw = np.sqrt(w)
    xs_shared = xs_shared * sqw[None, :]
    xt_shared = xt_shared * sqw[None, :]
    n_eff = int(np.sum(np.abs(P) > 1e-08))
    return {'xs_shared': np.asarray(xs_shared, dtype=np.float32), 'xt_shared': np.asarray(xt_shared, dtype=np.float32), 'xt_full': np.asarray(target_all_rg, dtype=np.float32), 'd_low': int(d_low), 'd_t': int(d_t), 'P': P, 'w': w, 'dbar': dbar, 'direction': direction, 'n_eff_mappings': n_eff, 'ks_matrix': D}

def _sparsify_columns(P: np.ndarray, top_k: int) -> np.ndarray:
    P = P.copy()
    d_high, d_low = P.shape
    k = min(top_k, d_high)
    for j in range(d_low):
        col = P[:, j]
        order = np.argsort(col)[::-1]
        keep = order[:k]
        mask = np.zeros(d_high, dtype=bool)
        mask[keep] = True
        col[~mask] = 0.0
        s = col.sum()
        if s > 1e-12:
            col /= s
        else:
            col[:] = 1.0 / d_high
        P[:, j] = col
    return P

def _rescale_std(combined: np.ndarray, reference: np.ndarray) -> np.ndarray:
    combined = combined.astype(np.float64, copy=True)
    for j in range(combined.shape[1]):
        ref_col = reference[:, j % reference.shape[1]]
        target_std = float(np.std(ref_col))
        cur_std = float(np.std(combined[:, j]))
        if cur_std > 1e-08 and target_std > 1e-08:
            combined[:, j] *= target_std / cur_std
    return combined
