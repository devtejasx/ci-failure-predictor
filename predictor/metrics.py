import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def flaky_threshold(y, p, w, max_miss=0.05):
    """Lowest threshold at which at most max_miss of real failures would be called safe to rerun."""
    y, p, w = map(np.asarray, (y, p, w))
    real = w[y == 0].sum()
    for t in np.unique(p):
        if w[(y == 0) & (p >= t)].sum() <= max_miss * real:
            return float(t)
    return float(np.nextafter(p.max(), 2))


def calibration_error(y, p, w, bins=10):
    y, p, w = map(np.asarray, (y, p, w))
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(np.average(y[b == i], weights=w[b == i]) - np.average(p[b == i], weights=w[b == i])) * w[b == i].sum()
                     for i in np.unique(b)) / w.sum())


def within_repo_auc(y, p, w, repo):
    """AUC inside each repo, so knowing a repo's flaky rate earns nothing."""
    y, p, w, repo = map(np.asarray, (y, p, w, repo))
    parts = [(roc_auc_score(y[m], p[m], sample_weight=w[m]), min(y[m].sum(), (1 - y[m]).sum()))
             for m in (repo == r for r in np.unique(repo)) if min(y[m].sum(), (1 - y[m]).sum()) >= 5]
    return float(np.average([a for a, _ in parts], weights=[n for _, n in parts])) if parts else float("nan")


def score(y, p, w, repo, threshold):
    y, p, w = map(np.asarray, (y, p, w))
    call = p >= threshold
    return dict(
        auc=float(roc_auc_score(y, p, sample_weight=w)), repo_auc=within_repo_auc(y, p, w, repo),
        ap=float(average_precision_score(y, p, sample_weight=w)), brier=float(brier_score_loss(y, p, sample_weight=w)),
        ece=calibration_error(y, p, w), caught=float(np.average(call[y == 1], weights=w[y == 1])),
        missed_bugs=float(np.average(call[y == 0], weights=w[y == 0])))


def bootstrap(groups, fn, n=300, seed=0):
    """95% interval from resampling whole incidents, since failures in one incident are not independent."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    index = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = []
    for _ in range(n):
        i = np.concatenate([index[j] for j in rng.integers(0, len(index), len(index))])
        try:
            v = fn(i)
        except ValueError:
            continue
        if np.isfinite(v):
            out.append(v)
    return [float(x) for x in np.percentile(out, [2.5, 97.5])] if len(out) > n / 2 else [float("nan")] * 2
