"""semisl_stream.py - semi-supervised learning on a drifting stream with only the first batch labelled
(extreme verification latency), first-pass check (S). CPU.

    python p3/semisl_stream.py --model compose     # compose | apt
Stream (synthetic, as allowed by registry 14.2): 4 classes, 2-D Gaussians (std 0.6) whose centres rotate by 180
degrees about the origin over 100 steps (gradual drift, the standard COMPOSE / APT setting); 200 points per step;
labels only for step 0. Metric: mean accuracy over steps 1-99 (each step predicted before it is used).
Reference: a static 5-NN classifier trained on step 0. Pass: mean accuracy above the reference.
Workshop deviation: the registry also names SEA / rotating-hyperplane streams; those have no cluster structure,
which both methods assume, so the drifting-Gaussian stream is used.

COMPOSE (Dyer et al. 2014): label spreading (k-NN graph, scikit-learn) on the current labelled core + the new batch,
then core-support extraction per class; Workshop: alpha-shape compaction replaced by keeping the densest 30 % of
each class (k-NN distance), which plays the same role (cores of the class distribution).
APT (Krempl 2011, arbitrary sub-population tracker): Gaussian components (2 per class, from k-means on step 0)
tracked by EM on every new batch with a constant-velocity prediction of each centre; a point takes the class of
its most responsible component.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import finish, make_run, seed  # noqa: E402

K, STEPS, NPS = 4, 100, 200


def stream(rng):
    base = np.array([[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]])
    out = []
    for t in range(STEPS):
        a = np.pi * t / (STEPS - 1)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        y = rng.integers(0, K, NPS)
        x = (base @ R.T)[y] + rng.normal(0, 0.6, (NPS, 2))
        out.append((x, y))
    return out


def knn_pred(xl, yl, x, k=5):
    d = ((x[:, None] - xl[None]) ** 2).sum(-1)
    nn_ = np.argsort(d, 1)[:, :k]
    return np.array([np.bincount(yl[r], minlength=K).argmax() for r in nn_])


def compose(data, run):
    from sklearn.semi_supervised import LabelSpreading
    xl, yl = data[0]
    accs = []
    for t in range(1, STEPS):
        x, y = data[t]
        X = np.concatenate([xl, x])
        Y = np.concatenate([yl, -np.ones(len(x), int)])
        ls = LabelSpreading(kernel="knn", n_neighbors=7, max_iter=100).fit(X, Y)
        pred = ls.transduction_[len(xl):]
        accs.append((pred == y).mean())
        run.log(t, acc=float(accs[-1]))
        cores, labs = [], []
        for c in range(K):                                                    # core support extraction
            pts = x[pred == c]
            if len(pts) < 5:
                continue
            d = np.sort(((pts[:, None] - pts[None]) ** 2).sum(-1), 1)[:, min(5, len(pts) - 1)]
            keep = pts[np.argsort(d)[: max(3, int(0.3 * len(pts)))]]
            cores.append(keep)
            labs.append(np.full(len(keep), c))
        xl, yl = np.concatenate(cores), np.concatenate(labs)
    return float(np.mean(accs))


def apt(data, run, rng):
    from sklearn.cluster import KMeans
    x0, y0 = data[0]
    mu, cov, cls, wts = [], [], [], []
    for c in range(K):
        pts = x0[y0 == c]
        km = KMeans(2, n_init=5, random_state=int(rng.integers(1e9))).fit(pts)
        for j in range(2):
            p = pts[km.labels_ == j]
            mu.append(p.mean(0))
            cov.append(np.cov(p.T) + 1e-3 * np.eye(2))
            cls.append(c)
            wts.append(len(p))
    mu, cov, cls = np.array(mu), np.array(cov), np.array(cls)
    w = np.array(wts, float) / sum(wts)
    vel = np.zeros_like(mu)
    accs = []
    for t in range(1, STEPS):
        x, y = data[t]
        pred_mu = mu + vel                                                    # constant-velocity prediction
        m = pred_mu.copy()
        for _ in range(10):                                                   # EM on the new batch
            inv = np.linalg.inv(cov)
            diff = x[:, None] - m[None]
            ll = -0.5 * np.einsum("nki,kij,nkj->nk", diff, inv, diff) - 0.5 * np.log(np.linalg.det(cov)) + np.log(w)
            r = np.exp(ll - ll.max(1, keepdims=True))
            r /= r.sum(1, keepdims=True)
            nk = r.sum(0) + 1e-6
            m = (r.T @ x) / nk[:, None]
            diff = x[:, None] - m[None]
            cov = np.einsum("nk,nki,nkj->kij", r, diff, diff) / nk[:, None, None] + 1e-3 * np.eye(2)
            w = nk / nk.sum()
        pred = cls[r.argmax(1)]
        accs.append((pred == y).mean())
        run.log(t, acc=float(accs[-1]))
        vel = 0.5 * vel + 0.5 * (m - mu)
        mu = m
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["compose", "apt"])
    ap.add_argument("--max-min", type=float, default=30)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    data = stream(np.random.default_rng(777))                             # same stream for every model and seed
    run = make_run(f"semi_{a.model}", "SEMISL_A", "S-fit", a.max_min)
    acc = compose(data, run) if a.model == "compose" else apt(data, run, rng)
    x0, y0 = data[0]
    ref = float(np.mean([(knn_pred(x0, y0, x) == y).mean() for x, y in data[1:]]))
    ok = acc > ref
    finish(run, "pass" if ok else "fail", "above the static step-0 classifier" if ok else
           "not above the static step-0 classifier", "mean stream accuracy (steps 1-99)", acc, ref,
           "4 rotating Gaussian classes, 100 steps x 200 points, only step 0 labelled")


if __name__ == "__main__":
    main()
