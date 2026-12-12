"""DB-CAA model experiments. Python 3.11, CPU.

Install: python -m pip install -r requirements.txt
Smoke test: python src/run_experiments.py --demo
Example: python src/run_experiments.py --data data/paper19 --direction P2A --target EQ --protocol inductive
Full grid: python src/run_experiments.py --data data/paper19 --budget n15 5 n0 --seeds 0 1 2 3 4

Provide cleaned metric data under data/paper19/<family>/<project>.npz with arrays
X (numeric samples x metrics) and y (binary labels, 1 = defective). Use the
same column order within each family. Keep the cleaned module order unchanged
when comparing split indices. No benchmark data are bundled. Each output line
is a JSON object for one target, seed and budget. Redirect stdout to save it.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score, recall_score
from sklearn.model_selection import train_test_split
import alignment as al
from train import train, CFG

PROJECTS = {
    "PROMISE": ["ant-1.7", "camel-1.6", "jedit-4.2", "log4j-1.2", "lucene-2.4",
                "poi-3.0", "synapse-1.2", "velocity-1.6", "xalan-2.6", "xerces-1.4.4"],
    "AEEEM": ["EQ", "JDT", "LC", "ML", "PDE"],
    "JIRA": ["activemq-5.0.0", "derby-10.2.1.6", "groovy-1_5_7", "hbase-0.94.0"],
}
DIRECTIONS = {"P2A": ("PROMISE", "AEEEM"), "P2J": ("PROMISE", "JIRA"),
              "A2P": ("AEEEM", "PROMISE")}
VARIANTS = ["full", "no-domain", "no-private", "equal-loss", "no-balance",
            "dense", "no-quality", "equal-fusion", "coral", "mmd",
            "projected-private", "lifted-private"]


def read_project(path):
    with np.load(path, allow_pickle=False) as data:
        x, y = np.asarray(data["X"], float), np.asarray(data["y"])
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError(f"Invalid feature/label arrays in {path}")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f"Expected both binary classes in {path}")
    return x, y.astype(int)


def source_views(projects, seed):
    z, ranks, labels = [], [], []
    for pos, (x, y) in enumerate(projects):
        indices, _ = train_test_split(np.arange(len(y)), test_size=.2,
                                      random_state=seed + 4049 * pos, stratify=y)
        raw = x[np.sort(indices)]
        ranks.append(al.fit_rankgauss(raw, [raw], seed)["transformed"][0])
        # SMOTE affects scaling only. No synthetic source rows train the network.
        part = al.prepare_source_split(x, y, seed, pos)
        z.append(part["X"][part["real"]])
        labels.append(part["y"][part["real"]])
    return np.vstack(z), np.vstack(ranks), np.concatenate(labels).astype(int)


def map_metrics(source, x, pool, seed, protocol, variant):
    z, ranks, ys = source
    fit = pool if protocol == "inductive" else np.arange(len(x))
    target = al.fit_rankgauss(x[fit], [x], seed)["transformed"][0]
    scaled = np.clip(al.apply_scaler(x, al.fit_pool_scaler(x[fit])), -10., 10.)
    importance = al.source_importance(z, ys)["normalized"]
    mapping = al.build_ot_bridge(z, scaled[fit], ranks, target[fit], importance,
                                 top_k_frac=1. if variant == "dense" else .25)
    w = np.sqrt(mapping["w"])
    if protocol == "inductive":
        shared = target
        if x.shape[1] >= z.shape[1]:
            shared = target @ mapping["P"]
            ref = target[fit, :mapping["d_low"]].std(axis=0)
            std = shared[fit].std(axis=0)
            ratio = np.divide(ref, std, out=np.ones_like(std), where=(ref > 1e-8) & (std > 1e-8))
            shared = shared * ratio
        mapping["xt_shared"] = (shared * w).astype(np.float32)
        mapping["xt_full"] = target.astype(np.float32)
    if variant == "no-quality":
        for name in ("xs_shared", "xt_shared"):
            mapping[name] = (mapping[name].astype(float) / w).astype(np.float32)
    if variant in ("projected-private", "lifted-private"):
        if protocol != "transductive":
            raise ValueError("The input-geometry controls use the transductive protocol.")
        raw = mapping["xt_full"].astype(float)
        aligned = mapping["xt_shared"].astype(float)
        dt, dl = mapping["d_t"], mapping["d_low"]
        if dt > dl:
            if variant == "projected-private":
                u, sigma, _ = np.linalg.svd(mapping["P"], full_matrices=False)
                u = u[:, sigma > 1e-10]
                changed = raw @ (u @ u.T)
            else:
                q, _ = np.linalg.qr(np.random.default_rng(2026).normal(size=(dt, dl)))
                changed = aligned @ q.T
            changed *= np.linalg.norm(raw) / (np.linalg.norm(changed) + 1e-12)
        else:
            changed = raw if variant == "projected-private" else aligned
        mapping["xt_full"] = changed.astype(np.float32)
    return mapping


def label_indices(pool, y_pool, n_total, budget, seed, sampling):
    if budget == "n0":
        return np.empty(0, dtype=int)
    count = max(1, min(15, len(pool)-4)) if budget == "n15" else al.anchor_budget(n_total, len(pool), .05)
    if not 0 < count < len(pool):
        raise ValueError("The candidate pool is too small for the requested budget.")
    if sampling == "single":
        chosen = al.random_anchors(len(pool), count, seed + 4901)
    else:
        chosen, _, ok = al.draw_dual_class_anchors(y_pool, count, seed)
        if not ok:
            raise ValueError("Could not draw both classes. Use --sampling single for fallback.")
    return pool[chosen]


def predict(mapping, ys, anchors, observed, pool, test, seed, variant):
    if not len(observed) and variant != "full":
        raise ValueError("Use --variant full for the source-only zero-label reference.")
    payload = {k: mapping[k] for k in ("d_low", "d_t", "xt_shared", "xt_full")}
    payload.update(xs=mapping["xs_shared"], ys=ys, anchor_idx=anchors,
                   anchor_y=observed, test_idx=test, rest_idx=np.setdiff1d(pool, anchors))
    source_only = len(np.unique(observed)) < 2
    # With no labels the reference is purely supervised. A single-class draw
    # disables local supervision and fusion but retains unlabeled adaptation.
    arm = {"no-domain":"NoAdv", "coral":"CORAL-5pct", "mmd":"MMD-5pct"}.get(variant, "DANN-5pct")
    result = train(payload, arm if len(anchors) else "NoAdv", seed,
                   cfg=dict(CFG, eta=1.) if variant == "equal-loss" else None,
                   source_only=source_only, private=variant != "no-private",
                   target_balance=variant != "no-balance")
    if variant == "equal-fusion" and not source_only:
        logits = .5*torch.tensor(result["test_logit_ot"]) + .5*torch.tensor(result["test_logit_full"])
        result.update(beta=.5, test_prob=torch.sigmoid(logits).tolist())
    return result


def evaluate(y, prob):
    pred = np.asarray(prob) >= .5
    recalls = recall_score(y, pred, labels=[0,1], average=None, zero_division=0)
    return dict(AUC=float(roc_auc_score(y, prob)), F1=float(f1_score(y, pred, zero_division=0)),
                MCC=float(matthews_corrcoef(y, pred)), GMean=float(np.sqrt(recalls.prod())))


def synthetic():
    rng = np.random.default_rng(41)
    def project(n, dim):
        x = rng.normal(size=(n, dim))
        return x, (rng.random(n) < expit(x[:,0]-x[:,1])).astype(int)
    return [project(120, 5)], project(100, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true")
    inputs.add_argument("--data", type=Path)
    parser.add_argument("--direction", choices=DIRECTIONS)
    parser.add_argument("--target")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--budget", nargs="+", choices=["n0","n15","5"], default=["n15"])
    parser.add_argument("--sampling", choices=["covering","single"], default="covering")
    parser.add_argument("--protocol", choices=["inductive","transductive"], default="transductive")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    args = parser.parse_args()
    if args.target and not args.demo and not any(args.target in PROJECTS[t] for d, (_, t) in DIRECTIONS.items()
                                                  if not args.direction or args.direction == d):
        parser.error("Unknown target for this direction.")
    for direction in (["demo"] if args.demo else [args.direction] if args.direction else DIRECTIONS):
        if args.demo:
            sources, example = synthetic()
            targets = ["synthetic"]
        else:
            sf, tf = DIRECTIONS[direction]
            sources = [read_project(args.data / sf / (n+".npz")) for n in PROJECTS[sf]]
            targets = PROJECTS[tf]
        for seed in args.seeds:
            source = source_views(sources, seed)
            for index, name in enumerate(targets):
                if args.target and not args.demo and name != args.target:
                    continue
                x, y = example if args.demo else read_project(args.data / tf / (name+".npz"))
                split = al.split_target(x, y, seed, index)
                pool, test = split["pool_idx"], split["test_idx"]
                mapping = map_metrics(source, x, pool, seed, args.protocol, args.variant)
                for budget in args.budget:
                    idx = label_indices(pool, y[pool], len(y), budget, seed, args.sampling)
                    result = predict(mapping, source[2], idx, y[idx], pool, test, seed, args.variant)
                    print(json.dumps(dict(project=name, direction=direction, seed=seed,
                                          budget=budget, n_labels=len(idx), protocol=args.protocol,
                                          sampling=args.sampling, variant=args.variant,
                                          private_weight=result["beta"],
                                          **evaluate(y[test], result["test_prob"])), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
