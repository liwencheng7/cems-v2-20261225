"""Evaluate matched held-out predictions and fit new components on inner OOF only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import StandardScaler

from pack_probabilities import pack


def metrics(gold, pred, maximum):
    result = []
    for y, p in zip(gold.T, pred.T):
        correlation_defined = np.ptp(y) > 0 and np.ptp(p) > 0
        result.append({
            "mae": float(np.abs(y - p).mean()), "rmse": float(np.sqrt(np.mean((y-p)**2))),
            "pearson": float(pearsonr(y, p).statistic) if correlation_defined else None,
            "spearman": float(spearmanr(y, p).statistic) if correlation_defined else None,
            "qwk": float(cohen_kappa_score(np.rint(y), np.rint(p), labels=list(range(1, maximum + 1)),
                                           weights="quadratic")),
        })
    macro = {key: float(np.mean([r[key] for r in result])) if all(r[key] is not None for r in result)
             else None for key in result[0]}
    return {"per_dimension": result, "macro": macro}


def neighbor_features(emb, gold, train, held):
    similarities = emb[held] @ emb[train].T
    near = np.argsort(-similarities, axis=1, kind="stable")[:, :5]
    similarity = np.take_along_axis(similarities, near, axis=1)
    values = gold[train][near]
    weights = np.maximum(similarity, .01)
    knn = (values * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None]
    return knn, similarity.mean(axis=1), values.std(axis=1)


def frozen_ridge(emb, gold, train, held):
    x = emb[train]
    center = x.mean(axis=0)
    x = x - center
    y = gold[train]
    mean = y.mean(axis=0)
    dual = np.linalg.solve(x @ x.T + 10 * np.eye(len(train)), y - mean)
    return np.clip((emb[held] - center) @ x.T @ dual + mean, 1, 5)


def fusion(base, modifiers, gold, train, gated):
    n, dims, branches = base.shape
    result = np.empty((n, dims))
    for d in range(dims):
        # Qwen is reference logit. Learn a shared intercept per dimension for comparability.
        x = base[:, d, :]
        z = StandardScaler().fit(modifiers[train, d]).transform(modifiers[:, d])
        width = branches + (z.shape[1] if gated else 0)

        def predict(params, use):
            weights = np.zeros((len(use), branches))
            weights[:, 1:] = params[:branches - 1]
            if gated:
                weights[:, 1] += z[use] @ params[branches - 1:-1]
            return (x[use] * softmax(weights, axis=1)).sum(axis=1) + params[-1]

        def objective(params):
            residual = predict(params, train) - gold[train, d]
            smooth_mae = np.sqrt(residual**2 + .03**2).mean()
            return smooth_mae + .005 * (params[:-1]**2).sum()

        fit = minimize(objective, np.zeros(width), method="L-BFGS-B",
                       bounds=[(-4., 4.)] * (width - 1) + [(-.5, .5)])
        if not fit.success:
            raise RuntimeError(fit.message)
        result[:, d] = predict(fit.x, np.arange(n))
    return result


def within_subset_delta(gold, pred, reference, groups, seed=20261126, repeats=2000):
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    mae = []
    rank = []
    for _ in range(repeats):
        idx = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        y, p, r = gold[idx], pred[idx], reference[idx]
        mae.append((np.abs(y - p) - np.abs(y - r)).mean())
        if all((np.ptp(z, axis=0) > 0).all() for z in (y, p, r)):
            ranks = rankdata(np.column_stack([y, p, r]), axis=0)
            ranks -= ranks.mean(axis=0)
            ranks /= np.linalg.norm(ranks, axis=0)
            gy, gp, gr = np.split(ranks, 3, axis=1)
            rank.append(float((gy * (gp - gr)).sum(axis=0).mean()))
    return {"delta_mae_ci95": np.quantile(mae, (.025, .975)).tolist(),
            "delta_spearman_ci95": np.quantile(rank, (.025, .975)).tolist() if len(rank) >= .95 * repeats else None,
            "rank_resamples_defined": len(rank)}


def run(task, cached_only):
    source = Path(f"input/{task}/data.json").read_bytes()
    data = json.loads(source)
    rows = data["rows"]
    dims = data["dimensions"]
    out = Path("output") / task
    emb = np.load(Path(f"input/{task}/frozen.npy")).astype(np.float64)
    assert emb.shape[0] == len(rows)
    gold = np.array([r["gold"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    kinds = np.array([r["kind"] for r in rows])
    mapping = None
    if (out / "mapping_distance.json").exists():
        raw = json.loads((out / "mapping_distance.json").read_bytes())
        assert [r[0] for r in raw] == [r["id"] for r in rows]
        mapping = np.array([r[1:] for r in raw], dtype=float)
    matched_ridge = None
    if (out / "frozen_large_ridge.npz").exists():
        with np.load(out / "frozen_large_ridge.npz") as archive:
            assert archive["ids"].tolist() == [r["id"] for r in rows]
            matched_ridge = archive["predictions"]
        assert matched_ridge.shape == (5, *gold.shape)
    assert all(len(np.unique(folds[groups == k])) == 1 for k in np.unique(groups))
    ordinal = None
    score_fingerprint = None
    if not cached_only:
        path = out / "ordinal_scores.npz"
        if not path.exists():
            path = pack(task)
        with np.load(path) as archive:
            assert archive["data_sha256"].item() == hashlib.sha256(source).hexdigest()
            ordinal = archive["array"].astype(np.float64)
            score_fingerprint = archive["score_fingerprint"].item()
        assert ordinal.shape == (5, len(rows), len(dims), 6) and np.isfinite(ordinal).all()
        assert np.allclose(ordinal[..., :5].sum(axis=-1), 1)
    pred = {"cems_v1": np.array([r["v1"] for r in rows])}
    role_index = {(r["outer"], r["id"]): r for r in data["roles"]}

    def add(name, values, indices):
        if name not in pred:
            pred[name] = np.full_like(gold, np.nan)
        pred[name][indices] = np.clip(values[indices], 1, 5)

    for outer in range(5):
        train, held = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
        roles = [role_index[outer, r["id"]] for r in rows]
        llm = np.array([r["qwen"] for r in roles])
        with np.load(out / f"encoder_outer_{outer}.npz") as archive:
            encoder = archive["predictions"]
        knn, s, spread = np.empty_like(gold), np.empty(len(rows)), np.empty_like(gold)
        ridge = np.empty_like(gold)
        for inner in range(5):
            pool = np.flatnonzero((folds != inner) & (folds != outer))
            val = np.flatnonzero(folds == inner)
            knn[val], s[val], spread[val] = neighbor_features(emb, gold, pool, val)
            ridge[val] = frozen_ridge(emb, gold, pool, val)
        similar = np.broadcast_to(s[:, None], spread.shape)
        neighbor = np.stack([similar, spread], axis=-1)
        add("cached_qwen", llm, held)
        add("frozen_bge_knn", knn, held)
        add("frozen_bge_ridge", ridge, held)
        add("finetuned_bge", encoder, held)
        original_base = np.stack([llm, knn, ridge], axis=-1)
        add("fixed_cached_qwen_frozen_ridge", fusion(original_base, neighbor, gold, train, False), held)
        old_base = np.stack([llm, knn, encoder], axis=-1)
        add("fixed_cached_qwen_encoder", fusion(old_base, neighbor, gold, train, False), held)
        add("fixed_cached_qwen_encoder_without_knn",
            fusion(old_base[:, :, [0, 2]], neighbor, gold, train, False), held)
        if matched_ridge is not None:
            large = matched_ridge[outer]
            add("frozen_large_ridge", large, held)
            large_base = np.stack([llm, knn, large], axis=-1)
            add("fixed_cached_qwen_frozen_large_ridge", fusion(large_base, neighbor, gold, train, False), held)
        cached_gate = fusion(old_base, neighbor, gold, train, True)
        add("gated_cached_qwen_encoder", cached_gate, held)
        candidates = [("cached_gated_joint", old_base, cached_gate)]
        if ordinal is not None:
            p = ordinal[outer, ..., :5]
            expected = p @ np.arange(1., 6.)
            hard = p.argmax(-1) + 1.
            entropy = -(p * np.log(np.maximum(p, 1e-30))).sum(-1)
            full_features = np.concatenate([neighbor, entropy[..., None]], axis=-1)
            add("ordinal_argmax", hard, held)
            add("ordinal_expectation", expected, held)
            for label, score in (("argmax", hard), ("expectation", expected)):
                offset = np.median(gold[train] - score[train], axis=0)
                add(f"ordinal_{label}_offset", score + np.clip(offset, -.5, .5), held)
                iso = np.column_stack([
                    IsotonicRegression(out_of_bounds="clip").fit(score[train, j], gold[train, j])
                    .predict(score[:, j]) for j in range(len(dims))
                ])
                add(f"ordinal_{label}_isotonic", iso, held)
            base = np.stack([expected, knn, encoder], axis=-1)
            add("fixed_ordinal_encoder", fusion(base, neighbor, gold, train, False), held)
            add("fixed_ordinal_encoder_without_knn",
                fusion(base[:, :, [0, 2]], neighbor, gold, train, False), held)
            add("gated_ordinal_encoder_neighbor_only", fusion(base, neighbor, gold, train, True), held)
            gate = fusion(base, full_features, gold, train, True)
            add("gated_ordinal_encoder_entropy", gate, held)
            candidates.append(("cems_v2", base, gate))
        extra = {"": np.empty((len(rows), 0))}
        if mapping is not None:
            present = mapping[:, 0] == 1
            center = np.median(mapping[train[present[train]], 1])
            distance = np.where(present, mapping[:, 1], center)
            extra["_mapping_available"] = mapping[:, :1]
            extra["_mapping_distance"] = np.column_stack([present, distance])
        for name, base, gate in candidates:
            residual = gold[train] - gate[train]
            for suffix, mapping_features in extra.items():
                corrected = gate.copy()
                for d in range(len(dims)):
                    # Other dimensions are residual covariates for the target trait.
                    others = np.delete(base, d, axis=1).reshape(len(rows), -1)
                    x = np.column_stack([others, mapping_features])
                    z = StandardScaler().fit(x[train]).transform(x)
                    corrected[:, d] += Ridge(alpha=100).fit(z[train], residual[:, d]).predict(z)
                add(name + suffix, corrected, held)
    assert all(np.isfinite(p).all() for p in pred.values())
    maximum = 7 if task == "wang" else 5
    scale = lambda a: 1 + (a - 1) * (maximum - 1) / 4
    y = scale(gold)
    strata = {"all": np.ones(len(rows), dtype=bool)}
    if task == "wang":
        strata.update({k: kinds == k for k in np.unique(kinds)})
    comparisons = {
        "finetuned_bge": "cems_v1",
        "fixed_cached_qwen_encoder": "fixed_cached_qwen_frozen_ridge",
        "gated_cached_qwen_encoder": "fixed_cached_qwen_encoder",
        "fixed_cached_qwen_encoder_without_knn": "fixed_cached_qwen_encoder",
        "cached_gated_joint": "gated_cached_qwen_encoder",
        "ordinal_expectation": "ordinal_argmax",
        "fixed_ordinal_encoder_without_knn": "fixed_ordinal_encoder",
        "gated_ordinal_encoder_entropy": "gated_ordinal_encoder_neighbor_only",
        "cems_v2": "cached_gated_joint",
    }
    report = {}
    for name, use in strata.items():
        report[name] = {"n": int(use.sum()), "methods": {}}
        for method, p in pred.items():
            report[name]["methods"][method] = metrics(y[use], scale(p)[use], maximum)
        if name not in ("all", "novel_metaphor"):
            continue
        for method, alternatives in comparisons.items():
            if method in pred:
                references = [alternatives]
                if method in ("cached_gated_joint", "cems_v2"):
                    references.append("cems_v1")
                if matched_ridge is not None and method == "fixed_cached_qwen_encoder":
                    references.append("fixed_cached_qwen_frozen_large_ridge")
                for reference in references:
                    report[name]["methods"][method]["paired_vs_" + reference] = within_subset_delta(
                        y[use], scale(pred[method])[use], scale(pred[reference])[use], groups[use])
        reference = "cached_gated_joint" if cached_only else "cems_v2"
        if mapping is not None:
            method = reference + "_mapping_distance"
            control = reference + "_mapping_available"
            report[name]["methods"][method]["paired_vs_" + control] = within_subset_delta(
                y[use], scale(pred[method])[use], scale(pred[control])[use], groups[use])
    doc = {"dimensions": dims, "scale": [1, maximum], "strata": report,
           "data_sha256": hashlib.sha256(source).hexdigest(), "score_fingerprint": score_fingerprint,
           "predictions": [{"id": r["id"], "group": r["group"], "fold": r["fold"], "kind": r["kind"],
                            "text": r["text"], "gold": y[i].tolist(),
                            **{m: scale(p[i]).tolist() for m, p in pred.items()}} for i, r in enumerate(rows)]}
    if ordinal is not None:
        mass = ordinal[folds, np.arange(len(rows)), :, 5]
        doc["ordinal_digit_mass"] = {
            name: {d: np.quantile(mass[use, j], [.1, .5, .9]).tolist() for j, d in enumerate(dims)}
            for name, use in strata.items()
        }
    path = out / ("cached_fusion.json" if cached_only else "cems_v2.json")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["cogmed", "wang"])
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    run(args.task, args.cached_only)
