#!/usr/bin/env python3
"""Evaluate CEMS Evidence Agent V2 (Digit, Continuous, Blend) & Dual-Logit Quality Gate.

Supports:
  - `--mode pilot`: fast 60-item paired standalone audit (rubric vs evidence, digit & cont).
  - `--mode full`: full 5x4 nested group-disjoint CV with 2,000-draw paired bootstrap CIs,
    comparing V1 1-logit gate vs V2 Dual-Logit Quality Gate vs +ev_ordinal Ridge calibration.
  - `--replay-v1`: zero-GPU offline benchmark of the Dual-Logit Quality Gate on cached
    `output/{cogmed,wang}.sqlite`.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import StandardScaler

from evidence_v2 import verify_card
from fusion_reference import fusion as fusion_v1, neighbor_features
from score_aes import connect, read_task


def calibrate(score: np.ndarray, gold: np.ndarray, train: np.ndarray) -> np.ndarray:
    return np.column_stack([
        IsotonicRegression(out_of_bounds="clip").fit(score[train, d], gold[train, d]).predict(score[:, d])
        for d in range(gold.shape[1])
    ])


def compute_metrics(gold: np.ndarray, pred: np.ndarray, max_scale: int) -> dict:
    dims = gold.shape[1]
    maes = np.abs(gold - pred).mean(axis=0)
    rmses = np.sqrt(((gold - pred) ** 2).mean(axis=0))
    rhos = [float(spearmanr(gold[:, d], pred[:, d]).statistic) for d in range(dims)]
    qwks = [
        float(cohen_kappa_score(np.rint(gold[:, d]), np.rint(pred[:, d]),
                                labels=list(range(1, max_scale + 1)), weights="quadratic"))
        for d in range(dims)
    ]
    return {
        "mae": float(maes.mean()),
        "rmse": float(rmses.mean()),
        "spearman": float(np.mean(rhos)),
        "qwk": float(np.mean(qwks)),
        "per_dimension_mae": [float(x) for x in maes],
        "per_dimension_spearman": rhos,
    }


def fusion_dual_gate(base: np.ndarray, ev_mods: np.ndarray, knn_mods: np.ndarray,
                     gold: np.ndarray, train: np.ndarray, l2_reg: float = 0.015) -> tuple[np.ndarray, np.ndarray]:
    """Evidence-Quality-Aware Dual-Logit Gate (Encoder as reference logit 0).

    logit_q(i,d) = a_qd + u_qd^T z_ev(i,d)
    logit_k(i,d) = a_kd + u_kd^T z_knn(i,d)
    logit_e(i,d) = 0
    """
    n, dims, branches = base.shape
    assert branches == 3
    p_ev, p_knn = ev_mods.shape[2], knn_mods.shape[2]
    result = np.empty((n, dims), dtype=float)
    weights_out = np.empty((n, dims, 3), dtype=float)

    for d in range(dims):
        x = base[:, d, :]
        z_ev = StandardScaler().fit(ev_mods[train, d]).transform(ev_mods[:, d])
        z_knn = StandardScaler().fit(knn_mods[train, d]).transform(knn_mods[:, d])
        n_params = 2 + p_ev + p_knn + 1

        def forward(params: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            logits = np.zeros((len(idx), 3), dtype=float)
            logits[:, 0] = params[0] + z_ev[idx] @ params[2 : 2 + p_ev]
            logits[:, 1] = params[1] + z_knn[idx] @ params[2 + p_ev : 2 + p_ev + p_knn]
            w = softmax(logits, axis=1)
            return (x[idx] * w).sum(axis=1) + params[-1], w

        def objective(params: np.ndarray) -> float:
            pred, _ = forward(params, train)
            resid = pred - gold[train, d]
            return float(np.sqrt(resid ** 2 + 0.03 ** 2).mean()) + l2_reg * float((params[:-1] ** 2).sum())

        bounds = [(-4.0, 4.0)] * (n_params - 1) + [(-0.5, 0.5)]
        fit = minimize(objective, np.zeros(n_params), method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
        if not fit.success:
            raise RuntimeError(f"Dual gate failed on dim {d}: {fit.message}")
        result[:, d], weights_out[:, d, :] = forward(fit.x, np.arange(n))
    return result, weights_out


def cross_trait_ridge(base: np.ndarray, gate: np.ndarray, gold: np.ndarray, train: np.ndarray,
                      extra_feats: np.ndarray | None = None, alpha: float = 100.0) -> np.ndarray:
    full = gate.copy()
    n = gold.shape[0]
    for d in range(gold.shape[1]):
        others = np.delete(base, d, axis=1).reshape(n, -1)
        cov = np.column_stack([others, extra_feats]) if extra_feats is not None else others
        z = StandardScaler().fit(cov[train]).transform(cov)
        model = Ridge(alpha=alpha).fit(z[train], gold[train, d] - gate[train, d])
        full[:, d] += model.predict(z)
    return np.clip(full, 1.0, 5.0)


def bootstrap_ci(gold: np.ndarray, pred: np.ndarray, ref: np.ndarray, groups: np.ndarray,
                 scale: float, seed: int = 20261224, draws: int = 2000) -> dict:
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    diff = scale * (np.abs(pred - gold) - np.abs(ref - gold))
    samples = np.array([
        diff[np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])].mean(axis=0)
        for _ in range(draws)
    ])
    return {
        "delta_mae": float(diff.mean()),
        "ci95": [float(x) for x in np.quantile(samples.mean(axis=1), [0.025, 0.975])],
        "per_dim_delta": [float(x) for x in diff.mean(axis=0)],
    }


def evaluate_pilot(root: Path, scorer_tag: str, task: str) -> None:
    _, data, _ = read_task(root, task)
    rows = {r["id"]: r for r in data["rows"]}
    dims = data["dimensions"]
    db_path = root / "output_v2" / scorer_tag / "pilot" / f"{task}.sqlite"
    with closing(connect(db_path)) as db:
        recs = {k: json.loads(v) for k, v in db.execute("SELECT key, payload FROM records")}

    scale = 1.5 if task == "wang" else 1.0
    ext_keys = [k for k in recs if k.startswith("ext_v2/")]
    n_ext = len(ext_keys)
    passed = sum(recs[k]["audit"]["passed"] for k in ext_keys)
    echoes = sum(recs[k]["audit"]["is_echo"] for k in ext_keys)
    copies = sum(recs[k]["audit"]["is_rubric_copy"] for k in ext_keys)
    repaired = sum(recs[k]["repaired"] for k in ext_keys)

    item_ids = sorted({k.split("/")[2] for k in recs if k.startswith("rubric_digit/") or k.startswith("rubric_cont/")})
    gold = np.array([rows[i]["gold"] for i in item_ids], dtype=float)
    folds = np.array([rows[i]["fold"] for i in item_ids])

    def cal_oof(q: np.ndarray) -> np.ndarray:
        out = np.empty_like(q)
        for f in range(5):
            tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            out[te] = calibrate(q, gold, tr)[te]
        return out

    print(f"\n=== PILOT [{scorer_tag} / {task}] (n={len(item_ids)}) ===")
    print(f"Audit: passed={passed}/{n_ext} ({100*passed/n_ext:.1f}%), echo={echoes}, copy={copies}, repaired={repaired}")

    has_dig = all(f"rubric_digit/{rows[i]['fold']}/{i}/{d}" in recs for i in item_ids for d in dims)
    has_cnt = all(f"rubric_cont/{rows[i]['fold']}/{i}/{d}" in recs for i in item_ids for d in dims)

    if has_dig:
        rd = np.array([[recs[f"rubric_digit/{rows[i]['fold']}/{i}/{d}"]["p"] for d in dims] for i in item_ids]) @ np.arange(1., 6.)
        ed = np.array([[recs[f"evidence_digit/{rows[i]['fold']}/{i}/{d}"]["p"] for d in dims] for i in item_ids]) @ np.arange(1., 6.)
        rd_c, ed_c = cal_oof(rd), cal_oof(ed)
        print(f"DIGIT raw : rubric={scale*abs(rd-gold).mean():.4f} -> evidence={scale*abs(ed-gold).mean():.4f} ({scale*(abs(ed-gold)-abs(rd-gold)).mean():+.4f})")
        print(f"DIGIT iso : rubric={scale*abs(rd_c-gold).mean():.4f} -> evidence={scale*abs(ed_c-gold).mean():.4f} ({scale*(abs(ed_c-gold)-abs(rd_c-gold)).mean():+.4f})")
        for j, d in enumerate(dims):
            print(f"  [dig] {d:15s}: {scale*abs(rd_c[:,j]-gold[:,j]).mean():.4f} -> {scale*abs(ed_c[:,j]-gold[:,j]).mean():.4f} ({scale*(abs(ed_c[:,j]-gold[:,j])-abs(rd_c[:,j]-gold[:,j])).mean():+.4f})")

    if has_cnt:
        rc = np.array([[recs[f"rubric_cont/{rows[i]['fold']}/{i}/{d}"]["score"] for d in dims] for i in item_ids], float)
        ec = np.array([[recs[f"evidence_cont/{rows[i]['fold']}/{i}/{d}"]["score"] for d in dims] for i in item_ids], float)
        rc_c, ec_c = cal_oof(rc), cal_oof(ec)
        print(f"CONT  raw : rubric={scale*abs(rc-gold).mean():.4f} -> evidence={scale*abs(ec-gold).mean():.4f} ({scale*(abs(ec-gold)-abs(rc-gold)).mean():+.4f})")
        print(f"CONT  iso : rubric={scale*abs(rc_c-gold).mean():.4f} -> evidence={scale*abs(ec_c-gold).mean():.4f} ({scale*(abs(ec_c-gold)-abs(rc_c-gold)).mean():+.4f})")
        for j, d in enumerate(dims):
            print(f"  [cnt] {d:15s}: {scale*abs(rc_c[:,j]-gold[:,j]).mean():.4f} -> {scale*abs(ec_c[:,j]-gold[:,j]).mean():.4f} ({scale*(abs(ec_c[:,j]-gold[:,j])-abs(rc_c[:,j]-gold[:,j])).mean():+.4f})")

    if has_dig and has_cnt:
        rb = 0.5 * rd + 0.5 * rc
        eb = 0.5 * ed + 0.5 * ec
        rb_c, eb_c = cal_oof(rb), cal_oof(eb)
        print(f"BLEND iso : rubric={scale*abs(rb_c-gold).mean():.4f} -> evidence={scale*abs(eb_c-gold).mean():.4f} ({scale*(abs(eb_c-gold)-abs(rb_c-gold)).mean():+.4f})")


def evaluate_full(root: Path, task: str, *, scorer_tag: str | None = None, replay_v1: bool = False) -> dict:
    _, data, _ = read_task(root, task)
    rows, dims = data["rows"], data["dimensions"]
    ids = [r["id"] for r in rows]
    gold = np.array([r["gold"] for r in rows], dtype=float)
    folds = np.array([r["fold"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    emb = np.load(root / "assets/input" / task / "frozen.npy").astype(float)
    scale = 1.5 if task == "wang" else 1.0
    max_scale = 7 if task == "wang" else 5

    if replay_v1:
        db_path = root / "output" / f"{task}.sqlite"
        tag = "v1_replay"
    else:
        assert scorer_tag is not None
        db_path = root / "output_v2" / scorer_tag / f"{task}.sqlite"
        tag = f"v2_{scorer_tag}"

    with closing(connect(db_path)) as db:
        recs = {k: json.loads(v) for k, v in db.execute("SELECT key, payload FROM records")}

    # Fold-independent reliability matrix r_ev (n, D) & structured ordinal matrix ev_ord (n, D)
    r_ev = np.empty_like(gold)
    ev_ord = np.empty_like(gold)
    audit_stats = {"echo": 0, "copy": 0, "passed": 0, "uncertain": 0, "repaired": 0, "total": 0}
    for j, d in enumerate(dims):
        for i, row in enumerate(rows):
            if replay_v1:
                aud = verify_card(d, row["text"], recs[f"extract/{row['id']}"][d])
                rep = False
            else:
                ext = recs[f"ext_v2/{row['id']}/{d}"]
                aud, rep = ext["audit"], bool(ext["repaired"])
            r_ev[i, j] = aud["ev_reliability"]
            ev_ord[i, j] = aud.get("ev_ordinal", 0.5)
            audit_stats["total"] += 1
            audit_stats["echo"] += int(aud["is_echo"])
            audit_stats["copy"] += int(aud["is_rubric_copy"])
            audit_stats["passed"] += int(aud["passed"])
            audit_stats["uncertain"] += int(aud["uncertain"])
            audit_stats["repaired"] += int(rep)

    has_cont = (not replay_v1) and (f"rubric_cont/0/{ids[0]}/{dims[0]}" in recs)
    preds: dict[str, np.ndarray] = {}
    w_store: dict[str, list[np.ndarray]] = {}

    for outer in range(5):
        train, held = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
        with np.load(root / "assets/output" / task / f"encoder_outer_{outer}.npz") as arch:
            encoder = arch["predictions"]
        knn, cos, spread = np.empty_like(gold), np.empty(len(gold)), np.empty_like(gold)
        for inner in range(5):
            val = np.flatnonzero(folds == inner)
            ref = np.flatnonzero((folds != inner) & (folds != outer))
            knn[val], cos[val], spread[val] = neighbor_features(emb, gold, ref, val)
        cos_mat = np.broadcast_to(cos[:, None], gold.shape)

        fold_scores: dict[str, np.ndarray] = {"bge": encoder, "bge_iso": calibrate(encoder, gold, train)}

        # Gather digit probabilities & expectations
        if replay_v1:
            p_rub = np.array([[recs[f"rubric/{outer}/{rid}/{d}"]["p"] for d in dims] for rid in ids])
            p_ev = np.array([[recs[f"evidence/{outer}/{rid}/{d}"]["p"] for d in dims] for rid in ids])
        else:
            p_rub = np.array([[recs[f"rubric_digit/{outer}/{rid}/{d}"]["p"] for d in dims] for rid in ids])
            p_ev = np.array([[recs[f"evidence_digit/{outer}/{rid}/{d}"]["p"] for d in dims] for rid in ids])
        q_rub_d = p_rub @ np.arange(1., 6.)
        q_ev_d = p_ev @ np.arange(1., 6.)
        H_rub = -(p_rub * np.log(np.maximum(p_rub, 1e-30))).sum(-1)
        H_ev = -(p_ev * np.log(np.maximum(p_ev, 1e-30))).sum(-1)

        modes = [("dig", q_rub_d, q_ev_d, H_rub, H_ev)]
        if has_cont:
            q_rub_c = np.array([[recs[f"rubric_cont/{outer}/{rid}/{d}"]["score"] for d in dims] for rid in ids], float)
            q_ev_c = np.array([[recs[f"evidence_cont/{outer}/{rid}/{d}"]["score"] for d in dims] for rid in ids], float)
            modes.append(("cnt", q_rub_c, q_ev_c, H_rub, H_ev))
            modes.append(("bld", 0.5 * q_rub_d + 0.5 * q_rub_c, 0.5 * q_ev_d + 0.5 * q_ev_c, H_rub, H_ev))

        for mtag, qr, qe, hr, he in modes:
            for side, q_use, H_use in (("rub", qr, hr), ("ev", qe, he)):
                base = np.stack([q_use, knn, encoder], axis=-1)
                knn_mods = np.stack([cos_mat, spread, H_use], axis=-1)
                ev_mods = np.stack([H_use, r_ev, cos_mat], axis=-1) if side == "ev" else np.stack([H_use, cos_mat], axis=-1)

                g_v1 = fusion_v1(base, knn_mods, gold, train, True)
                f_v1 = cross_trait_ridge(base, g_v1, gold, train)

                g_dual, w_dual = fusion_dual_gate(base, ev_mods, knn_mods, gold, train, l2_reg=0.015)
                f_dual = cross_trait_ridge(base, g_dual, gold, train)
                w_store.setdefault(f"{mtag}_{side}", []).append(w_dual[held])

                fold_scores[f"{mtag}_{side}_iso"] = calibrate(q_use, gold, train)
                fold_scores[f"{mtag}_{side}_v1_iso"] = calibrate(f_v1, gold, train)
                fold_scores[f"{mtag}_{side}_dual_iso"] = calibrate(f_dual, gold, train)
                if side == "ev" and not replay_v1:
                    f_ord = cross_trait_ridge(base, g_dual, gold, train, extra_feats=ev_ord)
                    fold_scores[f"{mtag}_{side}_dual_ord_iso"] = calibrate(f_ord, gold, train)

        for name, val in fold_scores.items():
            preds.setdefault(name, np.full_like(gold, np.nan))[held] = np.clip(val[held], 1.0, 5.0)

    gold_orig = 1.0 + scale * (gold - 1.0)
    preds_orig = {k: 1.0 + scale * (v - 1.0) for k, v in preds.items()}
    results = {k: compute_metrics(gold_orig, v, max_scale) for k, v in preds_orig.items()}

    comparisons = {
        "dig_ev_vs_rub_iso": bootstrap_ci(gold, preds["dig_ev_iso"], preds["dig_rub_iso"], groups, scale),
        "dig_ev_vs_rub_v1": bootstrap_ci(gold, preds["dig_ev_v1_iso"], preds["dig_rub_v1_iso"], groups, scale),
        "dig_ev_vs_rub_dual": bootstrap_ci(gold, preds["dig_ev_dual_iso"], preds["dig_rub_dual_iso"], groups, scale),
        "dig_dual_vs_v1": bootstrap_ci(gold, preds["dig_ev_dual_iso"], preds["dig_ev_v1_iso"], groups, scale),
    }
    if has_cont:
        for m in ("cnt", "bld"):
            comparisons[f"{m}_ev_vs_rub_iso"] = bootstrap_ci(gold, preds[f"{m}_ev_iso"], preds[f"{m}_rub_iso"], groups, scale)
            comparisons[f"{m}_ev_vs_rub_v1"] = bootstrap_ci(gold, preds[f"{m}_ev_v1_iso"], preds[f"{m}_rub_v1_iso"], groups, scale)
            comparisons[f"{m}_ev_v1_vs_dig_rub_v1"] = bootstrap_ci(gold, preds[f"{m}_ev_v1_iso"], preds["dig_rub_v1_iso"], groups, scale)
            comparisons[f"{m}_ev_vs_rub_dual"] = bootstrap_ci(gold, preds[f"{m}_ev_dual_iso"], preds[f"{m}_rub_dual_iso"], groups, scale)
            comparisons[f"{m}_dual_ord_vs_rub_v1"] = bootstrap_ci(gold, preds[f"{m}_ev_dual_ord_iso"], preds[f"{m}_rub_v1_iso"], groups, scale)

    w_summary = {}
    for wk, wl in w_store.items():
        wa = np.concatenate(wl, axis=0)
        w_summary[wk] = {"llm": float(wa[:, :, 0].mean()), "knn": float(wa[:, :, 1].mean()), "enc": float(wa[:, :, 2].mean())}

    out_dir = root / "output_v2" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"task": task, "tag": tag, "n": len(rows), "dimensions": dims, "audit": audit_stats,
              "dual_gate_weights": w_summary, "methods": results, "comparisons": comparisons}
    (out_dir / f"{task}_regression.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(out_dir / f"{task}_heldout_predictions.npz", ids=ids, gold=gold_orig, **preds_orig)

    print(f"\n=== [{tag} / {task}] (n={len(rows)}, scale=1-{max_scale}) ===")
    tot = audit_stats["total"]
    print(f"Audit: passed={audit_stats['passed']}/{tot} ({100*audit_stats['passed']/tot:.1f}%), "
          f"echo={audit_stats['echo']}, copy={audit_stats['copy']}, repaired={audit_stats['repaired']}")
    for k, m in sorted(results.items()):
        print(f"  {k:24s} MAE={m['mae']:.5f}  RMSE={m['rmse']:.5f}  rho={m['spearman']:.4f}  QWK={m['qwk']:.4f}")
    for wk, wv in w_summary.items():
        print(f"  weights[{wk:8s}]: LLM={100*wv['llm']:.1f}%, k-NN={100*wv['knn']:.1f}%, Enc={100*wv['enc']:.1f}%")
    for ck, cv in comparisons.items():
        print(f"  Δ({ck:24s}): {cv['delta_mae']:+.5f}  95% CI [{cv['ci95'][0]:+.5f}, {cv['ci95'][1]:+.5f}]")
    # Print per-dimension MAE deltas for best fused method vs dig_rub_v1_iso baseline
    fused_keys = [k for k in results if ("_v1_iso" in k or "_dual" in k) and k != "dig_rub_v1_iso"]
    if fused_keys and "dig_rub_v1_iso" in results:
        best_k = min(fused_keys, key=lambda k: results[k]["mae"])
        ref_maes = results["dig_rub_v1_iso"]["per_dimension_mae"]
        best_maes = results[best_k]["per_dimension_mae"]
        print(f"  Per-dim Δ ({best_k} vs dig_rub_v1_iso):")
        for d, bm, rm in zip(dims, best_maes, ref_maes):
            print(f"    {d:15s}: {rm:.4f} -> {bm:.4f} ({bm-rm:+.4f})")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--scorer-tag", help="e.g. qwen14, qwen8, llama8, mistral7")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument("--replay-v1", action="store_true")
    parser.add_argument("task", nargs="+", choices=["wang", "cogmed"])
    args = parser.parse_args()
    for task in args.task:
        if args.mode == "pilot":
            evaluate_pilot(args.root, args.scorer_tag, task)
        else:
            evaluate_full(args.root, task, scorer_tag=args.scorer_tag, replay_v1=args.replay_v1)


if __name__ == "__main__":
    main()
