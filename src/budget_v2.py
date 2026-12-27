#!/usr/bin/env python3
"""V2 Training Budget scoring & evaluation (25%, 50%, 100%) for Qwen3-14B-AWQ.

Reuses cached `ext_v2` cards from `output_v2/<ev_tag>/{task}.sqlite` and pre-trained
25%/50% BGE encoder predictions in `budget_output/{25,50}/{task}/encoder_outer_*.npz`.
Supports `--mode score` (GPU via vLLM) and `--mode eval` (0-GPU CPU).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from evaluate_v2 import bootstrap_ci, calibrate, compute_metrics, cross_trait_ridge, fusion_dual_gate
from evidence_v2_clean import ALL_METHODS, predict_i2, verify_card_i2
from fusion_reference import fusion as fusion_v1, neighbor_features
from score_aes import connect, dump, read_task


def score_budgets(args: argparse.Namespace, ids: list[int]) -> None:
    out_dir = args.root / "output_v2" / args.budget_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())

    for task in args.task:
        folder = args.root / "assets/input" / task
        _, data, rows = read_task(args.root, task)
        budgets = json.loads((folder / "budgets.json").read_text(encoding="utf-8"))
        dims = data["dimensions"]

        ev_db = args.root / "output_v2" / args.ev_tag / f"{task}.sqlite"
        with closing(sqlite3.connect(f"file:{ev_db}?mode=ro", uri=True)) as edb:
            ext_cache = {
                k: json.loads(v)
                for k, v in edb.execute("SELECT key, payload FROM records WHERE key LIKE 'ext_v2/%'")
            }

        db = connect(out_dir / f"{task}_budget.sqlite")
        sig = hashlib.sha256(
            (folder / "budgets.json").read_bytes()
            + Path(__file__).read_bytes()
            + args.model_identity.encode("utf-8")
            + args.ev_tag.encode("utf-8")
        ).hexdigest()
        old = db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        if old and old[0] != sig:
            raise RuntimeError(f"Budget fingerprint mismatch for {task}")
        db.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint', ?)", (sig,))
        db.commit()

        existing = {k for k, in db.execute("SELECT key FROM records")}
        jobs = []
        for pct in (25, 50):
            for role in budgets["roles"][str(pct)]:
                for d in dims:
                    for m in methods:
                        key = f"{pct}/{m}/{role['outer']}/{role['id']}/{d}"
                        if key not in existing:
                            jobs.append((key, role, d, m))
        print(f"[{args.budget_tag}/{task}] budget pending: {len(jobs)} (cached {len(existing)})", flush=True)

        def worker(job):
            key, role, d, m = job
            ex = ext_cache[f"ext_v2/{role['id']}/{d}"]
            for att in range(3):
                try:
                    res = predict_i2(
                        args.url, args.model, rows[role["id"]], role, d, m, ex, ids,
                        is_qwen3=args.is_qwen3,
                    )
                    return key, res, None
                except Exception as exc:
                    if att == 2:
                        return key, None, repr(exc)
                    time.sleep(att + 1)

        errors = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, (key, res, err) in enumerate(pool.map(worker, jobs), 1):
                if err:
                    errors += 1
                    if errors <= 10:
                        print(f"[{args.budget_tag}/{task}] FAIL {key}: {err}", flush=True)
                else:
                    db.execute("INSERT INTO records VALUES (?, ?)", (key, dump(res)))
                if i % 500 == 0:
                    db.commit()
                    print(f"[{args.budget_tag}/{task}] {i}/{len(jobs)} done, {errors} failed", flush=True)
                if errors >= 25 and errors == i:
                    db.commit()
                    raise RuntimeError(f"{task}: initial 25 requests all failed")
        db.commit()
        db.close()
        if errors:
            raise RuntimeError(f"{task}: {errors} budget score failures")
        print(f"[{args.budget_tag}/{task}] BUDGET SCORE COMPLETE", flush=True)


def eval_budgets(args: argparse.Namespace) -> None:
    out_dir = args.root / "output_v2" / args.budget_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for task in args.task:
        folder = args.root / "assets/input" / task
        _, data, _ = read_task(args.root, task)
        budgets = json.loads((folder / "budgets.json").read_text(encoding="utf-8"))
        rows, dims = data["rows"], data["dimensions"]
        ids = [r["id"] for r in rows]
        groups = np.array([r["group"] for r in rows])
        folds = np.array([r["fold"] for r in rows])
        gold = np.array([r["gold"] for r in rows], float)
        emb = np.load(folder / "frozen.npy").astype(float)
        scale = 1.5 if task == "wang" else 1.0
        max_scale = 7 if task == "wang" else 5

        full_db = args.root / "output_v2" / args.full_tag / f"{task}.sqlite"
        bud_db = out_dir / f"{task}_budget.sqlite"
        with closing(sqlite3.connect(f"file:{full_db}?mode=ro", uri=True)) as fdb:
            full_recs = {k: json.loads(v) for k, v in fdb.execute("SELECT key, payload FROM records")}
        with closing(sqlite3.connect(f"file:{bud_db}?mode=ro", uri=True)) as bdb:
            bud_recs = {k: json.loads(v) for k, v in bdb.execute("SELECT key, payload FROM records")}

        r_ev = np.empty_like(gold)
        ev_ord = np.empty_like(gold)
        for j, d in enumerate(dims):
            for i, row in enumerate(rows):
                aud = full_recs[f"ext_v2/{row['id']}/{d}"]["audit"]
                r_ev[i, j] = aud["ev_reliability"]
                ev_ord[i, j] = aud.get("ev_ordinal", 0.5)

        summary[task] = {}
        for pct in (25, 50, 100):
            mask = np.array(budgets["masks"][str(pct)], dtype=bool)
            roles = {(r["outer"], r["id"]): r for r in budgets["roles"][str(pct)]}
            preds: dict[str, np.ndarray] = {}

            for outer in range(5):
                tr = np.flatnonzero(mask & (folds != outer))
                te = np.flatnonzero(folds == outer)
                enc_dir = args.root / "assets/output" / task if pct == 100 else args.root / "budget_output" / str(pct) / task
                with np.load(enc_dir / f"encoder_outer_{outer}.npz") as arch:
                    enc = arch["predictions"]

                knn, cos, sd = np.empty_like(gold), np.empty(len(gold)), np.empty_like(gold)
                for inner in range(5):
                    val = np.flatnonzero(folds == inner)
                    ref = np.flatnonzero(mask & (folds != inner) & (folds != outer))
                    knn[val], cos[val], sd[val] = neighbor_features(emb, gold, ref, val)
                cos_mat = np.broadcast_to(cos[:, None], gold.shape)
                near = np.stack([cos_mat, sd], axis=-1)

                def save(name: str, v: np.ndarray) -> None:
                    preds.setdefault(name, np.full_like(gold, np.nan))[te] = np.clip(v[te], 1.0, 5.0)

                def get_rec(method: str, idx: int, d: str):
                    rid = ids[idx]
                    if pct == 100:
                        return full_recs[f"{method}/{outer}/{rid}/{d}"]
                    return bud_recs[f"{pct}/{method}/{outer}/{rid}/{d}"]

                # Two-branch control (encoder + k-NN)
                two = np.stack([enc, knn], axis=-1)
                two_gate = fusion_v1(two, near, gold, tr, True)
                two_full = cross_trait_ridge(two, two_gate, gold, tr)
                save("two_branch_iso", calibrate(two_full, gold, tr))

                # Load all 4 modes on active indices (tr U te)
                active = np.r_[tr, te]
                p_rub = np.full((*gold.shape, 5), 0.2)
                p_ev = np.full((*gold.shape, 5), 0.2)
                q_rub_c = np.full_like(gold, 3.0)
                q_ev_c = np.full_like(gold, 3.0)
                for i in active:
                    for j, d in enumerate(dims):
                        p_rub[i, j] = get_rec("rubric_digit", i, d)["p"]
                        p_ev[i, j] = get_rec("evidence_digit", i, d)["p"]
                        q_rub_c[i, j] = float(get_rec("rubric_cont", i, d)["score"])
                        q_ev_c[i, j] = float(get_rec("evidence_cont", i, d)["score"])

                q_rub_d = p_rub @ np.arange(1.0, 6.0)
                q_ev_d = p_ev @ np.arange(1.0, 6.0)
                H_rub = -(p_rub * np.log(np.maximum(p_rub, 1e-30))).sum(-1)
                H_ev = -(p_ev * np.log(np.maximum(p_ev, 1e-30))).sum(-1)

                for mtag, qr, qe in [
                    ("dig", q_rub_d, q_ev_d),
                    ("cnt", q_rub_c, q_ev_c),
                    ("bld", 0.5 * q_rub_d + 0.5 * q_rub_c, 0.5 * q_ev_d + 0.5 * q_ev_c),
                ]:
                    base_ev = np.stack([qe, knn, enc], axis=-1)
                    base_rb = np.stack([qr, knn, enc], axis=-1)
                    knn_ev = np.stack([cos_mat, sd, H_ev], axis=-1)
                    knn_rb = np.stack([cos_mat, sd, H_rub], axis=-1)
                    ev_mods = np.stack([H_ev, r_ev, cos_mat], axis=-1)

                    # V1 gate + cross-trait Ridge + iso
                    g_ev_v1 = fusion_v1(base_ev, knn_ev, gold, tr, True)
                    f_ev_v1 = cross_trait_ridge(base_ev, g_ev_v1, gold, tr)
                    save(f"{mtag}_ev_v1_iso", calibrate(f_ev_v1, gold, tr))

                    g_rb_v1 = fusion_v1(base_rb, knn_rb, gold, tr, True)
                    f_rb_v1 = cross_trait_ridge(base_rb, g_rb_v1, gold, tr)
                    save(f"{mtag}_rub_v1_iso", calibrate(f_rb_v1, gold, tr))

                    # Dual gate + cross-trait Ridge (+ ev_ordinal) + iso
                    g_ev_d, _ = fusion_dual_gate(base_ev, ev_mods, knn_ev, gold, tr, l2_reg=0.015)
                    f_ev_d = cross_trait_ridge(base_ev, g_ev_d, gold, tr)
                    save(f"{mtag}_ev_dual_iso", calibrate(f_ev_d, gold, tr))
                    f_ev_do = cross_trait_ridge(base_ev, g_ev_d, gold, tr, extra_feats=ev_ord)
                    save(f"{mtag}_ev_dual_ord_iso", calibrate(f_ev_do, gold, tr))

                    # Ridge stack (alpha=1 on standardized 3-branch predictions across traits)
                    x_flat = base_ev.reshape(len(gold), -1)
                    z = StandardScaler().fit(x_flat[tr]).transform(x_flat)
                    st = Ridge(alpha=1.0).fit(z[tr], gold[tr]).predict(z)
                    save(f"{mtag}_ridge_stack_iso", calibrate(np.clip(st, 1.0, 5.0), gold, tr))

            assert all(np.isfinite(v).all() for v in preds.values())
            gold_orig = 1.0 + scale * (gold - 1.0)
            preds_orig = {k: 1.0 + scale * (v - 1.0) for k, v in preds.items()}
            metrics_out = {k: compute_metrics(gold_orig, v, max_scale) for k, v in preds_orig.items()}
            comps = {
                "cnt_ev_v1_vs_two": bootstrap_ci(gold, preds["cnt_ev_v1_iso"], preds["two_branch_iso"], groups, scale),
                "cnt_ev_v1_vs_stack": bootstrap_ci(gold, preds["cnt_ev_v1_iso"], preds["cnt_ridge_stack_iso"], groups, scale),
                "cnt_ev_v1_vs_rub_v1": bootstrap_ci(gold, preds["cnt_ev_v1_iso"], preds["cnt_rub_v1_iso"], groups, scale),
                "bld_ev_dual_vs_two": bootstrap_ci(gold, preds["bld_ev_dual_iso"], preds["two_branch_iso"], groups, scale),
                "bld_ev_dual_vs_stack": bootstrap_ci(gold, preds["bld_ev_dual_iso"], preds["bld_ridge_stack_iso"], groups, scale),
                "bld_ev_dual_ord_vs_two": bootstrap_ci(gold, preds["bld_ev_dual_ord_iso"], preds["two_branch_iso"], groups, scale),
                "bld_ev_dual_ord_vs_stack": bootstrap_ci(gold, preds["bld_ev_dual_ord_iso"], preds["bld_ridge_stack_iso"], groups, scale),
                "bld_ev_v1_vs_two": bootstrap_ci(gold, preds["bld_ev_v1_iso"], preds["two_branch_iso"], groups, scale),
                "dig_ev_v1_vs_two": bootstrap_ci(gold, preds["dig_ev_v1_iso"], preds["two_branch_iso"], groups, scale),
            }
            np.savez_compressed(out_dir / f"{task}_{pct}.npz", ids=ids, groups=groups, fold=folds, gold=gold_orig, **preds_orig)
            rep = {"task": task, "pct": pct, "methods": metrics_out, "comparisons": comps}
            (out_dir / f"{task}_{pct}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            summary[task][str(pct)] = rep
            print(f"\n=== BUDGET [{args.budget_tag} / {task} / {pct}%] ===")
            for k in ("two_branch_iso", "dig_ev_v1_iso", "cnt_ridge_stack_iso", "cnt_rub_v1_iso", "cnt_ev_v1_iso", "cnt_ev_dual_iso", "bld_ev_v1_iso", "bld_ev_dual_iso", "bld_ev_dual_ord_iso", "bld_ridge_stack_iso"):
                print(f"  {k:22s}: MAE={metrics_out[k]['mae']:.5f}  rho={metrics_out[k]['spearman']:.4f}")
            for ck in ("bld_ev_dual_ord_vs_two", "bld_ev_dual_ord_vs_stack", "cnt_ev_v1_vs_rub_v1", "bld_ev_dual_vs_two"):
                cv = comps[ck]
                print(f"  Δ({ck:20s}): {cv['delta_mae']:+.5f}  CI [{cv['ci95'][0]:+.5f}, {cv['ci95'][1]:+.5f}]")

    (out_dir / "budget_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nBUDGET_V2_EVAL_COMPLETE", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--mode", choices=["score", "eval", "both"], default="both")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--model-identity", default="Qwen3-14B-AWQ")
    p.add_argument("--ev-tag", default="qwen14_i2")
    p.add_argument("--full-tag", default="qwen14_i2")
    p.add_argument("--budget-tag", default="qwen14_budgets")
    p.add_argument("--url", default="http://127.0.0.1:18255/v1")
    p.add_argument("--model", default="cems-scorer")
    p.add_argument("--methods", default=",".join(ALL_METHODS))
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--is-qwen3", action="store_true")
    p.add_argument("task", nargs="+", choices=["wang", "cogmed"])
    args = p.parse_args()

    if args.mode in ("score", "both"):
        assert args.model_dir is not None
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        unk = tok.unk_token_id
        ids = []
        for i in range(1, 6):
            enc = tok.encode(str(i), add_special_tokens=False)
            tid = enc[0] if len(enc) == 1 else tok.convert_tokens_to_ids(str(i))
            assert isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk)
            ids.append(tid)
        score_budgets(args, ids)
    if args.mode in ("eval", "both"):
        eval_budgets(args)


if __name__ == "__main__":
    main()
