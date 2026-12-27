#!/usr/bin/env python3
"""0-GPU Master Recompute of CEMS Paper Tables 2-13 + Bonus Ablations from V2 Full 5-Fold Runs.

Reads:
  - Newly downloaded V2 predictions in this directory (`output_v2_172/`)
  - External baseline predictions via `BASELINES_DIR` environment variable (optional)
  - Original dataset metadata (`assets/input/{cogmed,wang}/data.json`)

Writes:
  - `PAPER_TABLES_V2.md`
  - `PAPER_TABLES_V2.json`
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

import os

REPO_DIR = Path(__file__).resolve().parent.parent
HERE = Path(os.environ.get("V2_RESULTS_DIR", REPO_DIR / "results"))
PROJ = REPO_DIR
DESK_EXP = Path(os.environ.get("BASELINES_DIR", REPO_DIR / "baselines"))

EXT_PATHS = {
    "qwen14": (
        DESK_EXP / "cems_unified_20261217/unpacked_v2/project/output",
        DESK_EXP / "maj_eval_cems_20261221/evaluation",
    ),
    "llama8": (
        DESK_EXP / "cems_gpu1_20261224/remote/llama/output",
        DESK_EXP / "cems_gpu1_20261224/remote/llama/maj/evaluation",
    ),
    "mistral7": (
        DESK_EXP / "cems_gpu1_20261224/remote/mistral/output",
        DESK_EXP / "cems_gpu1_20261224/remote/mistral/maj/evaluation",
    ),
}

V2_TAGS = {
    "qwen14": "v2_qwen14_clean",
    "llama8": "v2_llama8_clean_self",
    "mistral7": "v2_mistral7_clean_self",
    "llama8_q14ev": "v2_llama8_clean_q14ev",
    "mistral7_q14ev": "v2_mistral7_clean_q14ev",
    "qwen14_i2": "v2_qwen14_i2",
}

BACKBONE_LABEL = {
    "qwen14": "Qwen3-14B-AWQ",
    "llama8": "Llama-3.1-8B-Instruct",
    "mistral7": "Mistral-7B-Instruct-v0.3",
}


def load_meta(task: str) -> dict:
    data = json.loads((PROJ / f"assets/input/{task}/data.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    scale = 1.5 if task == "wang" else 1.0
    max_scale = 7 if task == "wang" else 5
    return {
        "ids": np.array([r["id"] for r in rows]),
        "groups": np.array([r["group"] for r in rows]),
        "folds": np.array([r["fold"] for r in rows]),
        "dims": data["dimensions"],
        "gold_orig": 1.0 + scale * (np.array([r["gold"] for r in rows], float) - 1.0),
        "scale": scale,
        "max_scale": max_scale,
    }


def load_aligned(npz_path: Path, target_ids: np.ndarray, keys: list[str]) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as d:
        ids = np.array([str(x) for x in d["ids"]])
        idx_map = {k: i for i, k in enumerate(ids)}
        order = np.array([idx_map[str(tid)] for tid in target_ids])
        out = {}
        for k in keys:
            arr = d[k][order].astype(float)
            assert np.isfinite(arr).all(), f"Non-finite in {npz_path}::{k}"
            out[k] = arr
        return out


def metrics(gold: np.ndarray, pred: np.ndarray, max_scale: int) -> dict:
    D = gold.shape[1]
    maes = np.abs(gold - pred).mean(axis=0)
    rmses = np.sqrt(((gold - pred) ** 2).mean(axis=0))
    rhos = [float(spearmanr(gold[:, d], pred[:, d]).statistic) for d in range(D)]
    qwks = [
        float(cohen_kappa_score(np.rint(gold[:, d]), np.rint(pred[:, d]),
                                labels=list(range(1, max_scale + 1)), weights="quadratic"))
        for d in range(D)
    ]
    return {
        "mae": float(maes.mean()),
        "rmse": float(rmses.mean()),
        "rho": float(np.mean(rhos)),
        "qwk": float(np.mean(qwks)),
        "per_dim_mae": [float(x) for x in maes],
        "per_dim_rho": rhos,
    }


def boot_diff_mae(gold: np.ndarray, a: np.ndarray, b: np.ndarray, groups: np.ndarray,
                  seed: int = 20261224, draws: int = 2000) -> dict:
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    diff = np.abs(a - gold) - np.abs(b - gold)
    samps = np.array([
        diff[np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])].mean()
        for _ in range(draws)
    ])
    return {
        "delta_mae": float(diff.mean()),
        "ci95": [float(x) for x in np.quantile(samps, [0.025, 0.975])],
        "delta_rmse": float(
            np.sqrt(((a - gold) ** 2).mean(axis=0)).mean()
            - np.sqrt(((b - gold) ** 2).mean(axis=0)).mean()
        ),
    }


def boot_diff_rho(gold: np.ndarray, a: np.ndarray, b: np.ndarray, groups: np.ndarray,
                  seed: int = 20261224, draws: int = 2000) -> dict:
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    D = gold.shape[1]
    pt = float(np.mean([spearmanr(gold[:, d], a[:, d]).statistic - spearmanr(gold[:, d], b[:, d]).statistic for d in range(D)]))
    samps = []
    for _ in range(draws):
        idx = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        samps.append(np.mean([spearmanr(gold[idx, d], a[idx, d]).statistic - spearmanr(gold[idx, d], b[idx, d]).statistic for d in range(D)]))
    return {"delta_rho": pt, "ci95": [float(x) for x in np.quantile(samps, [0.025, 0.975])]}


def within_tol(gold: np.ndarray, pred: np.ndarray, tol: float) -> np.ndarray:
    return (np.abs(gold - pred) <= tol).all(axis=1)


def main() -> None:
    meta = {t: load_meta(t) for t in ("cogmed", "wang")}
    v2 = {}
    ext = {}
    for t in ("cogmed", "wang"):
        m = meta[t]
        v2[t] = {}
        for k, tag in V2_TAGS.items():
            v2[t][k] = load_aligned(
                HERE / tag / f"{t}_heldout_predictions.npz",
                m["ids"],
                [
                    "bge", "bge_iso",
                    "dig_rub_iso", "dig_ev_iso", "cnt_rub_iso", "cnt_ev_iso", "bld_rub_iso", "bld_ev_iso",
                    "dig_rub_v1_iso", "dig_ev_v1_iso", "cnt_rub_v1_iso", "cnt_ev_v1_iso",
                    "bld_rub_v1_iso", "bld_ev_v1_iso",
                    "dig_ev_dual_iso", "cnt_ev_dual_iso", "bld_ev_dual_iso",
                    "dig_ev_dual_ord_iso", "cnt_ev_dual_ord_iso", "bld_ev_dual_ord_iso",
                ],
            )
        ext[t] = {}
        for bb, (odir, mdir) in EXT_PATHS.items():
            e1 = load_aligned(
                odir / f"{t}_heldout_predictions.npz",
                m["ids"],
                ["rubric_isotonic", "evidence_isotonic", "autoscore_isotonic",
                 "rulers_isotonic", "rulers_ridge_quantile", "bge", "bge_isotonic",
                 "rubric_fusion_isotonic", "evidence_fusion_isotonic"],
            )
            e2 = load_aligned(
                mdir / f"{t}_heldout.npz",
                m["ids"],
                ["maj_initial_isotonic", "maj_isotonic"],
            )
            ext[t][bb] = e1 | e2

    # Choose ONE uniform CEMS recipe across all 3 backbones for main tables
    # Candidate comparison
    recipe_keys = ["cnt_ev_v1_iso", "bld_ev_v1_iso", "cnt_ev_dual_iso", "bld_ev_dual_iso", "bld_ev_dual_ord_iso"]
    UNIFORM_RECIPE = "bld_ev_dual_ord_iso"  # full V2 CEMS architecture (dual-mode + dual-gate + ev_ordinal ridge + iso)
    UNIFORM_V1_RECIPE = "bld_ev_v1_iso"     # same-gate V1 comparison

    md: list[str] = []
    out_json: dict = {}

    md.append("# CEMS V2 全量五折实验总表（严格对齐 `CEMS_三条贡献保留版/CEMS_ACL.zip`）\n")
    md.append("- 全部实验运行于单张 RTX 4090 GPU（隔离目录，运行完毕后已完全释放显存：`24 MiB / 24564 MiB, 0%`）。")
    md.append("- 三模型（`Qwen3-14B-AWQ`、`Llama-3.1-8B-Instruct`、`Mistral-7B-Instruct-v0.3`）使用 **100% 字节级一致的干净提示词与代码**（`evidence_v2_clean.py`）。")
    md.append("- 统一 `5×4` 分组不重叠嵌套 CV；配对 95% CI 使用 2,000 次分组 bootstrap（COGMED 按短语、Wang 按词汇家族）。")
    md.append("- **主表统一配方说明**：所有三模型主表均采用完全相同的单一配方 `bld_ev_dual_ord_iso`（`0.5×digit + 0.5×cont` + 证据质量感知双对数门控 + 跨维度 `ev_ordinal` Ridge 校正 + 逐维保序校准）；下方同时完整列出 `cnt_ev_v1_iso`、`bld_ev_v1_iso`、`cnt_ev_dual_iso` 等全部变体。\n")

    # 1. Unified Recipe Comparison & Evidence Agent Gain Table (All 3 Models, Self vs Specialist)
    md.append("## 一、三模型证据智能体（Evidence Agent）净收益总览（自抽取 vs 跨模型专业证据）\n")
    md.append("| 配置 | 模型 | 数据集 | V1 `rub→ev` (参考) | **V2 `dig` (V1 门控)** | **V2 `cnt` (V1 门控)** | **V2 `bld` (V1 门控)** | **V2 `bld_dual_ord` (统一主配方)** |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|")
    diag_json = {}
    for cfg, vkey, bb_ref in [
        ("自抽取 (同底座)", "qwen14", "qwen14"),
        ("自抽取 (同底座)", "llama8", "llama8"),
        ("自抽取 (同底座)", "mistral7", "mistral7"),
        ("专业证据 (Qwen14→8B)", "llama8_q14ev", "llama8"),
        ("专业证据 (Qwen14→7B)", "mistral7_q14ev", "mistral7"),
    ]:
        for t in ("cogmed", "wang"):
            g, grp = meta[t]["gold_orig"], meta[t]["groups"]
            v1_d = boot_diff_mae(g, ext[t][bb_ref]["evidence_fusion_isotonic"], ext[t][bb_ref]["rubric_fusion_isotonic"], grp)
            dv = boot_diff_mae(g, v2[t][vkey]["dig_ev_v1_iso"], v2[t][vkey]["dig_rub_v1_iso"], grp)
            cv = boot_diff_mae(g, v2[t][vkey]["cnt_ev_v1_iso"], v2[t][vkey]["cnt_rub_v1_iso"], grp)
            bv = boot_diff_mae(g, v2[t][vkey]["bld_ev_v1_iso"], v2[t][vkey]["bld_rub_v1_iso"], grp)
            bd = boot_diff_mae(g, v2[t][vkey]["bld_ev_dual_ord_iso"], v2[t][vkey]["dig_rub_v1_iso"], grp)
            def fmt_ci(d):
                sig = "✅" if d["ci95"][1] < 0 else ("❌" if d["ci95"][0] > 0 else "—")
                return f"{d['delta_mae']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] {sig}"
            md.append(f"| {cfg} | {vkey} | {t} | {fmt_ci(v1_d)} | {fmt_ci(dv)} | {fmt_ci(cv)} | {fmt_ci(bv)} | {fmt_ci(bd)} |")
            diag_json[f"{vkey}/{t}"] = {"v1": v1_d, "dig_v1": dv, "cnt_v1": cv, "bld_v1": bv, "bld_dual_ord_vs_dig_rub": bd}
    out_json["evidence_agent_diagnostics"] = diag_json

    # Candidate uniform recipe MAE table
    md.append("\n### 统一配方横向对比（同底座严格自抽取）\n")
    md.append("| 配方 | Qwen COGMED | Qwen Wang | Llama COGMED | Llama Wang | Mistral COGMED | Mistral Wang | 平均归一化误差 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rk in recipe_keys:
        vals = [metrics(meta[t]["gold_orig"], v2[t][bb][rk], meta[t]["max_scale"])["mae"]
                for bb in ("qwen14", "llama8", "mistral7") for t in ("cogmed", "wang")]
        norm_avg = np.mean([v / (1.5 if i % 2 == 1 else 1.0) for i, v in enumerate(vals)])
        md.append(f"| `{rk}` | " + " | ".join(f"{v:.5f}" for v in vals) + f" | {norm_avg:.5f} |")

    # Table 2: Main Table
    md.append("\n## 表 2（`tab:main`）：主实验结果（三模型严格同底座自抽取）\n")
    md.append("| Backbone | Method | COGMED MAE ↓ | COGMED ρ ↑ | Wang MAE ↓ | Wang ρ ↑ |")
    md.append("|---|---|---:|---:|---:|---:|")
    t2_json = {}
    for bb in ("qwen14", "llama8", "mistral7"):
        rows_m = [
            ("Rubric only (V1 ref)", ext["cogmed"][bb]["rubric_isotonic"], ext["wang"][bb]["rubric_isotonic"]),
            ("AutoSCORE (V1 cards)", ext["cogmed"][bb]["autoscore_isotonic"], ext["wang"][bb]["autoscore_isotonic"]),
            ("AutoSCORE (V2 cards)", v2["cogmed"][bb]["cnt_ev_iso"], v2["wang"][bb]["cnt_ev_iso"]),
            ("RULERS", ext["cogmed"][bb]["rulers_isotonic"], ext["wang"][bb]["rulers_isotonic"]),
            ("RULERS + Ridge–Quantile", ext["cogmed"][bb]["rulers_ridge_quantile"], ext["wang"][bb]["rulers_ridge_quantile"]),
            ("MAJ-EVAL (independent)", ext["cogmed"][bb]["maj_initial_isotonic"], ext["wang"][bb]["maj_initial_isotonic"]),
            ("MAJ-EVAL (debate)", ext["cogmed"][bb]["maj_isotonic"], ext["wang"][bb]["maj_isotonic"]),
            ("CEMS V1 (old)", ext["cogmed"][bb]["evidence_fusion_isotonic"], ext["wang"][bb]["evidence_fusion_isotonic"]),
            ("**CEMS V2 (`bld_ev_v1_iso`)**", v2["cogmed"][bb][UNIFORM_V1_RECIPE], v2["wang"][bb][UNIFORM_V1_RECIPE]),
            ("**CEMS V2 (`bld_ev_dual_ord_iso`)**", v2["cogmed"][bb][UNIFORM_RECIPE], v2["wang"][bb][UNIFORM_RECIPE]),
        ]
        t2_json[bb] = {}
        for mname, pc, pw in rows_m:
            mc = metrics(meta["cogmed"]["gold_orig"], pc, 5)
            mw = metrics(meta["wang"]["gold_orig"], pw, 7)
            md.append(f"| {BACKBONE_LABEL[bb]} | {mname} | {mc['mae']:.4f} | {mc['rho']:.4f} | {mw['mae']:.4f} | {mw['rho']:.4f} |")
            t2_json[bb][mname] = {"cogmed": mc, "wang": mw}
    out_json["table2_main"] = t2_json

    # Table 3: Ablation (Qwen3-14B-AWQ, qwen14_clean)
    t3 = json.loads((HERE / "qwen14_clean_table3_ablation.json").read_text(encoding="utf-8"))
    out_json["table3_ablation"] = t3
    md.append("\n## 表 3（`tab:ablation`）：Qwen3-14B-AWQ 组件消融（`qwen14_clean`）\n")
    for mode_lbl, prefix in [("Blend (`0.5×dig + 0.5×cnt`)", "bld"), ("Continuous (`cnt`)", "cnt")]:
        md.append(f"### {mode_lbl}\n")
        md.append("| Configuration | COGMED MAE ↓ | RMSE ↓ | ρ ↑ | QWK ↑ | Wang MAE ↓ | RMSE ↓ | ρ ↑ | QWK ↑ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lbl, suf in [
            ("Rubric only", "rubric_only_iso"),
            ("With evidence", "with_evidence_iso"),
            ("Fusion without cards", "fusion_no_cards_iso"),
            ("Fixed, no neighbors", "fixed_no_knn_iso"),
            ("Fixed, with neighbors", "fixed_with_knn_iso"),
            ("Adaptive, no ridge", "adaptive_no_ridge_iso"),
            ("Adaptive, no isotonic fit", "adaptive_no_iso"),
            ("Full CEMS (V1 gate)", "full_v1_iso"),
            ("Full CEMS (Dual gate)", "full_dual_iso"),
            ("Full CEMS (Dual gate + ev_ord)", "full_dual_ord_iso"),
        ]:
            mc, mw = t3["cogmed"][f"{prefix}_{suf}"], t3["wang"][f"{prefix}_{suf}"]
            md.append(f"| {lbl} | {mc['mae']:.3f} | {mc['rmse']:.3f} | {mc['spearman']:.3f} | {mc['qwk']:.3f} | {mw['mae']:.3f} | {mw['rmse']:.3f} | {mw['spearman']:.3f} | {mw['qwk']:.3f} |")

    # Table 4: Joint half-point accuracy
    md.append("\n## 表 4（`tab:joint`）：全维度误差均 ≤ 0.5 的样本数（Qwen3-14B-AWQ）\n")
    md.append("| Model | COGMED (`n=671`) | Wang (`n=356`) |")
    md.append("|---|---:|---:|")
    t4 = {}
    for lbl, pc, pw in [
        ("BGE", v2["cogmed"]["qwen14"]["bge"], v2["wang"]["qwen14"]["bge"]),
        ("BGE + Iso", v2["cogmed"]["qwen14"]["bge_iso"], v2["wang"]["qwen14"]["bge_iso"]),
        ("AutoSCORE (V2 cards)", v2["cogmed"]["qwen14"]["cnt_ev_iso"], v2["wang"]["qwen14"]["cnt_ev_iso"]),
        ("No cards (`dig_rub_v1_iso`)", v2["cogmed"]["qwen14"]["dig_rub_v1_iso"], v2["wang"]["qwen14"]["dig_rub_v1_iso"]),
        ("No cards (`bld_rub_v1_iso`)", v2["cogmed"]["qwen14"]["bld_rub_v1_iso"], v2["wang"]["qwen14"]["bld_rub_v1_iso"]),
        ("CEMS V2 (`cnt_ev_v1_iso`)", v2["cogmed"]["qwen14"]["cnt_ev_v1_iso"], v2["wang"]["qwen14"]["cnt_ev_v1_iso"]),
        ("CEMS V2 (`bld_ev_dual_ord_iso`)", v2["cogmed"]["qwen14"][UNIFORM_RECIPE], v2["wang"]["qwen14"][UNIFORM_RECIPE]),
    ]:
        nc, nw = int(within_tol(meta["cogmed"]["gold_orig"], pc, 0.5).sum()), int(within_tol(meta["wang"]["gold_orig"], pw, 0.5).sum())
        md.append(f"| {lbl} | {nc} ({100*nc/671:.1f}%) | {nw} ({100*nw/356:.1f}%) |")
        t4[lbl] = {"cogmed": nc, "wang": nw}
    out_json["table4_joint"] = t4

    # Table 5: Paired comparisons across backbones vs strongest competitor
    md.append("\n## 表 5（`tab:pairedmodels`）：三模型 CEMS V2 (`bld_ev_dual_ord_iso`) vs 最强竞争方法\n")
    md.append("| Collection | Backbone | Strongest Competitor | ΔMAE | 95% CI |")
    md.append("|---|---|---|---:|---:|")
    t5 = []
    for t in ("cogmed", "wang"):
        g, grp = meta[t]["gold_orig"], meta[t]["groups"]
        for bb in ("qwen14", "llama8", "mistral7"):
            comps = {
                "AutoSCORE (V1)": ext[t][bb]["autoscore_isotonic"],
                "AutoSCORE (V2)": v2[t][bb]["cnt_ev_iso"],
                "RULERS": ext[t][bb]["rulers_isotonic"],
                "RULERS+RQ": ext[t][bb]["rulers_ridge_quantile"],
                "MAJ-EVAL (ind)": ext[t][bb]["maj_initial_isotonic"],
                "MAJ-EVAL (deb)": ext[t][bb]["maj_isotonic"],
            }
            best_name = min(comps, key=lambda k: np.abs(comps[k] - g).mean())
            d = boot_diff_mae(g, v2[t][bb][UNIFORM_RECIPE], comps[best_name], grp)
            md.append(f"| {t.upper()} | {BACKBONE_LABEL[bb]} | {best_name} | {d['delta_mae']:+.4f} | [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] |")
            t5.append({"task": t, "backbone": bb, "competitor": best_name, **d})
    out_json["table5_pairedmodels"] = t5

    # Table 6: Per-trait audit across all 3 models
    audit_pkg = json.loads((HERE / "audit_and_samples_v2.json").read_text(encoding="utf-8"))
    out_json["table6_audit"] = audit_pkg["audits"]
    md.append("\n## 表 6（`tab:audit`）：三模型证据卡质量核验明细（V2-Clean 统一核验标准）\n")
    md.append("| Backbone | Collection | Trait | Records | Passed (%) | Echo | Rubric-Copy | Repaired |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|")
    for tag, lbl in [("qwen14_clean", "Qwen3-14B-AWQ"), ("llama8_clean_self", "Llama-3.1-8B"), ("mistral7_clean_self", "Mistral-7B-v0.3")]:
        for t in ("cogmed", "wang"):
            for dname, st in audit_pkg["audits"][tag][t].items():
                md.append(f"| {lbl} | {t.upper()} | {dname} | {st['records']} | {st['passed']} ({100*st['passed']/st['records']:.1f}%) | {st['echo']} | {st['rubric_copy']} | {st['repaired']} |")

    # Table 7: Qwen3-14B paired intervals vs every baseline
    md.append("\n## 表 7（`tab:intervals`）：Qwen3-14B-AWQ CEMS V2 (`bld_ev_dual_ord_iso`) vs 各基线\n")
    md.append("| Collection | Baseline | ΔMAE | 95% CI | ΔRMSE |")
    md.append("|---|---|---:|---:|---:|")
    t7 = []
    for t in ("cogmed", "wang"):
        g, grp = meta[t]["gold_orig"], meta[t]["groups"]
        ref_map = [
            ("BGE raw", v2[t]["qwen14"]["bge"]),
            ("BGE + Iso", v2[t]["qwen14"]["bge_iso"]),
            ("AutoSCORE (V2 cards)", v2[t]["qwen14"]["cnt_ev_iso"]),
            ("RULERS", ext[t]["qwen14"]["rulers_isotonic"]),
            ("RULERS + Ridge–Quantile", ext[t]["qwen14"]["rulers_ridge_quantile"]),
            ("Fusion w/o cards (V1 ref)", v2[t]["qwen14"]["dig_rub_v1_iso"]),
            ("Fusion w/o cards (`bld_rub_v1_iso`)", v2[t]["qwen14"]["bld_rub_v1_iso"]),
            ("CEMS V1 (old)", ext[t]["qwen14"]["evidence_fusion_isotonic"]),
        ]
        for bname, barr in ref_map:
            d = boot_diff_mae(g, v2[t]["qwen14"][UNIFORM_RECIPE], barr, grp)
            md.append(f"| {t.upper()} | {bname} | {d['delta_mae']:+.4f} | [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['delta_rmse']:+.4f} |")
            t7.append({"task": t, "baseline": bname, **d})
    out_json["table7_intervals"] = t7

    # Table 8: Per-trait MAE on Qwen3-14B
    md.append("\n## 表 8（`tab:traits`）：Qwen3-14B-AWQ 逐维度 MAE ↓\n")
    md.append("| Trait | Rubric (`dig`) | Evidence (`dig`) | AutoSCORE (`cnt_ev`) | RULERS | BGE Iso | No cards (`dig_rub_v1`) | CEMS V2 (`cnt_ev_v1`) | CEMS V2 (`bld_dual_ord`) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    t8 = {}
    for t in ("cogmed", "wang"):
        g, ms = meta[t]["gold_orig"], meta[t]["max_scale"]
        cols = [
            metrics(g, v2[t]["qwen14"]["dig_rub_iso"], ms)["per_dim_mae"],
            metrics(g, v2[t]["qwen14"]["dig_ev_iso"], ms)["per_dim_mae"],
            metrics(g, v2[t]["qwen14"]["cnt_ev_iso"], ms)["per_dim_mae"],
            metrics(g, ext[t]["qwen14"]["rulers_isotonic"], ms)["per_dim_mae"],
            metrics(g, v2[t]["qwen14"]["bge_iso"], ms)["per_dim_mae"],
            metrics(g, v2[t]["qwen14"]["dig_rub_v1_iso"], ms)["per_dim_mae"],
            metrics(g, v2[t]["qwen14"]["cnt_ev_v1_iso"], ms)["per_dim_mae"],
            metrics(g, v2[t]["qwen14"][UNIFORM_RECIPE], ms)["per_dim_mae"],
        ]
        t8[t] = {}
        for j, dname in enumerate(meta[t]["dims"]):
            vals = [c[j] for c in cols]
            md.append(f"| {t.upper()} / {dname} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
            t8[t][dname] = vals
    out_json["table8_traits"] = t8

    # Table 9: Rating-band MAE (Lower / Middle / Upper training quartiles per fold & trait)
    md.append("\n## 表 9（`tab:range`）：按训练四分位分桶的宏平均 MAE ↓（Qwen3-14B-AWQ）\n")
    md.append("| Collection | Band | Pairs | AutoSCORE (V2) | RULERS | BGE Iso | No cards | CEMS V2 (`bld_dual_ord`) |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    t9 = []
    for t in ("cogmed", "wang"):
        g, folds = meta[t]["gold_orig"], meta[t]["folds"]
        D = g.shape[1]
        band = np.empty(g.shape, dtype=int)  # 0=lower,1=mid,2=upper
        for o in range(5):
            tr, te = np.flatnonzero(folds != o), np.flatnonzero(folds == o)
            for d in range(D):
                q1, q3 = np.quantile(g[tr, d], [0.25, 0.75])
                band[te, d] = np.where(g[te, d] <= q1, 0, np.where(g[te, d] >= q3, 2, 1))
        for bidx, bname in [(0, "Lower"), (1, "Middle"), (2, "Upper")]:
            mask = band == bidx
            row_vals = [
                float(np.abs(v2[t]["qwen14"]["cnt_ev_iso"] - g)[mask].mean()),
                float(np.abs(ext[t]["qwen14"]["rulers_isotonic"] - g)[mask].mean()),
                float(np.abs(v2[t]["qwen14"]["bge_iso"] - g)[mask].mean()),
                float(np.abs(v2[t]["qwen14"]["dig_rub_v1_iso"] - g)[mask].mean()),
                float(np.abs(v2[t]["qwen14"][UNIFORM_RECIPE] - g)[mask].mean()),
            ]
            md.append(f"| {t.upper()} | {bname} | {int(mask.sum())} | " + " | ".join(f"{v:.3f}" for v in row_vals) + " |")
            t9.append({"task": t, "band": bname, "pairs": int(mask.sum()), "values": row_vals})
    out_json["table9_range"] = t9

    # Table 10 & Table 11: Tolerance overlap & card turnover
    md.append("\n## 表 10（`tab:items`）：全维度达标重叠度（CEMS V2 `bld_ev_dual_ord_iso` vs BGE）\n")
    md.append("| Collection | Tolerance | Both | CEMS V2 only | BGE only | Neither |")
    md.append("|---|---:|---:|---:|---:|---:|")
    t10 = []
    for t in ("cogmed", "wang"):
        g = meta[t]["gold_orig"]
        bge_ref = v2[t]["qwen14"]["bge"] if t == "cogmed" else v2[t]["qwen14"]["bge_iso"]
        cems = v2[t]["qwen14"][UNIFORM_RECIPE]
        for tol in (0.25, 0.5, 0.75):
            a, b = within_tol(g, cems, tol), within_tol(g, bge_ref, tol)
            md.append(f"| {t.upper()} | {tol:.2f} | {int((a&b).sum())} | {int((a&~b).sum())} | {int((~a&b).sum())} | {int((~a&~b).sum())} |")
            t10.append({"task": t, "tol": tol, "both": int((a&b).sum()), "cems_only": int((a&~b).sum()), "bge_only": int((~a&b).sum()), "neither": int((~a&~b).sum())})
    out_json["table10_items"] = t10

    md.append("\n## 表 11（`tab:overlap`）：有/无证据卡在 0.5 容差下的样本周转（Qwen3-14B-AWQ）\n")
    md.append("| Collection | Predictor | Both | With card only | Without card only | Neither |")
    md.append("|---|---|---:|---:|---:|---:|")
    t11 = []
    for t in ("cogmed", "wang"):
        g = meta[t]["gold_orig"]
        for lbl, w_card, wo_card in [
            ("Qwen alone (`cnt`)", v2[t]["qwen14"]["cnt_ev_iso"], v2[t]["qwen14"]["cnt_rub_iso"]),
            ("Fusion (`bld_v1_iso`)", v2[t]["qwen14"]["bld_ev_v1_iso"], v2[t]["qwen14"]["bld_rub_v1_iso"]),
            ("Fusion (`cnt_v1_iso`)", v2[t]["qwen14"]["cnt_ev_v1_iso"], v2[t]["qwen14"]["cnt_rub_v1_iso"]),
        ]:
            a, b = within_tol(g, w_card, 0.5), within_tol(g, wo_card, 0.5)
            md.append(f"| {t.upper()} | {lbl} | {int((a&b).sum())} | {int((a&~b).sum())} | {int((~a&b).sum())} | {int((~a&~b).sum())} |")
            t11.append({"task": t, "predictor": lbl, "both": int((a&b).sum()), "with_only": int((a&~b).sum()), "without_only": int((~a&b).sum()), "neither": int((~a&~b).sum())})
    out_json["table11_overlap"] = t11

    # Table 12: Training budgets
    bsum = json.loads((HERE / "qwen14_clean_budgets/budget_summary.json").read_text(encoding="utf-8"))
    out_json["table12_budget"] = bsum
    md.append("\n## 表 12（`tab:budget`）：训练分组预算实验（Qwen3-14B-AWQ，`qwen14_clean`）\n")
    md.append("| Budget | COGMED Two-branch | Ridge stack (`cnt`) | CEMS V2 (`cnt_ev_v1`) | CEMS V2 (`bld_ev_dual`) | Wang Two-branch | Ridge stack (`cnt`) | CEMS V2 (`cnt_ev_v1`) | CEMS V2 (`bld_ev_dual`) |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pct in ("25", "50", "100"):
        cm, wm = bsum["cogmed"][pct]["methods"], bsum["wang"][pct]["methods"]
        md.append(
            f"| {pct}% | {cm['two_branch_iso']['mae']:.3f} | {cm['cnt_ridge_stack_iso']['mae']:.3f} | {cm['cnt_ev_v1_iso']['mae']:.3f} | {cm['bld_ev_dual_iso']['mae']:.3f} "
            f"| {wm['two_branch_iso']['mae']:.3f} | {wm['cnt_ridge_stack_iso']['mae']:.3f} | {wm['cnt_ev_v1_iso']['mae']:.3f} | {wm['bld_ev_dual_iso']['mae']:.3f} |"
        )

    # Table 13: Per-trait Spearman rho
    md.append("\n## 表 13（`tab:ranks`）：Qwen3-14B-AWQ 逐维度 Spearman ρ ↑\n")
    md.append("| Dataset | Trait | BGE Iso | RULERS | MAJ Before | MAJ After | No ev (`dig_rub_v1`) | CEMS V2 (`bld_dual_ord`) |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    t13 = {}
    for t in ("cogmed", "wang"):
        g, ms = meta[t]["gold_orig"], meta[t]["max_scale"]
        cols = [
            metrics(g, v2[t]["qwen14"]["bge_iso"], ms)["per_dim_rho"],
            metrics(g, ext[t]["qwen14"]["rulers_ridge_quantile"], ms)["per_dim_rho"],
            metrics(g, ext[t]["qwen14"]["maj_initial_isotonic"], ms)["per_dim_rho"],
            metrics(g, ext[t]["qwen14"]["maj_isotonic"], ms)["per_dim_rho"],
            metrics(g, v2[t]["qwen14"]["dig_rub_v1_iso"], ms)["per_dim_rho"],
            metrics(g, v2[t]["qwen14"][UNIFORM_RECIPE], ms)["per_dim_rho"],
        ]
        t13[t] = {}
        for j, dname in enumerate(meta[t]["dims"]):
            vals = [c[j] for c in cols]
            md.append(f"| {t.upper()} | {dname} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
            t13[t][dname] = vals
    out_json["table13_ranks"] = t13

    # Bonus: Fig 1 & Appendix D sample cards
    md.append("\n## 附：图 1（`市场嗅潮流`）与附录 D（`盔甲` 对）真实 V2 证据卡\n")
    s_cog = audit_pkg["samples"]["cogmed"]["cogmed_2_23"]
    md.append(f"### 图 1 案例：`{s_cog['text']}` (`cogmed_2_23`, fold {s_cog['fold']})\n")
    for d in ("figurativeness", "imageability", "familiarity"):
        info = s_cog["traits"][d]
        md.append(f"- **{d}** (gold=`{info['gold_1_5']:.2f}` | `dig`: `{info['dig_rub']:.2f}→{info['dig_ev']:.2f}` | `cnt`: `{info['cnt_rub']:.2f}→{info['cnt_ev']:.2f}`): `{json.dumps(info['card'], ensure_ascii=False)}`")
    md.append("\n### 附录 D 案例（Wang `figurativeness`，1–7 量表）\n")
    for tid, info in audit_pkg["samples"].get("wang_appendix_d", {}).items():
        md.append(f"- **`{info['text']}`** (`{tid}`, fold {info['fold']}, gold=`{info['gold_1_7']:.2f}` | `cnt`: `{info['cnt_rub_1_7']:.2f}→{info['cnt_ev_1_7']:.2f}`): `{json.dumps(info['card'], ensure_ascii=False)}`")

    (HERE / "PAPER_TABLES_V2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (HERE / "PAPER_TABLES_V2.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("WROTE PAPER_TABLES_V2.md and PAPER_TABLES_V2.json")
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
