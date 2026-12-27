#!/usr/bin/env python3
"""Update Figure 2 (agent_mae.pdf) and Figure 3 (per_trait_delta_mae.pdf) with V2-Clean results."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import os

REPO_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("FIG_DIR", REPO_DIR / "paper" / "src" / "figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
V2_DIR = Path(os.environ.get("V2_DIR", REPO_DIR / "results"))
PROJ = REPO_DIR
DESK = Path(os.environ.get("BASELINES_DIR", REPO_DIR / "baselines"))

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
})


def plot_agent_mae() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 1.58), dpi=300)
    plt.subplots_adjust(wspace=0.42, left=0.22, right=0.96, top=0.78, bottom=0.22)

    labels = ["CEMS collaboration", "After debate", "Independent ratings"]
    colors = ["#0F6261", "#C25E2E", "#7B8FA6"]

    specs = [
        ("COGMED (1–5)", [0.230, 0.371, 0.357], 0.63, [0, 0.2, 0.4, 0.6]),
        ("Wang (1–7)", [0.488, 0.627, 0.592], 0.78, [0, 0.2, 0.4, 0.6]),
    ]
    for ax, (title, vals, xmax, ticks) in zip(axes, specs):
        y = np.arange(len(labels))
        bars = ax.barh(y, vals, height=0.58, color=colors, edgecolor="none", zorder=3)
        ax.set_yticks(y)
        if ax is axes[0]:
            ax.set_yticklabels(labels, fontsize=8.5, color="#1E293B")
        else:
            ax.set_yticklabels([])
        ax.set_xlim(0, xmax)
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelsize=7.5, colors="#475569", length=0)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color="#E2E8F0", linewidth=0.7, zorder=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.set_title(title, fontsize=9.2, fontweight="bold", color="#0F172A", pad=7)
        for idx, (bar, v) in enumerate(zip(bars, vals)):
            ax.text(
                v + xmax * 0.02, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", ha="left",
                fontsize=7.8, fontweight="bold" if idx == 0 else "normal",
                color="#0F172A",
            )
    fig.savefig(OUT_DIR / "agent_mae.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved agent_mae.pdf")


def load_aligned(path: Path, target_ids: np.ndarray, key: str) -> np.ndarray:
    with np.load(path, allow_pickle=True) as z:
        imap = {str(x): i for i, x in enumerate(z["ids"])}
        return z[key][np.array([imap[str(x)] for x in target_ids])].astype(float)


def plot_per_trait_delta_mae() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.85), dpi=300)
    plt.subplots_adjust(wspace=0.35, left=0.12, right=0.98, top=0.80, bottom=0.19)

    col_auto = "#146B7A"
    col_rul = "#BF5B24"
    col_bge = "#6B5B95"

    trait_names = {
        "cogmed": ["Familiarity", "Meaningfulness", "Metaphoricity", "Valence", "Difficulty", "Imageability", "Naturalness"],
        "wang": ["Familiarity", "Meaningfulness", "Metaphoricity"],
    }

    for ax, task in zip(axes, ("cogmed", "wang")):
        data = json.loads((PROJ / f"assets/input/{task}/data.json").read_text(encoding="utf-8"))
        ids = np.array([r["id"] for r in data["rows"]])
        scale = 1.5 if task == "wang" else 1.0
        gold = 1.0 + scale * (np.array([r["gold"] for r in data["rows"]], float) - 1.0)

        cems = load_aligned(V2_DIR / f"v2_qwen14_clean/{task}_heldout_predictions.npz", ids, "bld_ev_dual_ord_iso")
        auto = load_aligned(V2_DIR / f"v2_qwen14_clean/{task}_heldout_predictions.npz", ids, "cnt_ev_iso")
        bge = load_aligned(V2_DIR / f"v2_qwen14_clean/{task}_heldout_predictions.npz", ids, "bge_iso")
        rul = load_aligned(DESK / f"cems_unified_20261217/unpacked_v2/project/output/{task}_heldout_predictions.npz", ids, "rulers_isotonic")

        d_auto = (np.abs(cems - gold) - np.abs(auto - gold)).mean(axis=0)
        d_rul = (np.abs(cems - gold) - np.abs(rul - gold)).mean(axis=0)
        d_bge = (np.abs(cems - gold) - np.abs(bge - gold)).mean(axis=0)

        names = trait_names[task]
        y = np.arange(len(names))[::-1]
        h = 0.24
        ax.barh(y + h, d_auto, height=h, color=col_auto, label="AutoSCORE (V2)", zorder=3)
        ax.barh(y, d_rul, height=h, color=col_rul, label="RULERS", zorder=3)
        ax.barh(y - h, d_bge, height=h, color=col_bge, label="BGE + Iso", zorder=3)
        ax.axvline(0.0, color="#1E293B", linewidth=0.9, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7.8, color="#1E293B")
        ax.set_xlabel("CEMS V2 minus baseline MAE", fontsize=8.0, color="#1E293B")
        ax.set_title(task.upper() if task == "cogmed" else "Wang", fontsize=9.5, color="#0F172A", pad=7)
        ax.tick_params(axis="x", labelsize=7.3, colors="#334155")
        ax.grid(axis="x", color="#E2E8F0", linewidth=0.6, zorder=0)
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_color("#CBD5E1")
        min_x = min(d_auto.min(), d_rul.min(), d_bge.min())
        ax.set_xlim(min_x * 1.12, 0.008)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.76, 0.99),
               ncol=3, frameon=False, fontsize=7.8, handlelength=1.4, columnspacing=1.5)
    fig.savefig(OUT_DIR / "per_trait_delta_mae.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved per_trait_delta_mae.pdf")


if __name__ == "__main__":
    plot_agent_mae()
    plot_per_trait_delta_mae()
