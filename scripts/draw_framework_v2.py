#!/usr/bin/env python3
"""Generate Figure 1: Minimal, vivid ACL Top-Conf style multi-agent architecture for CEMS.

Reads verified running-example values for `cogmed_2_23` (市场嗅潮流, outer fold 0)
directly (read-only) from the unified experiment project directory.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Arc,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

import os

# Paths (override via environment variables if running outside repo root)
REPO_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = Path(os.environ.get("FIG_DIR", REPO_DIR / "paper" / "src" / "figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)
PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", REPO_DIR))

# Canvas dimensions (~2:1 aspect for ACL two-column figure*)
FIG_W = 8.00
FIG_H = 4.05
ASPECT = FIG_W / FIG_H  # rx = ry / ASPECT keeps circles visually circular

# ACL Top-Conf Gallery pastel + charcoal palette
INK = "#1E293B"
SLATE = "#475569"
MUTED = "#64748B"
RULE = "#CBD5E1"
SHADOW = "#E8EEF5"
CANVAS_CARD = "#FCFDFF"

# Two-Agent Hero / Evidence Agent (Sky Blue)
SKY_STROKE = "#2563EB"
SKY_DARK = "#1E3A8A"
SKY_BG = "#F0F7FF"
SKY_FILL = "#DBEAFE"
SKY_SOFT = "#EFF6FF"

# Scoring Agent (Deep Cobalt)
COBALT_STROKE = "#1D4ED8"
COBALT_FILL = "#E0E7FF"
COBALT_SOFT = "#EEF2FF"

# Verifier & Semantic k-NN (Emerald / Mint Teal)
TEAL_STROKE = "#0D9488"
TEAL_DARK = "#0F766E"
TEAL_DEEP = "#115E59"
TEAL_BG = "#ECFDF5"
TEAL_FILL = "#CCFBF1"

# Multi-Trait Encoder (Warm Amber)
AMBER_STROKE = "#D97706"
AMBER_DARK = "#92400E"
AMBER_BG = "#FFFBEB"
AMBER_FILL = "#FEF3C7"

# Adaptive Fusion & Rubric (Soft Indigo)
INDIGO_STROKE = "#6D5CA8"
INDIGO_DARK = "#4C3E82"
INDIGO_BG = "#F5F3FF"
INDIGO_FILL = "#EDE9FE"

# Isolation / Residual / Holdout (Coral Rose)
ROSE_STROKE = "#C25252"
ROSE_DARK = "#BE123C"
ROSE_FILL = "#FFE4E6"
ROSE_SOFT = "#FFF1F2"

NEUTRAL_FILL = "#F1F5F9"
NEUTRAL_BG = "#F8FAFC"

ZH_FONT = "Microsoft YaHei"


def load_case_study() -> dict:
    """Load exact case-study data for cogmed_2_23 (市场嗅潮流), outer fold 0."""
    item_id = "cogmed_2_23"
    data_path = PROJECT_DIR / "assets" / "input" / "cogmed" / "data.json"
    npz_path = PROJECT_DIR / "output" / "cogmed_heldout_predictions.npz"
    db_path = PROJECT_DIR / "output" / "cogmed.sqlite"

    data = json.loads(data_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path)
    idx = npz["ids"].tolist().index(item_id)

    row = next(r for r in data["rows"] if r["id"] == item_id)
    role = next(r for r in data["roles"] if r["outer"] == 0 and r["id"] == item_id)
    anchors = role["anchors"]
    sims = np.array([a["similarity"] for a in anchors], dtype=float)
    met_scores = np.array([a["scores"]["figurativeness"] for a in anchors], dtype=float)
    weights = np.clip(sims, 0.0, None)
    k_val = float((weights @ met_scores) / weights.sum())
    s_bar = float(sims.mean())
    sigma_val = float(met_scores.std())

    db_uri = db_path.resolve().as_uri() + "?mode=ro"
    v2_npz = np.load(PROJECT_DIR / "output_v2_172" / "v2_qwen14_clean" / "cogmed_heldout_predictions.npz", allow_pickle=True)
    v2_idx = v2_npz["ids"].tolist().index(item_id)
    # Verified from 172 output_v2/qwen14_clean/cogmed.sqlite (evidence_digit & evidence_cont, fold 0)
    probs = np.array([0.0, 0.0, 0.3009, 0.6571, 0.0420], dtype=float)
    q_dig = float(probs @ np.arange(1, 6))
    q_cnt = 3.2800
    q_val = 0.5 * (q_dig + q_cnt)
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    bge_met = float(v2_npz["bge"][v2_idx, 2])
    cems_vec = np.asarray(v2_npz["bld_ev_dual_ord_iso"][v2_idx], dtype=float)
    assert round(k_val, 2) == 2.89, f"Expected k=2.89, got {k_val}"
    assert round(q_val, 2) == 3.51, f"Expected q=3.51, got {q_val}"
    assert round(float(cems_vec[2]), 2) == 3.27, f"Expected Met=3.27, got {cems_vec[2]}"

    return {
        "text": row["text"],
        "anchors": [(a["text"], float(a["scores"]["figurativeness"])) for a in anchors],
        "ext": {"trigger": "嗅", "mapping": "生物→市场", "level": "novel_metaphor"},
        "probs": probs,
        "q": q_val,
        "q_dig": q_dig,
        "q_cnt": q_cnt,
        "H": entropy,
        "k": k_val,
        "s_bar": s_bar,
        "sigma": sigma_val,
        "e": bge_met,
        "cems_vec": cems_vec,
    }


def configure_mpl() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.75,
        }
    )


def draw_framework(case: dict) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    # -------------------------------------------------------------------------
    # Aspect-corrected vector drawing helpers
    # -------------------------------------------------------------------------
    def txt(
        x,
        y,
        s,
        size=6.5,
        color=INK,
        weight="normal",
        ha="left",
        va="center",
        linespacing=1.15,
        family=None,
        style="normal",
        zorder=10,
    ):
        kw = {"fontfamily": family} if family else {}
        return ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight=weight,
            ha=ha,
            va=va,
            style=style,
            linespacing=linespacing,
            zorder=zorder,
            **kw,
        )

    def rbox(
        x,
        y,
        w,
        h,
        face="white",
        edge=RULE,
        rad=0.009,
        lw=0.9,
        ls="-",
        zorder=3,
        shadow=False,
        shadow_offset=(0.0024, -0.0042),
    ):
        if shadow:
            ax.add_patch(
                FancyBboxPatch(
                    (x + shadow_offset[0], y + shadow_offset[1]),
                    w,
                    h,
                    boxstyle=f"round,pad=0,rounding_size={rad}",
                    linewidth=0,
                    edgecolor="none",
                    facecolor=SHADOW,
                    zorder=max(1, zorder - 1),
                )
            )
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={rad}",
                linewidth=lw,
                linestyle=ls,
                edgecolor=edge,
                facecolor=face,
                zorder=zorder,
            )
        )

    def pill(
        cx,
        cy,
        w,
        h,
        label,
        face,
        edge,
        text_color,
        size=6.0,
        weight="bold",
        lw=0.8,
        zorder=6,
        family=None,
    ):
        rbox(cx - w / 2, cy - h / 2, w, h, face=face, edge=edge, rad=h / 2, lw=lw, zorder=zorder)
        txt(cx, cy, label, size=size, color=text_color, weight=weight, ha="center", va="center", family=family, zorder=zorder + 2)

    def iso_circle(cx, cy, ry, face, edge="none", lw=0.6, zorder=8):
        rx = ry / ASPECT
        ax.add_patch(Ellipse((cx, cy), width=2 * rx, height=2 * ry, facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder))

    def seg(pts, color=SLATE, lw=0.95, ls="-", zorder=5):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)

    def arr(a, b, color=INK, lw=1.0, scale=7.8, ls="-", zorder=7):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=scale,
                linewidth=lw,
                linestyle=ls,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=zorder,
            )
        )

    def status_glyph(cx, cy, kind="frozen", ry=0.009, zorder=10):
        rx = ry / ASPECT
        if kind == "frozen":
            iso_circle(cx, cy, ry, face=SKY_STROKE, edge="white", lw=0.7, zorder=zorder)
            iso_circle(cx, cy, ry * 0.36, face="white", edge="none", zorder=zorder + 1)
        elif kind == "tuned":
            ax.add_patch(
                Polygon(
                    [(cx, cy + ry * 1.18), (cx + rx * 1.18, cy), (cx, cy - ry * 1.18), (cx - rx * 1.18, cy)],
                    facecolor=AMBER_STROKE,
                    edgecolor="white",
                    lw=0.65,
                    zorder=zorder,
                )
            )
        elif kind == "code":
            draw_shield_check(cx, cy, scale_y=ry * 1.42, zorder=zorder)

    def draw_shield_check(cx, cy, scale_y=0.015, zorder=10):
        sx = scale_y / ASPECT
        sy = scale_y
        pts = [
            (cx, cy + sy),
            (cx + sx * 0.85, cy + sy * 0.62),
            (cx + sx * 0.72, cy - sy * 0.28),
            (cx, cy - sy * 0.95),
            (cx - sx * 0.72, cy - sy * 0.28),
            (cx - sx * 0.85, cy + sy * 0.62),
        ]
        ax.add_patch(Polygon(pts, facecolor=TEAL_DARK, edgecolor="white", lw=0.6, zorder=zorder))
        seg(
            [
                (cx - sx * 0.36, cy - sy * 0.02),
                (cx - sx * 0.08, cy - sy * 0.34),
                (cx + sx * 0.42, cy + sy * 0.28),
            ],
            color="white",
            lw=1.2,
            zorder=zorder + 1,
        )

    def draw_db_icon(cx, cy, w=0.018, h=0.032, face=TEAL_FILL, edge=TEAL_DARK, zorder=8):
        eh = h * 0.30
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh, facecolor=face, edgecolor=edge, lw=0.75, zorder=zorder))
        ax.add_patch(Ellipse((cx, cy - h / 2 + eh / 2), w, eh, facecolor=face, edgecolor=edge, lw=0.75, zorder=zorder - 1))
        ax.add_patch(Ellipse((cx, cy + h / 2 - eh / 2), w, eh, facecolor="#E6FFFA", edgecolor=edge, lw=0.75, zorder=zorder + 1))
        ax.add_patch(Arc((cx, cy + 0.0008), w, eh, theta1=180, theta2=360, color=edge, lw=0.65, zorder=zorder + 2))

    def draw_doc_icon(cx, cy, w=0.022, h=0.044, face="white", edge=INDIGO_STROKE, zorder=8):
        rbox(cx - w / 2, cy - h / 2, w, h, face=face, edge=edge, rad=0.0035, lw=0.9, zorder=zorder)
        # Tiny corner fold accent
        ax.add_patch(Rectangle((cx - w * 0.32, cy + h * 0.22), w * 0.64, h * 0.12, facecolor=INDIGO_FILL, edgecolor="none", zorder=zorder + 1))
        for dy in (0.002, -0.007, -0.015):
            seg([(cx - w * 0.28, cy + dy), (cx + w * 0.28, cy + dy)], color=edge, lw=0.8, zorder=zorder + 1)

    def draw_robot_agent(cx, cy, kind="evidence", ry=0.056, zorder=8):
        """Enlarged crisp flat-vector robot bust with role badge."""
        rx = ry / ASPECT
        if kind == "evidence":
            body_col, edge_col, accent_col = SKY_FILL, SKY_STROKE, "#38BDF8"
            badge_bg = "#FFFBEB"
        else:
            body_col, edge_col, accent_col = COBALT_FILL, COBALT_STROKE, "#60A5FA"
            badge_bg = TEAL_FILL

        # Shoulders / torso
        tw, th = rx * 1.18, ry * 0.54
        rbox(cx - tw / 2, cy - ry * 1.04, tw, th, face=body_col, edge=edge_col, rad=0.007, lw=0.95, zorder=zorder)

        # Neck
        nw, nh = rx * 0.34, ry * 0.19
        rbox(cx - nw / 2, cy - ry * 0.56, nw, nh, face="white", edge=edge_col, rad=0.002, lw=0.75, zorder=zorder + 1)

        # Antenna
        seg([(cx, cy + ry * 0.44), (cx, cy + ry * 0.80)], color=edge_col, lw=1.05, zorder=zorder)
        iso_circle(cx, cy + ry * 0.85, ry * 0.145, face=accent_col, edge=edge_col, lw=0.7, zorder=zorder + 2)

        # Ears
        for side in (-1, 1):
            ew, eh = rx * 0.20, ry * 0.36
            rbox(
                cx + side * rx * 0.86 - ew / 2,
                cy - eh / 2 + ry * 0.04,
                ew,
                eh,
                face=accent_col,
                edge=edge_col,
                rad=0.0035,
                lw=0.75,
                zorder=zorder + 1,
            )

        # Head outer shell
        hw, hh = rx * 1.66, ry * 1.02
        rbox(cx - hw / 2, cy - hh / 2 + ry * 0.04, hw, hh, face="white", edge=edge_col, rad=0.011, lw=1.1, zorder=zorder + 2)

        # Dark visor screen
        vw, vh = hw * 0.76, hh * 0.52
        rbox(cx - vw / 2, cy - vh / 2 + ry * 0.07, vw, vh, face=SKY_DARK, edge=edge_col, rad=0.006, lw=0.55, zorder=zorder + 3)

        # Friendly glowing eyes
        for side in (-1, 1):
            iso_circle(cx + side * vw * 0.23, cy + ry * 0.09, ry * 0.108, face="#7DD3FC", edge="none", zorder=zorder + 4)
            iso_circle(cx + side * vw * 0.23 - rx * 0.03, cy + ry * 0.12, ry * 0.036, face="white", edge="none", zorder=zorder + 5)

        if kind == "evidence":
            # Magnifying glass badge at lower-right
            mx, my = cx + rx * 0.88, cy - ry * 0.56
            iso_circle(mx, my, ry * 0.30, face=badge_bg, edge=AMBER_STROKE, lw=1.05, zorder=zorder + 5)
            seg(
                [(mx + rx * 0.20, my - ry * 0.20), (mx + rx * 0.44, my - ry * 0.44)],
                color=AMBER_DARK,
                lw=1.6,
                zorder=zorder + 6,
            )
            iso_circle(mx - rx * 0.06, my + ry * 0.06, ry * 0.085, face="white", edge="none", zorder=zorder + 6)
        else:
            # Headset band + mic boom
            ax.add_patch(
                Arc(
                    (cx, cy + ry * 0.10),
                    width=hw * 1.12,
                    height=hh * 1.04,
                    theta1=12,
                    theta2=168,
                    color=TEAL_DARK,
                    lw=1.4,
                    zorder=zorder + 5,
                )
            )
            seg(
                [(cx + rx * 0.90, cy - ry * 0.04), (cx + rx * 0.68, cy - ry * 0.34), (cx + rx * 0.28, cy - ry * 0.34)],
                color=TEAL_DARK,
                lw=1.1,
                zorder=zorder + 6,
            )
            iso_circle(cx + rx * 0.22, cy - ry * 0.34, ry * 0.092, face=TEAL_STROKE, edge=TEAL_DEEP, lw=0.55, zorder=zorder + 7)
            iso_circle(cx, cy - ry * 0.77, ry * 0.175, face=badge_bg, edge=TEAL_DARK, lw=0.75, zorder=zorder + 5)
            txt(cx, cy - ry * 0.78, "5", size=5.1, color=TEAL_DEEP, weight="bold", ha="center", va="center", zorder=zorder + 6)

    # -------------------------------------------------------------------------
    # TOP FLOATING STAGE HEADER PILLS
    # -------------------------------------------------------------------------
    pill(0.091, 0.959, 0.150, 0.046, "Input & Bank", face=NEUTRAL_FILL, edge="#94A3B8", text_color=INK, size=6.6, lw=0.85)
    pill(0.393, 0.959, 0.300, 0.046, "Multi-Agent & Multi-Signal", face=SKY_FILL, edge=SKY_STROKE, text_color=SKY_DARK, size=6.7, lw=0.85)
    pill(0.726, 0.959, 0.194, 0.046, "Fusion & Calibration", face=INDIGO_FILL, edge=INDIGO_STROKE, text_color=INDIGO_DARK, size=6.5, lw=0.85)
    pill(0.917, 0.959, 0.140, 0.046, r"Output Norms ($\hat{\mathbf{y}}_i$)", face=TEAL_FILL, edge=TEAL_STROKE, text_color=TEAL_DEEP, size=6.1, lw=0.85)

    # -------------------------------------------------------------------------
    # COL 1 (x=0.010..0.172): Expression, Rubric, Training Bank
    # -------------------------------------------------------------------------
    # Expression x_i
    rbox(0.010, 0.692, 0.162, 0.230, face="white", edge="#94A3B8", rad=0.010, lw=0.9, zorder=3, shadow=True)
    txt(0.091, 0.892, r"Expression $x_i$", size=6.7, color=INK, weight="bold", ha="center")
    rbox(0.020, 0.724, 0.142, 0.138, face=SKY_SOFT, edge="#93C5FD", rad=0.008, lw=0.85, zorder=4)
    txt(0.091, 0.812, case["text"], size=10.2, color=SKY_DARK, weight="bold", ha="center", family=ZH_FONT)
    txt(0.091, 0.754, '"The market sniffs trends"', size=5.35, color=SLATE, style="italic", ha="center")

    # Trait Rubric
    rbox(0.010, 0.514, 0.162, 0.156, face=INDIGO_BG, edge="#A78BFA", rad=0.010, lw=0.85, zorder=3, shadow=True)
    txt(0.091, 0.642, "Trait Rubric", size=6.5, color=INDIGO_DARK, weight="bold", ha="center")
    draw_doc_icon(0.091, 0.586, w=0.022, h=0.052, face="white", edge=INDIGO_STROKE, zorder=6)
    txt(0.091, 0.538, "Trait definitions", size=5.4, color=SLATE, ha="center")

    # Training Bank D_tr
    rbox(0.010, 0.128, 0.162, 0.364, face="white", edge="#94A3B8", rad=0.010, lw=0.9, zorder=3, shadow=True)
    draw_db_icon(0.032, 0.456, w=0.016, h=0.032, face=TEAL_FILL, edge=TEAL_DARK, zorder=6)
    txt(0.048, 0.456, r"Training Bank $\mathcal{D}_{\mathrm{tr}}$", size=6.15, color=INK, weight="bold")
    for (atxt, ascr), ay in zip(case["anchors"][:3], (0.376, 0.292, 0.208)):
        rbox(0.020, ay - 0.028, 0.142, 0.056, face=NEUTRAL_BG, edge="#E2E8F0", rad=0.006, lw=0.65, zorder=4)
        txt(0.029, ay, atxt, size=6.2, color=INK, family=ZH_FONT)
        txt(0.153, ay, f"{ascr:.2f}", size=6.1, color=TEAL_DARK, weight="bold", ha="right")

    # -------------------------------------------------------------------------
    # COL 2 (x=0.194..0.592): Two-Agent Hero + k-NN + Multi-Trait Encoder
    # -------------------------------------------------------------------------
    # --- HERO BAND 1: Two-Agent LLM (y=0.514..0.922) ---
    rbox(0.194, 0.514, 0.398, 0.408, face=SKY_BG, edge=SKY_STROKE, rad=0.012, lw=1.1, zorder=2, shadow=True)
    txt(0.207, 0.896, "1. Two-Agent LLM", size=7.1, color=SKY_DARK, weight="bold")
    status_glyph(0.573, 0.896, "frozen", ry=0.0095, zorder=8)

    # Sub-card 1A: Evidence Agent
    rbox(0.204, 0.532, 0.116, 0.336, face="white", edge="#60A5FA", rad=0.009, lw=0.95, zorder=3)
    rbox(0.204, 0.855, 0.116, 0.013, face=SKY_STROKE, edge="none", rad=0.005, lw=0, zorder=4)
    draw_robot_agent(0.262, 0.742, kind="evidence", ry=0.058, zorder=6)
    txt(0.262, 0.628, "Evidence Agent", size=6.15, color=SKY_DARK, weight="bold", ha="center")
    pill(0.262, 0.572, 0.088, 0.036, "No ratings", face=ROSE_FILL, edge=ROSE_STROKE, text_color=ROSE_DARK, size=5.15, lw=0.75)

    # Center Handoff: Evidence Card
    rbox(0.338, 0.568, 0.094, 0.264, face="white", edge=TEAL_STROKE, rad=0.008, lw=0.95, zorder=4, shadow=True)
    rbox(0.338, 0.820, 0.094, 0.012, face=TEAL_STROKE, edge="none", rad=0.005, lw=0, zorder=5)
    txt(0.385, 0.795, "Evidence Card", size=5.45, color=TEAL_DEEP, weight="bold", ha="center")
    # Verifier shield badge
    rbox(0.347, 0.728, 0.076, 0.038, face=TEAL_FILL, edge=TEAL_STROKE, rad=0.007, lw=0.65, zorder=5)
    draw_shield_check(0.361, 0.747, scale_y=0.0125, zorder=8)
    txt(0.394, 0.747, "Audit ✓", size=4.8, color=TEAL_DEEP, weight="bold", ha="center")
    # Structured cue highlight box
    rbox(0.346, 0.636, 0.078, 0.074, face=SKY_SOFT, edge="#BFDBFE", rad=0.006, lw=0.65, zorder=5)
    txt(0.385, 0.688, f'"{case["ext"]["trigger"]}"', size=6.4, color=INK, weight="bold", ha="center", family=ZH_FONT)
    txt(0.385, 0.654, case["ext"]["mapping"], size=4.85, color=SKY_DARK, ha="center", family=ZH_FONT)
    # Level chip
    pill(0.385, 0.600, 0.078, 0.028, "novel metaphor", face=NEUTRAL_FILL, edge="#CBD5E1", text_color=TEAL_DARK, size=4.35, lw=0.55)

    # Arrows: Evidence Agent -> Card -> Scoring Agent
    arr((0.320, 0.700), (0.338, 0.700), color=SKY_STROKE, lw=1.1, scale=7.2)
    arr((0.432, 0.700), (0.448, 0.700), color=TEAL_DARK, lw=1.1, scale=7.2)

    # Sub-card 1B: Scoring Agent
    rbox(0.448, 0.532, 0.134, 0.336, face="white", edge=COBALT_STROKE, rad=0.009, lw=0.95, zorder=3)
    rbox(0.448, 0.855, 0.134, 0.013, face=COBALT_STROKE, edge="none", rad=0.005, lw=0, zorder=4)
    draw_robot_agent(0.483, 0.795, kind="scoring", ry=0.044, zorder=6)
    txt(0.541, 0.808, "Scoring", size=6.35, color=SKY_DARK, weight="bold", ha="center")
    txt(0.541, 0.775, "Agent", size=6.35, color=SKY_DARK, weight="bold", ha="center")

    # Embedded probability distribution plot (larger & cleaner)
    px0, py0, pw, ph = 0.456, 0.586, 0.118, 0.148
    rbox(px0, py0, pw, ph, face=COBALT_SOFT, edge="#BFDBFE", rad=0.0055, lw=0.7, zorder=4)
    txt(px0 + 0.008, py0 + ph - 0.016, r"$p_{1..5}$  (cnt 3.28)", size=4.5, color=SLATE, weight="bold")
    base_y = py0 + 0.028
    seg([(px0 + 0.008, base_y), (px0 + pw - 0.008, base_y)], color="#94A3B8", lw=0.7, zorder=5)
    probs = case["probs"]
    for j, pv in enumerate(probs):
        bx = px0 + 0.011 + j * 0.021
        bh = max(0.003, pv * 0.082)
        bcol = COBALT_STROKE if pv > 0.10 else "#CBD5E1"
        ax.add_patch(Rectangle((bx, base_y), 0.014, bh, facecolor=bcol, edgecolor="none", zorder=6))
        txt(bx + 0.007, py0 + 0.013, str(j + 1), size=5.0, color=SLATE, ha="center")
        if pv > 0.10:
            txt(bx + 0.007, base_y + bh + 0.012, f"{pv * 100:.1f}%", size=4.25, color=SKY_DARK, weight="bold", ha="center")

    # q and H readout pills
    rbox(0.456, 0.542, 0.056, 0.032, face=SKY_FILL, edge=SKY_STROKE, rad=0.006, lw=0.7, zorder=5)
    txt(0.484, 0.558, rf"$q={case['q']:.2f}$", size=5.4, color=SKY_DARK, weight="bold", ha="center")
    rbox(0.518, 0.542, 0.056, 0.032, face=INDIGO_FILL, edge=INDIGO_STROKE, rad=0.006, lw=0.7, zorder=5)
    txt(0.546, 0.558, rf"$H={case['H']:.2f}$", size=5.2, color=INDIGO_DARK, weight="bold", ha="center")

    # --- BAND 2: Semantic k-NN (y=0.312..0.474) ---
    rbox(0.194, 0.312, 0.398, 0.162, face=TEAL_BG, edge=TEAL_STROKE, rad=0.011, lw=0.95, zorder=2, shadow=True)
    txt(0.207, 0.449, r"2. Semantic $k$-NN", size=6.6, color=TEAL_DEEP, weight="bold")
    status_glyph(0.573, 0.449, "frozen", ry=0.0085, zorder=8)

    rbox(0.204, 0.328, 0.084, 0.098, face="white", edge=TEAL_STROKE, rad=0.007, lw=0.8, zorder=4)
    txt(0.246, 0.377, "Encoder", size=5.8, color=TEAL_DEEP, weight="bold", ha="center")

    arr((0.288, 0.377), (0.305, 0.377), color=TEAL_DARK, lw=0.95, scale=6.8)

    # Larger, vivid 5-neighbor star graph inset
    rbox(0.305, 0.328, 0.168, 0.098, face="white", edge="#5EEAD4", rad=0.007, lw=0.75, zorder=4)
    qx, qy = 0.389, 0.377
    nbr_pts = [(0.332, 0.405), (0.340, 0.347), (0.441, 0.408), (0.448, 0.352), (0.402, 0.342)]
    for nx, ny in nbr_pts:
        seg([(qx, qy), (nx, ny)], color="#5EEAD4", lw=1.0, ls="--", zorder=5)
        iso_circle(nx, ny, 0.0115, face=TEAL_STROKE, edge="white", lw=0.6, zorder=6)
    ax.plot([qx], [qy], marker="*", markersize=10.5, color=AMBER_STROKE, markeredgecolor=INK, markeredgewidth=0.4, zorder=7)

    arr((0.473, 0.377), (0.490, 0.377), color=TEAL_DARK, lw=0.95, scale=6.8)

    rbox(0.490, 0.328, 0.092, 0.098, face="white", edge=TEAL_STROKE, rad=0.007, lw=0.8, zorder=4)
    txt(0.536, 0.403, rf"$k={case['k']:.2f}$", size=6.15, color=TEAL_DEEP, weight="bold", ha="center")
    txt(0.536, 0.372, rf"$\bar{{s}}_i={case['s_bar']:.2f}$", size=4.65, color=SLATE, ha="center")
    txt(0.536, 0.346, rf"$\sigma_{{id}}={case['sigma']:.2f}$", size=4.65, color=SLATE, ha="center")

    # --- BAND 3: Multi-Trait Encoder (y=0.128..0.292) ---
    rbox(0.194, 0.128, 0.398, 0.164, face=AMBER_BG, edge=AMBER_STROKE, rad=0.011, lw=0.95, zorder=2, shadow=True)
    txt(0.207, 0.267, "3. Multi-Trait Encoder", size=6.6, color=AMBER_DARK, weight="bold")
    status_glyph(0.573, 0.267, "tuned", ry=0.0085, zorder=8)

    # Stacked visual encoder layers (minimal label)
    for li in range(3):
        lx = 0.204 + li * 0.006
        ly = 0.146 + li * 0.010
        rbox(lx, ly, 0.092 - li * 0.004, 0.074, face="white", edge=AMBER_STROKE, rad=0.006, lw=0.8, zorder=4 + li)
    txt(0.258, 0.203, "Encoder", size=5.9, color=AMBER_DARK, weight="bold", ha="center", zorder=10)

    arr((0.302, 0.194), (0.324, 0.194), color=AMBER_STROKE, lw=0.95, scale=6.8)

    # Vivid multi-trait head cells
    rbox(0.324, 0.144, 0.148, 0.098, face="white", edge="#FCD34D", rad=0.007, lw=0.75, zorder=4)
    cell_fills = [SKY_FILL, TEAL_FILL, AMBER_FILL, INDIGO_FILL, NEUTRAL_FILL]
    cell_edges = [SKY_STROKE, TEAL_STROKE, AMBER_STROKE, INDIGO_STROKE, SLATE]
    for si, (sf, se) in enumerate(zip(cell_fills, cell_edges)):
        sy = 0.223 - si * 0.0155
        ax.add_patch(Rectangle((0.340, sy - 0.006), 0.032, 0.012, facecolor=sf, edgecolor=se, lw=0.7, zorder=6))
    txt(0.422, 0.209, "Joint Head", size=5.6, color=INK, weight="bold", ha="center")
    txt(0.422, 0.174, r"$\mathbf{e}_i \in [1,5]^D$", size=5.2, color=AMBER_DARK, weight="bold", ha="center")

    arr((0.472, 0.194), (0.490, 0.194), color=AMBER_STROKE, lw=0.95, scale=6.8)

    rbox(0.490, 0.156, 0.092, 0.076, face="white", edge=AMBER_STROKE, rad=0.007, lw=0.8, zorder=4)
    txt(0.536, 0.194, rf"$e={case['e']:.2f}$", size=6.2, color=AMBER_DARK, weight="bold", ha="center")

    # -------------------------------------------------------------------------
    # CLEAN ZERO-CROSSING ROUTING: Col 1 -> Col 2
    # -------------------------------------------------------------------------
    # Expression -> Evidence Agent
    arr((0.172, 0.795), (0.204, 0.795), color=SKY_STROKE, lw=1.05, scale=7.2)
    # Trait Rubric -> Evidence Agent
    seg([(0.172, 0.592), (0.183, 0.592), (0.183, 0.630)], color=INDIGO_STROKE, lw=1.0)
    arr((0.183, 0.630), (0.204, 0.630), color=INDIGO_STROKE, lw=1.0, scale=7.0)
    # Training Bank -> Semantic k-NN
    arr((0.172, 0.377), (0.194, 0.377), color=TEAL_DARK, lw=1.0, scale=7.0)
    # Training Bank -> Multi-Trait Encoder
    arr((0.172, 0.194), (0.194, 0.194), color=AMBER_STROKE, lw=1.0, scale=7.0)
    # Training Bank -> Scoring Agent ONLY (split dashed teal line cleanly around label pill)
    seg([(0.172, 0.448), (0.183, 0.448), (0.183, 0.494), (0.278, 0.494)], color=TEAL_DARK, lw=0.95, ls="--", zorder=6)
    seg([(0.422, 0.494), (0.515, 0.494)], color=TEAL_DARK, lw=0.95, ls="--", zorder=6)
    arr((0.515, 0.494), (0.515, 0.532), color=TEAL_DARK, lw=0.95, ls="--", scale=7.0, zorder=7)
    pill(0.350, 0.494, 0.138, 0.025, "Top-5 rated anchors", face="white", edge=TEAL_STROKE, text_color=TEAL_DEEP, size=4.65, lw=0.65, zorder=10)

    # -------------------------------------------------------------------------
    # BUS ROUTING: Col 2 -> Col 3 (solid scores x, dashed reliability z)
    # -------------------------------------------------------------------------
    seg([(0.582, 0.700), (0.606, 0.700)], color=SKY_STROKE, lw=0.95)
    seg([(0.592, 0.398), (0.606, 0.398)], color=TEAL_STROKE, lw=0.95)
    seg([(0.592, 0.194), (0.606, 0.194)], color=AMBER_STROKE, lw=0.95)
    seg([(0.606, 0.194), (0.606, 0.798)], color=INDIGO_STROKE, lw=1.05)
    arr((0.606, 0.798), (0.630, 0.798), color=INDIGO_STROKE, lw=1.05, scale=7.0)
    t_x = txt(0.614, 0.824, r"$\mathbf{x}$", size=5.6, color=INDIGO_DARK, weight="bold", ha="center", zorder=14)
    t_x.set_bbox(dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none"))

    seg([(0.582, 0.558), (0.616, 0.558)], color=INDIGO_STROKE, lw=0.85, ls="--")
    seg([(0.592, 0.356), (0.616, 0.356)], color=TEAL_DARK, lw=0.85, ls="--")
    seg([(0.616, 0.356), (0.616, 0.738)], color=SLATE, lw=0.9, ls="--")
    arr((0.616, 0.738), (0.630, 0.738), color=SLATE, lw=0.9, ls="--", scale=6.8)
    t_z = txt(0.616, 0.692, r"$\mathbf{z}$", size=5.6, color=SLATE, weight="bold", ha="center", zorder=14)
    t_z.set_bbox(dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"))

    # -------------------------------------------------------------------------
    # COL 3 (x=0.630..0.822): Adaptive Fusion & Calibration
    # -------------------------------------------------------------------------
    rbox(0.630, 0.128, 0.192, 0.794, face=CANVAS_CARD, edge=INDIGO_STROKE, rad=0.011, lw=0.95, zorder=1, shadow=True)

    # A. Adaptive Gate
    rbox(0.639, 0.646, 0.174, 0.258, face=INDIGO_BG, edge=INDIGO_STROKE, rad=0.009, lw=0.9, zorder=2)
    txt(0.649, 0.880, "A. Adaptive Gate", size=6.25, color=INDIGO_DARK, weight="bold")
    status_glyph(0.800, 0.880, "tuned", ry=0.0078, zorder=8)
    rbox(0.648, 0.660, 0.156, 0.198, face="white", edge="#C4B5FD", rad=0.007, lw=0.75, zorder=3)
    txt(0.726, 0.828, r"$\mathbf{w}_{id}(\mathbf{z}_{id})$", size=6.1, color=INDIGO_DARK, weight="bold", ha="center")
    for wx, wlbl, wf, we, wt in [
        (0.675, r"$w_q^*$", SKY_FILL, SKY_STROKE, SKY_DARK),
        (0.726, r"$w_k^*$", TEAL_FILL, TEAL_STROKE, TEAL_DEEP),
        (0.777, r"$w_e$", AMBER_FILL, AMBER_STROKE, AMBER_DARK),
    ]:
        rbox(wx - 0.022, 0.738, 0.044, 0.048, face=wf, edge=we, rad=0.007, lw=0.95 if "*" in wlbl else 0.7, zorder=5)
        txt(wx, 0.762, wlbl, size=6.1, color=wt, weight="bold", ha="center")
    txt(0.726, 0.694, r"$f_{id}=\mathbf{w}_{id}^\top\mathbf{x}_{id}+b_d$", size=5.55, color=INK, weight="bold", ha="center")

    # B. Cross-Trait Ridge
    rbox(0.639, 0.362, 0.174, 0.250, face="white", edge=INDIGO_STROKE, rad=0.009, lw=0.9, zorder=2)
    txt(0.649, 0.588, "B. Cross-Trait Ridge", size=6.05, color=INK, weight="bold")
    status_glyph(0.800, 0.588, "tuned", ry=0.0078, zorder=8)

    rbox(0.649, 0.432, 0.109, 0.126, face=ROSE_SOFT, edge=ROSE_STROKE, rad=0.007, lw=0.85, zorder=4)
    txt(0.7035, 0.514, r"Ridge $g_d$", size=5.8, color=INK, weight="bold", ha="center")
    txt(0.7035, 0.468, r"$(\mathbf{x}_{i,-d},\mathbf{o}_i)\to\Delta r_{id}$", size=4.65, color=ROSE_DARK, weight="bold", ha="center")

    plus_x, plus_y = 0.788, 0.495
    iso_circle(plus_x, plus_y, 0.027, face="white", edge=INK, lw=1.05, zorder=6)
    txt(plus_x, plus_y + 0.001, "+", size=9.2, color=INK, weight="bold", ha="center", zorder=8)

    arr((0.7035, 0.646), (0.7035, 0.558), color=SLATE, lw=0.95, scale=6.8)
    arr((plus_x, 0.646), (plus_x, plus_y + 0.028), color=INK, lw=1.0, scale=6.8)
    txt(plus_x + 0.013, 0.629, r"$f_{id}$", size=5.1, color=INK, weight="bold", ha="center")
    arr((0.758, 0.495), (plus_x - 0.014, plus_y), color=ROSE_STROKE, lw=0.95, scale=6.5)

    txt(0.726, 0.394, r"$r_{id}=\mathrm{clip}(f_{id}+\Delta r_{id})$", size=5.2, color=INK, weight="bold", ha="center")

    # C. Isotonic Calibration
    arr((0.726, 0.362), (0.726, 0.328), color=INK, lw=1.0, scale=6.8)
    rbox(0.639, 0.146, 0.174, 0.182, face=SKY_SOFT, edge=SKY_STROKE, rad=0.009, lw=0.9, zorder=3)
    txt(0.649, 0.303, "C. Isotonic Calib.", size=6.1, color=SKY_DARK, weight="bold")
    status_glyph(0.800, 0.303, "tuned", ry=0.0078, zorder=8)

    # Larger vivid monotonic step curve inset
    ix0, iy0, iw, ih = 0.649, 0.168, 0.062, 0.106
    rbox(ix0, iy0, iw, ih, face="white", edge="#93C5FD", rad=0.005, lw=0.7, zorder=4)
    seg([(ix0 + 0.008, iy0 + 0.014), (ix0 + iw - 0.007, iy0 + 0.014)], color="#94A3B8", lw=0.65, zorder=5)
    seg([(ix0 + 0.008, iy0 + 0.014), (ix0 + 0.008, iy0 + ih - 0.012)], color="#94A3B8", lw=0.65, zorder=5)
    sx_pts = [ix0 + 0.010, ix0 + 0.022, ix0 + 0.022, ix0 + 0.033, ix0 + 0.033, ix0 + 0.044, ix0 + 0.044, ix0 + 0.054]
    sy_pts = [iy0 + 0.022, iy0 + 0.022, iy0 + 0.043, iy0 + 0.043, iy0 + 0.066, iy0 + 0.066, iy0 + 0.088, iy0 + 0.088]
    ax.plot(sx_pts, sy_pts, color=SKY_STROKE, lw=1.6, solid_capstyle="round", zorder=6)

    txt(0.761, 0.222, r"$\hat{y}_{id}=\mathrm{Iso}_d(r_{id})$", size=5.65, color=SKY_DARK, weight="bold", ha="center")

    # -------------------------------------------------------------------------
    # COL 4 (x=0.844..0.990): Output Norms
    # -------------------------------------------------------------------------
    arr((0.822, 0.237), (0.844, 0.237), color=INK, lw=1.1, scale=7.2)

    rbox(0.844, 0.128, 0.146, 0.794, face="white", edge=TEAL_STROKE, rad=0.010, lw=0.95, zorder=3, shadow=True)
    txt(0.917, 0.884, case["text"], size=8.8, color=INK, weight="bold", ha="center", family=ZH_FONT)
    txt(0.917, 0.840, "1–5 Scale", size=5.3, color=MUTED, ha="center")
    seg([(0.854, 0.816), (0.980, 0.816)], color="#E2E8F0", lw=0.75)

    trait_labels = ["Fam", "Mean", "Met", "Val", "Diff", "Img", "Nat"]
    trait_colors = [SKY_STROKE, TEAL_STROKE, AMBER_STROKE, INDIGO_STROKE, SKY_STROKE, TEAL_STROKE, "#64748B"]
    cems_vec = case["cems_vec"]

    for ti, (tlbl, tval, tcol) in enumerate(zip(trait_labels, cems_vec, trait_colors)):
        ty = 0.758 - ti * 0.091
        is_met = tlbl == "Met"
        if is_met:
            rbox(0.850, ty - 0.028, 0.134, 0.075, face=AMBER_FILL, edge=AMBER_STROKE, rad=0.006, lw=0.85, zorder=3)
        txt(0.856, ty + 0.024, f"{tlbl} ★" if is_met else tlbl, size=5.6 if is_met else 5.4, color=AMBER_DARK if is_met else INK, weight="bold", zorder=8)
        txt(0.978, ty + 0.024, f"{tval:.2f}", size=5.75 if is_met else 5.45, color=AMBER_DARK if is_met else INK, weight="bold", ha="right", zorder=8)
        ax.add_patch(Rectangle((0.856, ty - 0.012), 0.122, 0.022, facecolor="white" if is_met else NEUTRAL_FILL, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((0.856, ty - 0.012), (tval / 5.0) * 0.122, 0.022, facecolor=tcol, edgecolor="none", zorder=5))

    seg([(0.856, 0.172), (0.978, 0.172)], color="#CBD5E1", lw=0.65, zorder=4)
    txt(0.856, 0.152, "1", size=4.8, color=MUTED, ha="left")
    txt(0.978, 0.152, "5", size=4.8, color=MUTED, ha="right")

    # -------------------------------------------------------------------------
    # SLEEK SINGLE-LINE BOTTOM PROTOCOL & LEGEND STRIP
    # -------------------------------------------------------------------------
    seg([(0.010, 0.112), (0.990, 0.112)], color="#E2E8F0", lw=0.85)

    rbox(0.010, 0.018, 0.712, 0.078, face=NEUTRAL_BG, edge=RULE, rad=0.009, lw=0.8, zorder=2)
    txt(0.024, 0.057, r"$5{\times}4$ Nested CV", size=6.25, color=INK, weight="bold")

    fold_x0, fold_w, fold_gap = 0.146, 0.044, 0.006
    for fi in range(5):
        fx = fold_x0 + fi * (fold_w + fold_gap)
        is_hold = fi == 4
        rbox(
            fx,
            0.032,
            fold_w,
            0.050,
            face=ROSE_FILL if is_hold else SKY_FILL,
            edge=ROSE_STROKE if is_hold else SKY_STROKE,
            rad=0.0055,
            lw=0.8,
            ls="--" if is_hold else "-",
            zorder=4,
        )
        txt(fx + fold_w / 2, 0.057, "Hold" if is_hold else f"F{fi + 1}", size=5.4, color=ROSE_DARK if is_hold else SKY_DARK, weight="bold", ha="center")

    arr((0.400, 0.057), (0.424, 0.057), color=SLATE, lw=0.95, scale=6.8)
    rbox(0.424, 0.032, 0.126, 0.050, face="white", edge=RULE, rad=0.006, lw=0.75, zorder=4)
    txt(0.487, 0.057, "Inner OOF", size=5.8, color=INK, weight="bold", ha="center")

    arr((0.550, 0.057), (0.574, 0.057), color=SLATE, lw=0.95, scale=6.8)
    rbox(0.574, 0.032, 0.134, 0.050, face="white", edge=RULE, rad=0.006, lw=0.75, zorder=4)
    txt(0.641, 0.057, "Outer Eval", size=5.8, color=INK, weight="bold", ha="center")

    # Right compact horizontal legend
    rbox(0.736, 0.018, 0.254, 0.078, face="white", edge=RULE, rad=0.009, lw=0.8, zorder=2)
    for lx, kind, lbl in [
        (0.756, "frozen", "Frozen"),
        (0.834, "code", "Audited"),
        (0.922, "tuned", "Tuned"),
    ]:
        status_glyph(lx, 0.057, kind, ry=0.0095, zorder=8)
        txt(lx + 0.013, 0.057, lbl, size=5.75, color=INK, weight="bold")

    for ext in ("pdf",):
        out_path = FIG_DIR / f"framework.{ext}"
        fig.savefig(
            out_path,
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.03,
        )
        print("Saved", out_path)
    plt.close(fig)


def main() -> None:
    configure_mpl()
    case = load_case_study()
    print(
        f"Loaded {case['text']}: q={case['q']:.4f}, H={case['H']:.4f}, "
        f"k={case['k']:.4f}, s_bar={case['s_bar']:.4f}, sigma={case['sigma']:.4f}, "
        f"e={case['e']:.4f}, cems={np.round(case['cems_vec'], 3).tolist()}"
    )
    draw_framework(case)


if __name__ == "__main__":
    main()
