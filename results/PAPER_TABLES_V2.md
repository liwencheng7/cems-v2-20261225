# CEMS V2 全量五折实验总表（严格对齐 `CEMS_三条贡献保留版/CEMS_ACL.zip`）

- 全部实验运行于单张 RTX 4090 GPU（隔离目录，运行完毕后已完全释放显存：`24 MiB / 24564 MiB, 0%`）。
- 三模型（`Qwen3-14B-AWQ`、`Llama-3.1-8B-Instruct`、`Mistral-7B-Instruct-v0.3`）使用 **100% 字节级一致的干净提示词与代码**（`evidence_v2_clean.py`）。
- 统一 `5×4` 分组不重叠嵌套 CV；配对 95% CI 使用 2,000 次分组 bootstrap（COGMED 按短语、Wang 按词汇家族）。
- **主表统一配方说明**：所有三模型主表均采用完全相同的单一配方 `bld_ev_dual_ord_iso`（`0.5×digit + 0.5×cont` + 证据质量感知双对数门控 + 跨维度 `ev_ordinal` Ridge 校正 + 逐维保序校准）；下方同时完整列出 `cnt_ev_v1_iso`、`bld_ev_v1_iso`、`cnt_ev_dual_iso` 等全部变体。

## 一、三模型证据智能体（Evidence Agent）净收益总览（自抽取 vs 跨模型专业证据）

| 配置 | 模型 | 数据集 | V1 `rub→ev` (参考) | **V2 `dig` (V1 门控)** | **V2 `cnt` (V1 门控)** | **V2 `bld` (V1 门控)** | **V2 `bld_dual_ord` (统一主配方)** |
|---|---|---|---:|---:|---:|---:|---:|
| 自抽取 (同底座) | qwen14 | cogmed | -0.0056 [-0.0099,-0.0013] ✅ | -0.0091 [-0.0141,-0.0038] ✅ | -0.0108 [-0.0160,-0.0055] ✅ | -0.0101 [-0.0154,-0.0047] ✅ | -0.0136 [-0.0189,-0.0081] ✅ |
| 自抽取 (同底座) | qwen14 | wang | -0.0175 [-0.0335,-0.0020] ✅ | -0.0425 [-0.0659,-0.0200] ✅ | -0.0192 [-0.0382,-0.0011] ✅ | -0.0296 [-0.0513,-0.0086] ✅ | -0.0597 [-0.0899,-0.0310] ✅ |
| 自抽取 (同底座) | llama8 | cogmed | -0.0004 [-0.0025,+0.0018] — | -0.0028 [-0.0054,+0.0000] — | -0.0039 [-0.0072,-0.0004] ✅ | -0.0050 [-0.0083,-0.0018] ✅ | -0.0110 [-0.0156,-0.0060] ✅ |
| 自抽取 (同底座) | llama8 | wang | -0.0006 [-0.0078,+0.0064] — | -0.0041 [-0.0122,+0.0039] — | -0.0244 [-0.0393,-0.0098] ✅ | -0.0155 [-0.0260,-0.0047] ✅ | -0.0265 [-0.0456,-0.0081] ✅ |
| 自抽取 (同底座) | mistral7 | cogmed | +0.0033 [-0.0002,+0.0066] — | -0.0040 [-0.0073,-0.0006] ✅ | -0.0003 [-0.0037,+0.0032] — | -0.0028 [-0.0062,+0.0007] — | -0.0053 [-0.0099,-0.0010] ✅ |
| 自抽取 (同底座) | mistral7 | wang | -0.0114 [-0.0229,+0.0010] — | -0.0079 [-0.0204,+0.0032] — | -0.0002 [-0.0158,+0.0145] — | -0.0057 [-0.0206,+0.0083] — | -0.0150 [-0.0365,+0.0047] — |
| 专业证据 (Qwen14→8B) | llama8_q14ev | cogmed | -0.0004 [-0.0025,+0.0018] — | -0.0075 [-0.0113,-0.0037] ✅ | -0.0130 [-0.0179,-0.0074] ✅ | -0.0128 [-0.0177,-0.0077] ✅ | -0.0178 [-0.0239,-0.0115] ✅ |
| 专业证据 (Qwen14→8B) | llama8_q14ev | wang | -0.0006 [-0.0078,+0.0064] — | -0.0058 [-0.0130,+0.0012] — | -0.0358 [-0.0575,-0.0160] ✅ | -0.0326 [-0.0486,-0.0167] ✅ | -0.0453 [-0.0691,-0.0230] ✅ |
| 专业证据 (Qwen14→7B) | mistral7_q14ev | cogmed | +0.0033 [-0.0002,+0.0066] — | -0.0108 [-0.0152,-0.0062] ✅ | -0.0099 [-0.0143,-0.0052] ✅ | -0.0136 [-0.0183,-0.0089] ✅ | -0.0180 [-0.0239,-0.0117] ✅ |
| 专业证据 (Qwen14→7B) | mistral7_q14ev | wang | -0.0114 [-0.0229,+0.0010] — | -0.0237 [-0.0377,-0.0098] ✅ | -0.0250 [-0.0465,-0.0053] ✅ | -0.0282 [-0.0465,-0.0118] ✅ | -0.0510 [-0.0770,-0.0257] ✅ |

### 统一配方横向对比（同底座严格自抽取）

| 配方 | Qwen COGMED | Qwen Wang | Llama COGMED | Llama Wang | Mistral COGMED | Mistral Wang | 平均归一化误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnt_ev_v1_iso` | 0.22708 | 0.50628 | 0.24173 | 0.52785 | 0.24595 | 0.54237 | 0.29429 |
| `bld_ev_v1_iso` | 0.22919 | 0.49737 | 0.24125 | 0.53786 | 0.24518 | 0.53745 | 0.29401 |
| `cnt_ev_dual_iso` | 0.22786 | 0.50178 | 0.24380 | 0.52557 | 0.24779 | 0.54399 | 0.29450 |
| `bld_ev_dual_iso` | 0.22980 | 0.49415 | 0.24142 | 0.53263 | 0.24625 | 0.54250 | 0.29395 |
| `bld_ev_dual_ord_iso` | 0.22956 | 0.48812 | 0.23924 | 0.52333 | 0.24456 | 0.54076 | 0.29136 |

## 表 2（`tab:main`）：主实验结果（三模型严格同底座自抽取）

| Backbone | Method | COGMED MAE ↓ | COGMED ρ ↑ | Wang MAE ↓ | Wang ρ ↑ |
|---|---|---:|---:|---:|---:|
| Qwen3-14B-AWQ | Rubric only (V1 ref) | 0.3710 | 0.4838 | 0.7557 | 0.5940 |
| Qwen3-14B-AWQ | AutoSCORE (V1 cards) | 0.2630 | 0.7246 | 0.5857 | 0.6879 |
| Qwen3-14B-AWQ | AutoSCORE (V2 cards) | 0.2676 | 0.7201 | 0.5185 | 0.7667 |
| Qwen3-14B-AWQ | RULERS | 0.2796 | 0.7130 | 0.5754 | 0.7143 |
| Qwen3-14B-AWQ | RULERS + Ridge–Quantile | 0.3114 | 0.6950 | 0.6335 | 0.7407 |
| Qwen3-14B-AWQ | MAJ-EVAL (independent) | 0.3571 | 0.4883 | 0.5921 | 0.6761 |
| Qwen3-14B-AWQ | MAJ-EVAL (debate) | 0.3711 | 0.4208 | 0.6273 | 0.6169 |
| Qwen3-14B-AWQ | CEMS V1 (old) | 0.2369 | 0.7842 | 0.5228 | 0.7367 |
| Qwen3-14B-AWQ | **CEMS V2 (`bld_ev_v1_iso`)** | 0.2292 | 0.7966 | 0.4974 | 0.7632 |
| Qwen3-14B-AWQ | **CEMS V2 (`bld_ev_dual_ord_iso`)** | 0.2296 | 0.7959 | 0.4881 | 0.7775 |
| Llama-3.1-8B-Instruct | Rubric only (V1 ref) | 0.3738 | 0.4284 | 0.8197 | 0.5318 |
| Llama-3.1-8B-Instruct | AutoSCORE (V1 cards) | 0.2922 | 0.6539 | 0.7474 | 0.5860 |
| Llama-3.1-8B-Instruct | AutoSCORE (V2 cards) | 0.3305 | 0.5903 | 0.7529 | 0.6272 |
| Llama-3.1-8B-Instruct | RULERS | 0.4071 | 0.3902 | 0.9674 | 0.4398 |
| Llama-3.1-8B-Instruct | RULERS + Ridge–Quantile | 0.4797 | 0.4591 | 0.7500 | 0.6500 |
| Llama-3.1-8B-Instruct | MAJ-EVAL (independent) | 0.4355 | 0.2553 | 0.9447 | 0.4069 |
| Llama-3.1-8B-Instruct | MAJ-EVAL (debate) | 0.4536 | 0.1823 | 0.9664 | 0.4112 |
| Llama-3.1-8B-Instruct | CEMS V1 (old) | 0.2490 | 0.7606 | 0.5430 | 0.7196 |
| Llama-3.1-8B-Instruct | **CEMS V2 (`bld_ev_v1_iso`)** | 0.2413 | 0.7731 | 0.5379 | 0.7273 |
| Llama-3.1-8B-Instruct | **CEMS V2 (`bld_ev_dual_ord_iso`)** | 0.2392 | 0.7743 | 0.5233 | 0.7387 |
| Mistral-7B-Instruct-v0.3 | Rubric only (V1 ref) | 0.4485 | 0.2274 | 1.1073 | 0.3406 |
| Mistral-7B-Instruct-v0.3 | AutoSCORE (V1 cards) | 0.3227 | 0.6003 | 0.8220 | 0.5656 |
| Mistral-7B-Instruct-v0.3 | AutoSCORE (V2 cards) | 0.3133 | 0.6045 | 0.7371 | 0.6186 |
| Mistral-7B-Instruct-v0.3 | RULERS | 0.4320 | 0.3278 | 1.1301 | 0.3631 |
| Mistral-7B-Instruct-v0.3 | RULERS + Ridge–Quantile | 0.5277 | 0.3440 | 1.0181 | 0.5028 |
| Mistral-7B-Instruct-v0.3 | MAJ-EVAL (independent) | 0.4185 | 0.2645 | 0.8863 | 0.4210 |
| Mistral-7B-Instruct-v0.3 | MAJ-EVAL (debate) | 0.4233 | 0.2421 | 0.8818 | 0.4234 |
| Mistral-7B-Instruct-v0.3 | CEMS V1 (old) | 0.2489 | 0.7576 | 0.5408 | 0.7163 |
| Mistral-7B-Instruct-v0.3 | **CEMS V2 (`bld_ev_v1_iso`)** | 0.2452 | 0.7635 | 0.5375 | 0.7196 |
| Mistral-7B-Instruct-v0.3 | **CEMS V2 (`bld_ev_dual_ord_iso`)** | 0.2446 | 0.7603 | 0.5408 | 0.7170 |

## 表 3（`tab:ablation`）：Qwen3-14B-AWQ 组件消融（`qwen14_clean`）

### Blend (`0.5×dig + 0.5×cnt`)

| Configuration | COGMED MAE ↓ | RMSE ↓ | ρ ↑ | QWK ↑ | Wang MAE ↓ | RMSE ↓ | ρ ↑ | QWK ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rubric only | 0.284 | 0.375 | 0.688 | 0.455 | 0.546 | 0.770 | 0.744 | 0.778 |
| With evidence | 0.292 | 0.386 | 0.669 | 0.445 | 0.511 | 0.717 | 0.773 | 0.787 |
| Fusion without cards | 0.239 | 0.316 | 0.784 | 0.616 | 0.527 | 0.734 | 0.742 | 0.788 |
| Fixed, no neighbors | 0.241 | 0.318 | 0.778 | 0.595 | 0.503 | 0.676 | 0.756 | 0.798 |
| Fixed, with neighbors | 0.236 | 0.313 | 0.783 | 0.610 | 0.504 | 0.673 | 0.748 | 0.795 |
| Adaptive, no ridge | 0.232 | 0.309 | 0.788 | 0.619 | 0.507 | 0.695 | 0.755 | 0.791 |
| Adaptive, no isotonic fit | 0.229 | 0.302 | 0.800 | 0.661 | 0.513 | 0.683 | 0.776 | 0.807 |
| Full CEMS (V1 gate) | 0.229 | 0.305 | 0.797 | 0.634 | 0.497 | 0.682 | 0.763 | 0.807 |
| Full CEMS (Dual gate) | 0.230 | 0.306 | 0.795 | 0.629 | 0.494 | 0.663 | 0.768 | 0.810 |
| Full CEMS (Dual gate + ev_ord) | 0.230 | 0.305 | 0.796 | 0.636 | 0.488 | 0.653 | 0.777 | 0.816 |
### Continuous (`cnt`)

| Configuration | COGMED MAE ↓ | RMSE ↓ | ρ ↑ | QWK ↑ | Wang MAE ↓ | RMSE ↓ | ρ ↑ | QWK ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rubric only | 0.272 | 0.368 | 0.713 | 0.495 | 0.566 | 0.805 | 0.726 | 0.748 |
| With evidence | 0.268 | 0.359 | 0.720 | 0.504 | 0.519 | 0.721 | 0.767 | 0.778 |
| Fusion without cards | 0.238 | 0.315 | 0.784 | 0.625 | 0.525 | 0.726 | 0.738 | 0.777 |
| Fixed, no neighbors | 0.236 | 0.313 | 0.783 | 0.609 | 0.512 | 0.683 | 0.758 | 0.793 |
| Fixed, with neighbors | 0.237 | 0.314 | 0.779 | 0.597 | 0.508 | 0.679 | 0.756 | 0.788 |
| Adaptive, no ridge | 0.235 | 0.312 | 0.783 | 0.605 | 0.520 | 0.710 | 0.754 | 0.782 |
| Adaptive, no isotonic fit | 0.225 | 0.298 | 0.802 | 0.651 | 0.514 | 0.683 | 0.776 | 0.800 |
| Full CEMS (V1 gate) | 0.227 | 0.302 | 0.797 | 0.634 | 0.506 | 0.684 | 0.763 | 0.797 |
| Full CEMS (Dual gate) | 0.228 | 0.303 | 0.797 | 0.633 | 0.502 | 0.678 | 0.766 | 0.799 |
| Full CEMS (Dual gate + ev_ord) | 0.228 | 0.302 | 0.797 | 0.632 | 0.493 | 0.660 | 0.776 | 0.801 |

## 表 4（`tab:joint`）：全维度误差均 ≤ 0.5 的样本数（Qwen3-14B-AWQ）

| Model | COGMED (`n=671`) | Wang (`n=356`) |
|---|---:|---:|
| BGE | 320 (47.7%) | 55 (15.4%) |
| BGE + Iso | 323 (48.1%) | 80 (22.5%) |
| AutoSCORE (V2 cards) | 295 (44.0%) | 93 (26.1%) |
| No cards (`dig_rub_v1_iso`) | 366 (54.5%) | 98 (27.5%) |
| No cards (`bld_rub_v1_iso`) | 371 (55.3%) | 91 (25.6%) |
| CEMS V2 (`cnt_ev_v1_iso`) | 390 (58.1%) | 94 (26.4%) |
| CEMS V2 (`bld_ev_dual_ord_iso`) | 386 (57.5%) | 99 (27.8%) |

## 表 5（`tab:pairedmodels`）：三模型 CEMS V2 (`bld_ev_dual_ord_iso`) vs 最强竞争方法

| Collection | Backbone | Strongest Competitor | ΔMAE | 95% CI |
|---|---|---|---:|---:|
| COGMED | Qwen3-14B-AWQ | AutoSCORE (V1) | -0.0334 | [-0.0420, -0.0247] |
| COGMED | Llama-3.1-8B-Instruct | AutoSCORE (V1) | -0.0530 | [-0.0630, -0.0432] |
| COGMED | Mistral-7B-Instruct-v0.3 | AutoSCORE (V2) | -0.0688 | [-0.0788, -0.0589] |
| WANG | Qwen3-14B-AWQ | AutoSCORE (V2) | -0.0304 | [-0.0515, -0.0092] |
| WANG | Llama-3.1-8B-Instruct | AutoSCORE (V1) | -0.2241 | [-0.2784, -0.1709] |
| WANG | Mistral-7B-Instruct-v0.3 | AutoSCORE (V2) | -0.1964 | [-0.2395, -0.1526] |

## 表 6（`tab:audit`）：三模型证据卡质量核验明细（V2-Clean 统一核验标准）

| Backbone | Collection | Trait | Records | Passed (%) | Echo | Rubric-Copy | Repaired |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3-14B-AWQ | COGMED | familiarity | 671 | 671 (100.0%) | 0 | 0 | 4 |
| Qwen3-14B-AWQ | COGMED | meaningfulness | 671 | 671 (100.0%) | 0 | 0 | 0 |
| Qwen3-14B-AWQ | COGMED | figurativeness | 671 | 620 (92.4%) | 48 | 0 | 54 |
| Qwen3-14B-AWQ | COGMED | valence | 671 | 665 (99.1%) | 6 | 0 | 10 |
| Qwen3-14B-AWQ | COGMED | difficulty_raw | 671 | 671 (100.0%) | 0 | 0 | 0 |
| Qwen3-14B-AWQ | COGMED | imageability | 671 | 669 (99.7%) | 0 | 0 | 11 |
| Qwen3-14B-AWQ | COGMED | naturalness | 671 | 671 (100.0%) | 0 | 0 | 0 |
| Qwen3-14B-AWQ | WANG | familiarity | 356 | 356 (100.0%) | 0 | 0 | 0 |
| Qwen3-14B-AWQ | WANG | meaningfulness | 356 | 356 (100.0%) | 0 | 0 | 0 |
| Qwen3-14B-AWQ | WANG | figurativeness | 356 | 345 (96.9%) | 11 | 0 | 11 |
| Llama-3.1-8B | COGMED | familiarity | 671 | 664 (99.0%) | 0 | 7 | 7 |
| Llama-3.1-8B | COGMED | meaningfulness | 671 | 660 (98.4%) | 1 | 0 | 15 |
| Llama-3.1-8B | COGMED | figurativeness | 671 | 559 (83.3%) | 68 | 18 | 336 |
| Llama-3.1-8B | COGMED | valence | 671 | 668 (99.6%) | 0 | 0 | 254 |
| Llama-3.1-8B | COGMED | difficulty_raw | 671 | 671 (100.0%) | 0 | 0 | 0 |
| Llama-3.1-8B | COGMED | imageability | 671 | 648 (96.6%) | 0 | 0 | 24 |
| Llama-3.1-8B | COGMED | naturalness | 671 | 668 (99.6%) | 3 | 0 | 170 |
| Llama-3.1-8B | WANG | familiarity | 356 | 352 (98.9%) | 0 | 4 | 4 |
| Llama-3.1-8B | WANG | meaningfulness | 356 | 352 (98.9%) | 2 | 0 | 7 |
| Llama-3.1-8B | WANG | figurativeness | 356 | 293 (82.3%) | 18 | 4 | 115 |
| Mistral-7B-v0.3 | COGMED | familiarity | 671 | 661 (98.5%) | 0 | 10 | 11 |
| Mistral-7B-v0.3 | COGMED | meaningfulness | 671 | 671 (100.0%) | 0 | 0 | 2 |
| Mistral-7B-v0.3 | COGMED | figurativeness | 671 | 655 (97.6%) | 0 | 14 | 31 |
| Mistral-7B-v0.3 | COGMED | valence | 671 | 407 (60.7%) | 0 | 264 | 265 |
| Mistral-7B-v0.3 | COGMED | difficulty_raw | 671 | 671 (100.0%) | 0 | 0 | 0 |
| Mistral-7B-v0.3 | COGMED | imageability | 671 | 580 (86.4%) | 0 | 6 | 91 |
| Mistral-7B-v0.3 | COGMED | naturalness | 671 | 520 (77.5%) | 0 | 151 | 159 |
| Mistral-7B-v0.3 | WANG | familiarity | 356 | 325 (91.3%) | 0 | 31 | 35 |
| Mistral-7B-v0.3 | WANG | meaningfulness | 356 | 356 (100.0%) | 0 | 0 | 0 |
| Mistral-7B-v0.3 | WANG | figurativeness | 356 | 356 (100.0%) | 0 | 0 | 0 |

## 表 7（`tab:intervals`）：Qwen3-14B-AWQ CEMS V2 (`bld_ev_dual_ord_iso`) vs 各基线

| Collection | Baseline | ΔMAE | 95% CI | ΔRMSE |
|---|---|---:|---:|---:|
| COGMED | BGE raw | -0.0380 | [-0.0456, -0.0303] | -0.0463 |
| COGMED | BGE + Iso | -0.0343 | [-0.0413, -0.0270] | -0.0413 |
| COGMED | AutoSCORE (V2 cards) | -0.0380 | [-0.0452, -0.0308] | -0.0543 |
| COGMED | RULERS | -0.0501 | [-0.0599, -0.0402] | -0.0694 |
| COGMED | RULERS + Ridge–Quantile | -0.0819 | [-0.0959, -0.0685] | -0.1188 |
| COGMED | Fusion w/o cards (V1 ref) | -0.0136 | [-0.0189, -0.0081] | -0.0165 |
| COGMED | Fusion w/o cards (`bld_rub_v1_iso`) | -0.0097 | [-0.0152, -0.0044] | -0.0111 |
| COGMED | CEMS V1 (old) | -0.0074 | [-0.0128, -0.0021] | -0.0087 |
| WANG | BGE raw | -0.1726 | [-0.2141, -0.1326] | -0.2250 |
| WANG | BGE + Iso | -0.1269 | [-0.1653, -0.0900] | -0.2066 |
| WANG | AutoSCORE (V2 cards) | -0.0304 | [-0.0515, -0.0092] | -0.0678 |
| WANG | RULERS | -0.0872 | [-0.1230, -0.0527] | -0.1610 |
| WANG | RULERS + Ridge–Quantile | -0.1453 | [-0.1842, -0.1070] | -0.1851 |
| WANG | Fusion w/o cards (V1 ref) | -0.0597 | [-0.0899, -0.0310] | -0.1057 |
| WANG | Fusion w/o cards (`bld_rub_v1_iso`) | -0.0389 | [-0.0626, -0.0160] | -0.0813 |
| WANG | CEMS V1 (old) | -0.0347 | [-0.0560, -0.0145] | -0.0584 |

## 表 8（`tab:traits`）：Qwen3-14B-AWQ 逐维度 MAE ↓

| Trait | Rubric (`dig`) | Evidence (`dig`) | AutoSCORE (`cnt_ev`) | RULERS | BGE Iso | No cards (`dig_rub_v1`) | CEMS V2 (`cnt_ev_v1`) | CEMS V2 (`bld_dual_ord`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| COGMED / familiarity | 0.424 | 0.415 | 0.387 | 0.376 | 0.370 | 0.356 | 0.338 | 0.335 |
| COGMED / meaningfulness | 0.304 | 0.307 | 0.240 | 0.252 | 0.233 | 0.220 | 0.209 | 0.211 |
| COGMED / figurativeness | 0.434 | 0.393 | 0.294 | 0.332 | 0.294 | 0.271 | 0.234 | 0.241 |
| COGMED / valence | 0.243 | 0.261 | 0.209 | 0.219 | 0.251 | 0.201 | 0.191 | 0.189 |
| COGMED / difficulty_raw | 0.235 | 0.232 | 0.192 | 0.208 | 0.191 | 0.182 | 0.170 | 0.172 |
| COGMED / imageability | 0.280 | 0.316 | 0.247 | 0.266 | 0.217 | 0.204 | 0.192 | 0.200 |
| COGMED / naturalness | 0.353 | 0.373 | 0.305 | 0.304 | 0.292 | 0.269 | 0.255 | 0.258 |
| WANG / familiarity | 0.654 | 0.586 | 0.572 | 0.600 | 0.721 | 0.651 | 0.573 | 0.550 |
| WANG / meaningfulness | 0.638 | 0.619 | 0.625 | 0.613 | 0.747 | 0.637 | 0.610 | 0.593 |
| WANG / figurativeness | 0.472 | 0.374 | 0.358 | 0.512 | 0.377 | 0.356 | 0.336 | 0.321 |

## 表 9（`tab:range`）：按训练四分位分桶的宏平均 MAE ↓（Qwen3-14B-AWQ）

| Collection | Band | Pairs | AutoSCORE (V2) | RULERS | BGE Iso | No cards | CEMS V2 (`bld_dual_ord`) |
|---|---|---:|---:|---:|---:|---:|---:|
| COGMED | Lower | 1203 | 0.356 | 0.378 | 0.339 | 0.310 | 0.289 |
| COGMED | Middle | 2299 | 0.210 | 0.217 | 0.213 | 0.209 | 0.201 |
| COGMED | Upper | 1195 | 0.290 | 0.301 | 0.286 | 0.241 | 0.224 |
| WANG | Lower | 271 | 0.597 | 0.662 | 0.781 | 0.675 | 0.591 |
| WANG | Middle | 532 | 0.487 | 0.529 | 0.569 | 0.539 | 0.474 |
| WANG | Upper | 265 | 0.501 | 0.579 | 0.539 | 0.435 | 0.410 |

## 表 10（`tab:items`）：全维度达标重叠度（CEMS V2 `bld_ev_dual_ord_iso` vs BGE）

| Collection | Tolerance | Both | CEMS V2 only | BGE only | Neither |
|---|---:|---:|---:|---:|---:|
| COGMED | 0.25 | 19 | 67 | 31 | 554 |
| COGMED | 0.50 | 258 | 128 | 62 | 223 |
| COGMED | 0.75 | 482 | 74 | 39 | 76 |
| WANG | 0.25 | 1 | 13 | 15 | 327 |
| WANG | 0.50 | 48 | 51 | 32 | 225 |
| WANG | 0.75 | 125 | 60 | 24 | 147 |

## 表 11（`tab:overlap`）：有/无证据卡在 0.5 容差下的样本周转（Qwen3-14B-AWQ）

| Collection | Predictor | Both | With card only | Without card only | Neither |
|---|---|---:|---:|---:|---:|
| COGMED | Qwen alone (`cnt`) | 213 | 82 | 84 | 292 |
| COGMED | Fusion (`bld_v1_iso`) | 302 | 68 | 69 | 232 |
| COGMED | Fusion (`cnt_v1_iso`) | 322 | 68 | 54 | 227 |
| WANG | Qwen alone (`cnt`) | 61 | 32 | 25 | 238 |
| WANG | Fusion (`bld_v1_iso`) | 67 | 31 | 24 | 234 |
| WANG | Fusion (`cnt_v1_iso`) | 70 | 24 | 22 | 240 |

## 表 12（`tab:budget`）：训练分组预算实验（Qwen3-14B-AWQ，`qwen14_clean`）

| Budget | COGMED Two-branch | Ridge stack (`cnt`) | CEMS V2 (`cnt_ev_v1`) | CEMS V2 (`bld_ev_dual`) | Wang Two-branch | Ridge stack (`cnt`) | CEMS V2 (`cnt_ev_v1`) | CEMS V2 (`bld_ev_dual`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% | 0.329 | 0.309 | 0.296 | 0.301 | 0.673 | 0.605 | 0.550 | 0.551 |
| 50% | 0.303 | 0.280 | 0.271 | 0.273 | 0.590 | 0.516 | 0.521 | 0.511 |
| 100% | 0.243 | 0.234 | 0.227 | 0.230 | 0.547 | 0.489 | 0.506 | 0.494 |

## 表 13（`tab:ranks`）：Qwen3-14B-AWQ 逐维度 Spearman ρ ↑

| Dataset | Trait | BGE Iso | RULERS | MAJ Before | MAJ After | No ev (`dig_rub_v1`) | CEMS V2 (`bld_dual_ord`) |
|---|---|---:|---:|---:|---:|---:|---:|
| COGMED | familiarity | 0.641 | 0.575 | 0.492 | 0.477 | 0.663 | 0.699 |
| COGMED | meaningfulness | 0.667 | 0.621 | 0.322 | 0.181 | 0.704 | 0.731 |
| COGMED | figurativeness | 0.871 | 0.786 | 0.688 | 0.616 | 0.888 | 0.907 |
| COGMED | valence | 0.929 | 0.920 | 0.838 | 0.782 | 0.947 | 0.954 |
| COGMED | difficulty_raw | 0.711 | 0.679 | 0.369 | 0.273 | 0.746 | 0.771 |
| COGMED | imageability | 0.734 | 0.675 | 0.264 | 0.197 | 0.767 | 0.778 |
| COGMED | naturalness | 0.647 | 0.609 | 0.444 | 0.418 | 0.695 | 0.732 |
| WANG | familiarity | 0.583 | 0.728 | 0.736 | 0.717 | 0.637 | 0.743 |
| WANG | meaningfulness | 0.549 | 0.708 | 0.600 | 0.500 | 0.685 | 0.730 |
| WANG | figurativeness | 0.841 | 0.787 | 0.692 | 0.633 | 0.859 | 0.859 |

## 附：图 1（`市场嗅潮流`）与附录 D（`盔甲` 对）真实 V2 证据卡

### 图 1 案例：`市场嗅潮流` (`cogmed_2_23`, fold 0)

- **figurativeness** (gold=`3.20` | `dig`: `3.00→3.74` | `cnt`: `2.85→3.28`): `{"clue": "市场像生物一样有嗅觉，能感知潮流", "domain_conflict": true, "figurative_level": "novel_metaphor", "mapping": "生物感官→市场能力", "trigger": "嗅"}`
- **imageability** (gold=`3.91` | `dig`: `3.80→4.27` | `cnt`: `3.55→4.05`): `{"head_concreteness": "concrete_object_scene", "modifier_modality": "odor_taste_sensory", "scene_note": "市场中弥漫着某种气味，可能与商品、人群或环境有关，嗅觉感知清晰", "sensory_word": "嗅"}`
- **familiarity** (gold=`3.73` | `dig`: `3.07→3.67` | `cnt`: `3.25→3.65`): `{"phrase_pattern": "common_daily", "rare_component": "", "usage_note": "该表达在新闻或商业语境中较为常见，用于形容对市场趋势的敏锐感知。"}`

### 附录 D 案例（Wang `figurativeness`，1–7 量表）

- **`皮肤是盔甲`** (`wang_018_novel_metaphor`, fold 1, gold=`5.28` | `cnt`: `1.53→2.28`): `{"clue": "皮肤和盔甲都具有保护身体的功能，因此存在功能上的相似性，属于跨域映射。", "domain_conflict": true, "figurative_level": "novel_metaphor", "mapping": "盔甲→皮肤", "trigger": "皮肤是盔甲"}`
- **`皮肤像盔甲`** (`wang_018_novel_simile`, fold 1, gold=`4.90` | `cnt`: `5.28→5.28`): `{"clue": "皮肤与盔甲在功能和属性上存在差异，但通过'像'字建立比喻关系。", "domain_conflict": true, "figurative_level": "simile", "mapping": "盔甲→皮肤", "trigger": "像盔甲"}`
- **`这种服装是盔甲`** (`wang_018_literal`, fold 1, gold=`1.79` | `cnt`: `1.53→1.75`): `{"clue": "服装与盔甲在功能和形态上存在差异，但通过隐喻映射强调其保护性或限制性。", "domain_conflict": true, "figurative_level": "novel_metaphor", "mapping": "盔甲→服装", "trigger": "盔甲"}`
- **`婚外情是胡椒`** (`wang_074_novel_metaphor`, fold 1, gold=`6.28` | `cnt`: `5.20→5.00`): `{"clue": "胡椒通常指一种调味品，具有刺激性，与婚外情的隐秘、刺激或负面特质可能产生关联，但该表达并非常见隐喻或明喻，属于新颖跨域隐喻。", "domain_conflict": true, "figurative_level": "novel_metaphor", "mapping": "调味品→婚外情", "trigger": "胡椒"}`
