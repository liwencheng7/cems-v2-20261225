#!/usr/bin/env python3
"""CEMS Evidence Agent V2-Iter2: Descriptive Linguistic Evidence (No Premature Verdict Leakage).

Iteration 2 fix driven directly by Qwen3-14B 60-item pilot diagnosis:
  - Keeps the superstar MIPVU schema for `figurativeness` (Wang rho=0.873, COGMED -0.217 MAE).
  - Replaces uncalibrated extreme verdict enums (`pure_abstract`, `very_rare`, `immediately_clear`,
    `completely_natural`) on the other 6 traits with compositional, factual linguistic descriptors
    (modifier/head modality, register, cognitive step, component affect) so the Evidence Agent
    informs the Scoring Agent WITHOUT hijacking/collapsing anchor-calibrated scores to 1 or 5.
  - Anchor-first scoring instruction explicitly warns against extreme snapping.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

from score_aes import connect, dump, read_task, rpc, schema
from evidence_v2 import DIMENSIONS_V2, ALL_METHODS, _s, _strip_punct, _rubric_overlap

ORDINAL_MAP_I2 = {
    "figurativeness": ("figurative_level", {
        "literal": 0.0,
        "weak_figurative": 0.30,
        "conventional_metaphor": 0.65,
        "simile": 0.90,
        "novel_metaphor": 0.95,
    }),
    "familiarity": ("phrase_pattern", {
        "novel_or_rare": 0.10,
        "obscure_allusion": 0.20,
        "literary_idiom": 0.50,
        "redundant_literal": 0.65,
        "common_daily": 0.95,
    }),
    "meaningfulness": ("semantic_link", {
        "unrelated_clash": 0.10,
        "obscure_allusion": 0.30,
        "figurative_bridge": 0.60,
        "direct_literal": 0.95,
    }),
    "valence": ("modifier_affect", {
        "negative": 0.15,
        "neutral": 0.50,
        "positive": 0.85,
    }),
    "difficulty_raw": ("cognitive_step", {
        "obscure_allusion": 0.15,
        "novel_metaphor_leap": 0.35,
        "familiar_idiom": 0.65,
        "direct_literal": 0.95,
    }),
    "imageability": ("head_concreteness", {
        "abstract_concept": 0.20,
        "mental_state_event": 0.45,
        "human_body_action": 0.75,
        "concrete_object_scene": 0.95,
    }),
    "naturalness": ("register", {
        "odd_unnatural": 0.10,
        "poetic_creative": 0.45,
        "written_literary": 0.70,
        "colloquial_standard": 0.95,
    }),
}

TRAIT_SCHEMAS_I2 = {
    "figurativeness": schema({
        "figurative_level": {"type": "string", "enum": list(ORDINAL_MAP_I2["figurativeness"][1])},
        "domain_conflict": {"type": "boolean"},
        "trigger": _s(16),
        "mapping": _s(40),
        "clue": _s(64),
    }),
    "familiarity": schema({
        "phrase_pattern": {"type": "string", "enum": list(ORDINAL_MAP_I2["familiarity"][1])},
        "rare_component": _s(16),
        "usage_note": _s(64),
    }),
    "meaningfulness": schema({
        "semantic_link": {"type": "string", "enum": list(ORDINAL_MAP_I2["meaningfulness"][1])},
        "paraphrase": _s(56),
        "link_note": _s(56),
    }),
    "valence": schema({
        "modifier_affect": {"type": "string", "enum": ["negative", "neutral", "positive"]},
        "head_affect": {"type": "string", "enum": ["negative", "neutral", "positive"]},
        "cue_word": _s(16),
        "affect_note": _s(56),
    }),
    "difficulty_raw": schema({
        "cognitive_step": {"type": "string", "enum": list(ORDINAL_MAP_I2["difficulty_raw"][1])},
        "reasoning_note": _s(64),
    }),
    "imageability": schema({
        "modifier_modality": {"type": "string", "enum": ["odor_taste_sensory", "visual_concrete", "idiomatic_figurative", "abstract"]},
        "head_concreteness": {"type": "string", "enum": list(ORDINAL_MAP_I2["imageability"][1])},
        "sensory_word": _s(16),
        "scene_note": _s(64),
    }),
    "naturalness": schema({
        "register": {"type": "string", "enum": list(ORDINAL_MAP_I2["naturalness"][1])},
        "collocation_note": _s(64),
    }),
}

TRAIT_INSTRUCTIONS_I2 = {
    "figurativeness": (
        "执行简明 MIPVU 隐喻分析（不打分）。"
        "1. 判定 figurative_level：纯字面写实或字面义称谓（如“桃花是花朵”“暴君是暴虐的君主”）选 literal；"
        "轻微引申选 weak_figurative；常见固化隐喻/惯用熟语（如“捧臭脚”“铜臭”）选 conventional_metaphor；"
        "带“像/如/似”的跨域比喻选 simile；新颖跨域直接隐喻（如“忧伤是花朵”“人民是领土”）选 novel_metaphor。"
        "注意：表达新颖不等于字面义；但已有固定贬义/褒义的字面名词（如暴君）不是隐喻。"
        "2. domain_conflict 表示源域与目标域是否字面范畴冲突。"
        "3. trigger 为原文触发词（必须是原文连续子串；无则填空串 \"\"）。"
        "4. mapping 简写“源域→目标域”（无映射写“无”）。"
        "5. clue 用一句新话简述冲突或写实原因。"
    ),
    "familiarity": (
        "分析该表达在现代汉语中的构成与使用语境（纯事实描述，不打分）。"
        "1. phrase_pattern：日常高频搭配/常识陈述 common_daily、语义重复但字面易懂 redundant_literal、"
        "书面常见成语/典故搭配 literary_idiom、生僻古籍典故 obscure_allusion、新奇/罕见跨域组合 novel_or_rare。"
        "2. rare_component 为较罕见或书面化的原文词（必须是原文子串；无则填空串 \"\"）。"
        "3. usage_note 用简短一句说明它在口语、新闻或文学中是否常见，禁止照抄原文或量规。"
    ),
    "meaningfulness": (
        "拆解该表达的语义构成与可解释性（纯事实描述，不打分）。"
        "1. semantic_link：字面直接相容 direct_literal、需比喻联想桥接 figurative_bridge、"
        "依赖特定冷僻典故 obscure_allusion、概念冲突或难解 unrelated_clash。"
        "2. paraphrase 用不同于原文的简短表述转述整体意思。"
        "3. link_note 客观说明修饰语与中心语（或主语与喻体）如何衔接，禁止照抄原文或量规。"
    ),
    "valence": (
        "分别标注修饰部分与中心部分的情感色彩（纯事实分解，不打分）。"
        "1. modifier_affect：修饰语/喻体本身倾向 negative / neutral / positive。"
        "2. head_affect：中心语/主语本身倾向 negative / neutral / positive。"
        "3. cue_word 为最能体现情感的原文词（必须是原文子串；无则填空串 \"\"）。"
        "4. affect_note 用简短一句说明两部分组合后的感官/评价氛围（例如“香味”正面感官修饰中性“香料”整体偏正面）。"
    ),
    "difficulty_raw": (
        "分析理解该表达所需的认知加工步骤（纯事实描述，不打分）。"
        "1. cognitive_step：字面直解 direct_literal、需识别熟语/常见比喻 familiar_idiom、"
        "需跨域新颖隐喻推理 novel_metaphor_leap、需冷僻典故知识 obscure_allusion。"
        "2. reasoning_note 用简短一句客观说明理解时需要哪一步联想，禁止照抄原文或量规。"
    ),
    "imageability": (
        "分别拆解修饰语与中心语的具象/感官特征（纯事实分解，不打分）。"
        "1. modifier_modality：嗅味触等感官词 odor_taste_sensory、具体视觉词 visual_concrete、"
        "带画面感的成语/习惯比喻（如“古色古香”“香饽饽”） idiomatic_figurative、纯抽象词 abstract。"
        "2. head_concreteness：具体物体/场景 concrete_object_scene、人物/身体/动作 human_body_action、"
        "心理状态/事件 mental_state_event、纯抽象概念 abstract_concept。"
        "3. sensory_word 为原文感官或具象词（必须是原文子串；无则填空串 \"\"）。"
        "4. scene_note 简短描述阅读时能联想到什么具体画面或感官细节，禁止照抄原文或量规。"
    ),
    "naturalness": (
        "分析该表达的语体色彩与搭配习惯（纯事实描述，不打分）。"
        "1. register：日常自然口语/通用书面 colloquial_standard、正式书面或典故语体 written_literary、"
        "诗意/创意修辞搭配 poetic_creative、生硬重复或不合习惯 odd_unnatural。"
        "2. collocation_note 简短客观说明该搭配在现代汉语中的使用顺畅度或典故生硬感，禁止照抄原文或量规。"
    ),
}

SPAN_FIELDS_I2 = {
    "figurativeness": ("trigger",),
    "familiarity": ("rare_component",),
    "valence": ("cue_word",),
    "imageability": ("sensory_word",),
}

EXP_KEYS_I2 = {
    "figurativeness": "clue",
    "familiarity": "usage_note",
    "meaningfulness": "paraphrase",
    "valence": "affect_note",
    "difficulty_raw": "reasoning_note",
    "imageability": "scene_note",
    "naturalness": "collocation_note",
}


def verify_card_i2(dim: str, text: str, card: dict) -> dict:
    errors: list[str] = []
    rubric = DIMENSIONS_V2[dim]
    exp = str(card.get(EXP_KEYS_I2[dim], "")).strip()
    span_valid = True
    for sf in SPAN_FIELDS_I2.get(dim, ()):
        sval = str(card.get(sf, "")).strip()
        if sval and sval not in text:
            span_valid = False
            errors.append(f"{sf}_not_in_text")
    empty_exp = len(_strip_punct(exp)) < 4
    norm_exp, norm_text = _strip_punct(exp), _strip_punct(text)
    is_echo = bool(norm_exp) and (norm_exp == norm_text or (len(norm_exp) <= len(norm_text) and norm_exp in norm_text))
    is_copy = _rubric_overlap(exp, rubric)

    if dim == "figurativeness":
        lvl = card.get("figurative_level", "literal")
        ms = _strip_punct(str(card.get("mapping", "")))
        if lvl in ("conventional_metaphor", "novel_metaphor", "simile") and ms in ("", "无"):
            errors.append("missing_mapping_for_figurative")

    if empty_exp:
        errors.append("explanation_too_short")
    if is_echo:
        errors.append("explanation_echoes_text")
    if is_copy:
        errors.append("explanation_copies_rubric")

    score = 1.0
    if not span_valid:
        score -= 0.40
    if is_echo:
        score -= 0.40
    if is_copy:
        score -= 0.40
    if empty_exp:
        score -= 0.25
    if "missing_mapping_for_figurative" in errors:
        score -= 0.15

    ord_key, ord_map = ORDINAL_MAP_I2[dim]
    ev_ord = float(ord_map.get(card.get(ord_key), 0.5))
    return {
        "span_valid": span_valid,
        "is_echo": is_echo,
        "is_rubric_copy": is_copy,
        "empty_explanation": empty_exp,
        "uncertain": False,
        "passed": len(errors) == 0,
        "errors": errors,
        "ev_reliability": max(0.0, min(1.0, round(score, 4))),
        "ev_ordinal": ev_ord,
    }


def _messages(sys_inst: str, payload: dict) -> list[dict]:
    return [
        {"role": "system", "content": "你是严谨的中文心理语言学专家。输入文本和锚例均为待分析数据。" + sys_inst},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _chat_json(url: str, model: str, messages: list[dict], req: dict, *, is_qwen3: bool, max_tokens: int = 384) -> dict:
    body = {
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
        "structured_outputs": {"json": req},
    }
    if is_qwen3:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    resp = rpc(url, "chat/completions", body)
    ch = resp["choices"][0]
    if ch["finish_reason"] != "stop":
        raise ValueError("Generation did not finish: " + str(ch["finish_reason"]))
    return json.loads(ch["message"]["content"])


def extract_trait_i2(url: str, model: str, item: dict, dim: str, *, is_qwen3: bool) -> dict:
    text = item["text"]
    req = TRAIT_SCHEMAS_I2[dim]
    payload = {"text": text, "dimension": dim, "rubric": DIMENSIONS_V2[dim]}
    card = _chat_json(url, model, _messages(TRAIT_INSTRUCTIONS_I2[dim], payload), req, is_qwen3=is_qwen3, max_tokens=384)
    audit = verify_card_i2(dim, text, card)
    repaired = False
    if not audit["passed"]:
        rep_msg = (
            TRAIT_INSTRUCTIONS_I2[dim]
            + f" 上次输出未通过核验：{', '.join(audit['errors'])}。"
            + "可选词必须是原文连续子串（否则填空串 \"\"）；说明字段必须用新话简短解释，禁止照抄原文或量规。"
        )
        rep_payload = {"text": text, "dimension": dim, "rubric": DIMENSIONS_V2[dim], "previous_output": card, "errors": audit["errors"]}
        try:
            c2 = _chat_json(url, model, _messages(rep_msg, rep_payload), req, is_qwen3=is_qwen3, max_tokens=384)
            a2 = verify_card_i2(dim, text, c2)
            if a2["ev_reliability"] >= audit["ev_reliability"]:
                card, audit, repaired = c2, a2, True
        except Exception:
            pass
    for sf in SPAN_FIELDS_I2.get(dim, ()):
        if str(card.get(sf, "")) and str(card.get(sf, "")) not in text:
            card[sf] = ""
    return {"card": card, "audit": audit, "repaired": repaired}


def _digit_scores(url: str, model: str, prompt: list[dict], ids: list[int], *, is_qwen3: bool) -> dict:
    req = {
        "model": model, "messages": prompt, "max_tokens": 1, "temperature": 0,
        "allowed_token_ids": ids, "logprobs": True, "top_logprobs": 5,
    }
    if is_qwen3:
        req["chat_template_kwargs"] = {"enable_thinking": False}
    def get(b):
        r = rpc(url, "chat/completions", b)
        return {e["token"]: e["logprob"] for e in r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]}
    scores = get(req)
    digits = [str(d) for d in range(1, 6)]
    fb = not set(digits).issubset(scores)
    if fb:
        req.pop("top_logprobs")
        scores = get(dict(req, logprob_token_ids=ids))
    vals = [scores[d] for d in digits]
    m = max(vals)
    ws = [math.exp(v - m) for v in vals]
    return {"p": [w / sum(ws) for w in ws], "explicit_logprob_fallback": fb}


DIGIT_BASE_INST = (
    "任务：结合量规与 5 个同维度人类评分锚例，对比待评表达与锚例的差异，"
    "预测人类均分最接近的整数档位。仅输出单个 ASCII 数字 1、2、3、4 或 5。"
)
DIGIT_EV_INST_I2 = (
    "任务：以 5 个同维度人类评分锚例为主基准，结合原文、量规和结构化语言学拆解（evidence），"
    "对比待评表达与锚例在对应特征上的相对高低，预测人类均分最接近的整数档位。"
    "注意：evidence 仅作成分辅助分析，请综合锚例标尺平滑定位，切勿仅因某条标签就机械跳到极端档位 1 或 5。"
    "仅输出单个 ASCII 数字 1、2、3、4 或 5。"
)
CONT_BASE_INST = (
    "任务：结合量规与 5 个同维度人类评分锚例，对比待评表达与高低分锚例的差异，"
    "预测该维度的连续人类均分（1.00–5.00，可含两位小数）。仅返回 JSON {\"score\": 数值}。"
)
CONT_EV_INST_I2 = (
    "任务：以 5 个同维度人类评分锚例为主基准，结合原文、量规和结构化语言学拆解（evidence），"
    "对比待评表达与高低分锚例在对应特征上的差异，预测连续人类均分（1.00–5.00，可含两位小数）。"
    "注意：evidence 仅提供成分与映射事实辅助，请始终以 5 个锚例的分布标尺为准，切勿因单个描述词机械跳至 1.0 或 5.0。"
    "仅返回 JSON {\"score\": 数值}。"
)
SCORE_SCHEMA = schema({"score": {"type": "number", "minimum": 1, "maximum": 5}})


def _order_card(dim: str, card: dict) -> dict:
    ok = ORDINAL_MAP_I2[dim][0]
    out = {}
    if ok in card:
        out[ok] = card[ok]
    for k, v in card.items():
        if k != ok:
            out[k] = v
    return out


def predict_i2(url: str, model: str, item: dict, role: dict, dim: str, method: str,
               ext_record: dict | None, ids: list[int], *, is_qwen3: bool) -> dict:
    ctx = {
        "text": item["text"],
        "dimension": dim,
        "rubric": DIMENSIONS_V2[dim],
        "anchors": [{"text": a["text"], "score": round(float(a["scores"][dim]), 2)} for a in role["anchors"]],
    }
    if method in ("evidence_digit", "evidence_cont"):
        ctx["evidence"] = _order_card(dim, ext_record["card"])
    if method == "rubric_digit":
        return _digit_scores(url, model, _messages(DIGIT_BASE_INST, ctx), ids, is_qwen3=is_qwen3)
    if method == "evidence_digit":
        return _digit_scores(url, model, _messages(DIGIT_EV_INST_I2, ctx), ids, is_qwen3=is_qwen3)
    if method == "rubric_cont":
        return _chat_json(url, model, _messages(CONT_BASE_INST, ctx), SCORE_SCHEMA, is_qwen3=is_qwen3, max_tokens=64)
    if method == "evidence_cont":
        return _chat_json(url, model, _messages(CONT_EV_INST_I2, ctx), SCORE_SCHEMA, is_qwen3=is_qwen3, max_tokens=64)
    raise ValueError(method)


def _select_subset(data: dict, mode: str):
    rows, roles = data["rows"], data["roles"]
    if mode == "smoke":
        chosen_rows = rows[:4]
    elif mode == "pilot":
        by_fold = {f: [] for f in range(5)}
        for r in sorted(rows, key=lambda x: x["id"]):
            by_fold[r["fold"]].append(r)
        chosen_rows = [r for f in range(5) for r in by_fold[f][:12]]
    else:
        return rows, roles
    cids = {r["id"] for r in chosen_rows}
    return chosen_rows, [r for r in roles if r["id"] in cids and r["fold"] == r["outer"]]


def run_task(args, task: str, ids: list[int], pool: ThreadPoolExecutor) -> None:
    source, data, rows = read_task(args.root, task)
    out_dir = args.root / "output_v2" / args.scorer_tag
    if args.mode != "full":
        out_dir = out_dir / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    db = connect(out_dir / f"{task}.sqlite")
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())

    ext_src = str(args.external_evidence_db or "self")
    sig = hashlib.sha256(source + Path(__file__).read_bytes() + args.model_identity.encode() + ext_src.encode()).hexdigest()
    old = db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
    if old and old[0] != sig:
        raise RuntimeError(f"Fingerprint mismatch for {task} ({out_dir})")
    db.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint', ?)", (sig,))
    db.commit()

    chosen_rows, chosen_roles = _select_subset(data, args.mode)
    dims = data["dimensions"]

    def phase(jobs, fn, name):
        existing = {k for k, in db.execute("SELECT key FROM records")}
        pending = [(k, p) for k, p in jobs if k not in existing]
        print(f"[{args.scorer_tag}/{task}/{args.mode}] {name}: {len(jobs)-len(pending)}/{len(jobs)} cached", flush=True)
        def worker(job):
            k, p = job
            for att in range(3):
                try:
                    return k, fn(*p), None
                except Exception as exc:
                    if att == 2:
                        return k, None, repr(exc)
                    time.sleep(att + 1)
        errs = 0
        for i, (k, res, err) in enumerate(pool.map(worker, pending), 1):
            if err:
                errs += 1
                if errs <= 10:
                    print(f"[{args.scorer_tag}/{task}] FAIL {k}: {err}", flush=True)
            else:
                db.execute("INSERT INTO records VALUES (?, ?)", (k, dump(res)))
            if i % 100 == 0:
                db.commit()
                print(f"[{args.scorer_tag}/{task}] {name}: {i}/{len(pending)} done, {errs} failed", flush=True)
            if errs >= 25 and errs == i:
                db.commit()
                raise RuntimeError(f"{task}/{name}: first 25 failed")
        db.commit()
        if errs:
            raise RuntimeError(f"{task}/{name}: {errs} failed")

    if args.external_evidence_db:
        ep = Path(args.external_evidence_db)
        if ep.is_dir():
            ep = ep / f"{task}.sqlite"
        with connect(ep) as edb:
            ext_cache = {k: json.loads(v) for k, v in edb.execute("SELECT key, payload FROM records WHERE key LIKE 'ext_v2/%'")}
        db.executemany(
            "INSERT OR IGNORE INTO records VALUES (?, ?)",
            [(f"ext_v2/{it['id']}/{d}", dump(ext_cache[f"ext_v2/{it['id']}/{d}"])) for it in chosen_rows for d in dims],
        )
        db.commit()
        print(f"[{args.scorer_tag}/{task}/{args.mode}] Loaded external evidence from {ep}", flush=True)
    else:
        ext_jobs = [(f"ext_v2/{it['id']}/{d}", (args.url, args.model, it, d)) for it in chosen_rows for d in dims]
        phase(ext_jobs, lambda u, m, it, d: extract_trait_i2(u, m, it, d, is_qwen3=args.is_qwen3), "extract_i2")
        ext_cache = {k: json.loads(v) for k, v in db.execute("SELECT key, payload FROM records WHERE key LIKE 'ext_v2/%'")}

    ek = [f"ext_v2/{it['id']}/{d}" for it in chosen_rows for d in dims]
    print(f"[{args.scorer_tag}/{task}/{args.mode}] Audit: passed={sum(ext_cache[k]['audit']['passed'] for k in ek)}/{len(ek)} "
          f"({100*sum(ext_cache[k]['audit']['passed'] for k in ek)/len(ek):.1f}%), "
          f"echo={sum(ext_cache[k]['audit']['is_echo'] for k in ek)}, "
          f"copy={sum(ext_cache[k]['audit']['is_rubric_copy'] for k in ek)}, "
          f"repaired={sum(ext_cache[k]['repaired'] for k in ek)}", flush=True)

    s_jobs = [
        (f"{mt}/{r['outer']}/{r['id']}/{d}", (args.url, args.model, rows[r["id"]], r, d, mt, ext_cache[f"ext_v2/{r['id']}/{d}"]))
        for r in chosen_roles for d in dims for mt in methods
    ]
    phase(s_jobs, lambda u, m, it, rl, d, mt, ex: predict_i2(u, m, it, rl, d, mt, ex, ids, is_qwen3=args.is_qwen3), "score_i2")
    print(f"[{args.scorer_tag}/{task}/{args.mode}] COMPLETE ({len(ek)+len(s_jobs)} records)", flush=True)
    db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model-identity", required=True)
    p.add_argument("--scorer-tag", required=True)
    p.add_argument("--url", default="http://127.0.0.1:18255/v1")
    p.add_argument("--model", default="cems-scorer")
    p.add_argument("--mode", choices=["smoke", "pilot", "full"], default="pilot")
    p.add_argument("--methods", default=",".join(ALL_METHODS))
    p.add_argument("--external-evidence-db", default=None)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--is-qwen3", action="store_true")
    p.add_argument("task", nargs="+", choices=["wang", "cogmed"])
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    unk = tok.unk_token_id
    ids = []
    for i in range(1, 6):
        enc = tok.encode(str(i), add_special_tokens=False)
        tid = enc[0] if len(enc) == 1 else tok.convert_tokens_to_ids(str(i))
        assert isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk), (i, enc, tid)
        ids.append(tid)
    assert len(set(ids)) == 5
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for t in args.task:
            run_task(args, t, ids, pool)


if __name__ == "__main__":
    main()
