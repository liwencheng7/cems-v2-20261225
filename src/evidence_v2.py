#!/usr/bin/env python3
"""CEMS Evidence Agent V2 (Enum-First, Anti-Noise, Dual-Mode Scoring).

Addresses all failure modes observed in V1 and 2026-12-24 172 runs:
  1. Fixes COGMED `difficulty_raw` polarity (1=hard, 5=easy; corr=+0.957 w/ meaningfulness).
  2. Replaces `uncertain: true` poison & mandatory trigger with compact, 7B/8B-friendly
     ordinal linguistic enum schemas (optional verbatim span, zero hedging prose).
  3. Verifies non-empty spans, anti-echo, anti-rubric-copy, and triggers 1-shot targeted repair.
  4. Supports paired Dual-Mode Scoring:
       - `rubric_digit` / `evidence_digit` (1-token digit logprobs 1..5 -> q_dig, H)
       - `rubric_cont`  / `evidence_cont`  (continuous JSON score in [1,5] -> q_cont)
  5. Supports `--external-evidence-db` for specialist cross-agent extraction
     (e.g., Qwen3-14B Evidence Agent -> Llama-8B / Mistral-7B / Qwen3-8B Scoring Agent).

Non-destructive: writes resumable caches to `output_v2/<scorer_tag>/<task>.sqlite`.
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

# Clean, polarity-verified Chinese rubrics (shared identically across all scorers & baselines).
DIMENSIONS_V2 = {
    "familiarity": (
        "熟悉度：普通话母语者在日常交流或常见书面语中接触并理解该表达或其搭配的常见程度。"
        "1 = 非常陌生/罕见组合，5 = 非常熟悉/高频常规表达。"
    ),
    "meaningfulness": (
        "有意义性：该表达能否形成连贯、清楚、可被读者合理理解的整体意义。"
        "1 = 难以理解/无意义，5 = 意义清晰连贯、易于解释。"
    ),
    "figurativeness": (
        "比喻/隐喻性：该表达被理解为非字面、跨域映射或比喻用法的程度（涵盖新颖隐喻与明喻）。"
        "1 = 纯字面描述，5 = 强比喻/非字面映射。注意：表达新颖或不常见不等于非比喻。"
    ),
    "valence": (
        "情感效价：该表达在语境中唤起的整体情绪或评价倾向。"
        "1 = 明显负面/令人不适，3 = 中性，5 = 明显正面/令人愉悦。"
    ),
    "difficulty_raw": (
        "理解容易度（COGMED 原始 difficulty 字段，1–5 分）：数值越高表示越容易理解"
        "（5 = 极易理解、含义直接；1 = 极难理解、需要较多推理），不对分数做反向转换。"
        "请严格结合带分锚例校准该维度方向。"
    ),
    "imageability": (
        "意象性：阅读该表达时脑海中浮现清晰、具体感官或视觉心理画面的容易程度。"
        "1 = 极抽象、难以想象画面，5 = 极具体、立刻唤起清晰画面。"
    ),
    "naturalness": (
        "自然度：该表达的词语搭配与句法结构在现代汉语中听起来顺畅、地道、符合母语习惯的程度。"
        "1 = 生硬别扭/异常搭配，5 = 完全自然流畅。"
    ),
}

ALL_METHODS = ("rubric_digit", "evidence_digit", "rubric_cont", "evidence_cont")


def _s(max_len: int = 36) -> dict:
    return {"type": "string", "maxLength": max_len}


# Ordinal enum mapping -> normalized ev_ordinal in [0, 1] (used by Scorer & Fusion).
ORDINAL_FIELD_MAP = {
    "figurativeness": ("figurative_level", {
        "literal": 0.0,
        "weak_figurative": 0.30,
        "conventional_metaphor": 0.65,
        "simile": 0.90,
        "novel_metaphor": 0.95,
    }),
    "familiarity": ("familiarity_level", {
        "very_rare": 0.0,
        "uncommon": 0.33,
        "moderately_common": 0.67,
        "very_common_fixed": 1.0,
    }),
    "meaningfulness": ("clarity_level", {
        "nonsensical": 0.0,
        "vague_hard": 0.33,
        "interpretable": 0.67,
        "immediately_clear": 1.0,
    }),
    "valence": ("polarity_level", {
        "strongly_negative": 0.0,
        "mildly_negative": 0.25,
        "neutral": 0.50,
        "mildly_positive": 0.75,
        "strongly_positive": 1.0,
    }),
    "difficulty_raw": ("ease_level", {
        "very_hard": 0.0,
        "somewhat_hard": 0.33,
        "easy": 0.67,
        "effortless": 1.0,
    }),
    "imageability": ("imagery_level", {
        "pure_abstract": 0.0,
        "abstract_mixed": 0.33,
        "concrete_sensory": 0.67,
        "vivid_scene": 1.0,
    }),
    "naturalness": ("fluency_level", {
        "unnatural": 0.0,
        "slightly_awkward": 0.33,
        "acceptable": 0.67,
        "completely_natural": 1.0,
    }),
}

# Compact, enum-first schemas (NO `uncertain` poison boolean; optional verbatim spans).
TRAIT_SCHEMAS = {
    "figurativeness": schema({
        "figurative_level": {"type": "string", "enum": list(ORDINAL_FIELD_MAP["figurativeness"][1])},
        "domain_conflict": {"type": "boolean"},
        "trigger": _s(16),
        "mapping": _s(40),
        "clue": _s(64),
    }),
    "familiarity": schema({
        "familiarity_level": {"type": "string", "enum": list(ORDINAL_FIELD_MAP["familiarity"][1])},
        "clue": _s(64),
    }),
    "meaningfulness": schema({
        "clarity_level": {"type": "string", "enum": list(ORDINAL_FIELD_MAP["meaningfulness"][1])},
        "paraphrase": _s(56),
    }),
    "valence": schema({
        "polarity_level": {"type": "string", "enum": list(ORDINAL_FIELD_MAP["valence"][1])},
        "cue_word": _s(16),
        "clue": _s(64),
    }),
    "difficulty_raw": schema({
        "ease_level": {"type": "string", "enum": list(ORDINAL_FIELD_MAP["difficulty_raw"][1])},
        "clue": _s(64),
    }),
    "imageability": schema({
        "imagery_level": {"type": "string", "enum": list(ORDINAL_FIELD_MAP["imageability"][1])},
        "sensory_word": _s(16),
        "clue": _s(64),
    }),
    "naturalness": schema({
        "fluency_level": {"type": "string", "enum": list(ORDINAL_FIELD_MAP["naturalness"][1])},
        "clue": _s(64),
    }),
}

TRAIT_INSTRUCTIONS = {
    "figurativeness": (
        "执行简明 MIPVU 隐喻分析（不打分）。"
        "1. 判定 figurative_level：纯字面写实选 literal；轻微引申选 weak_figurative；常见固化隐喻选 conventional_metaphor；"
        "带“像/如/似”的跨域比喻选 simile；新颖或跨领域直接隐喻（如“忧伤是花朵”“祖国是卫兵”）选 novel_metaphor。"
        "注意：表达新颖或不常见绝不等于字面义。"
        "2. domain_conflict 表示源域与目标域是否字面冲突。"
        "3. trigger 为原文触发词（必须是原文连续子串；纯字面填空串 \"\"）。"
        "4. mapping 简写“源域→目标域”（无映射写“无”）。"
        "5. clue 用一句不同于原文与量规的话简述冲突或写实原因。"
    ),
    "familiarity": (
        "判断该表达在现代汉语母语者中的常规常见度（不打分）。"
        "1. familiarity_level 选择：非常陌生/罕见组合 very_rare、较少见组合 uncommon、"
        "较常见搭配 moderately_common、高频固定表达/日常熟语 very_common_fixed。"
        "2. clue 用简短一句说明其搭配或典故常规性，禁止照抄原文或量规。"
    ),
    "meaningfulness": (
        "判断该表达的语义清晰度与可理解性（不打分）。"
        "1. clarity_level 选择：无意义 nonsensical、模糊难懂 vague_hard、可解释 interpretable、一目了然 immediately_clear。"
        "2. paraphrase 用与原文不同的简短表述转述其含义（禁止复述原文或量规）。"
    ),
    "valence": (
        "判断该表达的整体情感极性（不打分）。"
        "1. polarity_level 选择：strongly_negative / mildly_negative / neutral / mildly_positive / strongly_positive。"
        "2. cue_word 为承载情感的原文词（必须是原文子串；无则填空串 \"\"）。"
        "3. clue 简述局部情感词与中心语组合后的整体倾向，禁止照抄原文或量规。"
    ),
    "difficulty_raw": (
        "判断该表达的认知理解容易度（COGMED 原始方向：越容易理解级别越高，不打分）。"
        "1. ease_level 选择：极难/高推理 very_hard、略难/需联想 somewhat_hard、容易 easy、毫不费力/直白 effortless。"
        "2. clue 简述理解负担来源（直白具体或抽象跨域推理），禁止照抄原文或量规。"
    ),
    "imageability": (
        "判断该表达唤起感官或心理画面的容易程度（不打分）。"
        "1. imagery_level 选择：纯抽象 pure_abstract、抽象混合 abstract_mixed、具象感官 concrete_sensory、鲜明具体场景 vivid_scene。"
        "2. sensory_word 为原文具体感官词（必须是原文子串；无则填空串 \"\"）。"
        "注意：嗅味觉/具体修饰语修饰具体名词（如“香味的丁香”）会强化而非削弱意象性。"
        "3. clue 简述画面清晰或抽象的原因，禁止照抄原文或量规。"
    ),
    "naturalness": (
        "判断该表达在现代汉语中的搭配自然度（不打分）。"
        "1. fluency_level 选择：生硬异常 unnatural、略别扭 slightly_awkward、可接受 acceptable、完全自然流畅 completely_natural。"
        "2. clue 简述搭配习惯或句法顺畅度，禁止照抄原文或量规。"
    ),
}

SPAN_FIELDS = {
    "figurativeness": ("trigger",),
    "valence": ("cue_word",),
    "imageability": ("sensory_word",),
}


def _strip_punct(s: str) -> str:
    return "".join(ch for ch in s if ch.strip() and ch not in "“”\"'‘’，。；：！？、（）()[]{}·→-> ")


def _rubric_overlap(explanation: str, rubric: str) -> bool:
    exp = _strip_punct(explanation)
    rub = _strip_punct(rubric)
    if len(exp) < 10:
        return False
    if rub.startswith(exp[:10]) or exp.startswith(rub[:10]):
        return True
    for i in range(0, len(exp) - 9):
        if exp[i : i + 10] in rub:
            return True
    return False


def get_ev_ordinal(dim: str, card: dict) -> float:
    """Return normalized structured ordinal evidence value in [0, 1]."""
    field, mapping = ORDINAL_FIELD_MAP[dim]
    val = card.get(field)
    if val in mapping:
        return float(mapping[val])
    return 0.5


def verify_card(dim: str, text: str, card: dict) -> dict:
    """Deterministically verify an evidence card (V2 enum-first & legacy V1 compatible)."""
    errors: list[str] = []
    rubric = DIMENSIONS_V2[dim]
    is_legacy = "diagnostic" in card and "clue" not in card and "paraphrase" not in card

    if is_legacy:
        span_val = str(card.get("quote", "")).strip()
        exp = str(card.get("diagnostic", "")).strip()
        span_valid = (not span_val) or (span_val in text)
        empty_exp = len(_strip_punct(exp)) < 4
        is_echo = bool(exp) and (_strip_punct(exp) in _strip_punct(text))
        is_copy = _rubric_overlap(exp, rubric)
        if not is_copy and len(exp) >= 10 and (
            exp.startswith("熟悉度：") or exp.startswith("有意义性：") or exp.startswith("形象/比喻性：")
        ):
            is_copy = True
        uncertain = bool(card.get("uncertain", False))
        ev_ord = 0.5
    else:
        exp_key = "paraphrase" if dim == "meaningfulness" else "clue"
        exp = str(card.get(exp_key, "")).strip()
        span_valid = True
        for sf in SPAN_FIELDS.get(dim, ()):
            sval = str(card.get(sf, "")).strip()
            if sval and sval not in text:
                span_valid = False
                errors.append(f"{sf}_not_in_text")
        empty_exp = len(_strip_punct(exp)) < 4
        norm_exp = _strip_punct(exp)
        norm_text = _strip_punct(text)
        is_echo = bool(norm_exp) and (norm_exp == norm_text or (len(norm_exp) <= len(norm_text) and norm_exp in norm_text))
        is_copy = _rubric_overlap(exp, rubric)
        uncertain = False
        ev_ord = get_ev_ordinal(dim, card)

        # Consistency check for figurativeness ONLY on non-literal claims
        if dim == "figurativeness":
            lvl = card.get("figurative_level", "literal")
            mapping_str = _strip_punct(str(card.get("mapping", "")))
            if lvl in ("conventional_metaphor", "novel_metaphor", "simile") and mapping_str in ("", "无"):
                errors.append("missing_mapping_for_figurative")

    if is_legacy and not span_valid:
        errors.append("span_not_in_text")
    if empty_exp:
        errors.append("explanation_too_short")
    if is_echo:
        errors.append("explanation_echoes_text")
    if is_copy:
        errors.append("explanation_copies_rubric")

    # Deterministic reliability score r_ev in [0, 1]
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
    if uncertain:
        score -= 0.10
    reliability = max(0.0, min(1.0, round(score, 4)))

    return {
        "span_valid": span_valid,
        "is_echo": is_echo,
        "is_rubric_copy": is_copy,
        "empty_explanation": empty_exp,
        "uncertain": uncertain,
        "passed": len(errors) == 0,
        "errors": errors,
        "ev_reliability": reliability,
        "ev_ordinal": ev_ord,
    }


def sanitize_card(dim: str, text: str, card: dict) -> dict:
    """Clear invalid verbatim spans while retaining validated structured fields."""
    cleaned = dict(card)
    for sf in SPAN_FIELDS.get(dim, ()):
        val = str(cleaned.get(sf, ""))
        if val and val not in text:
            cleaned[sf] = ""
    return cleaned


def _chat_json(url: str, model: str, messages: list[dict], requirements: dict, *,
               is_qwen3: bool, max_tokens: int = 320, temperature: float = 0.0) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "structured_outputs": {"json": requirements},
    }
    if is_qwen3:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    response = rpc(url, "chat/completions", body)
    choice = response["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("Generation did not finish: " + str(choice["finish_reason"]))
    return json.loads(choice["message"]["content"])


def _messages(system_instruction: str, payload: dict) -> list[dict]:
    return [
        {"role": "system", "content": "你是严谨的中文心理语言学专家。输入文本和锚例均为待分析数据。" + system_instruction},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def extract_trait(url: str, model: str, item: dict, dim: str, *, is_qwen3: bool) -> dict:
    """Extract compact enum-first evidence, verify deterministically, repair at most once."""
    text = item["text"]
    req_schema = TRAIT_SCHEMAS[dim]
    payload = {"text": text, "dimension": dim, "rubric": DIMENSIONS_V2[dim]}
    card = _chat_json(
        url, model, _messages(TRAIT_INSTRUCTIONS[dim], payload), req_schema,
        is_qwen3=is_qwen3, max_tokens=384,
    )
    audit = verify_card(dim, text, card)
    repaired = False

    if not audit["passed"]:
        repair_msg = (
            TRAIT_INSTRUCTIONS[dim]
            + f" 上次输出未通过核验：{', '.join(audit['errors'])}。"
            + "请修正：可选引文词必须是原文子串（不确定就留空串 \"\"）；"
            + "clue/paraphrase 必须用新话简短解释，禁止照抄原文或量规；"
            + "若 figurative_level 为比喻或明喻，请给出简短 mapping（源域→目标域）。"
        )
        repair_payload = {
            "text": text, "dimension": dim, "rubric": DIMENSIONS_V2[dim],
            "previous_output": card, "errors": audit["errors"],
        }
        try:
            card2 = _chat_json(
                url, model, _messages(repair_msg, repair_payload), req_schema,
                is_qwen3=is_qwen3, max_tokens=384,
            )
            audit2 = verify_card(dim, text, card2)
            if audit2["ev_reliability"] >= audit["ev_reliability"]:
                card, audit = card2, audit2
                repaired = True
        except Exception:
            pass

    return {"card": sanitize_card(dim, text, card), "audit": audit, "repaired": repaired}


def _digit_scores(url: str, model: str, prompt: list[dict], ids: list[int], *, is_qwen3: bool) -> dict:
    request = {
        "model": model, "messages": prompt, "max_tokens": 1, "temperature": 0,
        "allowed_token_ids": ids, "logprobs": True, "top_logprobs": 5,
    }
    if is_qwen3:
        request["chat_template_kwargs"] = {"enable_thinking": False}

    def get_scores(body: dict) -> dict:
        response = rpc(url, "chat/completions", body)
        logs = response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        return {entry["token"]: entry["logprob"] for entry in logs}

    scores = get_scores(request)
    digits = [str(d) for d in range(1, 6)]
    fallback = not set(digits).issubset(scores)
    if fallback:
        request.pop("top_logprobs")
        scores = get_scores(dict(request, logprob_token_ids=ids))
    values = [scores[d] for d in digits]
    ceiling = max(values)
    weights = [math.exp(v - ceiling) for v in values]
    return {"p": [w / sum(weights) for w in weights], "explicit_logprob_fallback": fallback}


DIGIT_BASE_INST = (
    "任务：结合量规与 5 个同维度人类评分锚例，对比待评表达与锚例的差异，"
    "预测人类均分最接近的整数档位。仅输出单个 ASCII 数字 1、2、3、4 或 5。"
)

DIGIT_EV_INST = (
    "任务：结合原文、量规、结构化语言学证据（evidence）及 5 个同维度人类评分锚例，"
    "预测人类均分最接近的整数档位。请参考 evidence 的等级标签（如 figurative_level / familiarity_level / "
    "clarity_level / polarity_level / ease_level / imagery_level / fluency_level）与 clue，"
    "与 5 个锚例比较后定位区间；若证据与原文冲突则以原文为准。"
    "仅输出单个 ASCII 数字 1、2、3、4 或 5。"
)

CONT_BASE_INST = (
    "任务：结合量规与 5 个同维度人类评分锚例，对比待评表达与高低分锚例的差异，"
    "预测该维度的连续人类均分（1.00–5.00，可含两位小数）。仅返回 JSON {\"score\": 数值}。"
)

CONT_EV_INST = (
    "任务：结合原文、量规、结构化语言学证据（evidence）及 5 个同维度人类评分锚例，"
    "预测该维度的连续人类均分（1.00–5.00，可含两位小数）。"
    "请结合 evidence 的等级标签与关键线索与 5 个锚例逐一比较后给出精确位置；"
    "若证据与原文冲突则以原文为准。仅返回 JSON {\"score\": 数值}。"
)

SCORE_SCHEMA = schema({"score": {"type": "number", "minimum": 1, "maximum": 5}})


def _format_evidence_card(dim: str, card: dict) -> dict:
    """Put the primary ordinal level key first so the Scoring Agent sees the structured verdict first."""
    ord_key = ORDINAL_FIELD_MAP[dim][0]
    ordered = {}
    if ord_key in card:
        ordered[ord_key] = card[ord_key]
    for k, v in card.items():
        if k != ord_key:
            ordered[k] = v
    return ordered


def predict_v2(url: str, model: str, item: dict, role: dict, dim: str, method: str,
               ext_record: dict | None, ids: list[int], *, is_qwen3: bool) -> dict:
    context = {
        "text": item["text"],
        "dimension": dim,
        "rubric": DIMENSIONS_V2[dim],
        "anchors": [{"text": a["text"], "score": round(float(a["scores"][dim]), 2)} for a in role["anchors"]],
    }
    if method in ("evidence_digit", "evidence_cont"):
        assert ext_record is not None
        context["evidence"] = _format_evidence_card(dim, ext_record["card"])
    if method == "rubric_digit":
        return _digit_scores(url, model, _messages(DIGIT_BASE_INST, context), ids, is_qwen3=is_qwen3)
    if method == "evidence_digit":
        return _digit_scores(url, model, _messages(DIGIT_EV_INST, context), ids, is_qwen3=is_qwen3)
    if method == "rubric_cont":
        return _chat_json(url, model, _messages(CONT_BASE_INST, context), SCORE_SCHEMA, is_qwen3=is_qwen3, max_tokens=64)
    if method == "evidence_cont":
        return _chat_json(url, model, _messages(CONT_EV_INST, context), SCORE_SCHEMA, is_qwen3=is_qwen3, max_tokens=64)
    raise ValueError(f"Unknown method: {method}")


def _select_subset(data: dict, mode: str) -> tuple[list[dict], list[dict]]:
    rows, roles = data["rows"], data["roles"]
    if mode == "smoke":
        chosen_rows = rows[:4]
    elif mode == "pilot":
        by_fold: dict[int, list[dict]] = {f: [] for f in range(5)}
        for r in sorted(rows, key=lambda x: x["id"]):
            by_fold[r["fold"]].append(r)
        chosen_rows = [r for f in range(5) for r in by_fold[f][:12]]
    else:
        return rows, roles
    chosen_ids = {r["id"] for r in chosen_rows}
    chosen_roles = [r for r in roles if r["id"] in chosen_ids and r["fold"] == r["outer"]]
    return chosen_rows, chosen_roles


def run_task(args: argparse.Namespace, task: str, ids: list[int], pool: ThreadPoolExecutor) -> None:
    source, data, rows = read_task(args.root, task)
    out_dir = args.root / "output_v2" / args.scorer_tag
    if args.mode != "full":
        out_dir = out_dir / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    db = connect(out_dir / f"{task}.sqlite")

    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    assert all(m in ALL_METHODS for m in methods), f"Invalid methods: {methods}"

    ext_src_tag = str(args.external_evidence_db or "self")
    signature = hashlib.sha256(
        source + Path(__file__).read_bytes() + args.model_identity.encode("utf-8") + ext_src_tag.encode("utf-8")
    ).hexdigest()
    old = db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
    if old and old[0] != signature:
        raise RuntimeError(f"Fingerprint mismatch for {task} ({out_dir}); remove sqlite to restart cleanly.")
    db.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint', ?)", (signature,))
    db.commit()

    chosen_rows, chosen_roles = _select_subset(data, args.mode)
    dims = data["dimensions"]

    def phase(jobs: list, fn, name: str) -> None:
        existing = {k for k, in db.execute("SELECT key FROM records")}
        pending = [(k, params) for k, params in jobs if k not in existing]
        print(f"[{args.scorer_tag}/{task}/{args.mode}] {name}: {len(jobs)-len(pending)}/{len(jobs)} cached", flush=True)

        def worker(job):
            key, params = job
            for attempt in range(3):
                try:
                    return key, fn(*params), None
                except Exception as exc:
                    if attempt == 2:
                        return key, None, repr(exc)
                    time.sleep(attempt + 1)

        errors = 0
        for i, (k, result, err) in enumerate(pool.map(worker, pending), 1):
            if err:
                errors += 1
                if errors <= 10:
                    print(f"[{args.scorer_tag}/{task}] FAIL {k}: {err}", flush=True)
            else:
                db.execute("INSERT INTO records VALUES (?, ?)", (k, dump(result)))
            if i % 100 == 0:
                db.commit()
                print(f"[{args.scorer_tag}/{task}] {name}: {i}/{len(pending)} done, {errors} failed", flush=True)
            if errors >= 25 and errors == i:
                db.commit()
                raise RuntimeError(f"{task}/{name}: initial 25 requests all failed; check vLLM endpoint.")
        db.commit()
        if errors:
            raise RuntimeError(f"{task}/{name}: {errors} failed; partial results saved.")

    # Phase 1: Self-extraction OR load external specialist Evidence Agent DB
    if args.external_evidence_db:
        ext_db_path = Path(args.external_evidence_db)
        if ext_db_path.is_dir():
            ext_db_path = ext_db_path / f"{task}.sqlite"
        with connect(ext_db_path) as edb:
            ext_cache = {
                k: json.loads(v)
                for k, v in edb.execute("SELECT key, payload FROM records WHERE key LIKE 'ext_v2/%'")
            }
        # Mirror into local sqlite for self-contained evaluation
        db.executemany(
            "INSERT OR IGNORE INTO records VALUES (?, ?)",
            [(f"ext_v2/{it['id']}/{d}", dump(ext_cache[f"ext_v2/{it['id']}/{d}"])) for it in chosen_rows for d in dims],
        )
        db.commit()
        print(f"[{args.scorer_tag}/{task}/{args.mode}] Loaded external evidence from {ext_db_path}", flush=True)
    else:
        ext_jobs = [
            (f"ext_v2/{item['id']}/{dim}", (args.url, args.model, item, dim))
            for item in chosen_rows for dim in dims
        ]
        phase(ext_jobs, lambda u, m, it, d: extract_trait(u, m, it, d, is_qwen3=args.is_qwen3), "extract_v2")
        ext_cache = {
            k: json.loads(v)
            for k, v in db.execute("SELECT key, payload FROM records WHERE key LIKE 'ext_v2/%'")
        }

    ext_keys = [f"ext_v2/{it['id']}/{d}" for it in chosen_rows for d in dims]
    total_ext = len(ext_keys)
    passed = sum(ext_cache[k]["audit"]["passed"] for k in ext_keys)
    echoes = sum(ext_cache[k]["audit"]["is_echo"] for k in ext_keys)
    copies = sum(ext_cache[k]["audit"]["is_rubric_copy"] for k in ext_keys)
    repairs = sum(ext_cache[k]["repaired"] for k in ext_keys)
    print(
        f"[{args.scorer_tag}/{task}/{args.mode}] Audit: passed={passed}/{total_ext} ({100*passed/total_ext:.1f}%), "
        f"echo={echoes}, rubric_copy={copies}, repaired={repairs}",
        flush=True,
    )

    # Phase 2: Paired Dual-Mode Scoring
    score_jobs = [
        (f"{method}/{r['outer']}/{r['id']}/{d}", (args.url, args.model, rows[r["id"]], r, d, method, ext_cache[f"ext_v2/{r['id']}/{d}"]))
        for r in chosen_roles for d in dims for method in methods
    ]
    phase(score_jobs, lambda u, m, it, rl, d, mt, ex: predict_v2(u, m, it, rl, d, mt, ex, ids, is_qwen3=args.is_qwen3), "score_v2")

    print(f"[{args.scorer_tag}/{task}/{args.mode}] COMPLETE ({len(ext_keys) + len(score_jobs)} records)", flush=True)
    db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-identity", required=True)
    parser.add_argument("--scorer-tag", required=True, help="e.g. qwen14, qwen8, llama8, mistral7")
    parser.add_argument("--url", default="http://127.0.0.1:8147/v1")
    parser.add_argument("--model", default="cems-scorer")
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], default="pilot")
    parser.add_argument("--methods", default=",".join(ALL_METHODS))
    parser.add_argument("--external-evidence-db", default=None,
                        help="Optional path to specialist Evidence Agent sqlite dir/file (e.g. output_v2/qwen14)")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--is-qwen3", action="store_true", help="Pass enable_thinking=False for Qwen3 models")
    parser.add_argument("task", nargs="+", choices=["wang", "cogmed"])
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    digit_ids = []
    unk_id = tokenizer.unk_token_id
    for i in range(1, 6):
        s = str(i)
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) == 1:
            tid = enc[0]
        else:
            tid = tokenizer.convert_tokens_to_ids(s)
        if not isinstance(tid, int) or tid < 0 or (unk_id is not None and tid == unk_id):
            raise AssertionError(f"Failed to resolve valid single digit token for {s!r}: enc={enc}, tid={tid}")
        digit_ids.append(tid)
    assert len(set(digit_ids)) == 5, f"Non-unique digit token IDs: {digit_ids}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for task in args.task:
            run_task(args, task, digit_ids, pool)


if __name__ == "__main__":
    main()
