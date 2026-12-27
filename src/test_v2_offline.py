#!/usr/bin/env python3
"""Zero-GPU offline tests for upgraded enum-first Evidence Agent V2 schemas and verifier."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from evidence_v2 import (
    ALL_METHODS,
    DIMENSIONS_V2,
    ORDINAL_FIELD_MAP,
    TRAIT_INSTRUCTIONS,
    TRAIT_SCHEMAS,
    get_ev_ordinal,
    verify_card,
)


def main() -> None:
    root = Path(__file__).resolve().parent
    expected_dims = {
        "familiarity", "meaningfulness", "figurativeness", "valence",
        "difficulty_raw", "imageability", "naturalness",
    }
    assert set(DIMENSIONS_V2) == expected_dims
    assert set(TRAIT_SCHEMAS) == expected_dims
    assert set(TRAIT_INSTRUCTIONS) == expected_dims
    assert set(ORDINAL_FIELD_MAP) == expected_dims
    assert len(ALL_METHODS) == 4
    assert "Table 1" not in DIMENSIONS_V2["difficulty_raw"]
    assert "越容易理解" in DIMENSIONS_V2["difficulty_raw"]
    for d in expected_dims:
        sch = TRAIT_SCHEMAS[d]
        assert sch["type"] == "object" and sch["additionalProperties"] is False
        assert "uncertain" not in sch["required"], f"uncertain poison flag still in {d}!"
    print("[PASS] All 7 enum-first schemas, ordinal maps, and rubrics verified.")

    # 1. Valid novel metaphor (previously poisoned by uncertain=true!)
    good_fig = {
        "figurative_level": "novel_metaphor",
        "domain_conflict": True,
        "trigger": "花朵",
        "mapping": "花朵→忧伤",
        "clue": "将抽象情绪比作具体植物以突出短暂美感",
    }
    r1 = verify_card("figurativeness", "忧伤是花朵", good_fig)
    assert r1["passed"] and r1["ev_reliability"] == 1.0 and r1["ev_ordinal"] == 0.95, r1

    # 2. Valid literal with EMPTY trigger (must PASS, fixing Llama 566/671 rejection bug!)
    good_lit = {
        "figurative_level": "literal",
        "domain_conflict": False,
        "trigger": "",
        "mapping": "无",
        "clue": "直接陈述常见花卉属性，无跨域映射",
    }
    r2 = verify_card("figurativeness", "桃花是花朵", good_lit)
    assert r2["passed"] and r2["ev_reliability"] == 1.0 and r2["ev_ordinal"] == 0.0, r2

    # 3. Missing mapping on novel metaphor -> must fail & trigger 1-shot repair
    bad_fig = dict(good_fig, mapping="无")
    r3 = verify_card("figurativeness", "忧伤是花朵", bad_fig)
    assert not r3["passed"] and "missing_mapping_for_figurative" in r3["errors"], r3

    # 4. Bad trigger not in text -> must fail
    bad_trig = dict(good_fig, trigger="玫瑰")
    r4 = verify_card("figurativeness", "忧伤是花朵", bad_trig)
    assert not r4["passed"] and "trigger_not_in_text" in r4["errors"], r4

    # 5. Legacy V1 echo & rubric copy detection
    r5 = verify_card("figurativeness", "市场嗅潮流", {"quote": "嗅潮流", "diagnostic": "嗅潮流", "uncertain": False})
    assert not r5["passed"] and r5["is_echo"] and r5["ev_reliability"] < 0.7, r5
    r6 = verify_card("familiarity", "技术像帮凶", {
        "quote": "技术像帮凶",
        "diagnostic": "熟悉度：普通话母语者对该表达/含义的熟悉程度。越熟悉分数越高。",
        "uncertain": False,
    })
    assert not r6["passed"] and r6["is_rubric_copy"] and r6["ev_reliability"] < 0.7, r6

    # 6. Check ordinal extraction
    assert get_ev_ordinal("difficulty_raw", {"ease_level": "effortless", "clue": "直白常见"}) == 1.0
    assert get_ev_ordinal("imageability", {"imagery_level": "vivid_scene", "sensory_word": "丁香", "clue": "鲜明嗅觉与视觉"}) == 1.0
    print("[PASS] Verifier & ordinal tests (novel metaphor, literal empty trigger, echo, rubric copy) passed.")

    # 7. Audit real cached V1 sqlite records
    for task in ("cogmed", "wang"):
        data = json.loads((root / f"assets/input/{task}/data.json").read_bytes())
        db_uri = (root / f"output/{task}.sqlite").resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(db_uri, uri=True) as db:
            recs = {
                k.removeprefix("extract/"): json.loads(v)
                for k, v in db.execute("SELECT key, payload FROM records WHERE key LIKE 'extract/%'")
            }
        tot = echoes = copies = 0
        for row in data["rows"]:
            for d in data["dimensions"]:
                aud = verify_card(d, row["text"], recs[row["id"]][d])
                tot += 1
                echoes += int(aud["is_echo"])
                copies += int(aud["is_rubric_copy"])
        print(f"[INFO] V1 {task} audit: {tot} cards, echo={echoes}, rubric_copy={copies} ({100*(echoes+copies)/tot:.1f}%)")


if __name__ == "__main__":
    main()
