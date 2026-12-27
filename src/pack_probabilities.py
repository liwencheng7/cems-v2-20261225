"""Build a compact, lossless transfer of float32 token probabilities."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def pack(task):
    data_path = Path(f"input/{task}/data.json")
    data_bytes = data_path.read_bytes()
    data = json.loads(data_bytes)
    ids = {row["id"]: i for i, row in enumerate(data["rows"])}
    dims = {d: j for j, d in enumerate(data["dimensions"])}
    out = Path("output") / task
    array = np.full((5, len(ids), len(dims), 6), np.nan, dtype=np.float32)
    roles = out / "scores.jsonl"
    with roles.open() as handle:
        for line in handle:
            row = json.loads(line)
            index = (row["outer"], ids[row["id"]], dims[row["dim"]])
            assert np.isnan(array[index]).all()
            array[index] = [*row["p"], row["digit_mass"]]
    if not np.isfinite(array).all():
        raise ValueError(f"Missing or invalid score roles for {task}")
    target = out / "ordinal_scores.npz"
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(temp, array=array, data_sha256=hashlib.sha256(data_bytes).hexdigest(),
                        score_fingerprint=(out / "scores.meta").read_text().strip())
    temp.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["wang", "cogmed"])
    print(pack(parser.parse_args().task))
