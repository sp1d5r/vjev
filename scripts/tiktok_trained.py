"""Compare tt-joint (trained) with the untrained hook score, within creator, on the 60 test creators.

    uv run python scripts/tiktok_trained.py   # needs /data/preds/tt-joint-tt-test.jsonl on the volume

The trained model's signal is the expected decile of its views distribution. The baseline is the
untrained hook-strength score from results/tiktok/jev.jsonl, restricted to the same creators,
and also to the exact posts both scored, so the two compare on the same people and posts.
"""

from __future__ import annotations

import json
import pathlib
import sys

import modal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tiktok_analyse import D, features, quartiles, test

PREDS = "preds/tt-joint-tt-test.jsonl"


def read(vol: modal.Volume, path: str) -> list[dict]:
    return [json.loads(x) for x in b"".join(vol.read_file(path)).decode().split("\n") if x]


def main() -> None:
    vol = modal.Volume.from_name("vjev-snapugc")
    index = {r["id"]: r for r in read(vol, "index/tt_test.jsonl")}
    trained = []
    for r in read(vol, PREDS):
        probs = r["scores"]["views"]["probs"]
        m = index[r["id"]]
        trained.append({"id": r["id"], "creator": m["creator"], "pct": m["pct"],
                        "expected": sum(i * p for i, p in enumerate(probs))})
    creators = {p["creator"] for p in trained}
    meta = {json.loads(x)["id"]: json.loads(x) for x in (D / "sample.jsonl").read_text().splitlines()}
    base = []
    for line in (D / "jev.jsonl").read_text().splitlines():
        r = json.loads(line)
        pid = pathlib.Path(r["path"]).stem
        if "res" in r and pid in meta and meta[pid]["creator"] in creators:
            base.append({"id": f"tt{pid}", "creator": meta[pid]["creator"],
                         "pct": meta[pid]["views_pct_within_creator"],
                         "hook_strength": features(r["res"])["hook_strength"]})
    by_id = {p["id"]: p for p in trained}
    shared = [{**b, "expected": by_id[b["id"]]["expected"]} for b in base if b["id"] in by_id]
    out = {
        "trained_all_test_posts": {"n": len(trained), "creators": len(creators),
                                   **test(trained, "expected"),
                                   "quartiles": quartiles(trained, "expected")},
        "same_posts": {"n": len(shared), "creators": len({p["creator"] for p in shared}),
                       "trained": test(shared, "expected"), "untrained_hook": test(shared, "hook_strength"),
                       "trained_quartiles": quartiles(shared, "expected"),
                       "untrained_quartiles": quartiles(shared, "hook_strength")},
    }
    (D / "trained_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
