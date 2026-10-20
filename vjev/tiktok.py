"""TikTok views: how a post did against the same creator's other posts.

    uv run python -m vjev.tiktok index                 # index/tt_{train,val,test}.jsonl on the volume
    uv run modal run vjev/tiktok.py::pull_tt           # videos R2 -> volume (tiktok/videos)
    uv run modal run vjev/tiktok.py::preprocess_tt     # decode 60 s at 2 fps, 336 px, plus audio

Data: Retina's TikTok dataset (~/agent-workspace/retina/main/tiktok-dataset, README there),
public posts scraped through Apify, 7 to 60 days old when collected. The videos are never
redistributed; weights trained on them may be published (Elijah's call, 2026-10-20).
Target: views_pct_within_creator, the post's views percentile among its creator's posts.
Split by creator, so test creators are never seen in training. Test is 60 of the 120 creators of the
untrained baseline (results/tiktok/sample.jsonl), so the two compare on the same people.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys

import modal

from vjev.common import DATA, app, data_vol, gpu_image

DATASET = pathlib.Path.home() / "agent-workspace/retina/main/tiktok-dataset/out"
SAMPLE = pathlib.Path(__file__).resolve().parent.parent / "results" / "tiktok" / "sample.jsonl"
VIDEOS = "tiktok/videos"
FPS, WINDOW_S, MAX_SIDE = 2.0, 60, 336  # the "moment" profile of the demo, so it can ask this
VAL_CREATORS = 30
TEST_CREATORS = 60
EDGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # deciles of a within-creator percentile
R2_KEYS = ("CLOUDFLARE_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")

INSTRUCTIONS = ("This is a TikTok post. Compared with the same creator's other recent posts, "
                "how many views will it get?")
CRITERIA = (["in the bottom 10% of this creator's posts"]
            + [f"between the {i * 10}th and {(i + 1) * 10}th percentile of this creator's posts"
               for i in range(1, 9)]
            + ["in the top 10% of this creator's posts"])


def record(rec: dict, duration: float) -> dict:
    return {"state": {"duration_seconds": round(duration, 1), "caption": rec.get("caption") or ""},
            "questions": {"views": {"type": "score", "instructions": INSTRUCTIONS,
                                    "criteria": CRITERIA}}}


def level(pct: float) -> int:
    return min(9, int(pct * 10))


def _r2_env() -> dict[str, str]:
    env = pathlib.Path.home() / "retina" / ".env"
    vals = {}
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() in R2_KEYS:
                vals[k.strip()] = v.strip().strip('"').strip("'")
    return {k: os.environ.get(k) or vals.get(k, "") for k in R2_KEYS}


r2_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("boto3").add_local_python_source("vjev")


def build_index() -> dict[str, list[dict]]:
    """Local: read the dataset export, split by creator, return rows per split."""
    lines = lambda p: [json.loads(x) for x in p.read_text().split("\n") if x]  # captions hold U+2028
    ok = {c["handle"] for c in lines(DATASET / "creators.jsonl")
          if c.get("usable") and c.get("english_share", 0) >= 0.5}
    base = sorted({json.loads(x)["creator"] for x in SAMPLE.read_text().splitlines()},
                  key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    test = set(base[:TEST_CREATORS])  # the other baseline creators train: the baseline was untrained
    rest = sorted(ok - test, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    val = set(rest[:VAL_CREATORS])
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for p in lines(DATASET / "posts.jsonl"):
        c = p["creator"]
        if c not in ok or not p.get("video_key") or p.get("views_pct_within_creator") is None:
            continue
        split = "test" if c in test else "val" if c in val else "train"
        out[split].append({"id": f"tt{p['id']}", "path": f"{VIDEOS}/{p['id']}.mp4",
                           "video_key": p["video_key"], "creator": c, "niche": p["niche"],
                           "pct": p["views_pct_within_creator"], "caption": p.get("caption") or ""})
    return out


@app.function(image=r2_image, volumes={DATA: data_vol}, cpu=1, timeout=3600, max_containers=30,
              secrets=[modal.Secret.from_dict(_r2_env())])
def tt_pull_shard(recs: list[dict]) -> dict:
    import boto3

    s3 = boto3.client("s3", endpoint_url=f"https://{os.environ['CLOUDFLARE_ACCOUNT_ID']}.r2.cloudflarestorage.com",
                      aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                      aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto")
    root = pathlib.Path(DATA)
    (root / VIDEOS).mkdir(parents=True, exist_ok=True)
    ok = cached = failed = 0
    for r in recs:
        dst = root / r["path"]
        if dst.exists():
            cached += 1
            continue
        try:
            s3.download_file("naomi", r["video_key"], str(dst))
            ok += 1
        except Exception:  # noqa: BLE001 - counted; a missing video drops one post
            failed += 1
    data_vol.commit()
    return {"ok": ok, "cached": cached, "failed": failed}


@app.function(image=gpu_image, volumes={DATA: data_vol}, cpu=4, memory=8192, timeout=3600,
              max_containers=40, retries=1)
def tt_preprocess_shard(recs: list[dict]) -> dict:
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from vjev.preprocess import extract, pre_path

    root = pathlib.Path(DATA)

    def one(rec: dict) -> str:
        out = pre_path(root, rec["id"])
        if out.exists():
            return "cached"
        if not (root / rec["path"]).exists():
            return "failed"
        try:
            arrays = extract(str(root / rec["path"]), fps=FPS, window_s=WINDOW_S, max_side=MAX_SIDE)
        except subprocess.CalledProcessError:
            return "failed"
        if len(arrays["offsets"]) < 3:
            return "failed"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **arrays)
        return "ok"

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(one, recs))
    data_vol.commit()
    return {k: results.count(k) for k in ("ok", "cached", "failed")}


def _all_recs() -> list[dict]:
    vol = modal.Volume.from_name("vjev-snapugc")
    recs = []
    for split in ("train", "val", "test"):
        recs += [json.loads(x) for x in b"".join(vol.read_file(f"index/tt_{split}.jsonl")).decode().splitlines()]
    return recs


def _run(fn, recs: list[dict], size: int) -> None:
    total: dict[str, int] = {}
    for i, res in enumerate(fn.map([recs[i:i + size] for i in range(0, len(recs), size)],
                                   return_exceptions=True)):
        if isinstance(res, Exception):
            print(f"shard {i} failed: {res!r}")
            continue
        total = {k: total.get(k, 0) + v for k, v in res.items()}
        if i % 20 == 0:
            print(i, total, flush=True)
    print("done", total)


@app.local_entrypoint()
def pull_tt():
    _run(tt_pull_shard, _all_recs(), 200)


@app.local_entrypoint()
def preprocess_tt():
    _run(tt_preprocess_shard, _all_recs(), 100)


if __name__ == "__main__" and sys.argv[1:2] == ["index"]:
    import io

    splits = build_index()
    vol = modal.Volume.from_name("vjev-snapugc")
    with vol.batch_upload(force=True) as up:
        for split, rows in splits.items():
            up.put_file(io.BytesIO("".join(json.dumps(r) + "\n" for r in rows).encode()),
                        f"index/tt_{split}.jsonl")
    for split, rows in splits.items():
        print(split, len(rows), "posts", len({r["creator"] for r in rows}), "creators")
