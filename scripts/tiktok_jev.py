"""Does Video Jev's hook score predict real views? Organic TikTok posts, compared within each creator.

    uv run python scripts/tiktok_jev.py sample --creators 120 --per 25   # -> results/tiktok/sample.jsonl
    uv run modal run scripts/tiktok_jev.py --what download                # R2 -> Modal volume, CPU only
    uv run modal run scripts/tiktok_jev.py --what score --limit 100       # smoke test
    uv run modal run scripts/tiktok_jev.py --what score                   # -> results/tiktok/jev.jsonl

Data: Retina's TikTok dataset (~/agent-workspace/retina/main/tiktok-dataset, README there), public
posts with views and each post's views percentile within its creator. Used to evaluate only, never
to train. R2 keys come from ~/retina/.env as an ephemeral Modal secret for the run.
"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import random
import sys

import modal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ads_jev import data, hf, image, questions, run_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "tiktok"
DATASET = pathlib.Path.home() / "agent-workspace/retina/main/tiktok-dataset/out"
VIDEOS = "/data/tiktok/videos"
R2_KEYS = ("CLOUDFLARE_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
KEEP = ("id", "creator", "niche", "duration_s", "views", "creator_median_views",
        "views_vs_creator_median", "views_pct_within_creator", "likes_per_view", "shares_per_view",
        "saves_per_view", "comments_per_view", "video_key")

app = modal.App("vjev-tiktok")
image = image.add_local_python_source("ads_jev")


def _env() -> dict[str, str]:
    env = pathlib.Path.home() / "retina" / ".env"
    vals = {}
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() in R2_KEYS:
                vals[k.strip()] = v.strip().strip('"').strip("'")
    return {k: os.environ.get(k) or vals.get(k, "") for k in R2_KEYS}


def tiktok_questions() -> dict[str, dict]:
    """The ad questions, worded for any short video. No product question: most posts sell nothing."""
    g = copy.deepcopy(questions())
    q = g["moment"]["questions"]
    q["format"]["instructions"] = "What format is this video?"
    del q["product_moment"]
    return g


def sample(creators: int, per: int, seed: int = 0) -> None:
    """Random usable English creators with enough video posts, then random posts from each."""
    posts = [json.loads(x) for x in (DATASET / "posts.jsonl").read_text().split("\n") if x]
    lines = (DATASET / "creators.jsonl").read_text().split("\n")
    ok = {c["handle"] for c in (json.loads(x) for x in lines if x)
          if c.get("usable") and c.get("english_share", 0) >= 0.5}
    by: dict[str, list[dict]] = {}
    for p in posts:
        if p["creator"] in ok and p.get("video_key") and p.get("views_pct_within_creator") is not None:
            by.setdefault(p["creator"], []).append(p)
    rng = random.Random(seed)
    pool = sorted(c for c, ps in by.items() if len(ps) >= per)
    chosen = rng.sample(pool, min(creators, len(pool)))
    rows = [{k: p.get(k) for k in KEEP} for c in chosen for p in rng.sample(by[c], per)]
    rng.shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} posts from {len(chosen)} creators ({len(pool)} eligible) -> {OUT / 'sample.jsonl'}")


@app.function(image=image, volumes={"/data": data}, cpu=1, timeout=1800, max_containers=20,
              secrets=[modal.Secret.from_dict(_env())])
def download(keys: list[str]) -> dict:
    import boto3

    s3 = boto3.client("s3", endpoint_url=f"https://{os.environ['CLOUDFLARE_ACCOUNT_ID']}.r2.cloudflarestorage.com",
                      aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                      aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto")
    out = pathlib.Path(VIDEOS)
    out.mkdir(parents=True, exist_ok=True)
    ok = failed = 0
    for key in keys:
        dst = out / pathlib.Path(key).name
        if dst.exists():
            ok += 1
            continue
        try:
            s3.download_file("naomi", key, str(dst))
            ok += 1
        except Exception:  # noqa: BLE001 - counted, one missing video skips one post
            failed += 1
    data.commit()
    return {"ok": ok, "failed": failed}


@app.function(image=image, gpu="H200", volumes={"/data": data, "/hf": hf}, timeout=4 * 3600,
              memory=65536, cpu=8)
def score(paths: list[str]) -> list[dict]:
    return run_score(paths, tiktok_questions())


@app.local_entrypoint()
def main(what: str = "score", limit: int = 0, shards: int = 2):
    rows = [json.loads(x) for x in (OUT / "sample.jsonl").read_text().splitlines()]
    rows = rows[:limit] if limit else rows
    if what == "download":
        tot = {"ok": 0, "failed": 0}
        for r in download.map([[x["video_key"] for x in rows[i::20]] for i in range(20)]):
            tot = {k: tot[k] + r[k] for k in tot}
        print(tot)
        return
    paths = [f"{VIDEOS}/{r['id']}.mp4" for r in rows]
    out = OUT / ("jev.jsonl" if not limit else f"jev_smoke{limit}.jsonl")
    res = [r for part in score.map([paths[i::shards] for i in range(shards)]) for r in part]
    out.write_text("".join(json.dumps(r) + "\n" for r in res))
    good = [r for r in res if "res" in r]
    print(f"{len(good)}/{len(res)} scored, mean {sum(r['s'] for r in good) / max(1, len(good)):.2f}"
          f" s/post, mean {sum(r['tokens'] for r in good) / max(1, len(good)):.0f} tokens -> {out}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["sample"]:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--creators", type=int, default=120)
        ap.add_argument("--per", type=int, default=25)
        a = ap.parse_args()
        sample(a.creators, a.per)
