"""Join Video Jev's answers on TikTok posts with each post's views percentile within its creator.

    uv run python scripts/tiktok_analyse.py   # prints and writes results/tiktok/summary.json

The target, views_pct_within_creator (0 to 1), already removes the creator: a post at 0.8 beat
80% of that creator's other posts. A feature with no link to views averages 0.5 in every group.
p-values shuffle the target within each creator.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ads_analyse import KEY, spearman, top

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "results" / "tiktok"
SHUFFLES = 1000


def features(res: dict) -> dict:
    yes = lambda k: res[k]["answers"][next(iter(res[k]["answers"]))]
    return {"hook_strength": res["hook_strength"]["expected"], "p_ad": yes("is_ad"),
            "face_open": yes("face_open") > 0.5, "speech": yes("speech") > 0.5,
            "music": yes("music") > 0.5, "on_screen_text": yes("on_screen_text") > 0.5,
            "p_ai": res["ai_generated"]["answers"]["AI-generated"],
            "format": KEY[top(res["format"]["answers"])], "hook": KEY[top(res["hook"]["answers"])]}


def within_rho(posts: list[dict], key: str, y: str = "pct") -> float:
    """Mean over creators of Spearman(feature, target), weighted by post count."""
    by = defaultdict(list)
    for p in posts:
        by[p["creator"]].append(p)
    num = den = 0.0
    for ps in by.values():
        xs = [float(p[key]) for p in ps]
        if len(ps) < 5 or len(set(xs)) < 2:
            continue
        r = spearman(xs, [p[y] for p in ps])
        if not math.isnan(r):
            num += r * len(ps)
            den += len(ps)
    return num / den if den else float("nan")


def shuffled(posts: list[dict], rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for p in posts:
        by[p["creator"]].append(p)
    out = []
    for ps in by.values():
        ys = [p["pct"] for p in ps]
        rng.shuffle(ys)
        out += [{**p, "pct": y} for p, y in zip(ps, ys, strict=True)]
    return out


def test(posts: list[dict], key: str) -> dict:
    rng = random.Random(0)
    obs = within_rho(posts, key)
    null = [within_rho(shuffled(posts, rng), key) for _ in range(SHUFFLES)]
    p = (1 + sum(abs(n) >= abs(obs) for n in null)) / (1 + SHUFFLES)
    return {"rho_within_creator": round(obs, 4), "p": round(p, 4)}


def groups(posts: list[dict], key: str) -> list[dict]:
    g = defaultdict(list)
    for p in posts:
        g[p[key]].append(p["pct"])
    return sorted(({"group": k, "n": len(v), "share": round(len(v) / len(posts), 3),
                    "mean_pct": round(sum(v) / len(v), 3)} for k, v in g.items()), key=lambda r: -r["n"])


def quartiles(posts: list[dict], key: str) -> dict:
    """Within each creator, split posts into top and bottom quarter by the feature; mean pct of each."""
    by = defaultdict(list)
    for p in posts:
        by[p["creator"]].append(p)
    hi, lo = [], []
    for ps in by.values():
        ps = sorted(ps, key=lambda p: p[key])
        q = len(ps) // 4
        if q:
            lo += [p["pct"] for p in ps[:q]]
            hi += [p["pct"] for p in ps[-q:]]
    return {"top_quarter_mean_pct": round(sum(hi) / len(hi), 3),
            "bottom_quarter_mean_pct": round(sum(lo) / len(lo), 3), "n_each": len(hi)}


def main() -> None:
    meta = {json.loads(x)["id"]: json.loads(x) for x in (D / "sample.jsonl").read_text().splitlines()}
    posts = []
    for line in (D / "jev.jsonl").read_text().splitlines():
        r = json.loads(line)
        pid = pathlib.Path(r["path"]).stem
        if "res" in r and pid in meta:
            m = meta[pid]
            posts.append({**features(r["res"]), "creator": m["creator"], "niche": m["niche"],
                          "pct": m["views_pct_within_creator"], "duration_s": m["duration_s"] or 0,
                          "views_vs_median": m["views_vs_creator_median"]})
    nums = ["hook_strength", "p_ai", "p_ad", "duration_s", "face_open", "speech", "music", "on_screen_text"]
    out = {
        "n_posts": len(posts), "n_creators": len({p["creator"] for p in posts}),
        "within_creator": {k: test(posts, k) for k in nums},
        "hook_strength_vs_duration_rho": round(within_rho(
            [{**p, "pct": p["duration_s"]} for p in posts], "hook_strength"), 4),
        "hook_strength_quartiles": quartiles(posts, "hook_strength"),
        "by_format": groups(posts, "format"), "by_hook": groups(posts, "hook"),
        "by_face_open": groups(posts, "face_open"),
    }
    # Per niche: is the hook link everywhere, or one niche?
    by_niche = defaultdict(list)
    for p in posts:
        by_niche[p["niche"]].append(p)
    out["hook_strength_by_niche"] = sorted(
        ({"niche": n, "n": len(ps), "rho": round(within_rho(ps, "hook_strength"), 3)}
         for n, ps in by_niche.items() if len(ps) >= 50), key=lambda r: -r["rho"])
    (D / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
