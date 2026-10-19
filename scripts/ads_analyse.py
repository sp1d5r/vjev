"""Join Video Jev's answers with ad survival and the Gemini reference labels.

    uv run python scripts/ads_analyse.py   # prints tables, writes results/ads/summary.json

"Lift" compares an ad with the other ads of the same brand: the mean of (survived - brand
survival rate). It removes the brand effect (some brands keep every ad, some rotate weekly).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ads_questions import AD_FORMATS, HOOKS

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "results" / "ads"


def load(name: str) -> list[dict]:
    p = D / name
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def auc(pos: list[float], neg: list[float]) -> float:
    pairs = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return pairs / (len(pos) * len(neg))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    p = k / n
    c = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    return (round(m - c, 3), round(m + c, 3))


KEY = {v: k for k, v in {**AD_FORMATS, **HOOKS}.items()}  # answer text -> short key


def top(ans: dict) -> str:
    return max(ans, key=ans.get)


def features(res: dict) -> dict:
    yes = lambda k: res[k]["answers"][next(iter(res[k]["answers"]))]
    return {
        "p_ad": yes("is_ad"),
        "format": KEY[top(res["format"]["answers"])],
        "hook": KEY[top(res["hook"]["answers"])],
        "hook_strength": res["hook_strength"]["expected"],
        "face_open": yes("face_open") > 0.5, "speech": yes("speech") > 0.5,
        "music": yes("music") > 0.5, "on_screen_text": yes("on_screen_text") > 0.5,
        "p_ai": res["ai_generated"]["answers"]["AI-generated"],
        "product_s": res["product_moment"]["span"]["start_s"],
    }


def table(ads: list[dict], key, brand_rate: dict) -> list[dict]:
    groups = defaultdict(list)
    for a in ads:
        groups[key(a)].append(a)
    rows = []
    for g, items in groups.items():
        k = sum(a["survived"] for a in items)
        lift = sum(a["survived"] - brand_rate[a["brand"]] for a in items) / len(items)
        rows.append({"group": g, "n": len(items), "share": round(len(items) / len(ads), 3),
                     "survived": round(k / len(items), 3), "ci95": wilson(k, len(items)),
                     "lift_vs_brand": round(lift, 3)})
    return sorted(rows, key=lambda r: -r["n"])


def bucket(s: float) -> str:
    return "0-2 s" if s < 2 else "2-6 s" if s < 6 else "6-15 s" if s < 15 else "15 s+"


def main() -> None:
    meta = {a["id"]: a for a in load("ads.jsonl")}
    jev = {pathlib.Path(r["path"]).stem: r for r in load("jev.jsonl") if "res" in r}
    ads = [{**meta[i], **features(r["res"])} for i, r in jev.items() if i in meta]
    neg = [features(r["res"]) for r in load("jev_negatives.jsonl") if "res" in r]
    by_brand = defaultdict(list)
    for a in ads:
        by_brand[a["brand"]].append(a["survived"])
    brand_rate = {b: sum(v) / len(v) for b, v in by_brand.items()}
    mixed = [a for a in ads if 0 < brand_rate[a["brand"]] < 1]  # brands with both outcomes
    out = {
        "n_ads": len(ads),
        "n_ads_mixed_brands": len(mixed),
        "mixed_brands": sorted({a["brand"] for a in mixed}), "n_brands": len(by_brand),
        "survival_rate": round(sum(a["survived"] for a in ads) / len(ads), 3),
        "is_ad_auc_vs_funqa": round(auc([a["p_ad"] for a in ads], [n["p_ad"] for n in neg]), 3)
        if neg else None,
        "p_ad_mean": {"ads": round(sum(a["p_ad"] for a in ads) / len(ads), 3),
                      "funqa": round(sum(n["p_ad"] for n in neg) / max(1, len(neg)), 3)},
        "hook_strength_auc_for_survival": round(auc(
            [a["hook_strength"] for a in ads if a["survived"]],
            [a["hook_strength"] for a in ads if not a["survived"]]), 3),
        "hook_strength_auc_within_brand": within_auc(ads, "hook_strength"),
        "p_ai_auc_within_brand": within_auc(ads, "p_ai"),
        "product_s_auc_within_brand": within_auc(ads, "product_s"),
        "mixed_by_format": table(mixed, lambda a: a["format"], brand_rate),
        "mixed_by_hook": table(mixed, lambda a: a["hook"], brand_rate),
        "mixed_by_product_time": table(mixed, lambda a: bucket(a["product_s"]), brand_rate),
        "by_format": table(ads, lambda a: a["format"], brand_rate),
        "by_hook": table(ads, lambda a: a["hook"], brand_rate),
        "by_product_time": table(ads, lambda a: bucket(a["product_s"]), brand_rate),
        "by_face_open": table(ads, lambda a: a["face_open"], brand_rate),
        "by_speech": table(ads, lambda a: a["speech"], brand_rate),
        "by_music": table(ads, lambda a: a["music"], brand_rate),
        "by_text": table(ads, lambda a: a["on_screen_text"], brand_rate),
        "by_ai": table(ads, lambda a: a["p_ai"] > 0.5, brand_rate),
        "by_brand": sorted(({"brand": b, "n": len(v), "survived": round(sum(v) / len(v), 3)}
                            for b, v in by_brand.items()), key=lambda r: -r["n"]),
    }
    gem = {r["id"]: r["label"] for r in load("gemini.jsonl") if "label" in r}
    if gem:
        both = [(a, gem[a["id"]]) for a in ads if a["id"] in gem]
        agree = {}
        for k in ("format", "hook", "face_open", "speech", "music", "on_screen_text"):
            pairs = [(a[k], g.get(k)) for a, g in both if g.get(k) is not None]
            agree[k] = {"n": len(pairs), "agree": round(sum(x == y for x, y in pairs) / len(pairs), 3),
                        "gemini_majority": round(max(
                            [y for _, y in pairs].count(v) for v in {y for _, y in pairs}) / len(pairs), 3)}
        ai = [(a["p_ai"], bool(g.get("ai_generated"))) for a, g in both]
        if any(y for _, y in ai) and not all(y for _, y in ai):
            agree["ai_generated_auc"] = round(auc([p for p, y in ai if y], [p for p, y in ai if not y]), 3)
        hs = [(a["hook_strength"], g.get("hook_strength")) for a, g in both if g.get("hook_strength")]
        agree["hook_strength_spearman"] = round(spearman(*zip(*hs, strict=True)), 3) if hs else None
        pt = [(a["product_s"], g.get("product_first_s")) for a, g in both
              if isinstance(g.get("product_first_s"), (int, float))]
        agree["product_time_within_2s"] = round(
            sum(abs(x - y) <= 2 for x, y in pt) / len(pt), 3) if pt else None
        agree["product_time_spearman"] = round(spearman(*zip(*pt, strict=True)), 3) if pt else None
        confusion = defaultdict(int)
        for a, g in both:
            confusion[f"{a['format']} | {g.get('format')}"] += 1
        agree["format_confusion_jev_vs_gemini"] = dict(sorted(confusion.items(), key=lambda kv: -kv[1]))
        out["gemini_agreement"] = agree
    (D / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def within_auc(ads: list[dict], key: str) -> float:
    """AUC for survival from one feature, over pairs of ads from the same brand only."""
    num = den = 0.0
    by = defaultdict(list)
    for a in ads:
        by[a["brand"]].append(a)
    for items in by.values():
        pos = [a[key] for a in items if a["survived"]]
        neg = [a[key] for a in items if not a["survived"]]
        num += sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        den += len(pos) * len(neg)
    return round(num / den, 3) if den else float("nan")


def spearman(x, y) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(list(x)), ranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else float("nan")


if __name__ == "__main__":
    main()
