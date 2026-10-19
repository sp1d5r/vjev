"""Scrape video ads from AI companies off the Meta Ad Library with Apify, then index them.

    APIFY_TOKEN=... uv run python scripts/ads_scrape.py scrape --per-page 70
    uv run python scripts/ads_scrape.py index

Survival label: an ad "survived" if it ran 60 days or more. Only ads that started at least
60 days before the scrape are kept, so every ad had the chance to reach 60 days.
The raw dump holds signed video URLs that expire in a few days; download them soon.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import re
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "ads"
RAW = OUT / "raw" / "ads.json"
ACTOR = "apify~facebook-ads-scraper"  # about $0.0058 per ad on the free tier price

# Advertiser pages, found by keyword search on the Ad Library (results/ads/raw/pages.json).
PAGES = {
    "ChatGPT": "616148004918000", "OpenAI": "434609730060978", "Claude": "989603317562933",
    "Cursor": "714727505056676", "ElevenLabs": "108361132071329", "Genspark": "601289203057574",
    "Grammarly": "139729956046003", "Hedra": "355826204279625", "Lovable": "162811713767410",
    "Manus": "779464311926422", "Notion": "825120160874613", "OpusClip": "118131587941629",
    "Otter.ai": "457901634669659", "Replit": "918361448197040", "Runway": "1369755289823565",
    "Speechify": "248986568895243", "Suno": "260207597182199", "Synthesia": "281905935908629",
    "Zapier": "309796912374932", "CapCut": "100742038248287", "Luma AI": "128208393698608",
    "Kimi AI": "988554371007134",
}
START_MIN, START_MAX = "2026-04-01", "2026-08-19"  # 2 to 6.5 months before the scrape
SURVIVE_DAYS = 60


def page_url(page_id: str) -> str:
    return ("https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=ALL"
            f"&media_type=video&search_type=page&view_all_page_id={page_id}")


def scrape(per_page: int) -> None:
    body = json.dumps({"startUrls": [{"url": page_url(p)} for p in PAGES.values()],
                       "resultsLimit": per_page,
                       # Newest first among ads running by START_MAX: ads that started
                       # near START_MAX come first. The Ad Library's own start_date URL filter
                       # means "running in the range", not "started in it".
                       "sorting": "relevancy_monthly_grouped",
                       "onlyAdsNewerThan": START_MIN, "onlyAdsOlderThan": START_MAX}).encode()
    url = (f"https://api.apify.com/v2/acts/{ACTOR}/run-sync-get-dataset-items"
           f"?token={os.environ['APIFY_TOKEN']}&timeout=3000")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    items = json.load(urllib.request.urlopen(req, timeout=3100))
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(json.dumps(items))
    print(len(items), "ads saved to", RAW)


def _video(snap: dict) -> str | None:
    for v in (snap.get("videos") or []) + (snap.get("cards") or []):
        url = v.get("videoHdUrl") or v.get("videoSdUrl")
        if url:
            return url
    return None


def _asset(url: str) -> str:
    """Meta's id for the video file, so the same creative in many ads counts once."""
    m = re.search(r'"xpv_asset_id":(\d+)', _efg(url))
    return m.group(1) if m else url.split("?")[0]


def _efg(url: str) -> str:
    import base64
    import urllib.parse

    efg = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("efg", [""])[0]
    try:
        return base64.b64decode(efg + "==").decode("utf8", "replace")
    except ValueError:
        return ""


def index() -> None:
    items = json.loads(RAW.read_text())
    names = {v: k for k, v in PAGES.items()}
    scraped = max(dt.date.fromisoformat(x["endDateFormatted"][:10]) for x in items)
    cutoff = scraped - dt.timedelta(days=SURVIVE_DAYS)
    rows, seen = [], set()
    for x in items:
        url = _video(x["snapshot"])
        start = dt.date.fromisoformat(x["startDateFormatted"][:10])
        end = dt.date.fromisoformat(x["endDateFormatted"][:10])
        if not url or x["pageID"] not in names or start > cutoff:
            continue
        asset = _asset(url)
        if asset in seen:
            continue
        seen.add(asset)
        days = (end - start).days
        snap = x["snapshot"]
        text = snap.get("body", {}).get("text") if isinstance(snap.get("body"), dict) else None
        text = text or next((c.get("body") for c in snap.get("cards") or [] if c.get("body")), "")
        rows.append({"id": x["adArchiveID"], "brand": names[x["pageID"]], "start": str(start),
                     "end": str(end), "days": days, "active": x["isActive"],
                     "survived": days >= SURVIVE_DAYS, "asset": asset, "text": text,
                     "cta": snap.get("ctaText"), "url": url})
    (OUT / "ads.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(items)} scraped, {len(rows)} unique video ads started by {cutoff}, "
          f"{sum(r['survived'] for r in rows)} ran {SURVIVE_DAYS}+ days")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["scrape", "index"])
    ap.add_argument("--per-page", type=int, default=70)
    a = ap.parse_args()
    scrape(a.per_page) if a.what == "scrape" else index()
