"""Post images for the ads study, in the Retina home-page style (../retina/web/src/components/home).

    uv run python scripts/ads_assets.py   # -> results/ads/assets/*.png (3200 x 1800)

Numbers come from results/ads/summary.json and jev.jsonl, so rerun after scripts/ads_analyse.py.
Rendered with headless Chrome; fonts load from Google Fonts.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
ADS = ROOT / "results" / "ads"
OUT = ADS / "assets"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W, H = 1600, 900

# Ads shown on the cover: (ad id, window dot colour). Each was checked by eye, and Video Jev
# agrees with Gemini on its format and face. Frames in assets/src were taken with
# `ffmpeg -ss T -frames:v 1 -vf scale=540:-2` at T = 0.5, 1.2, 1.5 and 2.6 s.
COVER = [("4315349912060032", "pink"), ("988312367635955", "green"),
         ("1195154509463212", "gold"), ("1513599770530504", "lilac")]
DOTS = {"pink": "#ff6183", "green": "#38f261", "gold": "#ffb835", "lilac": "#9e94c8"}
FORMAT_LABEL = {"ugc": "UGC, talking to camera", "demo": "Product demo", "animation": "Animation",
                "cinematic": "Cinematic", "skit": "Skit", "text": "Text on background",
                "testimonial": "Testimonial"}

CSS = """
:root{--canvas:#f7f4ef;--ink:#28292a;--night:#140206;--pink:#ff6183;--soft:#ffb4c5;
--green:#38f261;--gold:#ffb835;--lilac:#9e94c8;--tan:#c9bdaa}
*{box-sizing:border-box;margin:0}
html,body{width:1600px;height:900px;overflow:hidden}
body{background:var(--canvas);color:var(--ink);font-family:Inter,"Helvetica Neue",Arial,sans-serif;
position:relative;-webkit-font-smoothing:antialiased}
body::after{content:"";position:absolute;inset:0;pointer-events:none;opacity:.09;
mix-blend-mode:multiply;background:url(src/grain.png);background-size:374px 194px;z-index:50}
.display{font-family:"Bricolage Grotesque","Helvetica Neue",Arial,sans-serif;font-weight:400;
letter-spacing:-.035em;line-height:.98;font-optical-sizing:auto}
.display em{font-style:normal;padding:0 .06em;
background-image:linear-gradient(transparent 58%,var(--soft) 58%,var(--soft) 90%,transparent 90%)}
.raster{font-family:"Pixelify Sans",monospace;text-transform:uppercase;letter-spacing:.08rem;line-height:1}
.win{border:1.5px solid var(--night);background:#fff;box-shadow:6px 6px 0 0 var(--night);
display:flex;flex-direction:column}
.bar{display:flex;align-items:center;gap:7px;border-bottom:1.5px solid var(--night);padding:5px 7px}
.dot{width:12px;height:12px;flex:none}
.bar p{font-size:13px;flex:none}
.lines{flex:1;height:12px;display:flex;flex-direction:column;justify-content:space-between;padding:1px 0}
.lines span{display:block;height:1px;background:var(--night)}
.min{width:16px;height:16px;border:1.5px solid var(--night);flex:none}
.foot{position:absolute;left:72px;right:72px;bottom:44px;display:flex;justify-content:space-between;
align-items:center;z-index:5}
.foot img{height:26px}
.foot .raster{font-size:15px}
.tex{position:relative;overflow:hidden}
.tex::after{content:"";position:absolute;inset:0;background:url(src/bayer-dots.png);
background-size:4px 4px;image-rendering:pixelated;mix-blend-mode:multiply;opacity:.18}
.num{font-variant-numeric:tabular-nums}
"""
FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:'
         'opsz,wdth,wght@12..96,75..100,400;12..96,75..100,600&family=Inter:wght@400;500;600&'
         'family=Pixelify+Sans:wght@400;500&display=swap">')


def win(title: str, dot: str, body: str, style: str = "") -> str:
    lines = "".join("<span></span>" for _ in range(6))
    return (f'<div class="win" style="{style}"><div class="bar"><span class="dot" '
            f'style="background:{DOTS[dot]}"></span><p class="raster">{title}</p>'
            f'<div class="lines">{lines}</div><span class="min"></span></div>{body}</div>')


def page(body: str) -> str:
    foot = ('<div class="foot"><img src="src/retina-wordmark.svg" alt="retina">'
            '<span class="raster">Video Jev · retina.dev/coeus</span></div>')
    return f"<!doctype html><meta charset=utf-8>{FONTS}<style>{CSS}</style><body>{body}{foot}</body>"


def hbar(label: str, value: float, scale: float, text: str, color: str = "var(--pink)",
         width: int = 170, mark: float | None = None) -> str:
    m = (f'<span style="position:absolute;left:{mark / scale * 100:.1f}%;top:-5px;bottom:-5px;'
         f'width:2px;background:var(--night)"></span>') if mark is not None else ""
    return (f'<div style="display:grid;grid-template-columns:{width}px 1fr 92px;gap:16px;'
            f'align-items:center;font-size:21px"><span>{label}</span>'
            f'<div style="position:relative;height:22px;border:1.5px solid var(--night);background:#fff">'
            f'<div style="height:100%;width:{min(value / scale, 1) * 100:.1f}%;background:{color}">'
            f'</div>{m}</div><span class="num" style="text-align:right">{text}</span></div>')


def load_jev() -> dict[str, dict]:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import ads_analyse

    rows = ads_analyse.load("jev.jsonl")
    out = {}
    for r in rows:
        if "res" in r:
            ad_id = pathlib.Path(r["path"]).stem
            out[ad_id] = {"res": r["res"], **ads_analyse.features(r["res"])}
    return out


def cover(s: dict, jev: dict, meta: dict) -> str:
    cards = []
    offsets = [0, 46, 12, 58]
    for (ad_id, dot), dy in zip(COVER, offsets, strict=True):
        j, m = jev[ad_id], meta[ad_id]
        fmt = j["res"]["format"]["answers"]
        p_fmt = max(fmt.values())
        face = j["res"]["face_open"]["answers"]["yes, a face"]
        p_ad = j["p_ad"]
        rows = [("Format", FORMAT_LABEL[j["format"]], p_fmt),
                ("Face in 1st 3 s", "yes" if face > 0.5 else "no", max(face, 1 - face)),
                ("Is it an ad", "yes" if p_ad > 0.5 else "no", max(p_ad, 1 - p_ad))]
        readout = "".join(
            f'<div style="display:flex;flex-direction:column;gap:4px;padding:8px 10px;'
            f'border-top:1.5px solid var(--night)"><span class="raster" style="font-size:11px;'
            f'color:#6b6560">{k}</span><div style="display:flex;justify-content:space-between;'
            f'font-size:15px;font-weight:500"><span>{v}</span><span class="num">{p:.0%}</span></div>'
            f'<div style="height:6px;background:#eae5de"><div style="height:100%;width:{p * 100:.0f}%;'
            f'background:{DOTS[dot]}"></div></div></div>' for k, v, p in rows)
        body = (f'<div class="tex" style="height:300px"><img src="src/{ad_id}.jpg" style="width:100%;'
                f'height:100%;object-fit:cover;display:block"></div>{readout}')
        cards.append(win(m["brand"], dot, body, f"width:208px;margin-top:{dy}px"))
    return page(f"""
<div style="position:absolute;left:72px;top:96px;width:560px">
 <p class="raster" style="font-size:16px;margin-bottom:28px">{s['n_ads']} Meta video ads · {s['n_brands']} AI brands</p>
 <h1 class="display" style="font-size:96px">We <em>watched</em> {s['n_ads']} ads. Not their captions.</h1>
 <p style="font-size:24px;line-height:1.35;margin-top:30px;max-width:500px">Video Jev reads the frames and the sound of every ad, and gives a probability for every answer.</p>
 <p class="raster" style="font-size:15px;margin-top:30px;color:#6b6560">About 1 s per ad on one GPU · about $1 for all {s['n_ads']}</p>
</div>
<div style="position:absolute;right:72px;top:92px;display:flex;gap:22px;align-items:flex-start">{''.join(cards)}</div>
""")


def brand(s: dict) -> str:
    fmt = [r for r in s["by_format"] if r["n"] >= 30]
    fmt.sort(key=lambda r: -r["survived"])
    raw = "".join(hbar(FORMAT_LABEL[r["group"]].split(",")[0], r["survived"], 0.9,
                       f"{r['survived']:.0%}", width=150) for r in fmt)
    brands = sorted(s["by_brand"], key=lambda r: -r["survived"])
    top = [b for b in brands if b["survived"] > 0][:6]
    zero = [b["brand"] for b in brands if b["survived"] == 0]
    bb = "".join(hbar(b["brand"], b["survived"], 0.9, f"{b['survived']:.0%}", "var(--green)", 150)
                 for b in top)
    return page(f"""
<div style="position:absolute;left:72px;top:96px;width:520px">
 <p class="raster" style="font-size:16px;margin-bottom:28px">Which ads stay live for 60 days?</p>
 <h1 class="display" style="font-size:84px">Format tables mostly measure <em>the brand</em>.</h1>
 <p style="font-size:23px;line-height:1.38;margin-top:30px">Animation looks 2.5x better than UGC. But {len(zero)} of {s['n_brands']} brands kept no ad for 60 days, whatever the format. Zapier kept {next(b['survived'] for b in brands if b['brand'] == 'Zapier'):.0%}.</p>
</div>
<div style="position:absolute;right:72px;top:92px;width:860px;display:flex;flex-direction:column;gap:30px">
 {win("By format", "pink", f'<div style="padding:22px 24px;display:flex;flex-direction:column;gap:14px">{raw}</div>')}
 {win("By brand", "green", f'<div style="padding:22px 24px;display:flex;flex-direction:column;gap:14px">{bb}<p style="font-size:18px;line-height:1.4;margin-top:4px"><b>0%:</b> {", ".join(zero)}</p></div>')}
</div>
""")


def face(s: dict) -> str:
    rows = {r["group"]: r for r in s["by_face_open"]}
    yes, no = rows[True], rows[False]
    return page(f"""
<div style="position:absolute;left:72px;top:96px;width:640px">
 <p class="raster" style="font-size:16px;margin-bottom:28px">Within the same brand</p>
 <h1 class="display" style="font-size:84px">Ads that open <em>without a face</em> stay live longer.</h1>
 <p style="font-size:23px;line-height:1.38;margin-top:30px">We compared each ad only with its own brand's other ads. Most format gaps vanish. This one holds.</p>
 <p class="raster" style="font-size:15px;margin-top:28px;color:#6b6560">p = 0.01 · 500 within-brand shuffles · {s['n_ads']} ads</p>
</div>
<div style="position:absolute;right:72px;top:110px;width:720px;display:flex;flex-direction:column;gap:30px">
 {win("No face in first 3 s", "green", f'<div style="padding:26px 30px;display:flex;align-items:baseline;gap:22px"><span class="display num" style="font-size:150px">+{no["lift_vs_brand"] * 100:.1f}</span><span style="font-size:24px;line-height:1.3">points more likely to run 60 days than its brand average<br><span style="color:#6b6560">{no["n"]} ads</span></span></div>')}
 {win("Face in first 3 s", "pink", f'<div style="padding:26px 30px;display:flex;align-items:baseline;gap:22px"><span class="display num" style="font-size:150px">{yes["lift_vs_brand"] * 100:.1f}</span><span style="font-size:24px;line-height:1.3">points against its brand average<br><span style="color:#6b6560">{yes["n"]} ads</span></span></div>')}
</div>
""")


def trust(s: dict) -> str:
    g = s["gemini_agreement"]
    items = [("Face in first 3 s", "face_open"), ("Music", "music"), ("Speech", "speech"),
             ("Format", "format"), ("Hook type", "hook")]
    bars = "".join(hbar(lab, g[k]["agree"], 1.0, f"{g[k]['agree']:.0%}",
                        "var(--green)" if g[k]["agree"] >= 0.7 else "var(--gold)", 220,
                        mark=g[k]["gemini_majority"]) for lab, k in items)
    return page(f"""
<div style="position:absolute;left:72px;top:96px;width:560px">
 <p class="raster" style="font-size:16px;margin-bottom:28px">Is it right?</p>
 <h1 class="display" style="font-size:84px">It knows <em>an ad</em> when it sees one.</h1>
 <p style="font-size:23px;line-height:1.38;margin-top:30px">AUC {s['is_ad_auc_vs_funqa']} against 300 clips that are not ads. On {g['format']['n']} ads it mostly agrees with Gemini 2.5 Flash. Hook strength is still weak: we train that next.</p>
</div>
<div style="position:absolute;right:72px;top:150px;width:820px">
 {win("Agreement with Gemini, 199 ads", "lilac", f'<div style="padding:26px 28px;display:flex;flex-direction:column;gap:18px">{bars}<p style="font-size:17px;color:#6b6560;margin-top:6px">Black line: Gemini\'s most common answer alone. None of these questions were trained.</p></div>')}
</div>
""")


def cost() -> str:
    rows = [("Text Jev", "~50 tokens of ad copy", "$0.00006", "var(--tan)", 50),
            ("Video Jev", "~6,700 tokens of frames + audio", "$0.0013", "var(--pink)", 6700),
            ("Gemini 2.5 Flash", "~10,700 tokens", "$0.004", "var(--lilac)", 10700)]
    body = "".join(
        f'<div style="display:flex;flex-direction:column;gap:8px"><div style="display:flex;'
        f'justify-content:space-between;font-size:22px"><b style="font-weight:600">{n}</b>'
        f'<span class="num">{c} per ad</span></div><div style="height:26px;border:1.5px solid var(--night);'
        f'background:#fff"><div style="height:100%;width:{max(t / 10700, 0.006) * 100:.1f}%;'
        f'background:{col}"></div></div><span style="font-size:17px;color:#6b6560">{d}</span></div>'
        for n, d, c, col, t in rows)
    return page(f"""
<div style="position:absolute;left:72px;top:96px;width:580px">
 <p class="raster" style="font-size:16px;margin-bottom:28px">Why does watching cost more?</p>
 <h1 class="display" style="font-size:84px">A caption is 50 tokens. <em>The ad</em> is 6,700.</h1>
 <p style="font-size:23px;line-height:1.38;margin-top:30px">Video Jev still costs a third of having Gemini watch the ad first. Batching should bring it close to text prices.</p>
</div>
<div style="position:absolute;right:72px;top:170px;width:800px">
 {win("Input per ad", "gold", f'<div style="padding:28px 30px;display:flex;flex-direction:column;gap:26px">{body}</div>')}
</div>
""")


def main() -> None:
    s = json.loads((ADS / "summary.json").read_text())
    meta = {json.loads(x)["id"]: json.loads(x) for x in (ADS / "ads.jsonl").read_text().splitlines()}
    jev = load_jev()
    pages = {"1_cover": cover(s, jev, meta), "2_brand": brand(s), "3_face": face(s),
             "4_trust": trust(s), "5_cost": cost()}
    for name, html in pages.items():
        src = OUT / f"{name}.html"
        src.write_text(html)
        subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", f"--window-size={W},{H}",
                        "--force-device-scale-factor=2", "--virtual-time-budget=8000",
                        f"--screenshot={OUT / (name + '.png')}", src.as_uri()],
                       check=True, capture_output=True)
        print(OUT / f"{name}.png")


if __name__ == "__main__":
    main()
