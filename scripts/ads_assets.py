"""Animated post videos for the ads study, in the Retina home-page style (../retina/web/src/components/home).

    uv run --with playwright python scripts/ads_assets.py                 # -> results/ads/assets/*.mp4
    uv run --with playwright python scripts/ads_assets.py --gallery F.html  # also all slides, live, one file

Numbers come from results/ads/summary.json and jev.jsonl, so rerun after scripts/ads_analyse.py.
Each slide is HTML with one `render(root, t)` function, so a frame at time t is exact.
Playwright drives the installed Chrome, takes a screenshot per frame, and ffmpeg makes a 1920 x 1080 MP4.
Fonts load from Google Fonts.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import re
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
ADS = ROOT / "results" / "ads"
OUT = ADS / "assets"
W, H, SCALE, FPS = 1600, 900, 1.2, 30  # 1600 x 900 CSS px at 1.2 = 1920 x 1080
SEQ_FPS, SEQ_N = 8, 32  # cover frame strips: 4 s at 8 fps

# Ads shown on the cover: (ad id, window dot colour). Each was checked by eye, and Video Jev
# agrees with Gemini on its format and face. Strips in assets/src are the first 4 s of each ad:
# ffmpeg -t 4 -i ID.mp4 -vf "fps=8,crop='min(iw,ih*208/300)':'min(ih,iw*300/208)',scale=312:450,tile=1x32"
COVER = [("4315349912060032", "pink"), ("988312367635955", "green"),
         ("1195154509463212", "gold"), ("1513599770530504", "lilac")]
DOTS = {"pink": "#ff6183", "green": "#38f261", "gold": "#ffb835", "lilac": "#9e94c8"}
FORMAT_LABEL = {"ugc": "UGC, talking to camera", "demo": "Product demo", "animation": "Animation",
                "cinematic": "Cinematic", "skit": "Skit", "text": "Text on background",
                "testimonial": "Testimonial"}

CSS = """
.slide{--canvas:#f7f4ef;--ink:#28292a;--night:#140206;--pink:#ff6183;--soft:#ffb4c5;
--green:#38f261;--gold:#ffb835;--lilac:#9e94c8;--tan:#c9bdaa}
.slide,.slide *{box-sizing:border-box;margin:0}
.slide{width:1600px;height:900px;overflow:hidden;position:relative;background:var(--canvas);color:var(--ink);
font-family:Inter,"Helvetica Neue",Arial,sans-serif;font-size:16px;line-height:1.2;-webkit-font-smoothing:antialiased}
.slide::after{content:"";position:absolute;inset:0;pointer-events:none;opacity:.09;
mix-blend-mode:multiply;background:url(src/grain.png);background-size:374px 194px;z-index:50}
.slide .display{font-family:"Bricolage Grotesque","Helvetica Neue",Arial,sans-serif;font-weight:400;
letter-spacing:-.035em;line-height:.98;font-optical-sizing:auto}
.slide .display em{font-style:normal;padding:0 .06em;background-repeat:no-repeat;
background-image:linear-gradient(transparent 58%,var(--soft) 58%,var(--soft) 90%,transparent 90%)}
.slide .raster{font-family:"Pixelify Sans",monospace;text-transform:uppercase;letter-spacing:.08rem;line-height:1}
.slide .win{border:1.5px solid var(--night);background:#fff;box-shadow:6px 6px 0 0 var(--night);
display:flex;flex-direction:column}
.slide .bar{display:flex;align-items:center;gap:7px;border-bottom:1.5px solid var(--night);padding:5px 7px}
.slide .dot{width:12px;height:12px;flex:none}
.slide .bar p{font-size:13px;flex:none}
.slide .lines{flex:1;height:12px;display:flex;flex-direction:column;justify-content:space-between;padding:1px 0}
.slide .lines span{display:block;height:1px;background:var(--night)}
.slide .min{width:16px;height:16px;border:1.5px solid var(--night);flex:none}
.slide .foot{position:absolute;left:72px;right:72px;bottom:44px;display:flex;justify-content:space-between;
align-items:center;z-index:5}
.slide .foot img{height:26px}
.slide .foot .raster{font-size:15px}
.slide .tex{position:relative;overflow:hidden}
.slide .tex::after{content:"";position:absolute;inset:0;background:url(src/bayer-dots.png);
background-size:4px 4px;image-rendering:pixelated;mix-blend-mode:multiply;opacity:.18}
.slide .num{font-variant-numeric:tabular-nums}
"""
FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:'
         'opsz,wdth,wght@12..96,75..100,400;12..96,75..100,600&family=Inter:wght@400;500;600&'
         'family=Pixelify+Sans:wght@400;500&display=swap">')

# One frame of every slide is render(root, t). Markup holds the end state, so no script = still frame.
JS = """
function render(root,t){
 const E=x=>1-Math.pow(1-Math.max(0,Math.min(1,x)),3);
 const q=(s,f)=>root.querySelectorAll(s).forEach(f);
 const p=(e,k,d)=>E((t-Number(e.dataset[k]))/d);
 q('[data-in]',e=>{const v=p(e,'in',.6);e.style.opacity=v;e.style.transform=`translateY(${(1-v)*26}px)`});
 q('[data-pop]',e=>{const v=p(e,'pop',.45);e.style.opacity=Math.min(1,v*3);
  e.style.transform=`translate(${(1-v)*6}px,${(1-v)*6}px)`;e.style.boxShadow=`${v*6}px ${v*6}px 0 0 #140206`});
 q('[data-hl]',e=>{e.style.backgroundSize=`${p(e,'hl',.7)*100}% 100%`});
 q('[data-bar]',e=>{e.style.width=`${p(e,'bar',.9)*Number(e.dataset.w)}%`});
 q('[data-count]',e=>{const d=e.dataset,v=Number(d.to)*p(e,'count',.9);
  e.textContent=(d.pre||'')+v.toFixed(Number(d.dec||0))+(d.suf||'')});
 q('[data-seq]',e=>{const n=Number(e.dataset.seq),f=Math.floor(t*SEQ_FPS)%n;
  e.style.backgroundPositionY=`${f/(n-1)*100}%`});
}
if(!window.CAPTURE){const t0=performance.now();(function tick(){
 document.querySelectorAll('.slide').forEach(s=>render(s,((performance.now()-t0)/1000)%Number(s.dataset.dur)));
 requestAnimationFrame(tick)})()}
""".replace("SEQ_FPS", str(SEQ_FPS))


def count(value: float, t0: float, dec: int = 0, pre: str = "", suf: str = "") -> str:
    text = f"{pre}{value:.{dec}f}{suf}"
    return (f'<span class="num" data-count="{t0}" data-to="{value}" data-dec="{dec}" '
            f'data-pre="{pre}" data-suf="{suf}">{text}</span>')


def win(title: str, dot: str, body: str, style: str = "", t0: float = 0.6) -> str:
    lines = "".join("<span></span>" for _ in range(6))
    return (f'<div class="win" data-pop="{t0}" style="{style}"><div class="bar"><span class="dot" '
            f'style="background:{DOTS[dot]}"></span><p class="raster">{title}</p>'
            f'<div class="lines">{lines}</div><span class="min"></span></div>{body}</div>')


def slide(body: str, dur: float) -> str:
    foot = ('<div class="foot" data-in="0"><img src="src/retina-wordmark.svg" alt="retina">'
            '<span class="raster">Video Jev · retina.dev/coeus</span></div>')
    return f'<div class="slide" data-dur="{dur}">{body}{foot}</div>'


def intro(label: str, head: str, para: str, width: int, size: int = 84, note: str = "") -> str:
    """Left column: raster label, headline with a highlighter <em>, paragraph, optional note."""
    head = head.replace("<em>", '<em data-hl="0.9">')
    n = (f'<p class="raster" data-in="1.2" style="font-size:15px;margin-top:28px;color:#6b6560">'
         f'{note}</p>') if note else ""
    return (f'<div style="position:absolute;left:72px;top:96px;width:{width}px">'
            f'<p class="raster" data-in="0.1" style="font-size:16px;margin-bottom:28px">{label}</p>'
            f'<h1 class="display" data-in="0.3" style="font-size:{size}px">{head}</h1>'
            f'<p data-in="1.0" style="font-size:23px;line-height:1.38;margin-top:30px">{para}</p>{n}</div>')


def hbar(label: str, value: float, scale: float, text: str, t0: float, color: str = "var(--pink)",
         width: int = 170, mark: float | None = None) -> str:
    m = (f'<span style="position:absolute;left:{mark / scale * 100:.1f}%;top:-5px;bottom:-5px;'
         f'width:2px;background:var(--night)"></span>') if mark is not None else ""
    w = min(value / scale, 1) * 100
    return (f'<div style="display:grid;grid-template-columns:{width}px 1fr 92px;gap:16px;'
            f'align-items:center;font-size:21px"><span>{label}</span>'
            f'<div style="position:relative;height:22px;border:1.5px solid var(--night);background:#fff">'
            f'<div data-bar="{t0}" data-w="{w:.1f}" style="height:100%;width:{w:.1f}%;background:{color}">'
            f'</div>{m}</div><span style="text-align:right">{text}</span></div>')


def pct(v: float, t0: float) -> str:
    return count(round(v * 100), t0, suf="%")


def load_jev() -> dict[str, dict]:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import ads_analyse

    out = {}
    for r in ads_analyse.load("jev.jsonl"):
        if "res" in r:
            out[pathlib.Path(r["path"]).stem] = {"res": r["res"], **ads_analyse.features(r["res"])}
    return out


def cover(s: dict, jev: dict, meta: dict) -> str:
    cards = []
    offsets = [0, 46, 12, 58]
    for i, ((ad_id, dot), dy) in enumerate(zip(COVER, offsets, strict=True)):
        j, m = jev[ad_id], meta[ad_id]
        t0 = 0.7 + 0.18 * i
        face = j["res"]["face_open"]["answers"]["yes, a face"]
        p_ad = j["p_ad"]
        rows = [("Format", FORMAT_LABEL[j["format"]], max(j["res"]["format"]["answers"].values())),
                ("Face in 1st 3 s", "yes" if face > 0.5 else "no", max(face, 1 - face)),
                ("Is it an ad", "yes" if p_ad > 0.5 else "no", max(p_ad, 1 - p_ad))]
        readout = "".join(
            f'<div style="display:flex;flex-direction:column;gap:4px;padding:8px 10px;'
            f'border-top:1.5px solid var(--night)"><span class="raster" style="font-size:11px;'
            f'color:#6b6560">{k}</span><div style="display:flex;justify-content:space-between;'
            f'font-size:15px;font-weight:500"><span>{v}</span>{pct(p, t0 + 0.7 + 0.15 * r)}</div>'
            f'<div style="height:6px;background:#eae5de"><div data-bar="{t0 + 0.7 + 0.15 * r}" '
            f'data-w="{p * 100:.0f}" style="height:100%;width:{p * 100:.0f}%;background:{DOTS[dot]}">'
            f'</div></div></div>' for r, (k, v, p) in enumerate(rows))
        body = (f'<div class="tex" style="height:300px"><div data-seq="{SEQ_N}" style="width:100%;'
                f'height:100%;background:url(src/{ad_id}_seq.jpg) 0 0 / 100% {SEQ_N * 100}%"></div>'
                f'</div>{readout}')
        cards.append(win(m["brand"], dot, body, f"width:208px;margin-top:{dy}px", t0))
    n = s["n_ads"]
    left = intro(f"{n} Meta video ads · {s['n_brands']} AI brands",
                 f"We <em>watched</em> {n} ads. Not their captions.",
                 "Video Jev reads the frames and the sound of every ad, and gives a probability for every answer.",
                 560, 96, f"About 1 s per ad on one GPU · about $1 for all {n}")
    return slide(f'{left}<div style="position:absolute;right:72px;top:92px;display:flex;gap:22px;'
                 f'align-items:flex-start">{"".join(cards)}</div>', 8)


def stack(top: int, width: int, wins: list[str], gap: int = 30) -> str:
    return (f'<div style="position:absolute;right:72px;top:{top}px;width:{width}px;display:flex;'
            f'flex-direction:column;gap:{gap}px">{"".join(wins)}</div>')


def brand(s: dict) -> str:
    fmt = sorted((r for r in s["by_format"] if r["n"] >= 30), key=lambda r: -r["survived"])
    raw = "".join(hbar(FORMAT_LABEL[r["group"]].split(",")[0], r["survived"], 0.9,
                       pct(r["survived"], 1.0 + 0.12 * i), 1.0 + 0.12 * i, width=150)
                  for i, r in enumerate(fmt))
    brands = sorted(s["by_brand"], key=lambda r: -r["survived"])
    top = [b for b in brands if b["survived"] > 0][:6]
    zero = [b["brand"] for b in brands if b["survived"] == 0]
    bb = "".join(hbar(b["brand"], b["survived"], 0.9, pct(b["survived"], 1.6 + 0.12 * i),
                      1.6 + 0.12 * i, "var(--green)", 150) for i, b in enumerate(top))
    zap = next(b["survived"] for b in brands if b["brand"] == "Zapier")
    left = intro("Which ads stay live for 60 days?", "Format tables mostly measure <em>the brand</em>.",
                 f"Animation looks 2.5x better than UGC. But {len(zero)} of {s['n_brands']} brands kept "
                 f"no ad for 60 days, whatever the format. Zapier kept {zap:.0%}.", 520)
    pad = '<div style="padding:22px 24px;display:flex;flex-direction:column;gap:14px">'
    zero_p = (f'<p data-in="2.6" style="font-size:18px;line-height:1.4;margin-top:4px"><b>0%:</b> '
              f'{", ".join(zero)}</p>')
    return slide(left + stack(92, 860, [win("By format", "pink", f"{pad}{raw}</div>", t0=0.6),
                                       win("By brand", "green", f"{pad}{bb}{zero_p}</div>", t0=1.2)]), 7)


def face(s: dict) -> str:
    rows = {r["group"]: r for r in s["by_face_open"]}
    yes, no = rows[True], rows[False]
    left = intro("Within the same brand", "Ads that open <em>without a face</em> stay live longer.",
                 "We compared each ad only with its own brand's other ads. Most format gaps vanish. This one holds.",
                 640, note=f"p = 0.01 · 500 within-brand shuffles · {s['n_ads']} ads")

    def big(r: dict, t0: float, text: str) -> str:
        v = r["lift_vs_brand"] * 100
        return (f'<div style="padding:26px 30px;display:flex;align-items:baseline;gap:22px">'
                f'<span class="display" style="font-size:150px">{count(v, t0, 1, "+" if v > 0 else "")}'
                f'</span><span style="font-size:24px;line-height:1.3">{text}<br>'
                f'<span style="color:#6b6560">{r["n"]} ads</span></span></div>')
    return slide(left + stack(110, 720, [
        win("No face in first 3 s", "green",
            big(no, 1.0, "points more likely to run 60 days than its brand average"), t0=0.6),
        win("Face in first 3 s", "pink", big(yes, 1.5, "points against its brand average"), t0=1.1)]), 7)


def trust(s: dict) -> str:
    g = s["gemini_agreement"]
    items = [("Face in first 3 s", "face_open"), ("Music", "music"), ("Speech", "speech"),
             ("Format", "format"), ("Hook type", "hook")]
    bars = "".join(hbar(lab, g[k]["agree"], 1.0, pct(g[k]["agree"], 1.0 + 0.15 * i), 1.0 + 0.15 * i,
                        "var(--green)" if g[k]["agree"] >= 0.7 else "var(--gold)", 220,
                        mark=g[k]["gemini_majority"]) for i, (lab, k) in enumerate(items))
    left = intro("Is it right?", "It knows <em>an ad</em> when it sees one.",
                 f"AUC {s['is_ad_auc_vs_funqa']} against 300 clips that are not ads. On {g['format']['n']} ads "
                 "it mostly agrees with Gemini 2.5 Flash. Hook strength is still weak: we train that next.", 560)
    note = ('<p data-in="2.0" style="font-size:17px;color:#6b6560;margin-top:6px">Black line: Gemini\'s '
            "most common answer alone. None of these questions were trained.</p>")
    body = f'<div style="padding:26px 28px;display:flex;flex-direction:column;gap:18px">{bars}{note}</div>'
    return slide(left + stack(150, 820, [win("Agreement with Gemini, 199 ads", "lilac", body)]), 7)


def cost() -> str:
    rows = [("Text Jev", "~50 tokens of ad copy", "$0.00006", "var(--tan)", 50),
            ("Video Jev", "~6,700 tokens of frames + audio", "$0.0013", "var(--pink)", 6700),
            ("Gemini 2.5 Flash", "~10,700 tokens", "$0.004", "var(--lilac)", 10700)]
    body = "".join(
        f'<div style="display:flex;flex-direction:column;gap:8px"><div style="display:flex;'
        f'justify-content:space-between;font-size:22px"><b style="font-weight:600">{n}</b>'
        f'<span class="num">{c} per ad</span></div><div style="height:26px;border:1.5px solid var(--night);'
        f'background:#fff"><div data-bar="{1.0 + 0.35 * i}" data-w="{max(t / 10700, 0.006) * 100:.1f}" '
        f'style="height:100%;width:{max(t / 10700, 0.006) * 100:.1f}%;background:{col}"></div></div>'
        f'<span style="font-size:17px;color:#6b6560">{d}</span></div>'
        for i, (n, d, c, col, t) in enumerate(rows))
    left = intro("Why does watching cost more?", "A caption is 50 tokens. <em>The ad</em> is 6,700.",
                 "Video Jev still costs a third of having Gemini watch the ad first. Batching should bring it "
                 "close to text prices.", 580)
    pad = '<div style="padding:28px 30px;display:flex;flex-direction:column;gap:26px">'
    return slide(left + stack(170, 800, [win("Input per ad", "gold", f"{pad}{body}</div>")]), 7)


def inline(html: str) -> str:
    """Swap src/ asset paths for data URIs, so the HTML works on its own."""
    kinds = {"png": "image/png", "jpg": "image/jpeg", "svg": "image/svg+xml"}

    def uri(m: re.Match) -> str:
        data = base64.b64encode((OUT / "src" / m.group(1)).read_bytes()).decode()
        return f"data:{kinds[m.group(2)]};base64,{data}"
    return re.sub(r"src/([\w.-]+\.(png|jpg|svg))", uri, html)


def record(name: str, sl: str, tmp: pathlib.Path, browser) -> None:
    src = OUT / f"{name}.html"  # next to src/, so relative asset paths resolve
    src.write_text(f"<!doctype html><meta charset=utf-8>{FONTS}<style>body{{margin:0}}{CSS}</style>"
                   f"<body>{sl}<script>{JS}</script></body>")
    page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
    page.add_init_script("window.CAPTURE=1")
    page.goto(src.as_uri(), wait_until="networkidle")
    page.evaluate("document.fonts.ready")
    dur = float(re.search(r'data-dur="([\d.]+)"', sl).group(1))
    frames = tmp / name
    frames.mkdir()
    for i in range(int(dur * FPS)):
        page.evaluate(f"render(document.querySelector('.slide'), {i / FPS})")
        page.screenshot(path=frames / f"{i:04d}.png")
    page.close()
    src.unlink()
    mp4 = OUT / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(frames / "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                    str(mp4)], check=True)
    print(mp4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", type=pathlib.Path, help="write all slides, live and self-contained, here")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    s = json.loads((ADS / "summary.json").read_text())
    meta = {json.loads(x)["id"]: json.loads(x) for x in (ADS / "ads.jsonl").read_text().splitlines()}
    slides = {"1_cover": cover(s, load_jev(), meta), "2_brand": brand(s), "3_face": face(s),
              "4_trust": trust(s), "5_cost": cost()}
    if args.gallery:
        # A fragment for a page: .stage boxes scale their 1600 x 900 slide to fit.
        stages = "".join(f'<div class="stage">{sl}</div>' for sl in slides.values())
        fit = ("const fit=()=>document.querySelectorAll('.stage').forEach(st=>{st.firstElementChild.style"
               ".transform=`scale(${st.clientWidth/1600})`});new ResizeObserver(fit).observe(document.body);fit();")
        args.gallery.write_text(inline(
            f"{FONTS}<style>{CSS}.stage{{position:relative;width:100%;aspect-ratio:16/9;overflow:hidden}}"
            f".stage .slide{{position:absolute;left:0;top:0;transform-origin:0 0}}</style>"
            f'<div class="stages">{stages}</div><script>{JS}{fit}</script>'))
        print(args.gallery)
    if args.no_video:
        return
    from playwright.sync_api import sync_playwright

    tmp = pathlib.Path(tempfile.mkdtemp())
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome")
            for name, sl in slides.items():
                record(name, sl, tmp, browser)
            browser.close()
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
