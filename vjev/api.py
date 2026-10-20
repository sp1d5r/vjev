"""Trial API: ask Video Jev about one video over HTTP, with per-key and global daily limits.

    uv run modal deploy vjev/api.py

    # mint a key (the admin secret is in .secrets/vjev_admin_secret, gitignored)
    curl -X POST $URL/admin/keys -H "X-Admin-Secret: $S" -H 'content-type: application/json' \
         -d '{"user_id": "clerk_user_123"}'
    # ask questions: a URL as JSON, or an upload as multipart ("file" plus "questions" as JSON)
    curl -X POST $URL/v1/score -H "Authorization: Bearer vj_..." -H 'content-type: application/json' \
         -d '{"video_url": "https://.../clip.mp4", "questions": {"state": {}, "questions": {...}}}'
    curl -X POST $URL/v1/score -H "Authorization: Bearer vj_..." -F file=@clip.mp4 -F questions=@q.json

Answers come from the ComfyUI node's engine (comfyui/ComfyUI-VideoJev/engine.py), the same code
as the demo, so the response shape matches it. The first 60 s are read with the "moment" profile
(2 fps, 336 px, audio) unless the body names another profile. Keys are stored only as sha256
hashes; the key itself is returned once, at creation or rotation. A request counts against the
limits only when it succeeds.
"""

# No `from __future__ import annotations`: FastAPI is imported inside web(), and it must see
# real Request and Header objects in the route signatures, not strings.
import datetime as dt
import hashlib
import hmac
import ipaddress
import json
import os
import pathlib
import secrets
import socket
import time
import urllib.parse

import modal

from vjev.common import DATA, HF, _gpu_base, data_vol, hf_vol

RELEASE = "g4-joint"  # a directory under /data/release (vjev/release.py builds them)
PER_KEY_DAILY = 10  # videos per key per UTC day
GLOBAL_DAILY_USD = 5.0
GPU = "A100-80GB"
GPU_USD_PER_HOUR = 2.50  # Modal's A100 80 GB price
GLOBAL_DAILY_GPU_S = GLOBAL_DAILY_USD / GPU_USD_PER_HOUR * 3600
MAX_BYTES = 50 * 1024 * 1024
MAX_QUESTIONS = 20
PROFILES_OK = ("moment", "sound", "ai", "quality")  # "query" reads 150 s, over the 60 s limit
TYPES_OK = ("noul", "choice", "score", "moment")

NODE = pathlib.Path(__file__).resolve().parent.parent / "comfyui" / "ComfyUI-VideoJev"
app = modal.App("vjev-api")
keys = modal.Dict.from_name("vjev-api-keys", create_if_missing=True)
usage = modal.Dict.from_name("vjev-api-usage", create_if_missing=True)
admin_secret = modal.Secret.from_name("vjev-api-admin")

gpu_image = (_gpu_base.uv_pip_install("peft")
             .add_local_dir(NODE, "/node/videojev", ignore=["vjev", "**/__pycache__"])
             .add_local_python_source("vjev"))
web_image = (modal.Image.debian_slim(python_version="3.12")
             .uv_pip_install("fastapi[standard]", "python-multipart", "requests")
             .add_local_python_source("vjev"))


@app.cls(image=gpu_image, gpu=GPU, volumes={DATA: data_vol, HF: hf_vol},
         secrets=[modal.Secret.from_name("huggingface")], cpu=8, memory=65536, timeout=600,
         scaledown_window=30, min_containers=0, max_containers=1)
class Scorer:
    @modal.enter()
    def load(self):
        import sys

        sys.path.insert(0, "/node")
        from videojev import engine

        t = time.time()
        self.engine = engine
        self.net, self.proc = engine.load(f"{DATA}/release/{RELEASE}", "bf16")
        self.load_s = round(time.time() - t, 1)

    @modal.method()
    def score(self, video: bytes, record: dict, profile: str) -> dict:
        import io
        import itertools
        import subprocess
        import tempfile

        import numpy as np
        from PIL import Image
        from videojev.presets import PROFILES

        from vjev.preprocess import extract

        p = PROFILES[profile]
        t = time.time()
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(video)
            f.flush()
            try:
                arrays = extract(f.name, fps=p.fps, window_s=p.seconds, max_side=p.max_side)
            except subprocess.CalledProcessError:
                return {"error": "could not decode the video"}
        jpeg, offsets = arrays["jpeg"].tobytes(), arrays["offsets"]
        if len(offsets) < 3:
            return {"error": "the video is too short: it needs at least 1 s"}
        frames = np.stack([np.asarray(Image.open(io.BytesIO(jpeg[a:b])).convert("RGB"))
                           for a, b in itertools.pairwise(offsets)])
        wav = arrays["audio"].astype(np.float32) / 32768.0 if len(arrays["audio"]) else None
        answers = self.engine.ask(self.net, self.proc, {profile: record}, frames, p.fps, wav)
        return {"answers": answers, "release": RELEASE, "profile": profile,
                "seconds_read": round(len(frames) / p.fps, 1), "score_s": round(time.time() - t, 2)}


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _today() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")


def _public_host(url: str) -> bool:
    """Refuse URLs that resolve to private, loopback or link-local addresses."""
    host = urllib.parse.urlsplit(url).hostname
    if not host:
        return False
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except socket.gaierror:
        return False
    return all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs)


def _download(url: str) -> bytes:
    import requests

    for _ in range(4):  # follow up to 3 redirects, checking each host
        if urllib.parse.urlsplit(url).scheme not in ("http", "https") or not _public_host(url):
            raise ValueError("video_url must be a public http or https URL")
        with requests.get(url, stream=True, timeout=(5, 30), allow_redirects=False,
                          headers={"User-Agent": "video-jev-api/1.0"}) as r:
            if r.is_redirect:
                url = urllib.parse.urljoin(url, r.headers["location"])
                continue
            r.raise_for_status()
            if int(r.headers.get("content-length") or 0) > MAX_BYTES:
                raise ValueError("the video is over 50 MB")
            buf = bytearray()
            for chunk in r.iter_content(1 << 16):
                buf += chunk
                if len(buf) > MAX_BYTES:
                    raise ValueError("the video is over 50 MB")
            return bytes(buf)
    raise ValueError("too many redirects")


def _check_record(rec) -> str | None:
    """An error message, or None if the record is a usable Jev record."""
    if not isinstance(rec, dict) or not isinstance(rec.get("questions"), dict) or not rec["questions"]:
        return 'questions must be a Jev record: {"state": {...}, "questions": {name: question}}'
    if not isinstance(rec.get("state", {}), dict):
        return "state must be an object"
    if len(rec["questions"]) > MAX_QUESTIONS:
        return f"at most {MAX_QUESTIONS} questions per request"
    for name, q in rec["questions"].items():
        if not isinstance(q, dict) or q.get("type") not in TYPES_OK:
            return f"question {name!r}: type must be one of {', '.join(TYPES_OK)}"
        if not isinstance(q.get("instructions"), str) or not q["instructions"].strip():
            return f"question {name!r}: instructions must be a non-empty string"
        if q["type"] in ("choice", "score") and not q.get("criteria"):
            return f"question {name!r}: {q['type']} questions need criteria"
    return None


@app.function(image=web_image, secrets=[admin_secret], timeout=900, max_containers=1)
@modal.concurrent(max_inputs=20)
@modal.asgi_app(label="vjev-api")
def web():
    from fastapi import FastAPI, Header, HTTPException, Request

    api = FastAPI(title="Video Jev trial API")

    def admin(secret: str | None) -> None:
        if not secret or not hmac.compare_digest(secret, os.environ["VJEV_ADMIN_SECRET"]):
            raise HTTPException(401, "bad admin secret")

    @api.get("/healthz")
    def healthz():
        return {"ok": True, "release": RELEASE}

    @api.post("/admin/keys")
    async def create_key(request: Request, x_admin_secret: str | None = Header(None)):
        admin(x_admin_secret)
        body = await request.json()
        user = str(body.get("user_id") or "").strip()
        if not user:
            raise HTTPException(400, "user_id is required")
        old = keys.get(f"u:{user}")
        if old and not body.get("rotate"):
            raise HTTPException(409, "this user already has a key; send rotate: true to replace it")
        key = "vj_" + secrets.token_urlsafe(24)  # 32 url-safe characters
        h, now = _hash(key), dt.datetime.now(dt.UTC).isoformat()
        keys[f"k:{h}"] = {"user_id": user, "created": now}
        keys[f"u:{user}"] = {"hash": h, "prefix": key[:7], "created": now}
        if old:
            keys.pop(f"k:{old['hash']}", None)
        return {"key": key, "prefix": key[:7]}

    @api.delete("/admin/keys")
    async def revoke_key(user_id: str, x_admin_secret: str | None = Header(None)):
        admin(x_admin_secret)
        old = keys.pop(f"u:{user_id}", None)
        if old:
            keys.pop(f"k:{old['hash']}", None)
        return {"revoked": bool(old)}

    @api.get("/admin/usage")
    def user_usage(user_id: str, x_admin_secret: str | None = Header(None)):
        admin(x_admin_secret)
        u = keys.get(f"u:{user_id}")
        used = usage.get(f"{_today()}:k:{u['hash']}", 0) if u else 0
        return {"used_today": used, "limit": PER_KEY_DAILY, "has_key": bool(u),
                "prefix": u["prefix"] if u else None}

    @api.post("/v1/score")
    async def score(request: Request, authorization: str | None = Header(None)):
        key = (authorization or "").removeprefix("Bearer ").strip()
        h = _hash(key)
        if not key.startswith("vj_") or keys.get(f"k:{h}") is None:
            raise HTTPException(401, "missing or unknown API key")
        day = _today()
        used = usage.get(f"{day}:k:{h}", 0)
        if used >= PER_KEY_DAILY:
            raise HTTPException(429, f"this key has used its {PER_KEY_DAILY} videos for today "
                                     "(resets at 00:00 UTC)")
        if usage.get(f"{day}:gpu_s", 0.0) >= GLOBAL_DAILY_GPU_S:
            raise HTTPException(429, "the trial's shared daily budget is used up; "
                                     "try again after 00:00 UTC")
        if int(request.headers.get("content-length") or 0) > MAX_BYTES + (1 << 20):
            raise HTTPException(413, "the video is over 50 MB")
        try:
            if request.headers.get("content-type", "").startswith("multipart/"):
                form = await request.form()
                upload = form.get("file")
                if upload is None or isinstance(upload, str):
                    raise ValueError('send the video as the multipart field "file"')
                video = await upload.read(MAX_BYTES + 1)
                if len(video) > MAX_BYTES:
                    raise ValueError("the video is over 50 MB")
                qs = form.get("questions")  # a text field, or a file with curl -F questions=@q.json
                qs = (await qs.read(1 << 20)).decode() if hasattr(qs, "read") else qs
                body = {"questions": json.loads(qs or "null"),
                        "profile": form.get("profile")}
            else:
                body = await request.json()
                if not isinstance(body, dict) or not isinstance(body.get("video_url"), str):
                    raise ValueError("send JSON with video_url, or a multipart upload")
                video = _download(body["video_url"])
        except json.JSONDecodeError as e:
            raise HTTPException(400, "questions must be valid JSON") from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except Exception as e:  # network errors fetching the user's URL
            raise HTTPException(400, f"could not download video_url: {type(e).__name__}") from e
        profile = str(body.get("profile") or "moment")
        if profile not in PROFILES_OK:
            raise HTTPException(400, f"profile must be one of {', '.join(PROFILES_OK)}")
        if err := _check_record(body.get("questions")):
            raise HTTPException(400, err)
        t = time.time()
        try:
            out = await Scorer().score.remote.aio(video, body["questions"], profile)
        except Exception as e:  # e.g. a criteria shape the schema rejects
            raise HTTPException(422, f"could not answer: {type(e).__name__}: {str(e)[:200]}") from e
        gpu_s = time.time() - t  # wall time, so a cold start counts against the budget too
        usage[f"{day}:gpu_s"] = usage.get(f"{day}:gpu_s", 0.0) + gpu_s
        if "error" in out:
            raise HTTPException(400, out["error"])
        usage[f"{day}:k:{h}"] = used + 1
        out["usage"] = {"used_today": used + 1, "limit": PER_KEY_DAILY}
        return out

    return api
