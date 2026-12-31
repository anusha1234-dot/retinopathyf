"""
Phase 11: The app for users. Photo in, simple result out, in English, Kannada or Hindi.

    python patient_app.py            then open http://localhost:8501

Nothing technical is shown here. Developers use app.py (heatmaps, metrics) and Grafana. Set
DR_TELEMETRY=http://localhost:4318 to send speed, errors and result counts to Grafana; photos,
names and file names are never sent or saved.
"""

import contextlib
import hashlib
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from io import BytesIO

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from eye_model import EyeModel
from patient_report import COLORS, assess, build_doctor_report, build_patient_report, looks_like_fundus
from patient_text import LANGUAGES, TEXT

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 60_000_000
SERVICE = "dr-eye-check"


class Rejected(Exception):
    """The photo cannot be checked. `reason` is a key in patient_text.TEXT."""

    def __init__(self, reason):
        self.reason = reason


class AppMonitor:
    """Counts and timings for developers. Does nothing unless an endpoint is given."""

    def __init__(self, endpoint):
        self.telemetry = None
        if endpoint:
            from telemetry import Telemetry

            self.telemetry = t = Telemetry(SERVICE, endpoint)
            self.requests = t.meter.create_counter("dr_app_requests")
            self.stages = t.meter.create_counter("dr_app_results")
            self.duration = t.meter.create_histogram("dr_app_request_duration", unit="s")
            # Start every counter at 0, or Prometheus would miss the first event of each kind
            for outcome in ("ok", "not_eye", "bad_file", "too_big", "error"):
                self.requests.add(0, {"kind": "check", "outcome": outcome})
            for stage in range(5):
                for certainty in ("clear", "unsure", "unclear"):
                    self.stages.add(0, {"stage": str(stage), "certainty": certainty})

    @contextlib.contextmanager
    def request(self, kind):
        """Wrap one request. Set info["outcome"] inside; failures are recorded automatically."""
        info = {"outcome": "ok"}
        if not self.telemetry:
            yield info
            return
        start = time.perf_counter()
        with self.telemetry.span(kind) as span:
            try:
                yield info
            except Rejected as error:
                info["outcome"] = error.reason
                raise
            except Exception as error:
                info["outcome"] = "error"
                span.record_exception(error)
                self.telemetry.log("request failed", "ERROR", kind=kind, error=type(error).__name__)
                raise
            finally:
                self.duration.record(time.perf_counter() - start, {"kind": kind})
                self.requests.add(1, {"kind": kind, "outcome": info["outcome"]})
                self.telemetry.log("request finished", kind=kind, outcome=info["outcome"],
                                   seconds=round(time.perf_counter() - start, 2))

    def result(self, outcome):
        if self.telemetry:
            advice = "unclear" if outcome.unclear else "unsure" if outcome.unsure else "clear"
            self.stages.add(1, {"stage": str(outcome.grade), "certainty": advice})


def read_photo(data):
    if len(data) > MAX_BYTES:
        raise Rejected("too_big")
    try:
        image = Image.open(BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise Rejected("too_big")
        if image.format not in ("JPEG", "PNG"):
            raise Rejected("bad_file")
        img_rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise Rejected("bad_file") from None
    if min(img_rgb.shape[:2]) < 200 or not looks_like_fundus(img_rgb):
        raise Rejected("not_eye")
    return img_rgb


def create_app(model=None, telemetry_endpoint=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    model = model or EyeModel(os.path.join(HERE, "saved_model"))
    monitor = AppMonitor(telemetry_endpoint)
    # Remember a few results (numbers only, never photos) so opening a report is instant
    recent = OrderedDict()
    app.mount("/fonts", StaticFiles(directory=os.path.join(HERE, "web", "fonts")), name="fonts")
    with open(os.path.join(HERE, "web", "index.html"), encoding="utf-8") as f:
        page = f.read().replace("__TEXT__", json.dumps(TEXT, ensure_ascii=False)).replace(
            "__LANGUAGES__", json.dumps(LANGUAGES, ensure_ascii=False)).replace("__COLORS__", json.dumps(COLORS))

    def check(data):
        if not model.ready:
            raise Rejected("not_ready")
        img_rgb = read_photo(data)
        key = hashlib.sha256(data).digest()
        if key not in recent:
            recent[key] = model.predict(img_rgb)
            while len(recent) > 50:
                recent.popitem(last=False)
        prediction = recent[key]
        return img_rgb, prediction, assess(prediction["probs"], model.settings)

    @app.exception_handler(Rejected)
    def rejected(_, error):
        return JSONResponse({"error": error.reason}, status_code=503 if error.reason == "not_ready" else 422)

    @app.exception_handler(Exception)
    def failed(_, error):
        return JSONResponse({"error": "failed"}, status_code=500)  # never show internals to users

    @app.middleware("http")
    async def protect(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/", response_class=HTMLResponse)
    def index():
        return page

    # Plain `def`, not `async def`: FastAPI then runs these in worker threads, so the page stays
    # responsive while the model is thinking.
    @app.post("/api/check")
    def api_check(photo: UploadFile = File()):
        with monitor.request("check"):
            _, _, outcome = check(photo.file.read(MAX_BYTES + 1))
            monitor.result(outcome)
            return {"stage": outcome.grade, "unclear": outcome.unclear, "unsure": outcome.unsure,
                    "color": outcome.color}

    @app.post("/api/report/{kind}", response_class=HTMLResponse)
    def api_report(kind: str, photo: UploadFile = File(), name: str = Form("", max_length=80),
                   eye: str = Form("unknown", pattern="^(right|left|unknown)$"),
                   lang: str = Form("en", pattern="^(en|kn|hi)$")):
        if kind not in ("me", "doctor"):
            return JSONResponse({"error": "failed"}, status_code=404)
        with monitor.request(f"report_{kind}"):
            img_rgb, prediction, outcome = check(photo.file.read(MAX_BYTES + 1))
            if kind == "me":
                return build_patient_report(outcome, img_rgb, name, eye, lang)
            heatmaps = model.explain(img_rgb, outcome.grade)
            return build_doctor_report(outcome, prediction, img_rgb, heatmaps, model.card, name, eye)

    return app


def open_when_ready(url, host, port):
    """Tell the user where the app is, and open it in their browser once it answers."""
    for _ in range(120):
        with contextlib.suppress(OSError), socket.create_connection((host, port), timeout=1):
            print(f"\nThe app is ready: {url}\nKeep this window open. Press Ctrl+C to stop.\n", flush=True)
            if not os.getenv("NO_BROWSER"):
                webbrowser.open(url)
            return
        time.sleep(0.5)


if __name__ == "__main__":
    import uvicorn

    # 127.0.0.1 = this computer only. Behind a real server add HTTPS before using another address.
    host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8501"))
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"Port {port} is already in use. Is the app already running at http://localhost:{port}? "
                     "If not, close the other program and try again.")
    print("Loading the eye model. This can take a minute the first time...", flush=True)
    app = create_app(telemetry_endpoint=os.getenv("DR_TELEMETRY"))
    threading.Thread(target=open_when_ready, args=(f"http://localhost:{port}", "127.0.0.1", port), daemon=True).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
