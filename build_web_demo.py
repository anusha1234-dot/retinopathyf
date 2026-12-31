"""Build the browser-only demo page from the same web/index.html the Python app uses."""

import json
import os
import re
import shutil
import sys

from patient_report import COLORS
from patient_text import LANGUAGES, TEXT

out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
page = open(os.path.join(here, "web", "index.html"), encoding="utf-8").read()
backend = open(os.path.join(here, "web", "demo", "backend.js"), encoding="utf-8").read()
text = {lang: {**t, "privacy": t["privacy_browser"]} for lang, t in TEXT.items()}
page = re.sub(r"// backend:start.*?// backend:end\n", lambda _: backend, page, flags=re.S)
page = page.replace("url(/fonts/", "url(fonts/").replace(
    "<title>Diabetes Eye Check</title>",
    '<title>Diabetes Eye Check</title>\n<meta name="claude:search" content="Student demo that grades a retinal (fundus) photo for '
    "diabetic retinopathy, stage 0 to 4, inside the browser. Add an eye photo and read a simple result in English, Kannada or "
    'Hindi, with a plain report and one in medical language. Off-white page with a large teal eye to tap. Not a medical device.">')
for key, value in (("__TEXT__", text), ("__LANGUAGES__", LANGUAGES), ("__COLORS__", COLORS)):
    page = page.replace(key, json.dumps(value, ensure_ascii=False))
page = page.replace("body{margin:0;", "body{color-scheme:light;margin:0;", 1)
with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
    f.write(page)
shutil.copy(os.path.join(here, "web", "demo", "worker.js"), out)
card_path = os.path.join(out, "card.json")
with open(card_path) as f:
    card = json.load(f)
card["download_bytes"] = sum(os.path.getsize(os.path.join(out, n)) for n in ("model.bin", "ort-wasm-simd-threaded.wasm"))
with open(card_path, "w") as f:
    json.dump(card, f, indent=1)
