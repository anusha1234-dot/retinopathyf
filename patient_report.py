"""Phase 11: Turns a model prediction into a plain-language result and a printable report."""

import base64
import html
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from patient_text import LANGUAGES, TEXT

MEDICAL_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
COLORS = ["#15803d", "#a16207", "#c2410c", "#b91c1c", "#7e1d3f"]

# Both limits were chosen on the DeepDRiD validation photos, not the test photos:
# - below 45% confidence the predicted stage was right less than half the time
# - sending everyone with >= 30% chance of stage 2+ to a doctor catches 90% of those cases;
#   trusting only the single most likely stage would catch 81%
MIN_CONFIDENCE = 0.45
REFER_PROBABILITY = 0.30


@dataclass
class Outcome:
    grade: int
    unclear: bool  # looks like stage 0-1, but too much risk of stage 2+ to say "all fine"
    unsure: bool  # low confidence in the exact stage
    probs: list

    @property
    def color(self):
        return COLORS[2] if self.unclear else COLORS[self.grade]

    def found(self, lang):
        return TEXT[lang]["unclear_found"] if self.unclear else TEXT[lang]["found"][self.grade]

    def advice(self, lang):
        return TEXT[lang]["unclear_advice"] if self.unclear else TEXT[lang]["advice"][self.grade]


def assess(probs):
    probs = [float(p) for p in probs]
    grade = int(np.argmax(probs))
    return Outcome(
        grade=grade,
        unclear=grade < 2 and sum(probs[2:]) >= REFER_PROBABILITY,
        unsure=probs[grade] < MIN_CONFIDENCE,
        probs=probs,
    )


def looks_like_fundus(img_rgb):
    """Reject obvious non-retina photos. The model would happily grade a selfie otherwise."""
    # Retina photos are a bright reddish disc on a black frame. All three limits sit just outside
    # what 170+ real DeepDRiD photos show. This is a sanity check, not proof of a good photo.
    small = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    lit = small.max(axis=2) > 20
    if lit.mean() < 0.3:
        return False
    red, green, blue = (small[..., i][lit].mean() for i in range(3))
    k = 22
    corners = np.concatenate([small[:k, :k], small[:k, -k:], small[-k:, :k], small[-k:, -k:]]).max(axis=2)
    return bool(red > 1.05 * green and red > 1.05 * blue and (corners < 30).mean() > 0.85)


def build_report(outcome, img_rgb, name="", first_lang="en", now=None):
    """One self-contained HTML page with all three languages, ready to print or save as PDF."""
    # WHY HTML and not PDF? Kannada and Hindi letters join and reorder. Browsers draw them
    # correctly; most Python PDF libraries do not.
    now = now or datetime.now()
    buffer = BytesIO()
    thumb = Image.fromarray(img_rgb)
    thumb.thumbnail((480, 480))
    thumb.save(buffer, format="JPEG", quality=88)
    photo = base64.b64encode(buffer.getvalue()).decode()

    sections = []
    for lang in [first_lang] + [code for code in LANGUAGES if code != first_lang]:
        t = TEXT[lang]
        steps = "".join(
            f'<li class="{"on" if i == outcome.grade else ""}">{i}<br>{html.escape(s)}</li>'
            for i, s in enumerate(t["stages"]))
        unsure = f"<p>{html.escape(t['unsure'])}</p>" if outcome.unsure else ""
        sections.append(
            f'<section lang="{lang}"><h2>{html.escape(t["title"])}</h2>'
            f'<p class="found">{html.escape(outcome.found(lang))}</p><ol>{steps}</ol>{unsure}'
            f'<p><b>{html.escape(t["todo"])}:</b> {html.escape(outcome.advice(lang))}</p>'
            f'<p>{html.escape(t["emergency"])}</p><p class="note">{html.escape(t["disclaimer"])}</p></section>')

    t = TEXT[first_lang]
    who = f"<b>{html.escape(name.strip())}</b><br>" if name.strip() else ""
    rows = "".join(f"<tr><td>{i} – {n}</td><td>{p:.0%}</td></tr>"
                   for i, (n, p) in enumerate(zip(MEDICAL_NAMES, outcome.probs)))
    return f"""<!DOCTYPE html>
<html lang="{first_lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(t["title"])}</title><style>
body{{font:16px/1.55 "Noto Sans","Noto Sans Kannada","Noto Sans Devanagari","Nirmala UI",system-ui,sans-serif;color:#1c2b2a;max-width:760px;margin:24px auto;padding:0 20px}}
header{{display:flex;gap:20px;align-items:center;margin-bottom:8px}} header img{{width:130px;border-radius:8px}}
section{{border-top:4px solid {outcome.color};padding:4px 0 10px;break-inside:avoid}} h2{{font-size:19px;margin:10px 0 4px}}
p{{margin:6px 0}} .found{{font-size:19px;font-weight:700;color:{outcome.color}}} .note{{color:#52605f;font-size:14px}}
ol{{display:flex;gap:4px;list-style:none;padding:0;margin:10px 0}}
li{{flex:1;text-align:center;font-size:13px;line-height:1.35;padding:6px 2px;background:#eef2f1;border-radius:4px}}
li.on{{background:{outcome.color};color:#fff;font-weight:700}}
table{{border-collapse:collapse;font-size:14px}} td{{padding:2px 18px 2px 0}} .doctor{{border-top:1px solid #b9c4c2;break-inside:avoid}}
@media print{{body{{margin:0 auto;font-size:13px}} li.on{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}}}
</style></head><body>
<header><img src="data:image/jpeg;base64,{photo}" alt=""><div>{who}{html.escape(t["date"])}: {now:%d-%m-%Y %H:%M}</div></header>
{"".join(sections)}
<div class="doctor"><h2>For the doctor</h2><p>Screening output of a CNN + ResNet-50 model, ICDR scale. Not clinically validated.</p>
<table>{rows}</table></div></body></html>"""
