"""Phase 11: Turns a prediction into a plain result, a patient report and a clinician report."""

import base64
import html
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from hybrid_data import make_views
from patient_text import LANGUAGES, TEXT

MEDICAL_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
COLORS = ["#15803d", "#a16207", "#c2410c", "#b91c1c", "#7e1d3f"]

@dataclass
class Outcome:
    grade: int
    unclear: bool  # looks like stage 0-1, but too much risk of stage 2+ to say "all fine"
    unsure: bool  # low confidence in the exact stage
    probs: list
    referable: float  # probability of stage 2 or worse

    @property
    def color(self):
        return COLORS[2] if self.unclear else COLORS[self.grade]

    def found(self, lang):
        return TEXT[lang]["unclear_found"] if self.unclear else TEXT[lang]["found"][self.grade]

    def advice(self, lang):
        return TEXT[lang]["unclear_advice"] if self.unclear else TEXT[lang]["advice"][self.grade]


def assess(probs, settings):
    """Apply the safety rules. The limits come from model_card.json (see make_model_card.py)."""
    probs = [float(p) for p in probs]
    grade, referable = int(np.argmax(probs)), sum(probs[2:])
    return Outcome(
        grade=grade,
        unclear=grade < 2 and referable >= settings["refer_probability"],
        unsure=probs[grade] < settings["min_confidence"],
        probs=probs,
        referable=referable,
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


def _photo_tag(img_rgb, size=480, alt=""):
    buffer = BytesIO()
    thumb = Image.fromarray(img_rgb)
    thumb.thumbnail((size, size))
    thumb.save(buffer, format="JPEG", quality=88)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}" alt="{alt}">'


PAGE = """<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title}</title><style>
body{{font:16px/1.55 "Anek Latin","Noto Sans","Noto Sans Kannada","Noto Sans Devanagari","Nirmala UI",system-ui,sans-serif;color:#0c3a47;background:#fbfaf5;max-width:780px;margin:24px auto;padding:0 20px}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:19px;margin:18px 0 4px}} p{{margin:6px 0}} table{{border-collapse:collapse;width:100%}}
td,th{{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid #d5e3e5;vertical-align:inherit}} tr.on{{font-weight:700;background:#dceef1}}
.note{{color:#48636b;font-size:14px}} .print{{font:inherit;color:#fff;background:#0b6e86;border:0;border-radius:8px;padding:10px 18px;float:right;cursor:pointer}}
{css}
@media print{{body{{margin:0 auto;font-size:12.5px;background:#fff}} .print{{display:none}} *{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}}}
</style></head><body><button class="print" onclick="print()">{print_label}</button>{body}</body></html>"""


def build_patient_report(outcome, img_rgb, name="", eye="unknown", first_lang="en", now=None):
    """Plain-language page in all three languages, ready to print or save as PDF."""
    # WHY HTML and not PDF? Kannada and Hindi letters join and reorder. Browsers draw them
    # correctly; most Python PDF libraries do not.
    now = now or datetime.now()
    sections = []
    for lang in [first_lang] + [code for code in LANGUAGES if code != first_lang]:
        t = TEXT[lang]
        steps = "".join(
            f'<li class="{"on" if i == outcome.grade else ""}">{i}<br>{html.escape(s)}</li>'
            for i, s in enumerate(t["stages"]))
        sections.append(
            f'<section lang="{lang}"><h2>{html.escape(t["title"])}</h2>'
            f'<p class="found">{html.escape(outcome.found(lang))}</p><ol>{steps}</ol>'
            f'<p><b>{html.escape(t["todo"])}:</b> {html.escape(outcome.advice(lang))}</p>'
            f'<p>{html.escape(t["unsure" if outcome.unsure or outcome.unclear else "sure"])}</p>'
            f'<p>{html.escape(t["emergency"])}</p><p class="note">{html.escape(t["disclaimer"])}</p></section>')
    t = TEXT[first_lang]
    who = f"<b>{html.escape(name.strip())}</b><br>" if name.strip() else ""
    which = f'{html.escape(t["eyes"][eye])}<br>' if eye != "unknown" else ""
    css = f"""header{{display:flex;gap:20px;align-items:center;margin-bottom:10px}} header img{{width:130px;border-radius:50%}}
section{{border-top:4px solid {outcome.color};padding:2px 0 10px;break-inside:avoid}} .found{{font-size:19px;font-weight:700;color:{outcome.color}}}
ol{{display:flex;gap:4px;list-style:none;padding:0;margin:10px 0}} li{{flex:1;text-align:center;font-size:13px;line-height:1.35;padding:6px 2px;background:#e4eef0;border-radius:4px}}
li.on{{background:{outcome.color};color:#fff;font-weight:700}}"""
    header = (f'<header>{_photo_tag(img_rgb)}<div>{who}{which}{html.escape(t["date"])}: '
              f"{now:%d-%m-%Y %H:%M}</div></header>")
    return PAGE.format(lang=first_lang, title=html.escape(t["title"]), css=css, print_label=html.escape(t["print"]),
                       body=header + "".join(sections))


# ---------- report for clinicians ----------

def wilson(hits, total):
    """95% confidence interval for a proportion; honest even for very small groups."""
    if not total:
        return 0.0, 1.0
    z, p = 1.96, hits / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(pair):
    low, high = wilson(*pair)
    return f"{pair[0]}/{pair[1]} ({pair[0] / pair[1]:.0%}; 95% CI {low:.0%}–{high:.0%})" if pair[1] else "no cases"


def _percent(p):
    return "&gt;95%" if p > 0.95 else "&lt;1%" if p < 0.01 else f"{p:.0%}"  # never print 100%


def overlay(img_rgb, heatmap):
    """Heatmap over the photo it was computed on."""
    base = cv2.resize(img_rgb, (448, 448), interpolation=cv2.INTER_AREA)
    heat = cv2.resize(heatmap.astype(np.float32), (448, 448))
    color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * np.clip(heat, 0, 1)), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base, 0.6, color, 0.4, 0)


def build_doctor_report(outcome, prediction, img_rgb, heatmaps, card=None, name="", eye="unknown", now=None):
    """Clinical language, all uncertainty shown, no lesion findings claimed."""
    now = now or datetime.now()
    order = np.argsort(outcome.probs)[::-1]
    top, second = int(order[0]), int(order[1])
    agree = sum(m == top for m in prediction["members"])
    if outcome.unsure:
        certainty = "Low. Treat the grade as indeterminate."
    elif outcome.probs[top] - outcome.probs[second] < 0.2:
        certainty = "Moderate. The two leading grades are close."
    else:
        certainty = "Higher than average for this model, but not diagnostic."
    laterality = {"right": "OD (reported by user)", "left": "OS (reported by user)", "unknown": "Not stated"}[eye]
    facts = [
        ("Predicted grade (ICDR)", f"{top} – {MEDICAL_NAMES[top]}"),
        ("Leading differential", f"{second} – {MEDICAL_NAMES[second]} ({_percent(outcome.probs[second])})"),
        ("Model certainty", certainty),
        ("P(referable DR, grade ≥ 2)", _percent(outcome.referable)),
        ("P(severe NPDR or PDR, grade ≥ 3)", _percent(sum(outcome.probs[3:]))),
        ("Agreement", f"{agree} of {len(prediction['members'])} ensemble members chose this grade. "
                      f"CNN branch alone: {prediction['cnn']}. ResNet-50 branch alone: {prediction['resnet']}."),
    ]
    fact_rows = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in facts)
    prob_rows = "".join(
        f'<tr class="{"on" if i == top else ""}"><td>{i}</td><td>{n}</td><td>{_percent(p)}</td>'
        f'<td><div class="bar" style="width:{max(p, 0.01) * 100:.0f}%"></div></td></tr>'
        for i, (n, p) in enumerate(zip(MEDICAL_NAMES, outcome.probs)))
    if card:
        test = card["test"]
        g = test["per_grade"][top]
        performance = f"""<p>Measured on {test["n"]} held-out photographs ({card["dataset"]}) never used for training or tuning.
Counts are photographs; several come from the same patient, so true uncertainty is somewhat wider than the intervals shown.</p><table>
<tr><th>When the model reports grade {top}, it is correct in</th><td>{_rate(g["ppv"])}</td></tr>
<tr><th>Sensitivity for grade {top}</th><td>{_rate(g["sensitivity"])}</td></tr>
<tr><th>Specificity for grade {top}</th><td>{_rate(g["specificity"])}</td></tr>
<tr><th>Sensitivity for referable DR (app referral rule)</th><td>{_rate(test["refer_sensitivity"])}</td></tr>
<tr><th>Specificity for referable DR (app referral rule)</th><td>{_rate(test["refer_specificity"])}</td></tr>
<tr><th>Exact five-grade accuracy</th><td>{_rate(test["correct"])}</td></tr>
<tr><th>Quadratic weighted kappa</th><td>{test["qwk"]:.3f}</td></tr></table>"""
    else:
        performance = "<p>No measured performance is available for the installed model files.</p>"
    cnn_view, _ = make_views(img_rgb)
    who = html.escape(name.strip()) or "Not stated"
    body = f"""<h1>Diabetic retinopathy: automated screening report</h1>
<p>Investigational software output. Not a diagnosis. Requires review by an ophthalmologist.</p>
<table><tr><th>Patient</th><td>{who}</td><th>Laterality</th><td>{laterality}</td></tr>
<tr><th>Date</th><td>{now:%d-%m-%Y %H:%M}</td><th>Image</th><td>Colour fundus photograph, {img_rgb.shape[1]} × {img_rgb.shape[0]} px</td></tr></table>
<h2>Model output</h2><table>{fact_rows}</table>
<h2>Probability by ICDR grade</h2><table>{prob_rows}</table>
<h2>Images</h2><div class="pics">
<figure>{_photo_tag(img_rgb, alt="Fundus photograph")}<figcaption>Original</figcaption></figure>
<figure>{_photo_tag(overlay(cnn_view, heatmaps[0]), alt="CNN attention")}<figcaption>Grad-CAM, CNN branch (cropped, CLAHE)</figcaption></figure>
<figure>{_photo_tag(overlay(img_rgb, heatmaps[1]), alt="ResNet attention")}<figcaption>Grad-CAM, ResNet-50 branch</figcaption></figure></div>
<p class="note">Yellow areas had the most influence on the predicted grade. They are not lesion segmentations: the model does not
identify microaneurysms, haemorrhages, exudates, IRMA, venous beading or neovascularisation.</p>
<h2>Measured performance</h2>{performance}
<h2>Limitations</h2><ul>
<li>Diabetic macular oedema was not assessed. Other pathology (glaucoma, AMD, vascular occlusion, media opacity) was not assessed.</li>
<li>Image quality and gradability were not formally assessed.</li>
<li>A single 2D photograph cannot exclude peripheral lesions.</li>
<li>Previous laser photocoagulation or treatment is not recognised and may change the output.</li>
<li>Trained on photographs from Chinese screening programmes. Not validated in Indian patients or on other cameras.</li>
<li>No regulatory clearance and no prospective clinical validation.</li></ul>
<h2>Suggested correlation</h2><p>Dilated fundus examination; OCT if macular oedema is suspected; HbA1c, blood pressure, lipid and renal status,
at the clinician's discretion.</p>
<table class="sign"><tr><th>Clinician's grade</th><td></td><th>Signature and date</th><td></td></tr></table>"""
    css = """tr{vertical-align:middle}.bar{height:12px;margin:4px 0;background:#0b6e86;border-radius:3px}td:last-child{min-width:120px}.pics{display:flex;gap:12px}
figure{flex:1;margin:0}figure img{width:100%;aspect-ratio:1;object-fit:contain;background:#000}figcaption{font-size:13px}
ul{margin:4px 0;padding-left:20px}h2{break-after:avoid}table,.pics{break-inside:avoid}.sign{margin-top:22px}.sign td{min-width:130px;border-bottom:1px solid #0c3a47}"""
    return PAGE.format(lang="en", title="DR screening report", css=css, print_label="Print or save as PDF", body=body)
