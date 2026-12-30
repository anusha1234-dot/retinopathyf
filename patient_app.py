"""
Phase 11: The app for users. Photo in, simple result out, in English, Kannada or Hindi.

    streamlit run patient_app.py

Nothing technical is shown here. Developers use app.py (heatmaps, metrics) and Grafana (training).
"""

import os

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from hybrid_data import make_views, predict_views
from hybrid_model import load_checkpoint
from patient_report import assess, build_report, looks_like_fundus
from patient_text import LANGUAGES, TEXT

MODEL_PATH = os.getenv("DR_MODEL_PATH", os.path.join("saved_model", "hybrid.pt"))

STYLE = """<style>
.block-container{max-width:720px;padding-top:2.5rem}
html,body,.stApp{font-size:18px}
.card{border-radius:12px;padding:22px 24px;color:#fff;margin:6px 0 14px}
.card .stage{font-size:.95rem;opacity:.92}.card .found{font-size:1.45rem;font-weight:700;line-height:1.45;margin-top:4px}
.steps{display:flex;gap:5px;margin:0 0 18px}
.steps div{flex:1;text-align:center;font-size:.8rem;line-height:1.35;padding:9px 3px;border-radius:6px;background:#e8eeec;color:#33413f}
.steps div.on{color:#fff;font-weight:700}
.todo{font-size:1.15rem;line-height:1.55;margin-bottom:10px}
</style>"""


@st.cache_resource
def get_model():
    return load_checkpoint(MODEL_PATH)[0]


@st.cache_data(show_spinner=False, max_entries=8)
def predict(img_rgb):
    cnn_view, resnet_view = make_views(img_rgb)
    return predict_views(get_model(), cnn_view[None], resnet_view[None], use_tta=True)["hybrid"][0]


def main():
    st.set_page_config(page_title="Diabetes Eye Check", page_icon="👁️", layout="centered")
    st.markdown(STYLE, unsafe_allow_html=True)
    lang = st.radio("Language / ಭಾಷೆ / भाषा", list(LANGUAGES), format_func=LANGUAGES.get, horizontal=True)
    t = TEXT[lang]
    st.title(t["title"])
    st.write(t["intro"])
    if not os.path.exists(MODEL_PATH):
        st.error(t["not_ready"])
        return

    # Fixed keys keep the photo and name when the user switches language
    name = st.text_input(t["name"], key="name", max_chars=80)
    upload = st.file_uploader(t["upload"], type=["png", "jpg", "jpeg"], help=t["photo_help"], key="photo")
    st.caption(t["privacy"])
    if upload is None:
        return
    try:
        img_rgb = np.array(ImageOps.exif_transpose(Image.open(upload)).convert("RGB"))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        st.error(t["bad_file"])
        return
    if not looks_like_fundus(img_rgb):
        st.error(t["not_eye"])
        return
    with st.spinner(t["working"]):
        outcome = assess(predict(img_rgb))

    st.header(t["result"])
    st.markdown(
        f'<div class="card" style="background:{outcome.color}"><div class="stage">'
        f'{t["stage"].format(n=outcome.grade)}</div><div class="found">{outcome.found(lang)}</div></div>'
        '<div class="steps">' + "".join(
            f'<div class="on" style="background:{outcome.color}">{i}<br>{s}</div>' if i == outcome.grade
            else f"<div>{i}<br>{s}</div>" for i, s in enumerate(t["stages"])) + "</div>"
        f'<div class="todo"><b>{t["todo"]}:</b> {outcome.advice(lang)}</div>',
        unsafe_allow_html=True,
    )
    if outcome.unsure:
        st.info(t["unsure"])
    st.warning(t["emergency"])
    st.download_button(t["download"], build_report(outcome, img_rgb, name, lang), type="primary",
                       file_name="eye-check-report.html", mime="text/html")
    st.caption(t["print_hint"])
    st.image(img_rgb, width=260)
    st.caption(t["disclaimer"])


if __name__ == "__main__":
    main()
