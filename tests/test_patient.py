"""Tests for the user-facing app: safe wording, complete translations, photo check, report."""

import glob
import html
import os
import re
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from patient_report import assess, build_report, looks_like_fundus  # noqa: E402
from patient_text import LANGUAGES, TEXT  # noqa: E402

SAMPLES = sorted(glob.glob(os.path.join(ROOT, "samples", "*.png")))
SCRIPT = {"kn": r"[\u0C80-\u0CFF]", "hi": r"[\u0900-\u097F]"}


def read(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def test_every_language_has_every_sentence():
    for lang in LANGUAGES:
        assert TEXT[lang].keys() == TEXT["en"].keys()
        for key, value in TEXT[lang].items():
            values = value if isinstance(value, list) else [value]
            assert len(values) == (5 if isinstance(value, list) else 1) and all(values), (lang, key)
            if lang in SCRIPT:
                assert all(re.search(SCRIPT[lang], v) for v in values), (lang, key)
        assert "{n}" in TEXT[lang]["stage"]


def test_users_are_never_told_about_developer_tools():
    everything = str(TEXT) + open(os.path.join(ROOT, "patient_app.py"), encoding="utf-8").read().split('"""', 2)[2]
    assert not re.search(r"grafana|prometheus|localhost:3000|qwk|accuracy", everything, re.I)


@pytest.mark.parametrize("grade", range(5))
def test_confident_predictions_give_their_own_message(grade):
    o = assess(np.eye(5)[grade] * 0.9 + 0.02)
    assert o.grade == grade and not o.unclear and not o.unsure
    assert o.found("kn") == TEXT["kn"]["found"][grade]


def test_risky_mild_result_never_says_all_clear():
    o = assess([0.55, 0.10, 0.25, 0.06, 0.04])
    assert o.grade == 0 and o.unclear
    for lang in LANGUAGES:
        assert o.found(lang) == TEXT[lang]["unclear_found"] and o.advice(lang) == TEXT[lang]["unclear_advice"]


def test_low_confidence_is_admitted():
    assert assess([0.1, 0.1, 0.4, 0.3, 0.1]).unsure


def test_real_retina_photos_pass_and_other_pictures_do_not():
    assert all(looks_like_fundus(read(p)) for p in SAMPLES)
    skin = np.full((300, 300, 3), (220, 170, 140), np.uint8)
    sky = np.full((300, 300, 3), (90, 140, 220), np.uint8)
    noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    for picture in (skin, sky, noise, np.zeros_like(skin), np.full_like(skin, 255)):
        assert not looks_like_fundus(picture)


def test_report_has_all_languages_and_escapes_the_name():
    page = build_report(assess([0.02, 0.03, 0.05, 0.8, 0.1]), read(SAMPLES[3]), "<script>x</script>", "kn")
    assert "<script>" not in page and "&lt;script&gt;" in page
    for lang in LANGUAGES:
        assert html.escape(TEXT[lang]["found"][3]) in page and html.escape(TEXT[lang]["disclaimer"]) in page
    assert page.index('<section lang="kn"') < page.index('<section lang="en"')
    assert "http://" not in page and "https://" not in page  # nothing is loaded from the internet
