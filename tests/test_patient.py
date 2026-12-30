"""Tests for the user app: safe wording, complete translations, photo checks, both reports, the API."""

import glob
import html
import json
import os
import re
import sys
from io import BytesIO

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import make_model_card  # noqa: E402
from eye_model import DEFAULTS, EyeModel, calibrate  # noqa: E402
from patient_app import create_app  # noqa: E402
from patient_report import (  # noqa: E402
    assess,
    build_doctor_report,
    build_patient_report,
    looks_like_fundus,
    wilson,
)
from patient_text import LANGUAGES, TEXT  # noqa: E402

SAMPLES = sorted(glob.glob(os.path.join(ROOT, "samples", "*.png")))
SCRIPT = {"kn": r"[\u0C80-\u0CFF]", "hi": r"[\u0900-\u097F]"}
SEVERE = [0.02, 0.03, 0.10, 0.64, 0.21]


def read(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def jpeg(img_rgb):
    buffer = BytesIO()
    Image.fromarray(img_rgb).save(buffer, "JPEG")
    return buffer.getvalue()


class FakeModel:
    ready, settings, card = True, DEFAULTS, None

    def predict(self, img):
        return {"probs": np.array(SEVERE), "members": [3, 3, 4], "cnn": 2, "resnet": 3}

    def explain(self, img, grade):
        return np.random.rand(28, 28), np.random.rand(7, 7)


@pytest.fixture()
def client():
    return TestClient(create_app(FakeModel()), raise_server_exceptions=False)


@pytest.fixture(scope="session")
def photo():
    return jpeg(cv2.resize(read(SAMPLES[3]), (600, 600)))


# ---------- words ----------

def test_every_language_has_every_sentence():
    for lang in LANGUAGES:
        assert TEXT[lang].keys() == TEXT["en"].keys()
        for key, value in TEXT[lang].items():
            values = value if isinstance(value, list) else list(value.values()) if isinstance(value, dict) else [value]
            assert len(values) == {list: 5, dict: 3, str: 1}[type(value)] and all(values), (lang, key)
            if lang in SCRIPT:
                assert all(re.search(SCRIPT[lang], v) for v in values), (lang, key)
        assert "{n}" in TEXT[lang]["stage"]


def test_page_uses_only_existing_sentences_and_no_developer_words(client):
    page = client.get("/").text
    keys = set(re.findall(r'data-t="(\w+)"', page))
    assert keys and keys <= TEXT["en"].keys()
    assert "__TEXT__" not in page
    assert not re.search(r"grafana|prometheus|accuracy|qwk|https?://(?!www\.w3\.org)", page, re.I)


# ---------- safety rules ----------

@pytest.mark.parametrize("grade", range(5))
def test_confident_predictions_give_their_own_message(grade):
    o = assess(np.eye(5)[grade] * 0.9 + 0.02, DEFAULTS)
    assert o.grade == grade and not o.unclear and not o.unsure
    assert o.found("kn") == TEXT["kn"]["found"][grade]


def test_risky_mild_result_never_says_all_clear():
    o = assess([0.55, 0.10, 0.25, 0.06, 0.04], DEFAULTS)
    assert o.grade == 0 and o.unclear
    for lang in LANGUAGES:
        assert o.found(lang) == TEXT[lang]["unclear_found"] and o.advice(lang) == TEXT[lang]["unclear_advice"]


def test_low_confidence_is_admitted():
    assert assess([0.1, 0.1, 0.4, 0.3, 0.1], DEFAULTS).unsure


def test_real_retina_photos_pass_and_other_pictures_do_not():
    assert all(looks_like_fundus(read(p)) for p in SAMPLES)
    skin = np.full((300, 300, 3), (220, 170, 140), np.uint8)
    sky = np.full((300, 300, 3), (90, 140, 220), np.uint8)
    noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    for picture in (skin, sky, noise, np.zeros_like(skin), np.full_like(skin, 255)):
        assert not looks_like_fundus(picture)


def test_calibration_keeps_the_ranking():
    p = np.array([[0.5, 0.3, 0.1, 0.06, 0.04]])
    for t in (0.5, 1, 2):
        c = calibrate(p, t)
        assert c.sum() == pytest.approx(1) and (np.argsort(c) == np.argsort(p)).all()
    assert calibrate(p, 0.5).max() > 0.5 > calibrate(p, 2).max()


def test_limits_are_tuned_to_the_target_sensitivity():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 500)
    logits = rng.normal(size=(500, 5)) + 1.5 * np.eye(5)[y]
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    settings = make_model_card.tune(probs, y)
    result = make_model_card.measure(probs, y, settings)
    assert result["refer_sensitivity"][0] / result["refer_sensitivity"][1] >= 0.9
    assert sum(g["ppv"][1] for g in result["per_grade"]) == 500


def test_model_card_for_other_files_is_ignored(tmp_path):
    (tmp_path / "model_card.json").write_text(json.dumps({"members": ["hybrid_x.pt"], "settings": {"temperature": 9}}))
    model = EyeModel(str(tmp_path))
    assert not model.ready and model.card is None and model.settings == DEFAULTS


# ---------- reports ----------

def test_patient_report_has_all_languages_and_escapes_the_name():
    page = build_patient_report(assess(SEVERE, DEFAULTS), read(SAMPLES[3]), "<script>x</script>", "left", "kn")
    assert "<script>" not in page and "&lt;script&gt;" in page
    for lang in LANGUAGES:
        assert html.escape(TEXT[lang]["found"][3]) in page and html.escape(TEXT[lang]["disclaimer"]) in page
    assert page.index('<section lang="kn"') < page.index('<section lang="en"')
    assert TEXT["kn"]["eyes"]["left"] in page and "http" not in page


def test_doctor_report_never_claims_certainty():
    probs = [0.0, 0.0, 0.0, 0.0001, 0.9999]
    prediction = {"probs": probs, "members": [4, 4, 4], "cnn": 4, "resnet": 4}
    maps = (np.random.rand(28, 28), np.random.rand(7, 7))
    page = build_doctor_report(assess(probs, DEFAULTS), prediction, read(SAMPLES[4]), maps, name="<b>x")
    assert "&gt;95%" in page and "100%</td>" not in page and "<b>x" not in page
    for phrase in ("Not a diagnosis", "macular oedema was not assessed", "Not validated in Indian patients", "Proliferative DR"):
        assert phrase in page
    assert "No measured performance is available" in page  # no card, so no invented numbers


def test_confidence_interval_is_wide_for_few_cases():
    low, high = wilson(11, 20)
    assert low == pytest.approx(0.342, abs=0.01) and high == pytest.approx(0.742, abs=0.01)
    assert wilson(20, 20)[0] < 0.9  # 20 of 20 is still not proof of perfection


# ---------- the app ----------

def test_check_and_both_reports(client, photo):
    files = {"photo": ("eye.jpg", photo)}
    assert client.post("/api/check", files=files).json() == {
        "stage": 3, "unclear": False, "unsure": False, "color": "#b91c1c"}
    mine = client.post("/api/report/me", files=files, data={"lang": "hi", "name": "Asha"})
    assert mine.status_code == 200 and "Asha" in mine.text and TEXT["hi"]["found"][3] in mine.text
    doctor = client.post("/api/report/doctor", files=files, data={"eye": "right"})
    assert doctor.status_code == 200 and "Severe NPDR" in doctor.text and "OD (reported" in doctor.text
    assert "2 of 3 ensemble members" in doctor.text


def test_bad_uploads_get_a_reason_users_can_read(client):
    cases = {b"not a photo": "bad_file", jpeg(np.full((300, 300, 3), 200, np.uint8)): "not_eye", b"0" * (20 * 1024 * 1024 + 1): "too_big"}
    for data, reason in cases.items():
        response = client.post("/api/check", files={"photo": ("x.jpg", data)})
        assert response.status_code == 422 and response.json() == {"error": reason} and reason in TEXT["en"]


def test_internal_errors_are_hidden_from_users(photo):
    class Broken(FakeModel):
        def predict(self, img):
            raise RuntimeError("secret path /home/x")

    client = TestClient(create_app(Broken()), raise_server_exceptions=False)
    response = client.post("/api/check", files={"photo": ("x.jpg", photo)})
    assert response.status_code == 500 and response.json() == {"error": "failed"}


def test_missing_model_is_reported_politely(photo, tmp_path):
    response = TestClient(create_app(EyeModel(str(tmp_path)))).post("/api/check", files={"photo": ("x.jpg", photo)})
    assert response.status_code == 503 and response.json() == {"error": "not_ready"}
