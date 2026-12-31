# Diabetic Retinopathy Detection (Custom CNN + CLAHE + Grad-CAM)

A simple, clear, and explainable deep learning project to detect and grade **Diabetic Retinopathy (Grades 0–4)** from retinal fundus images using the **APTOS 2019** dataset.

---

## Project Files

| Phase | File | What it does |
|---|---|---|
| 1 | `eda.py` | Loads `data/train.csv`, prints grade counts (0–4), and plots class imbalance. |
| 2 | `preprocess.py` | Auto-crops dark outer borders, resizes to `224×224`, applies CLAHE, normalizes `/ 255.0`, and saves a Before/After chart. |
| 3 | `model.py` | Builds the custom 4-block CNN (`32 → 64 → 128 → 256`, `423,397` params) from scratch in Keras. |
| 4 | `train.py` | Splits data **70% train / 10% val / 20% test** (stratified), applies domain augmentation + Focal Loss + `ReduceLROnPlateau`, saves `saved_model/versions/cnn_v2.h5`, `saved_model/dr_cnn.h5`, and `saved_model/replay_buffer.csv`. |
| 5 | `evaluate.py` | Evaluates any checkpoint on the unseen 20% test set (Accuracy, Balanced Accuracy, QWK, Sensitivity/Specificity, ROC-AUC, TTA, Confusion Matrix, Curves). |
| 6 | `app.py` | Streamlit web app with auto-crop + CLAHE, optional 4-view TTA, Grad-CAM heatmap, experiment comparison, and verified-label saving. |
| 7 | `adapt.py` | Controlled continual learning with Experience Replay + optional EWC (`--ewc`) and a validation promotion gate. |
| 8 | `VIVA_GUIDE.md` | 5-slide outline and simple viva Q&A sheet. |
| 9 | `hybrid_model.py`, `hybrid_data.py`, `hybrid_train.py`, `hybrid_evaluate.py` | **Hybrid model**: our CNN + the RetinaAI ResNet-50, joined by a learned gate (PyTorch). |
| 9 | `DR_Hybrid_Colab.ipynb` | Trains and evaluates the hybrid on a free Colab GPU. |
| 10 | `hybrid_monitor.py`, `monitoring/`, `grafana/`, `compose.yaml`, `Makefile` | Live training monitor with alerts that adjust the learning rate (see below). |
| 9 | `tests/` | Automated tests: `python -m pytest tests -q` (no GPU, dataset or TensorFlow needed). |

---

## Hybrid Model (CNN + ResNet-50)

```
raw photo --+-- crop + CLAHE ---> Custom CNN (cnn_v2.h5) --> 128 features --+
            |                                                               +--> gate --> 5 grades
            +-- plain resize ---> ResNet-50 (ImageNet) ---> 2048 features --+
```

The gate learns, per image, how much to trust each network. Each branch also keeps its own
classifier, so `hybrid_evaluate.py` reports hybrid vs. ResNet-only vs. CNN-only on the same test images.

```bash
python hybrid_train.py                    # GPU recommended; writes saved_model/hybrid.pt
python hybrid_evaluate.py --tta --tag H1  # test scores, also logged to experiments.json
streamlit run app.py                      # the hybrid appears in the sidebar once hybrid.pt exists
```

**Results** on the 400 DeepDRiD test photos (100 patients), mean of three seeds +/- standard deviation:

| Model | Accuracy | QWK | Balanced accuracy | ROC-AUC |
|---|---|---|---|---|
| Hybrid | 71.8% +/- 1.4 | 0.843 +/- 0.015 | 60.3% +/- 6.5 | 0.910 +/- 0.003 |
| ResNet-50 alone | 71.3% +/- 2.1 | 0.828 +/- 0.012 | 60.1% +/- 4.5 | 0.901 +/- 0.006 |
| Custom CNN alone | 63.0% +/- 1.3 | 0.671 +/- 0.027 | 41.2% +/- 2.4 | 0.812 +/- 0.014 |

The hybrid is significantly better than the CNN alone (QWK +0.162, 95% CI 0.079 to 0.247). Its lead over ResNet-50
alone is **not** significant (+0.014, 95% CI -0.011 to 0.042). Full numbers: `saved_model/deepdrid_comparison.json`.
The hybrid has not been trained on APTOS yet, and it does poorly on the five APTOS photos in `samples/` (the 448 model gets none of them exactly right).

**Higher resolution.** One more hybrid sees 448x448 photos instead of 224x224 (`--resnet_size 448`, seed 42). On the same
400 test photos it scores 74.0% accuracy and QWK 0.859, against 71.8% and 0.844 for the three 224 models averaged together.
It was chosen on validation photos. The gain is **not** statistically significant (QWK +0.015, 95% CI -0.016 to 0.046),
and it is a single seed. The user app and the website use this model (`saved_model/hybrid_448.pt`); the three models
behind the table above are in `saved_model/runs_224/`.

**Do not report scores from `--resnet_ckpt resnet50_dr_final.pth`.** The RetinaAI ResNet was trained
on a different random split, so it has already seen images from our test set. The option exists for
demos; such results are marked `leaky_init` / `_LEAKY` automatically.

---

## Start the App

- **Website, nothing to install:** <https://anusha1234-dot.github.io/retinopathyf/>, once GitHub Pages is on
  (repository Settings, Pages, branch `main`, folder `/docs`). It runs one compressed model inside the visitor's browser.
- **Windows:** double-click `run_app.bat`. It installs what is needed the first time, then opens the app.
- **Mac / Linux:** `pip install -r requirements-app.txt`, then `python patient_app.py`.

The app opens at <http://localhost:8501>. That address works only on the computer where the app is running.

## Three Screens, Three Audiences

| Who | Start it with | What they see |
|---|---|---|
| **Users** | `python patient_app.py`, then open <http://localhost:8501> | Photo in; stage 0-4 and plain advice in English, Kannada and Hindi; one report for themselves, one in medical language for their doctor |
| Developers | `streamlit run app.py` | Heatmaps, probabilities, experiment tables |
| Developers | `make up`, then `make app` | Grafana (login required): one dashboard for training, one for the health of the user app. No photos or names are sent |

The user app averages every `saved_model/hybrid*.pt` file (an ensemble). It refuses photos that are clearly not
of a retina, says so when it is unsure, and does not say "no signs" when the risk of stage 2 or worse is above the
limit in `saved_model/model_card.json`. That file also holds the measured test results quoted in the doctor's report.
After changing model files, run `python make_model_card.py`: it tunes on validation photos and measures on test photos.
It is a student project, **not a medical device**: a doctor and native speakers must approve the wording in
`patient_text.py` before any real patient uses it.

---

## Live Training Monitor (Grafana)

```
training loop --> OpenTelemetry Collector --> Prometheus / Loki / Tempo --> Grafana dashboard --> alert rules
      ^                                                                                              |
      +------- change learning rate / roll back weights <------- Python controller <----- webhook ---+
```

Needs Docker, and training must run on the same computer (a Colab run cannot reach your laptop).

```bash
make up        # start everything, then open http://localhost:3000
make data      # once: download DeepDRiD (about 1 GB, no login)
make load      # short demo training; `make train` is the real one
make chaos     # multiply the learning rate by 100 and watch the alert fix it
make recover   # back to the planned learning rate and best weights
make check     # prove that metrics, traces and logs are arriving
```

| Grafana alert | Fires when | Controller's action |
|---|---|---|
| Validation loss rising | It rose 2 epochs in a row | Halve the learning rate |
| Learning rate too high | Training loss jumped over 10%, or LR is over 2x its plan | Cut the learning rate to a tenth |
| Gradient instability | Gradients over 10x their recent average, or NaN | Lower LR, clip gradients, reload best weights |
| Possible overfitting | Training accuracy up, validation accuracy down, 2 epochs in a row | Flag on the dashboard only |
| Training stopped unexpectedly | The trainer went silent without finishing | None: a person must look |

The best checkpoint is saved by the training loop itself whenever validation QWK improves, so a
monitoring outage can never lose the best model. If the controller is unreachable, the usual
`ReduceLROnPlateau` takes over. Decisions use validation data only, never the test set.

---

## Quick Setup & Dataset Download (APTOS 2019)

1. **Install dependencies** (already installed if using the project Python environment):
   ```bash
   pip install -r requirements.txt
   ```

2. **Download APTOS 2019 from Kaggle into `data/`**:
   - Visit: <https://www.kaggle.com/c/aptos2019-blindness-detection/data>
   - Click **Join Competition / I Understand and Accept** the rules.
   - Either download manually and extract `train.csv` and `train_images/` into `data/`, **or** use the Kaggle CLI (with your `kaggle.json` in `C:\Users\<YourUser>\.kaggle\kaggle.json`):
     ```bash
     pip install kaggle
     kaggle competitions download -c aptos2019-blindness-detection -p data --unzip
     ```
   - Final `data/` folder structure:
     ```
     data/
     ├── train.csv
     └── train_images/
         ├── 000c1434d8d7.png
         └── ...
     ```

3. **Run the Project Step by Step**:
   ```bash
   python eda.py              # Phase 1: Check dataset & plot grade counts
   python preprocess.py       # Phase 2: Save 5-image Before/After CLAHE chart
   python model.py            # Phase 3: View custom CNN architecture summary
   python train.py            # Phase 4: 70/10/20 split, adaptive Focal Loss + LR, save cnn_v2 & replay buffer
   python evaluate.py --tta   # Phase 5: Evaluate on strictly unseen 20% test set with TTA
   streamlit run app.py       # Phase 6: Launch web app with Grad-CAM & verified feedback
   python adapt.py --ewc      # Phase 7: Controlled continual learning on verified new images + replay + EWC
   ```
   See `VIVA_GUIDE.md` for your 5-slide outline and viva Q&A sheet.
