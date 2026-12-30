"""
Phase 9: Build train/val/test CSVs for DeepDRiD, an openly licensed DR dataset (CC BY-SA 4.0).

    git clone --depth 1 https://github.com/deepdrdoc/DeepDRiD data/DeepDRiD
    python prepare_deepdrid.py --src data/DeepDRiD --out data/deepdrid_splits

WHY DeepDRiD? It needs no Kaggle login. 500 patients, 4 photos each (2 per eye), grades 0-4.
We keep the authors' own split: 1,200 train / 400 validation / 400 test photos. Patients never
appear in two splits, which matters because one patient's photos look alike.
"""

import argparse
import os

import pandas as pd


def build_splits(src, out):
    base = os.path.join(src, "regular_fundus_images")
    splits = {}
    for name, folder in (("train", "regular-fundus-training"), ("val", "regular-fundus-validation")):
        df = pd.read_csv(os.path.join(base, folder, f"{folder}.csv"))
        # Each row grades one eye, so exactly one of the two columns is filled
        df["diagnosis"] = df["left_eye_DR_Level"].fillna(df["right_eye_DR_Level"]).astype(int)
        splits[name] = (folder, df[["image_id", "diagnosis"]])
    folder = "Online-Challenge1&2-Evaluation"
    df = pd.read_excel(os.path.join(base, folder, "Challenge1_labels.xlsx"))
    splits["test"] = (folder, df.rename(columns={"DR_Levels": "diagnosis"}))

    os.makedirs(out, exist_ok=True)
    patients = {}
    for name, (folder, df) in splits.items():
        df = df.rename(columns={"image_id": "id_code"})
        df["patient_id"] = df["id_code"].str.split("_").str[0]
        df["image_path"] = [
            os.path.join(base, folder, "Images", p, f"{i}.jpg") for p, i in zip(df["patient_id"], df["id_code"])
        ]
        patients[name] = set(df["patient_id"])
        df.to_csv(os.path.join(out, f"{name}_split.csv"), index=False)
        print(f"{name:<6}{len(df):>5} photos, {len(patients[name]):>3} patients, "
              f"grades {df['diagnosis'].value_counts().sort_index().to_dict()}")
    shared = (patients["train"] & patients["val"]) | (patients["train"] & patients["test"]) | (
        patients["val"] & patients["test"])
    if shared:
        raise ValueError(f"Patients in more than one split: {sorted(shared)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prepare DeepDRiD splits.")
    p.add_argument("--src", default=os.path.join("data", "DeepDRiD"))
    p.add_argument("--out", default=os.path.join("data", "deepdrid_splits"))
    a = p.parse_args()
    build_splits(a.src, a.out)
