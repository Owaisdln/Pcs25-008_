import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


FEATURE_ORDER: List[str] = [
    "age",
    "blood_pressure",
    "specific_gravity",
    "albumin",
    "sugar",
    "red_blood_cells",
    "pus_cell",
    "pus_cell_clumps",
    "bacteria",
    "blood_glucose_random",
    "blood_urea",
    "serum_creatinine",
    "sodium",
    "potassium",
    "hemoglobin",
    "packed_cell_volume",
    "white_blood_cell_count",
    "red_blood_cell_count",
    "hypertension",
    "diabetes_mellitus",
    "coronary_artery_disease",
    "appetite",
    "pedal_edema",
    "anemia",
]


CATEGORY_MAPPING: Dict[str, Dict[str, int]] = {
    "red_blood_cells": {"normal": 0, "abnormal": 1},
    "pus_cell": {"normal": 0, "abnormal": 1},
    "pus_cell_clumps": {"notpresent": 0, "present": 1},
    "bacteria": {"notpresent": 0, "present": 1},
    "hypertension": {"no": 0, "yes": 1},
    "diabetes_mellitus": {"no": 0, "yes": 1},
    "coronary_artery_disease": {"no": 0, "yes": 1},
    "appetite": {"good": 0, "poor": 1},
    "pedal_edema": {"no": 0, "yes": 1},
    "anemia": {"no": 0, "yes": 1},
}


@dataclass
class ModelArtifacts:
    model_path: str = "ckd_model.joblib"
    feature_names_path: str = "feature_names.json"


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    rename_dict = {
        "bp": "blood_pressure",
        "sg": "specific_gravity",
        "al": "albumin",
        "su": "sugar",
        "rbc": "red_blood_cells",
        "pc": "pus_cell",
        "pcc": "pus_cell_clumps",
        "ba": "bacteria",
        "bgr": "blood_glucose_random",
        "bu": "blood_urea",
        "sc": "serum_creatinine",
        "sod": "sodium",
        "pot": "potassium",
        "hemo": "hemoglobin",
        "pcv": "packed_cell_volume",
        "wc": "white_blood_cell_count",
        "rc": "red_blood_cell_count",
        "htn": "hypertension",
        "dm": "diabetes_mellitus",
        "cad": "coronary_artery_disease",
        "appet": "appetite",
        "pe": "pedal_edema",
        "ane": "anemia",
        "classification": "class",
    }
    df.rename(columns=rename_dict, inplace=True)
    return df


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in [
        "packed_cell_volume",
        "white_blood_cell_count",
        "red_blood_cell_count",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _fix_inconsistent_strings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "diabetes_mellitus" in df.columns:
        df["diabetes_mellitus"].replace(
            {"\tno": "no", "\tyes": "yes", " yes": "yes"}, inplace=True
        )
    if "coronary_artery_disease" in df.columns:
        df["coronary_artery_disease"].replace({"\tno": "no"}, inplace=True)
    if "class" in df.columns:
        df["class"].replace({"ckd\t": "ckd", "notckd": "not ckd"}, inplace=True)
        df["class"] = df["class"].map({"ckd": 0, "not ckd": 1})
        df["class"] = pd.to_numeric(df["class"], errors="coerce")
    return df


def _impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Identify column types after basic coercion
    cat_cols = [col for col in df.columns if df[col].dtype == "object"]
    num_cols = [col for col in df.columns if df[col].dtype != "object"]

    def random_value_imputation(feature: str) -> None:
        if df[feature].isna().sum() == 0:
            return
        random_sample = df[feature].dropna().sample(df[feature].isna().sum(), replace=True)
        random_sample.index = df[df[feature].isna()].index
        df.loc[df[feature].isna(), feature] = random_sample

    def impute_mode(feature: str) -> None:
        if df[feature].isna().sum() == 0:
            return
        mode_value = df[feature].mode(dropna=True)
        if len(mode_value) > 0:
            df[feature] = df[feature].fillna(mode_value[0])

    for col in num_cols:
        if col == "id":
            continue
        random_value_imputation(col)

    # Prefer random imputation for key medical categoricals similar to the notebook
    for col in ["red_blood_cells", "pus_cell"]:
        if col in df.columns and df[col].dtype == "object":
            random_value_imputation(col)

    for col in cat_cols:
        impute_mode(col)

    return df


def prepare_training_data(csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(csv_path)
    df = _clean_column_names(df)
    df = _coerce_numeric(df)
    df = _fix_inconsistent_strings(df)
    df = _impute_missing(df)

    # Encode categorical features to numeric using the same mapping as inference
    for col, mapping in CATEGORY_MAPPING.items():
        if col in df.columns and df[col].dtype == "object":
            # normalize case/spaces
            df[col] = df[col].astype(str).str.strip().str.lower()
            df[col] = df[col].map(mapping)

    # Ensure an id exists for parity with notebook, but drop from features
    if "id" not in df.columns:
        df.insert(0, "id", range(1, len(df) + 1))

    X = df.drop(columns=[c for c in ["id", "class"] if c in df.columns])
    # Coerce any remaining columns to numeric
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0)
    y = df["class"].astype(int)
    return X, y


def train_and_save_model(
    csv_path: str = "ckdData.csv", artifacts: ModelArtifacts = ModelArtifacts()
) -> Dict[str, str]:
    X, y = prepare_training_data(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )

    model = RandomForestClassifier(
        n_estimators=300,
        criterion="gini",
        max_depth=12,
        min_samples_split=3,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    test_acc = accuracy_score(y_test, model.predict(X_test))

    joblib.dump({"model": model, "columns": list(X.columns)}, artifacts.model_path)

    with open(artifacts.feature_names_path, "w", encoding="utf-8") as f:
        json.dump({"columns": list(X.columns), "test_accuracy": test_acc}, f, indent=2)

    return {"model_path": artifacts.model_path, "feature_names_path": artifacts.feature_names_path}


def ensure_model(csv_path: str = "ckdData.csv", artifacts: ModelArtifacts = ModelArtifacts()) -> None:
    if not os.path.exists(artifacts.model_path):
        train_and_save_model(csv_path, artifacts)


def load_model(artifacts: ModelArtifacts = ModelArtifacts()):
    ensure_model()
    bundle = joblib.load(artifacts.model_path)
    return bundle["model"], bundle["columns"]


def encode_user_input(feature_dict: Dict[str, object], columns: List[str]) -> np.ndarray:
    processed = {}
    for key, value in feature_dict.items():
        if key in CATEGORY_MAPPING:
            mapped = CATEGORY_MAPPING[key].get(str(value).lower(), value)
            processed[key] = int(mapped)
        else:
            processed[key] = value

    feature_row = [processed.get(col) for col in columns]
    return np.array(feature_row, dtype=float).reshape(1, -1)


