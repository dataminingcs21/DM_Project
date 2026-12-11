"""Serve the leak-free v2 pipeline (port-free) for the app: detection and batch inference.

The evaluated v2 system (``artifacts/models/v2_final/final_pipeline.joblib``, a 266 MB Random Forest)
is loaded when present; otherwise the compact demonstration model committed under ``demo/`` (built by
``scripts/30_build_demo_v2.py``) is used, so a fresh clone works with no download.

Either way the loaded object is a complete fitted pipeline: its first step is the v2 preprocessing
(inf -> NaN, median impute, signed log1p, correlation filter, scaling) on the 65 features, so
``Destination Port`` is excluded by the pipeline itself and is ignored even if the input still carries it.
Prediction is therefore ``pipeline.predict(frame[features])``; the caller never preprocesses by hand.

Nothing here reads the dataset or the test set, and nothing is trained: it only loads and predicts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import settings

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEMO_DIR = REPO_ROOT / "demo"
MAX_ISSUE_ROWS = 200  # cap the per-row error list shown in the UI


class V2PredictorError(RuntimeError):
    """The v2 model could not be loaded or a frame could not be served."""


@dataclass
class ValidationReport:
    n_rows: int
    missing_columns: list[str]
    issues: list[dict[str, Any]]          # per-row problems (capped at MAX_ISSUE_ROWS)
    n_filled: int                         # cells that will be median-filled by the pipeline
    extra_columns: list[str]
    clean: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    @property
    def ok(self) -> bool:
        return not self.missing_columns and self.n_rows > 0


@dataclass
class Prediction:
    codes: np.ndarray
    labels: list[str]
    proba: np.ndarray | None
    distribution: dict[str, int]


@dataclass
class ScoreReport:
    n_scored: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    classes_present: list[str]
    unknown_labels: list[str]


class V2Predictor:
    def __init__(self, pipeline: Any, classes: list[str], features: list[str],
                 model_name: str, source: Path, is_demo: bool, meta: dict[str, Any]) -> None:
        self.pipeline = pipeline
        self.classes = list(classes)
        self.features = list(features)
        self.model_name = model_name
        self.source = source
        self.is_demo = is_demo
        self.meta = meta

    # -- loading ------------------------------------------------------------
    @classmethod
    def load(cls, models_dir: Path | None = None, demo_dir: Path | None = None,
             prefer_final: bool = True) -> "V2Predictor":
        models_dir = models_dir or settings.MODELS_DIR
        demo_dir = demo_dir or DEFAULT_DEMO_DIR
        final_joblib = Path(models_dir) / "v2_final" / "final_pipeline.joblib"
        final_json = Path(models_dir) / "v2_final" / "final_pipeline.json"
        demo_joblib = Path(demo_dir) / "demo_model_v2.joblib"
        demo_json = Path(demo_dir) / "demo_model_v2.json"

        candidates = []
        if prefer_final:
            candidates.append((final_joblib, final_json, False))
        candidates.append((demo_joblib, demo_json, True))
        if not prefer_final:
            candidates.append((final_joblib, final_json, False))

        errors = []
        for joblib_path, json_path, is_demo in candidates:
            if not joblib_path.is_file() or not json_path.is_file():
                continue
            try:
                meta = json.loads(json_path.read_text(encoding="utf-8"))
                pipeline = joblib.load(joblib_path)
            except Exception as exc:  # noqa: BLE001 - surface any load failure to the UI
                errors.append(f"{joblib_path.name}: {exc}")
                continue
            classes = meta.get("classes")
            features = meta.get("features")
            if not classes or not features:
                errors.append(f"{json_path.name}: missing classes/features")
                continue
            return cls(pipeline=pipeline, classes=classes, features=features,
                       model_name=meta.get("model", "model"), source=joblib_path, is_demo=is_demo, meta=meta)
        detail = ("; ".join(errors)) if errors else (
            f"no v2 model found (looked for {final_joblib} and {demo_joblib})")
        raise V2PredictorError(detail)

    # -- validation ---------------------------------------------------------
    def validate_frame(self, frame: pd.DataFrame) -> ValidationReport:
        """Check a frame against the 65 required features and coerce it to numeric.

        Missing feature columns are fatal. Non-numeric or empty cells are not fatal: the pipeline
        fills them with the training median; they are counted and listed row by row as warnings.
        """
        cols = list(frame.columns)
        missing = [f for f in self.features if f not in cols]
        extra = [c for c in cols if c not in self.features]
        n_rows = int(len(frame))

        present = [f for f in self.features if f in cols]
        clean = pd.DataFrame(index=frame.index)
        issues: list[dict[str, Any]] = []
        n_filled = 0
        for f in self.features:
            if f in cols:
                raw = frame[f]
                num = pd.to_numeric(raw, errors="coerce")
                num = num.replace([np.inf, -np.inf], np.nan)
                bad = num.isna()
                n_filled += int(bad.sum())
                if bad.any():
                    for pos in np.flatnonzero(bad.to_numpy())[: MAX_ISSUE_ROWS - len(issues)]:
                        issues.append({"row": int(pos) + 1, "column": f,
                                       "value": "" if pos >= len(raw) else str(raw.iloc[pos]),
                                       "reason": "missing/non-numeric -> filled with training median"})
                clean[f] = num
            else:
                clean[f] = np.nan  # whole column missing (already reported as fatal)
        clean = clean[self.features]
        return ValidationReport(n_rows=n_rows, missing_columns=missing, issues=issues,
                                n_filled=n_filled, extra_columns=extra, clean=clean)

    # -- prediction ---------------------------------------------------------
    def _feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        report = self.validate_frame(frame)
        if report.missing_columns:
            raise V2PredictorError(
                f"{len(report.missing_columns)} required feature column(s) are missing, "
                f"e.g. {report.missing_columns[:5]}")
        return report.clean

    def predict_frame(self, frame: pd.DataFrame) -> Prediction:
        X = self._feature_frame(frame)
        codes = np.asarray(self.pipeline.predict(X)).astype(int)
        labels = [self.classes[c] for c in codes]
        proba = None
        if hasattr(self.pipeline, "predict_proba"):
            try:
                proba = np.asarray(self.pipeline.predict_proba(X), dtype=float)
            except Exception:  # noqa: BLE001
                proba = None
        counts = pd.Series(labels).value_counts()
        distribution = {cls: int(counts.get(cls, 0)) for cls in self.classes if counts.get(cls, 0) > 0}
        return Prediction(codes=codes, labels=labels, proba=proba, distribution=distribution)

    def predict_one(self, values: dict[str, Any]) -> Prediction:
        return self.predict_frame(pd.DataFrame([values]))

    # -- scoring (when the upload carries a label column) -------------------
    def label_column(self, frame: pd.DataFrame) -> str | None:
        for name in (settings.LABEL_COLUMN, "Label", "label"):
            if name in frame.columns:
                return name
        return None

    def score_frame(self, frame: pd.DataFrame, labels: list[str]) -> ScoreReport | None:
        col = self.label_column(frame)
        if col is None:
            return None
        truth = frame[col].astype(str).to_numpy()
        code = {c: i for i, c in enumerate(self.classes)}
        known = np.array([t in code for t in truth])
        unknown = sorted(set(truth[~known].tolist())) if (~known).any() else []
        if not known.any():
            return ScoreReport(0, float("nan"), float("nan"), float("nan"), [], unknown)
        y_true = np.array([code[t] for t in truth[known]])
        y_pred = np.array([code[labels[i]] for i in np.flatnonzero(known)])
        present = sorted({self.classes[c] for c in set(y_true.tolist())})
        acc = float((y_true == y_pred).mean())
        macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        return ScoreReport(int(known.sum()), acc, macro, weighted, present, unknown)

    # -- a CSV template for users ------------------------------------------
    def template_frame(self, n_examples: int = 5, samples: pd.DataFrame | None = None) -> pd.DataFrame:
        """A frame with exactly the 65 feature columns, optionally seeded with real example rows."""
        if samples is not None and len(samples):
            have = [f for f in self.features if f in samples.columns]
            if have:
                tmpl = samples[have].head(n_examples).copy()
                for f in self.features:
                    if f not in tmpl.columns:
                        tmpl[f] = 0.0
                return tmpl[self.features].reset_index(drop=True)
        return pd.DataFrame(0.0, index=range(n_examples), columns=self.features)
