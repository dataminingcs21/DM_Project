"""Checkpointed cross-validation runs and the per-finalist strategy decision (protocol Amendment 2).

Every fold result is written as soon as it exists (``runs/<model>__<strategy>/fold<k>.json`` and
``fold<k>_pred.npy``) with a fingerprint of the data, the folds and the configuration.  A rerun
reuses matching files and recomputes the rest, so a stopped run loses at most one fold.

Fold scores are **prior-corrected** (each validation row weighs ``full_count / sample_count`` of its
class), so they describe the full training mix although the screening runs on a 25 % sample.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from nids.evaluation.pipeline_benchmark import make_estimator
from nids.modeling.candidates import N_JOBS, build_candidate
from nids.modeling.stats import corrected_ttest, holm
from nids.modeling.strategies import DEFAULT_STRATEGY, SIMPLICITY

PRIMARY = "macro_f1_corrected"
MIN_GAIN = 0.005   # Amendment 2, item 4
ALPHA = 0.05
MAX_FOLD_MINUTES = 45.0  # Amendment 2, item 7


@dataclass
class ScreeningData:
    X: pd.DataFrame            # sampled training rows (feature columns at least)
    y: np.ndarray              # class codes 0..K-1
    weights: np.ndarray        # prior-correction weight of each row
    classes: list[str]
    benign_code: int
    features: list[str]
    reliable_codes: list[int]  # classes with >= 30 test rows (protocol section 3)
    folds: list[tuple[np.ndarray, np.ndarray]]
    data_fingerprint: str
    smote_target: int = 5_000
    benign_fraction: float = 0.25
    meta: dict = field(default_factory=dict)

    @property
    def test_train_ratio(self) -> float:
        tr, va = self.folds[0]
        return va.size / tr.size


def fingerprint(*parts) -> str:
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            h.update(np.ascontiguousarray(part).tobytes())
        else:
            h.update(json.dumps(part, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def fold_metrics(y: np.ndarray, pred: np.ndarray, w: np.ndarray, n_classes: int, benign: int, reliable: list[int]) -> dict:
    labels = np.arange(n_classes)
    attack, flagged = y != benign, pred != benign
    return {
        "macro_f1_corrected": float(f1_score(y, pred, labels=labels, average="macro", sample_weight=w, zero_division=0)),
        "reliable_macro_f1_corrected": float(f1_score(y, pred, labels=reliable, average="macro", sample_weight=w, zero_division=0)),
        "macro_f1_plain": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mcc_corrected": float(matthews_corrcoef(y, pred, sample_weight=w)),
        "detection_rate": float(w[attack & flagged].sum() / w[attack].sum()),
        "false_alarm_rate": float(w[~attack & flagged].sum() / w[~attack].sum()),
    }


def run_config(data: ScreeningData, model_key: str, strategy: str) -> dict:
    """What decides whether a saved fold can be reused."""
    estimator = make_estimator(model_key, n_jobs=N_JOBS)
    return {
        "data": data.data_fingerprint,
        "model": model_key,
        "estimator": type(estimator).__name__,
        "params": {k: v for k, v in sorted(estimator.get_params().items()) if not callable(v)},
        "strategy": strategy,
        "smote_target": data.smote_target,
        "benign_fraction": data.benign_fraction,
        "n_jobs": N_JOBS,
    }


def run_cv(
    data: ScreeningData,
    model_key: str,
    strategy: str,
    out_dir: Path,
    log: Callable[[str], None] = print,
    max_fold_minutes: float = MAX_FOLD_MINUTES,
) -> dict:
    """Cross-validate one (model, strategy); resume from saved folds.  Returns folds, OOF predictions, feasibility."""
    run_dir = Path(out_dir) / "runs" / f"{model_key}__{strategy}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = run_config(data, model_key, strategy)
    fp = fingerprint(cfg)
    oof = np.full(len(data.y), -1, dtype=np.int16)
    folds: list[dict] = []
    marker = run_dir / "infeasible.json"
    if marker.is_file() and json.loads(marker.read_text())["fingerprint"] == fp:
        log(f"  {model_key} / {strategy}: marked infeasible earlier, skipped")
        return {"model": model_key, "strategy": strategy, "feasible": False, "folds": [], "oof": oof}

    for k, (tr, va) in enumerate(data.folds, start=1):
        jf, pf = run_dir / f"fold{k}.json", run_dir / f"fold{k}_pred.npy"
        if jf.is_file() and pf.is_file():
            saved = json.loads(jf.read_text())
            if saved.get("fingerprint") == fp:
                folds.append(saved)
                oof[va] = np.load(pf)
                log(f"  {model_key} / {strategy} fold {k}: resumed ({PRIMARY} {saved[PRIMARY]:.4f})")
                continue
        pipe = build_candidate(model_key, strategy, data.features, data.benign_code,
                               smote_target=data.smote_target, benign_fraction=data.benign_fraction)
        started = time.perf_counter()
        pipe.fit(data.X.iloc[tr], data.y[tr])
        fit_s = time.perf_counter() - started
        started = time.perf_counter()
        pred = np.asarray(pipe.predict(data.X.iloc[va])).astype(np.int16)
        predict_s = time.perf_counter() - started
        resampler = pipe.named_steps.get("resample")
        row = {
            "fold": k,
            "fingerprint": fp,
            "config": cfg,
            **fold_metrics(data.y[va], pred, data.weights[va], len(data.classes), data.benign_code, data.reliable_codes),
            "fit_seconds": round(fit_s, 2),
            "predict_seconds": round(predict_s, 2),
            "rows_in": int(tr.size),
            "rows_after_resampling": int(resampler.n_out_) if resampler is not None else int(tr.size),
            "rows_validated": int(va.size),
        }
        np.save(pf, pred)
        jf.write_text(json.dumps(row, indent=2))
        folds.append(row)
        oof[va] = pred
        log(f"  {model_key} / {strategy} fold {k}: {PRIMARY} {row[PRIMARY]:.4f} (fit {fit_s / 60:.1f} min)")
        if (fit_s + predict_s) / 60.0 > max_fold_minutes:
            marker.write_text(json.dumps({"fingerprint": fp, "fold": k, "minutes": round((fit_s + predict_s) / 60, 1)}))
            log(f"  {model_key} / {strategy}: fold took more than {max_fold_minutes:.0f} min -> infeasible at this scale (Amendment 2, item 7)")
            return {"model": model_key, "strategy": strategy, "feasible": False, "folds": folds, "oof": oof}
    return {"model": model_key, "strategy": strategy, "feasible": True, "folds": folds, "oof": oof}


def summarize(runs: list[dict]) -> pd.DataFrame:
    rows = []
    metrics = ("macro_f1_corrected", "reliable_macro_f1_corrected", "macro_f1_plain", "balanced_accuracy",
               "mcc_corrected", "detection_rate", "false_alarm_rate", "fit_seconds", "rows_after_resampling")
    for run in runs:
        if not run["feasible"]:
            rows.append({"model": run["model"], "strategy": run["strategy"], "feasible": False})
            continue
        frame = pd.DataFrame(run["folds"])
        row = {"model": run["model"], "strategy": run["strategy"], "feasible": True, "n_folds": len(frame)}
        for m in metrics:
            row[f"{m}_mean"] = float(frame[m].mean())
            row[f"{m}_std"] = float(frame[m].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def fold_scores(run: dict, metric: str = PRIMARY) -> np.ndarray:
    return np.array([f[metric] for f in sorted(run["folds"], key=lambda f: f["fold"])])


def compare_to(reference: str, scores: dict[str, np.ndarray], ratio: float) -> pd.DataFrame:
    """Corrected t-test of every entry against ``reference`` (Holm over the comparisons)."""
    rows = []
    for name, s in scores.items():
        if name == reference:
            continue
        rows.append({"name": name, "vs": reference, **corrected_ttest(s, scores[reference], ratio)})
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = holm(table["p"].to_numpy())
    return table


def decide_strategy(scores: dict[str, np.ndarray], ratio: float) -> dict:
    """Amendment 2, item 4: keep class weighting unless a strategy is significantly and materially better."""
    if DEFAULT_STRATEGY not in scores:
        raise ValueError("the default strategy must have been run")
    tests = compare_to(DEFAULT_STRATEGY, scores, ratio)
    qualify = tests[(tests["p_holm"] < ALPHA) & (tests["mean_diff"] >= MIN_GAIN)] if len(tests) else tests
    if not len(qualify):
        chosen, reason = DEFAULT_STRATEGY, "no strategy is significantly (Holm) and materially (>= 0.005) better than class weighting"
    else:
        means = {n: float(np.mean(scores[n])) for n in qualify["name"]}
        best = max(means, key=means.get)
        close = [n for n in means if means[best] - means[n] < MIN_GAIN]
        chosen = min(close, key=SIMPLICITY.get)
        reason = (f"{best} has the best mean among the qualifying strategies"
                  + (f"; {chosen} is simpler and within 0.005 of it" if chosen != best else ""))
    return {"chosen": chosen, "reason": reason, "tests": tests}
