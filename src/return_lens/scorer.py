"""Train, evaluate, and serve the calibrated return-claim triage models."""

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .dataset import NOVEL_TYPOLOGY
from .features import FEATURE_COLUMNS, _query_features, extract_claim_features
from .schemas import FeatureContribution, MLScoreResult, ModelEvaluationReport, RiskTier

VAL_START = pd.Timestamp("2026-05-01")
TEST_START = pd.Timestamp("2026-08-01")
DEFAULT_PROB_THRESHOLD = 0.35
DEFAULT_ANOMALY_THRESHOLD = 0.65


def _positive_rate(decisions: np.ndarray) -> float:
    return float(decisions.mean()) if decisions.size else 0.0


@dataclass
class TriageScorer:
    classifier: LGBMClassifier
    calibrator: LogisticRegression
    scaler: StandardScaler
    isolation_forest: IsolationForest
    anomaly_floor: float
    anomaly_reference: float
    escalation_prob_threshold: float
    anomaly_threshold: float
    seed: int

    def risk_tier(self, probability: float, anomaly: float) -> RiskTier:
        probability_trigger = probability >= self.escalation_prob_threshold
        anomaly_trigger = anomaly >= self.anomaly_threshold
        if probability >= 0.70 or (probability_trigger and anomaly_trigger):
            return "high"
        return "medium" if probability_trigger or anomaly_trigger else "low"

    def predict_scores(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Compute calibrated probabilities and normalized anomaly scores in batch."""
        values = frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)
        margin = self.classifier.booster_.predict(values, raw_score=True, num_threads=1)
        probability = self.calibrator.predict_proba(np.asarray(margin).reshape(-1, 1))[:, 1]
        raw_anomaly = -self.isolation_forest.decision_function(self.scaler.transform(values))
        normalized = DEFAULT_ANOMALY_THRESHOLD * (
            (raw_anomaly - self.anomaly_floor) / (self.anomaly_reference - self.anomaly_floor)
        )
        anomaly = np.clip(normalized, 0.0, 1.0)
        return pd.DataFrame({
            "fraud_probability": probability,
            "anomaly_score": anomaly,
            "escalate_to_llm": (
                (probability >= self.escalation_prob_threshold)
                | (anomaly >= self.anomaly_threshold)
            ),
        }, index=frame.index)

    def score_claim(self, db_path: Path, claim_id: str) -> MLScoreResult:
        """Score one claim and return the strongest native TreeSHAP drivers."""
        start = perf_counter()
        features = extract_claim_features(db_path, claim_id)
        frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        scores = self.predict_scores(frame).iloc[0]
        probability = float(scores["fraud_probability"])
        anomaly = float(scores["anomaly_score"])
        probability_trigger = probability >= self.escalation_prob_threshold
        anomaly_trigger = anomaly >= self.anomaly_threshold
        reasons = []
        if probability_trigger:
            reasons.append("fraud_probability_threshold")
        if anomaly_trigger:
            reasons.append("anomaly_score_threshold")
        values = frame.to_numpy(dtype=float)
        contributions = self.classifier.booster_.predict(values, pred_contrib=True, num_threads=1)
        # The final column is the model's baseline margin, not a feature.
        shap = contributions[0, :-1]
        indices = np.argsort(-np.abs(shap), kind="stable")[:5]
        drivers = [
            FeatureContribution(
                feature=FEATURE_COLUMNS[index], value=float(values[0, index]),
                contribution=float(shap[index]),
                direction="increases_risk" if shap[index] >= 0 else "decreases_risk",
            )
            for index in indices
        ]
        return MLScoreResult(
            claim_id=claim_id, fraud_probability=probability, anomaly_score=anomaly,
            risk_tier=self.risk_tier(probability, anomaly),
            escalate_to_llm=bool(reasons), escalation_reasons=reasons,
            top_drivers=drivers, scoring_ms=(perf_counter() - start) * 1000,
        )


def load_labeled_frame(db_path: Path) -> pd.DataFrame:
    """Attach evaluation labels after computing all model inputs."""
    db_path = Path(db_path)
    uri = db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn, conn:
        conn.execute("BEGIN")
        features = _query_features(conn)
        labels = pd.read_sql_query("SELECT claim_id, is_abuse, typology FROM return_claims", conn)
    return features.merge(labels, on="claim_id", validate="one_to_one")


def train_scorer(
    db_path: Path,
    *,
    seed: int = 42,
    escalation_prob_threshold: float = DEFAULT_PROB_THRESHOLD,
    anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
) -> tuple[TriageScorer, ModelEvaluationReport]:
    """Fit on past claims, calibrate on validation, and evaluate once on held-out claims."""
    if not (0 <= escalation_prob_threshold <= 1 and 0 <= anomaly_threshold <= 1):
        raise ValueError("Escalation thresholds must be between 0 and 1.")
    frame = load_labeled_frame(db_path)
    dates = frame["claim_timestamp"]
    train = frame.loc[dates < VAL_START]
    val = frame.loc[(dates >= VAL_START) & (dates < TEST_START)]
    test = frame.loc[dates >= TEST_START]
    for name, split in (("train", train), ("validation", val), ("test", test)):
        if split["is_abuse"].nunique() != 2:
            raise ValueError(f"The {name} split must contain both classes.")

    columns = list(FEATURE_COLUMNS)
    x_train, x_val = train[columns], val[columns]
    classifier = LGBMClassifier(
        objective="binary", class_weight="balanced", n_estimators=120, num_leaves=15,
        learning_rate=0.05, min_child_samples=25, random_state=seed, n_jobs=1,
        deterministic=True, force_col_wise=True, verbosity=-1,
    )
    classifier.fit(x_train, train["is_abuse"])
    val_margin = classifier.booster_.predict(x_val, raw_score=True, num_threads=1)
    calibrator = LogisticRegression().fit(val_margin.reshape(-1, 1), val["is_abuse"])

    scaler = StandardScaler().fit(x_train.to_numpy())
    scaled_training = scaler.transform(x_train.to_numpy())
    isolation = IsolationForest(n_estimators=150, random_state=seed, n_jobs=1)
    isolation.fit(scaled_training)
    training_anomaly = -isolation.decision_function(scaled_training)
    floor, reference = np.quantile(training_anomaly, [0.05, 0.95])
    scorer = TriageScorer(
        classifier=classifier, calibrator=calibrator, scaler=scaler, isolation_forest=isolation,
        anomaly_floor=float(floor), anomaly_reference=float(max(reference, floor + 1e-12)),
        escalation_prob_threshold=escalation_prob_threshold, anomaly_threshold=anomaly_threshold,
        seed=seed,
    )
    report = _evaluate(scorer, test, len(train), len(val))
    return scorer, report


def _evaluate(scorer: TriageScorer, test: pd.DataFrame, train_rows: int,
              val_rows: int) -> ModelEvaluationReport:
    scores = scorer.predict_scores(test)
    y = test["is_abuse"].to_numpy(dtype=bool)
    probability = scores["fraud_probability"].to_numpy()
    supervised = probability >= scorer.escalation_prob_threshold
    hybrid = scores["escalate_to_llm"].to_numpy()
    novel = test["typology"].to_numpy() == NOVEL_TYPOLOGY
    top = np.argsort(-probability, kind="stable")[:math.ceil(len(y) * 0.10)]
    return ModelEvaluationReport(
        train_rows=train_rows, val_rows=val_rows, test_rows=len(test),
        pr_auc=float(average_precision_score(y, probability)),
        roc_auc=float(roc_auc_score(y, probability)), brier_score=float(brier_score_loss(y, probability)),
        precision_at_top_10pct=float(y[top].mean()), recall_at_threshold=_positive_rate(supervised[y]),
        auto_approve_rate=_positive_rate(~hybrid),
        novel_anomaly_recall_supervised_only=_positive_rate(supervised[novel]),
        novel_anomaly_recall_hybrid=_positive_rate(hybrid[novel]),
    )


def save_artifacts(model_dir: Path, scorer: TriageScorer, report: ModelEvaluationReport) -> None:
    """Write self-contained inference artifacts and JSON summaries."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "classifier": "LightGBM", "calibration": "sigmoid", "anomaly_model": "IsolationForest",
        "anomaly_floor": scorer.anomaly_floor, "anomaly_reference": scorer.anomaly_reference,
        "feature_columns": list(FEATURE_COLUMNS), "seed": scorer.seed,
        "validation_start": VAL_START.date().isoformat(), "test_start": TEST_START.date().isoformat(),
        "escalation_prob_threshold": scorer.escalation_prob_threshold,
        "anomaly_threshold": scorer.anomaly_threshold,
    }
    with NamedTemporaryFile(dir=model_dir, delete=False) as temp:
        staging = Path(temp.name)
    try:
        joblib.dump(scorer, staging, compress=3)
        (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (model_dir / "evaluation.json").write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        staging.replace(model_dir / "scorer.joblib")
    finally:
        staging.unlink(missing_ok=True)


def load_scorer(model_dir: Path) -> TriageScorer:
    """Reload a locally trained and trusted inference bundle."""
    scorer = joblib.load(Path(model_dir) / "scorer.joblib")
    if not isinstance(scorer, TriageScorer):
        raise TypeError("The artifact does not contain a TriageScorer.")
    return scorer
