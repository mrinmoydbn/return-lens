import numpy as np
import pytest

from return_lens.dataset import KNOWN_TYPOLOGIES, NOVEL_TYPOLOGY
from return_lens.features import FEATURE_COLUMNS, extract_claim_features
from return_lens.schemas import MLScoreResult, ModelEvaluationReport
from return_lens.scorer import TEST_START, load_labeled_frame, load_scorer, save_artifacts


@pytest.fixture(scope="module")
def held_out(warehouse, trained):
    scorer, _ = trained
    frame = load_labeled_frame(warehouse)
    test = frame.loc[frame["claim_timestamp"] >= TEST_START]
    return test.join(scorer.predict_scores(test))


def test_held_out_metrics_and_novel_recall(trained, held_out):
    scorer, report = trained
    assert (report.train_rows, report.val_rows, report.test_rows) == (2908, 546, 546)
    assert report.pr_auc > held_out["is_abuse"].mean() + 0.30
    assert report.roc_auc > 0.75
    assert report.auto_approve_rate == pytest.approx((~held_out["escalate_to_llm"]).mean())
    novel = held_out.loc[held_out["typology"] == NOVEL_TYPOLOGY]
    assert report.novel_anomaly_recall_supervised_only == pytest.approx(
        (novel["fraud_probability"] >= scorer.escalation_prob_threshold).mean()
    )
    assert report.novel_anomaly_recall_hybrid == pytest.approx(novel["escalate_to_llm"].mean())
    assert report.novel_anomaly_recall_hybrid > report.novel_anomaly_recall_supervised_only


def test_roundtrip_and_native_shap(tmp_path, warehouse, trained, held_out):
    scorer, report = trained
    save_artifacts(tmp_path, scorer, report)
    reloaded = load_scorer(tmp_path)
    known = held_out.loc[
        held_out["typology"].isin(KNOWN_TYPOLOGIES) & (held_out["fraud_probability"] >= 0.70)
    ].iloc[0]
    claim_id = known["claim_id"]
    original = scorer.score_claim(warehouse, claim_id)
    result = reloaded.score_claim(warehouse, claim_id)
    assert result.model_dump(exclude={"scoring_ms"}) == original.model_dump(exclude={"scoring_ms"})
    assert MLScoreResult.model_validate_json(result.model_dump_json()) == result
    saved_report = ModelEvaluationReport.model_validate_json(
        (tmp_path / "evaluation.json").read_text(encoding="utf-8")
    )
    assert saved_report == report
    assert result.risk_tier == "high" and result.escalate_to_llm and result.scoring_ms > 0
    assert result.fraud_probability == pytest.approx(known["fraud_probability"])
    assert result.anomaly_score == pytest.approx(known["anomaly_score"])

    features = extract_claim_features(warehouse, claim_id)
    values = np.array([[features[name] for name in FEATURE_COLUMNS]])
    booster = reloaded.classifier.booster_
    native = booster.predict(values, pred_contrib=True, num_threads=1)[0]
    assert native.sum() == pytest.approx(booster.predict(values, raw_score=True, num_threads=1)[0])
    strongest = np.argsort(-np.abs(native[:-1]), kind="stable")[:5]
    assert [driver.feature for driver in result.top_drivers] == [FEATURE_COLUMNS[i] for i in strongest]
    for driver, index in zip(result.top_drivers, strongest):
        assert driver.value == features[driver.feature]
        assert driver.contribution == pytest.approx(native[index])
        assert driver.direction == ("increases_risk" if native[index] >= 0 else "decreases_risk")


def test_auto_approval_and_anomaly_only_escalation(warehouse, trained, held_out):
    scorer, _ = trained
    low = held_out.loc[(held_out["is_abuse"] == 0) & ~held_out["escalate_to_llm"]].iloc[0]
    result = scorer.score_claim(warehouse, low["claim_id"])
    assert result.risk_tier == "low"
    assert not result.escalate_to_llm and not result.escalation_reasons
    assert result.fraud_probability < scorer.escalation_prob_threshold
    assert result.anomaly_score < scorer.anomaly_threshold

    novel = held_out.loc[
        (held_out["typology"] == NOVEL_TYPOLOGY)
        & (held_out["fraud_probability"] < scorer.escalation_prob_threshold)
        & held_out["escalate_to_llm"]
    ].iloc[0]
    result = scorer.score_claim(warehouse, novel["claim_id"])
    assert result.risk_tier == "medium" and result.escalate_to_llm
    assert result.escalation_reasons == ["anomaly_score_threshold"]
