"""Build the local warehouse, persist Stage 1 models, and score test examples."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from return_lens.dataset import KNOWN_TYPOLOGIES, NOVEL_TYPOLOGY, generate_database
from return_lens.scorer import (
    DEFAULT_ANOMALY_THRESHOLD,
    DEFAULT_PROB_THRESHOLD,
    TEST_START,
    load_labeled_frame,
    load_scorer,
    save_artifacts,
    train_scorer,
)


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Regenerate the synthetic warehouse.")
    parser.add_argument("--db-path", type=Path, default=os.getenv("DATABASE_PATH", "data/returns.db"))
    parser.add_argument("--model-dir", type=Path, default=os.getenv("MODEL_DIR", "artifacts"))
    args = parser.parse_args()
    db_path = ROOT / args.db_path
    model_dir = ROOT / args.model_dir
    if args.rebuild or not db_path.exists():
        generate_database(db_path)
    scorer, report = train_scorer(
        db_path,
        escalation_prob_threshold=float(os.getenv("ESCALATION_PROB_THRESHOLD", DEFAULT_PROB_THRESHOLD)),
        anomaly_threshold=float(os.getenv("ANOMALY_THRESHOLD", DEFAULT_ANOMALY_THRESHOLD)),
    )
    save_artifacts(model_dir, scorer, report)
    print("Held-out evaluation")
    print(report.model_dump_json(indent=2))
    lift = report.novel_anomaly_recall_hybrid - report.novel_anomaly_recall_supervised_only
    print(f"Novel-anomaly recall lift: {lift * 100:+.1f} percentage points")

    scorer = load_scorer(model_dir)
    frame = load_labeled_frame(db_path)
    test = frame.loc[frame["claim_timestamp"] >= TEST_START]
    test = test.join(scorer.predict_scores(test))
    probability = test["fraud_probability"]
    anomaly = test["anomaly_score"]
    high = (probability >= 0.70) | (
        (probability >= scorer.escalation_prob_threshold) & (anomaly >= scorer.anomaly_threshold)
    )
    low_legit = test.loc[(test["is_abuse"] == 0) & ~test["escalate_to_llm"] & ~high]
    high_known = test.loc[test["typology"].isin(KNOWN_TYPOLOGIES) & high & test["escalate_to_llm"]]
    novel = test.loc[test["typology"] == NOVEL_TYPOLOGY]
    novel = novel.assign(
        anomaly_only=(novel["fraud_probability"] < scorer.escalation_prob_threshold)
        & novel["escalate_to_llm"]
    ).sort_values(["anomaly_only", "anomaly_score"], ascending=False)
    examples = (
        ("Low-risk legitimate auto-approve", low_legit),
        ("High-risk known abuse", high_known),
        ("Test-only anomaly", novel),
    )
    for title, claims in examples:
        if claims.empty:
            print(f"\n{title}: no matching test claim at the configured thresholds.")
            continue
        claim = claims.iloc[0]
        print(f"\n{title} ({claim['typology']})")
        print(scorer.score_claim(db_path, claim["claim_id"]).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
