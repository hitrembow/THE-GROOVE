"""Conservatively report external candidate labels without changing production taxonomy."""
import argparse
import json
from pathlib import Path

from classify import load_split
from common import DATA, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=str(DATA / "splits.csv"))
    parser.add_argument("--evaluation", default=str(DATA / "evaluation.json"))
    parser.add_argument("--output", default=str(ROOT / "candidate_taxonomy.json"))
    args = parser.parse_args()
    rows = load_split(args.split)
    evaluation = json.loads(Path(args.evaluation).read_text())
    classes = evaluation["candidate_training_classes"]
    test_rows = [r for r in rows if r["split"] == "test"]
    train_rows = [r for r in rows if r["split"] == "train"]
    if (sorted({r["source_group"] for r in test_rows}) != evaluation["test_source_groups"] or
            sorted(r["sha256"] for r in test_rows) != evaluation["test_sha256"] or
            len(test_rows) != evaluation["test_count"] or
            sorted({r["source_group"] for r in train_rows}) != evaluation["candidate_training_source_groups"] or
            sorted({r["instrumento"] for r in train_rows}) != classes):
        raise ValueError("Evaluation does not match the current split")
    labels = {}
    for label in ("agogo", "cabasa", "claves", "cowbell", "darbuka", "timbale"):
        train = {r["source_group"] for r in rows if r["split"] == "train" and r["instrumento"] == label}
        test = {r["source_group"] for r in rows if r["split"] == "test" and r["instrumento"] == label}
        stats = evaluation["candidate"]["per_class"].get(label)
        independent = bool(train and test and not train & test and label in classes and stats and
                           stats["support"] >= 5 and evaluation["test_count"] > stats["support"])
        eligible = independent and all(stats[k] >= .8 for k in ("precision", "recall", "f1"))
        labels[label] = {"status": "eligible_for_proposal" if eligible else "observation",
                         "train_source_groups": sorted(train), "test_source_groups": sorted(test),
                         "metrics": stats, "independent_evidence": independent}
    Path(args.output).write_text(json.dumps({
        "scope": "research only; no production integration or authorization",
        "rule": "independent train/test source groups, >=5 test positives and test negatives, "
                "precision, recall and F1 each >=0.80",
        "labels": labels}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
