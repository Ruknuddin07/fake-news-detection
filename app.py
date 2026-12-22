"""Fake News Detection command-line demo."""

import argparse
import sys
import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

LABELS = ["reliable", "unreliable"]


def load_data(path):
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    texts = [(row.get("text") or "").strip() for row in rows]
    labels = [(row.get("label") or "").strip() for row in rows]
    if not all(texts) or set(labels) != set(LABELS):
        raise ValueError("Provide nonempty texts and both supported labels.")
    if len({text.casefold() for text in texts}) != len(texts):
        raise ValueError("Remove duplicate texts before training or evaluation.")
    return texts, labels


def train(texts, labels):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                         LogisticRegression(max_iter=500)).fit(texts, labels)


def evaluate(texts, labels):
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels)
    predicted = train(x_train, y_train).predict(x_test)
    return dict(test_rows=len(y_test), label_order=LABELS,
                confusion_matrix=confusion_matrix(y_test, predicted, labels=LABELS).tolist(),
                balanced_accuracy=balanced_accuracy_score(y_test, predicted),
                macro_f1=f1_score(y_test, predicted, average="macro"))


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/news.csv")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--text")
    action.add_argument("--evaluate", action="store_true")
    if not argv:
        argv = ["--evaluate"]
    args = parser.parse_args(argv)
    try:
        texts, labels = load_data(args.data)
        if args.evaluate:
            result = evaluate(texts, labels)
        else:
            if not args.text.strip():
                raise ValueError("Provide a nonempty headline or article.")
            model = train(texts, labels)
            result = dict(predicted_label=str(model.predict([args.text])[0]))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
