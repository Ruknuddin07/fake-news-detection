import unittest
from pathlib import Path
from app import LABELS, evaluate, load_data, train


class ProjectTests(unittest.TestCase):
    def test_held_out_metrics_and_prediction(self):
        texts, labels = load_data(Path("data/news.csv"))
        result = evaluate(texts, labels)
        self.assertEqual(sum(map(sum, result["confusion_matrix"])), result["test_rows"])
        self.assertGreaterEqual(result["macro_f1"], 0)
        self.assertLessEqual(result["macro_f1"], 1)
        self.assertIn(train(texts, labels).predict(["agency publishes report"])[0], LABELS)


if __name__ == "__main__":
    unittest.main()
