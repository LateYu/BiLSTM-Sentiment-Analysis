"""无需原始数据，检查编码、随附模型和批量预测。"""
import csv
import unittest

from config import ROOT
from dataset import encode
from predict import load_model, predict, predict_batch


class ProjectTests(unittest.TestCase):
    def test_encoding(self):
        ids, length = encode("   ", {}, 3)
        self.assertEqual((ids.tolist(), length), ([1, 0, 0], 1))
        ids, length = encode("好 好 好", {"好": 2}, 2)
        self.assertEqual((ids.tolist(), length), ([2, 2], 2))

    def test_predictions(self):
        model_args = load_model()
        with (ROOT / "sample_reviews.csv").open(encoding="utf-8-sig") as file:
            texts = [row["review"] for row in csv.DictReader(file)]
        self.assertTrue(texts)
        results = predict_batch(texts, *model_args)
        self.assertEqual(len(results), len(texts))
        for text, result in zip(texts, results):
            self.assertIn(result["label"], (0, 1))
            self.assertAlmostEqual(result["positive"] + result["negative"], 1, places=5)
            single = predict(text, *model_args)
            self.assertAlmostEqual(single["positive"], result["positive"], delta=1e-4)
            print(f"{text} → {result['sentiment']} {result['confidence']:.2%}")


if __name__ == "__main__":
    unittest.main()
