
import unittest
import numpy as np

from src.data import Vocabulary, draw, image_features, make_dataset, tokenize
from src.model import (ContrastiveEncoder, SoftmaxClassifier,
                       semantic_recall_at_k)


class TestData(unittest.TestCase):
    def test_tokenize_and_bow(self):
        self.assertEqual(tokenize("A Red Circle!"), ["a", "red", "circle"])
        vocab = Vocabulary(["a red circle", "a blue square"])
        bow = vocab.bow(["red circle", "unknown words here"])
        self.assertEqual(bow.shape, (2, len(vocab)))
        self.assertAlmostEqual(float(np.linalg.norm(bow[0])), 1.0, places=5)
        self.assertEqual(float(bow[1].sum()), 0.0)

    def test_image_feature_shape(self):
        data = make_dataset(n=20, seed=1)
        feats = image_features(data["images"])
        self.assertEqual(feats.shape, (20, 73))
        self.assertEqual(len(data["captions"]), 20)


class TestModel(unittest.TestCase):
    def test_contrastive_loss_decreases_and_embeddings_normalised(self):
        data = make_dataset(n=400, seed=2)
        vocab = Vocabulary(data["captions"])
        img, txt = image_features(data["images"]), vocab.bow(data["captions"])
        enc = ContrastiveEncoder(img.shape[1], txt.shape[1])
        losses = enc.fit(img, txt, epochs=30)
        self.assertLess(losses[-1], losses[0])
        emb = enc.encode_image(img)
        np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)

    def test_semantic_recall_perfect(self):
        emb = np.eye(4)
        labels = np.array([0, 1, 2, 3])
        out = semantic_recall_at_k(emb, emb, labels, labels, ks=(1,))
        self.assertEqual(out["recall@1"], 1.0)

    def test_softmax_classifier_learns(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (300, 6))
        y = np.argmax(X[:, :3], axis=1)
        clf = SoftmaxClassifier(6, 3).fit(X, y, epochs=200)
        self.assertGreater(clf.accuracy(X, y), 0.9)


class TestInputValidation(unittest.TestCase):
    def test_image_features_rejects_wrong_shape_and_non_finite(self):
        with self.assertRaisesRegex(ValueError, "16, 16, 3"):
            image_features(np.zeros((2, 8, 8, 3), np.float32))
        bad = np.zeros((1, 16, 16, 3), np.float32); bad[0, 0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            image_features(bad)
        with self.assertRaises(ValueError):
            make_dataset(n=10**9)
        with self.assertRaises(ValueError):
            draw(99, "red", 8, 8, 3, np.random.default_rng(0))

    def test_encoder_bounds(self):
        with self.assertRaisesRegex(ValueError, "temperature"):
            ContrastiveEncoder(4, 4, temperature=0)
        with self.assertRaises(ValueError):
            ContrastiveEncoder(10**9, 4)
        enc = ContrastiveEncoder(4, 4)
        with self.assertRaisesRegex(ValueError, "columns"):
            enc.encode_image(np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, "aligned"):
            enc.fit(np.zeros((3, 4)), np.zeros((2, 4)), epochs=1)

    def test_classifier_and_recall_bounds(self):
        clf = SoftmaxClassifier(4, 3)
        with self.assertRaisesRegex(ValueError, "class ids"):
            clf.fit(np.zeros((3, 4)), np.array([0, 1, 99]), epochs=1)
        emb = np.eye(4); labels = np.array([0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, "gallery"):
            semantic_recall_at_k(emb, emb, labels, labels, ks=(99,))


if __name__ == "__main__":
    unittest.main()
