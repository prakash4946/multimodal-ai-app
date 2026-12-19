
"""Contrastive image-text alignment (CLIP-style objective, from scratch)
plus a fusion classifier.

Two linear projection towers map image features and caption bag-of-words
into a shared 32-dim embedding space, trained with the symmetric InfoNCE
loss used by CLIP -- but on synthetic data with hand-crafted features and
no pretrained weights. Gradients through the L2 normalisation and the
cross-entropy are derived and implemented manually; optimisation is Adam.

NOTE: an interface to a real pretrained CLIP model is sketched in
clip_interface.py but is NOT used anywhere in this project.
"""
from __future__ import annotations
import numpy as np


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


class ContrastiveEncoder:
    def __init__(self, image_dim: int, text_dim: int, embed_dim: int = 32,
                 temperature: float = 0.1, seed: int = 5):
        rng = np.random.default_rng(seed)
        self.W_img = rng.normal(0, 0.1, (image_dim, embed_dim))
        self.W_txt = rng.normal(0, 0.1, (text_dim, embed_dim))
        self.temperature = temperature

    def encode_image(self, feats): return _normalise(feats @ self.W_img)
    def encode_text(self, feats): return _normalise(feats @ self.W_txt)

    def fit(self, img_feats, txt_feats, epochs: int = 250, lr: float = 0.01,
            batch: int = 256, seed: int = 7) -> list[float]:
        rng = np.random.default_rng(seed)
        params = [self.W_img, self.W_txt]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step, losses = 0, []
        n = len(img_feats)
        for _ in range(epochs):
            order = rng.permutation(n)
            epoch_loss, batches = 0.0, 0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, tb = img_feats[idx], txt_feats[idx]
                a, b = xb @ self.W_img, tb @ self.W_txt
                na = np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
                nb = np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
                emb_i, emb_t = a / na, b / nb
                logits = emb_i @ emb_t.T / self.temperature
                # symmetric cross-entropy, targets = diagonal
                def softmax_rows(z):
                    z = z - z.max(1, keepdims=True)
                    e = np.exp(z)
                    return e / e.sum(1, keepdims=True)
                p_rows = softmax_rows(logits)        # image -> text
                p_cols = softmax_rows(logits.T)      # text -> image
                bs = len(idx)
                loss = -(np.log(np.diag(p_rows) + 1e-12).mean()
                         + np.log(np.diag(p_cols) + 1e-12).mean()) / 2
                epoch_loss += loss; batches += 1
                dlogits = (p_rows + p_cols.T) / 2
                dlogits[np.arange(bs), np.arange(bs)] -= 1
                dlogits /= bs * self.temperature
                d_emb_i = dlogits @ emb_t
                d_emb_t = dlogits.T @ emb_i
                # gradient through L2 normalisation
                da = (d_emb_i - emb_i * np.sum(d_emb_i * emb_i, 1, keepdims=True)) / na
                db = (d_emb_t - emb_t * np.sum(d_emb_t * emb_t, 1, keepdims=True)) / nb
                grads = [xb.T @ da, tb.T @ db]
                step += 1
                for i in range(2):
                    m[i] = 0.9 * m[i] + 0.1 * grads[i]
                    v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                    params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / \
                        (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
                self.W_img, self.W_txt = params
            losses.append(epoch_loss / batches)
        return losses


class SoftmaxClassifier:
    """Multinomial logistic regression, manual gradient descent (Adam)."""

    def __init__(self, dim: int, n_classes: int, seed: int = 3):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.05, (dim, n_classes))
        self.b = np.zeros(n_classes)

    def fit(self, X, y, epochs: int = 300, lr: float = 0.02):
        mW, vW = np.zeros_like(self.W), np.zeros_like(self.W)
        mb, vb = np.zeros_like(self.b), np.zeros_like(self.b)
        n = len(y)
        for step in range(1, epochs + 1):
            logits = X @ self.W + self.b
            logits -= logits.max(1, keepdims=True)
            probs = np.exp(logits); probs /= probs.sum(1, keepdims=True)
            probs[np.arange(n), y] -= 1
            probs /= n
            gW, gb = X.T @ probs, probs.sum(0)
            for param, grad, m, v in ((self.W, gW, mW, vW), (self.b, gb, mb, vb)):
                m[:] = 0.9 * m + 0.1 * grad
                v[:] = 0.999 * v + 0.001 * grad ** 2
                param -= lr * (m / (1 - 0.9 ** step)) / \
                    (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        return self

    def accuracy(self, X, y) -> float:
        return float(np.mean(np.argmax(X @ self.W + self.b, axis=1) == y))


def semantic_recall_at_k(query_emb, gallery_emb, query_labels,
                         gallery_labels, ks=(1, 5, 10)) -> dict:
    """Fraction of queries with a same-class gallery item in the top-k.

    Semantic (same shape+colour) rather than exact-pair retrieval, because
    many synthetic pairs share a class and near-identical captions.
    """
    sims = query_emb @ gallery_emb.T
    order = np.argsort(-sims, axis=1)
    hits = {k: 0 for k in ks}
    for i in range(len(query_labels)):
        ranked_labels = gallery_labels[order[i]]
        for k in ks:
            hits[k] += int(query_labels[i] in ranked_labels[:k])
    return {f"recall@{k}": round(hits[k] / len(query_labels), 4) for k in ks}
