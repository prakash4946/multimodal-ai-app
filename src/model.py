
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


MAX_DIM = 4_096
MAX_ROWS = 1_000_000


def _check_dim(value, name):
    if (not isinstance(value, int) or isinstance(value, bool)
            or not 1 <= value <= MAX_DIM):
        raise ValueError(f"{name} must be an integer in [1, {MAX_DIM}]")


def _finite_matrix(values, name, width=None):
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[0] > MAX_ROWS \
            or (width is not None and arr.shape[1] != width) \
            or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 2-D matrix"
                         + (f" with {width} columns" if width else ""))
    return arr


def _check_training(epochs, lr, batch=None):
    if (not isinstance(epochs, int) or isinstance(epochs, bool)
            or not 1 <= epochs <= 100_000):
        raise ValueError("epochs must be an integer in [1, 100000]")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if batch is not None and (not isinstance(batch, int)
                              or isinstance(batch, bool)
                              or not 1 <= batch <= MAX_ROWS):
        raise ValueError(f"batch must be an integer in [1, {MAX_ROWS}]")


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


class ContrastiveEncoder:
    def __init__(self, image_dim: int, text_dim: int, embed_dim: int = 32,
                 temperature: float = 0.1, seed: int = 5):
        _check_dim(image_dim, "image_dim")
        _check_dim(text_dim, "text_dim")
        _check_dim(embed_dim, "embed_dim")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.image_dim, self.text_dim = image_dim, text_dim
        rng = np.random.default_rng(seed)
        self.W_img = rng.normal(0, 0.1, (image_dim, embed_dim))
        self.W_txt = rng.normal(0, 0.1, (text_dim, embed_dim))
        self.temperature = temperature

    def encode_image(self, feats):
        return _normalise(_finite_matrix(feats, "image features",
                                         self.image_dim) @ self.W_img)

    def encode_text(self, feats):
        return _normalise(_finite_matrix(feats, "text features",
                                         self.text_dim) @ self.W_txt)

    def fit(self, img_feats, txt_feats, epochs: int = 250, lr: float = 0.01,
            batch: int = 256, seed: int = 7) -> list[float]:
        _check_training(epochs, lr, batch)
        img_feats = _finite_matrix(img_feats, "img_feats", self.image_dim)
        txt_feats = _finite_matrix(txt_feats, "txt_feats", self.text_dim)
        if len(img_feats) != len(txt_feats):
            raise ValueError("img_feats and txt_feats must be aligned")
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
        _check_dim(dim, "dim")
        _check_dim(n_classes, "n_classes")
        self.dim, self.n_classes = dim, n_classes
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.05, (dim, n_classes))
        self.b = np.zeros(n_classes)

    def fit(self, X, y, epochs: int = 300, lr: float = 0.02):
        _check_training(epochs, lr)
        X = _finite_matrix(X, "X", self.dim)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or y.min() < 0 \
                or y.max() >= self.n_classes \
                or not np.all(y == y.astype(int)):
            raise ValueError("y must be integer class ids aligned with X")
        y = y.astype(int)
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
    query_emb = _finite_matrix(query_emb, "query_emb")
    gallery_emb = _finite_matrix(gallery_emb, "gallery_emb",
                                 query_emb.shape[1])
    query_labels = np.asarray(query_labels)
    gallery_labels = np.asarray(gallery_labels)
    if len(query_labels) != len(query_emb) \
            or len(gallery_labels) != len(gallery_emb):
        raise ValueError("labels must be aligned with embeddings")
    if any(not isinstance(k, int) or isinstance(k, bool)
           or not 1 <= k <= len(gallery_emb) for k in ks):
        raise ValueError("each k must be in [1, gallery size]")
    sims = query_emb @ gallery_emb.T
    order = np.argsort(-sims, axis=1)
    hits = {k: 0 for k in ks}
    for i in range(len(query_labels)):
        ranked_labels = gallery_labels[order[i]]
        for k in ks:
            hits[k] += int(query_labels[i] in ranked_labels[:k])
    return {f"recall@{k}": round(hits[k] / len(query_labels), 4) for k in ks}
