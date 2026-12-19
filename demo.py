
"""Train contrastive alignment + fusion classifier; evaluate classification
(image-only / text-only / fusion) and cross-modal retrieval. Writes
results.json.
"""
import json
from pathlib import Path
import numpy as np

from src.data import N_CLASSES, Vocabulary, image_features, make_dataset
from src.model import ContrastiveEncoder, SoftmaxClassifier, semantic_recall_at_k


def main() -> None:
    data = make_dataset(n=2000, seed=31)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(data["labels"]))
    test_idx, train_idx = idx[:400], idx[400:]
    vocab = Vocabulary([data["captions"][i] for i in train_idx])
    img_feats = image_features(data["images"])
    txt_feats = vocab.bow(data["captions"])
    y = data["labels"]

    encoder = ContrastiveEncoder(img_feats.shape[1], txt_feats.shape[1])
    losses = encoder.fit(img_feats[train_idx], txt_feats[train_idx])
    print(f"contrastive loss {losses[0]:.4f} -> {losses[-1]:.4f}")

    emb_img = encoder.encode_image(img_feats)
    emb_txt = encoder.encode_text(txt_feats)
    fused = np.hstack([emb_img, emb_txt])

    accuracies = {}
    for name, feats in (("image_only", emb_img), ("text_only", emb_txt),
                        ("fusion", fused)):
        clf = SoftmaxClassifier(feats.shape[1], N_CLASSES).fit(
            feats[train_idx], y[train_idx])
        accuracies[name] = round(clf.accuracy(feats[test_idx], y[test_idx]), 4)
        print(name, "accuracy", accuracies[name])

    text_to_image = semantic_recall_at_k(
        emb_txt[test_idx], emb_img[test_idx], y[test_idx], y[test_idx])
    image_to_text = semantic_recall_at_k(
        emb_img[test_idx], emb_txt[test_idx], y[test_idx], y[test_idx])
    print("text->image", text_to_image)
    print("image->text", image_to_text)

    results = {
        "data": "synthetic image-caption pairs: 2000 coloured-shape images "
                "with templated captions, 16 shape+colour classes, "
                "1600 train / 400 test",
        "vocabulary_size": len(vocab),
        "contrastive_loss_first_epoch": round(losses[0], 4),
        "contrastive_loss_last_epoch": round(losses[-1], 4),
        "classification_accuracy": accuracies,
        "retrieval_semantic_same_class": {
            "text_to_image": text_to_image,
            "image_to_text": image_to_text,
            "gallery_size": int(len(test_idx)),
        },
        "pretrained_models_used": "none (CLIP interface stub is not used)",
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print("Wrote results.json")


if __name__ == "__main__":
    main()
