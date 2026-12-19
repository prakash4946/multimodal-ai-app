# multimodal-ai-app

A small multimodal system that aligns images and text in a shared
embedding space using the **contrastive (InfoNCE) objective popularised
by CLIP — implemented from scratch** in numpy, trained on synthetic
image–caption pairs. It supports cross-modal retrieval (text→image and
image→text) and a fusion classifier that combines both modalities.

**No pretrained model is used.** `clip_interface.py` is a labelled stub
showing where a real CLIP backbone would plug in; it is not run and no
result here comes from it.

Data are **synthetic**: 2,000 16×16 RGB images of coloured shapes
(4 shapes × 4 colours = 16 classes) with templated captions
("a small red circle in the top left", with word-order/filler variation).

## Approach

- `src/data.py` — pair generator; image features = 8×8 downsampled
  grayscale + mean shape colour + shape statistics
  (area, bounding-box extent, centroid; 73-dim); text features = L2-normalised
  bag-of-words over a 27-word vocabulary.
- `src/model.py`
  - `ContrastiveEncoder`: linear image/text projection towers into a
    shared 32-dim space, symmetric InfoNCE loss, manual gradients through
    the L2 normalisation, Adam.
  - `SoftmaxClassifier`: multinomial logistic regression on image-only,
    text-only, or concatenated (fusion) embeddings.
  - `semantic_recall_at_k`: same-class retrieval recall.
- `demo.py` — 1,600 train / 400 test split; reports classification
  accuracy per modality and both retrieval directions.

## How to run

```bash
pip install -r requirements.txt
python3 demo.py                       # writes results.json
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

Contrastive loss 5.097 → 2.2267

Classification accuracy (16 shape+colour classes, 400 test pairs):

| Input | Accuracy |
|---|---|
| Image only | 0.8425 |
| Text only | 1.0 |
| Fusion (image + text) | 1.0 |

Cross-modal retrieval over the 400-item test gallery (semantic recall:
a same shape+colour item in the top-k):

| Direction | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| Text → image | 0.9525 | 1.0 | 1.0 |
| Image → text | 0.82 | 0.915 | 0.965 |

Text-only accuracy is near-ceiling because captions literally name the
shape and colour; the interesting signals are image-only accuracy (the
visual tower must ground shape+colour from pixels) and retrieval, which
only works if the two towers genuinely align.

## Limitations

- Synthetic templated captions and procedural images: vocabulary is tiny,
  there is no linguistic ambiguity, occlusion or real-world visual variety.
  Nothing here estimates performance on real image–text data.
- Hand-crafted image features and bag-of-words text (no word order, no
  learned visual features); linear projection towers. A real system uses
  CNN/ViT + transformer towers — the contrastive training loop and
  retrieval interface are the transferable parts.
- Semantic (same-class) retrieval recall, not exact-pair recall: many
  synthetic pairs share a class and near-identical captions, so exact-pair
  recall would mostly measure tie-breaking.
- Fusion is simple concatenation; no cross-attention between modalities.
