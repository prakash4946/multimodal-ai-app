
"""Optional pretrained-CLIP interface -- NOT USED in this project.

No pretrained model is downloaded or run here; all results come from the
from-scratch contrastive encoder in src/model.py trained on synthetic
pairs. This stub only documents where a real CLIP backbone would plug in
(replacing image_features/Vocabulary+bow with CLIP's image/text towers,
keeping the same embedding/retrieval interface).
"""


class PretrainedCLIPEncoder:  # pragma: no cover - intentionally unused
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Pretrained CLIP is not used in this project; see src/model.py "
            "for the from-scratch contrastive encoder that produced all "
            "reported results.")
