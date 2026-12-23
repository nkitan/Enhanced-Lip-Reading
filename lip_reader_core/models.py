from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VsrModelSpec:
    """Descriptor for a modern visual speech recognition (VSR) architecture."""

    key: str
    name: str
    family: str
    reference_url: str
    modalities: tuple[str, ...]
    lrs3_wer_range: str
    recommended: bool
    notes: str


SOTA_VSR_MODELS: dict[str, VsrModelSpec] = {
    "auto-avsr": VsrModelSpec(
        key="auto-avsr",
        name="Auto-AVSR (Conformer VSR / AV-ASR)",
        family="Auto-AVSR",
        reference_url="https://github.com/mpc001/auto_avsr",
        modalities=("video", "audio-video"),
        lrs3_wer_range="~17-20%",
        recommended=True,
        notes="Practical end-to-end Conformer baseline with pseudo-labeled scaling.",
    ),
    "av-hubert": VsrModelSpec(
        key="av-hubert",
        name="AV-HuBERT Large",
        family="AV-HuBERT",
        reference_url="https://facebookresearch.github.io/av_hubert/",
        modalities=("video", "audio-video"),
        lrs3_wer_range="~26-29%",
        recommended=False,
        notes="Self-supervised masked prediction backbone strong in low-resource regimes.",
    ),
    "vallr": VsrModelSpec(
        key="vallr",
        name="VALLR (Phoneme Video Transformer + LLM)",
        family="VALLR",
        reference_url="https://openaccess.thecvf.com/content/CVPR2025/html/Thomas_VALLR_Visual_ASR_Language_Model_for_Lip_Reading_CVPR_2025_paper.html",
        modalities=("video", "text"),
        lrs3_wer_range="SOTA low-data",
        recommended=True,
        notes="Predicts CTC phonemes first, then decodes coherent text via fine-tuned LLM.",
    ),
    "dllm-vsr": VsrModelSpec(
        key="dllm-vsr",
        name="DLLM-VSR (Diffusion LLM Decoder)",
        family="DLLM-VSR",
        reference_url="https://arxiv.org/abs/2506.00000",
        modalities=("video", "text"),
        lrs3_wer_range="SOTA bidirectional",
        recommended=False,
        notes="Non-sequential bidirectional decoding resolves viseme ambiguity using context.",
    ),
}

DEFAULT_VSR_MODEL_KEY = "auto-avsr"


def resolve_vsr_model(key: str | None = None) -> VsrModelSpec:
    """Return the requested VSR model spec, defaulting to Auto-AVSR."""
    if key is None:
        return SOTA_VSR_MODELS[DEFAULT_VSR_MODEL_KEY]
    if not isinstance(key, str):
        raise ValueError("model key must be a string")
    normalized = key.strip().lower()
    if not normalized:
        return SOTA_VSR_MODELS[DEFAULT_VSR_MODEL_KEY]
    if normalized not in SOTA_VSR_MODELS:
        raise ValueError(
            f"Unsupported VSR model '{key}'. Available: {', '.join(sorted(SOTA_VSR_MODELS))}"
        )
    return SOTA_VSR_MODELS[normalized]


def list_vsr_models(*, recommended_only: bool = False) -> list[VsrModelSpec]:
    """Return VSR model specs sorted by key, optionally filtered to recommended ones."""
    specs = sorted(SOTA_VSR_MODELS.values(), key=lambda spec: spec.key)
    if recommended_only:
        return [spec for spec in specs if spec.recommended]
    return specs
