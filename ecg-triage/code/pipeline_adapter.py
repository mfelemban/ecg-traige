"""Adapter between the revision scripts and YOUR pipeline code (used by e12 and e14).

Fill in each function by calling your existing implementation. Keep the signatures.
Until filled, the functions raise NotImplementedError and e12/e14 report what is missing.
"""
from __future__ import annotations


def layer1(image_path: str, params: dict | None = None):
    """PDF/PNG -> (mask, confidence C, preprocessed image). params may override
    {'blend': 0.7, 'w_cov': .4, 'w_cont': .3, 'w_contr': .2, 'w_grid': .1, 'sauvola_k': .2, 'sauvola_R': 128}."""
    raise NotImplementedError("layer1")


def layer2(mask, preprocessed_image):
    """mask -> measurements dict (also return reconstructed signals if available)."""
    raise NotImplementedError("layer2")


def layer3(measurements):
    """measurements -> dict code -> rule score r."""
    raise NotImplementedError("layer3")


def cnn(image_path_or_array, mc_passes: int = 0):
    """image -> dict code -> calibrated probability (mc_passes > 0 runs MC dropout)."""
    raise NotImplementedError("cnn")


def triage_and_template_narrative(fused_scores: dict, measurements):
    """-> (tier, code list, template narrative text)."""
    raise NotImplementedError("triage_and_template_narrative")


def llm_narrative(fused_scores: dict, measurements, tier):
    """-> narrative text from Llama 3.1 8B + RAG (leave-one-out retrieval)."""
    raise NotImplementedError("llm_narrative")
