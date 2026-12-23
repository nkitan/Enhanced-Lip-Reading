---
title: Enhanced-Lip-Reading Architecture
description: Separation between pure core logic, ML inference pipeline, and Django web app.
status: accepted
owner: nkitan
updated: 2026-12-23
tags: [architecture, python, django, ml]
source_of_truth_for: repo-architecture
---

# Architecture

- **`lip_reader_core/`**: Pure Python helpers with zero ML/GPU imports:
  - config/path confinement (`InferenceConfig`, `safe_resolve_child`, `resolve_video_path`)
  - WER/CER metrics (`word_error_rate`, `character_error_rate`, `corpus_word_error_rate`, `levenshtein_distance`)
  - transcript/video helpers (`normalize_transcript`, `is_supported_video`)
  - CTC decoding helpers (`collapse_repeats`, `smooth_predictions`, `top_k_confidence`)
  - modern VSR model registry (`SOTA_VSR_MODELS`, `resolve_vsr_model`, `list_vsr_models`)
- **`lip_reader_ai/`**: ResNet18 + TCN training/inference code and facial landmark predictor. The prediction endpoint resolves configs, models, labels, and uploaded/recorded video paths through the pure path-confinement helpers and rejects traversal, symlink escapes, missing assets, and malformed inputs with JSON errors.
- **`lip-reader-website/`, `cam_app/`, `cam_app2/`, `home/`**: Django/Wagtail web UI and camera stream handling. Legacy Wagtail imports require Django 4.1 / Wagtail 4.x as pinned in `pyproject.toml` and `requirements.txt`.
- **`tests/`**: Fast offline unit tests covering `lip_reader_core`.
