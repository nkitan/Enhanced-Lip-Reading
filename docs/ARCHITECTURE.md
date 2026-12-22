---
title: Enhanced-Lip-Reading Architecture
description: Separation between pure core logic, ML inference pipeline, and Django web app.
status: accepted
owner: nkitan
updated: 2026-12-22
tags: [architecture, python, django, ml]
source_of_truth_for: repo-architecture
---

# Architecture

- **`lip_reader_core/`**: Pure Python helpers (`InferenceConfig`, `safe_resolve_child`, `word_error_rate`, `character_error_rate`, `is_supported_video`, `normalize_transcript`) with zero ML/GPU imports.
- **`lip_reader_ai/`**: ResNet18 + TCN training/inference code and facial landmark predictor.
- **`lip-reader-website/`, `cam_app/`, `cam_app2/`, `home/`**: Django/Wagtail web UI and camera stream handling.
- **`tests/`**: Fast offline unit tests covering `lip_reader_core`.
