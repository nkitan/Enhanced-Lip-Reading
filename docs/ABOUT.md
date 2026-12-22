---
title: About Enhanced-Lip-Reading
description: Background on ResNet18 and Temporal Convolutional Networks for lip reading.
status: accepted
owner: nkitan
updated: 2026-12-22
tags: [ml, lip-reading, tcn, resnet18]
source_of_truth_for: project-overview
---

# About

Enhanced-Lip-Reading is an Automated Lip Reading (ALR) model combining **ResNet18** visual feature extraction with **Temporal Convolutional Networks (TCNs)** trained on Lip Reading in the Wild (LRW).

- **ResNet18**: Analyzes individual frames to extract lip-region spatial features.
- **TCN**: Captures temporal sequences of lip movements across frames using causal convolutions.
- **Web Interface**: Django/Wagtail app supporting webcam and uploaded video inference.
