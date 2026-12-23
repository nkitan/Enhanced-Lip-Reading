---
title: Contributing to Enhanced-Lip-Reading
description: Local development setup, offline tests, and commit standards.
status: accepted
owner: nkitan
updated: 2026-12-23
tags: [contributing, python, testing]
source_of_truth_for: contributor-workflow
---

# Contributing

```bash
uv sync --extra dev
python3 -m unittest discover -s tests -v
bash scripts/verify.sh
```

Never commit `.env*`, secrets, `.venv/`, or temporary media artifacts. Follow Conventional Commits (`<= 50` chars, imperative, no AI `Co-authored-by`).
