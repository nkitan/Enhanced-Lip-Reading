# AGENTS.md

Operational and engineering standards for Enhanced-Lip-Reading.

- **Toolchain**: `uv` (Python >= 3.11) defined in `pyproject.toml`.
- **Commands**: `python3 -m unittest discover -s tests -v`, `bash scripts/verify.sh`.
- **Python rules**: Start new modules with `from __future__ import annotations`, type-annotate public APIs, use `pathlib.Path` and frozen `@dataclass`, catch narrow exceptions.
- **Core separation**: Keep pure config, path confinement, and WER/CER evaluation logic in `lip_reader_core/` without GPU/dlib imports.
- **Docs**: Keep all `docs/*.md` with required YAML frontmatter (`title`, `description`, `status`, `owner`, `updated`, `tags`, `source_of_truth_for`).
- **Git**: Conventional Commits (`<= 50` chars, imperative, no AI `Co-authored-by`).
