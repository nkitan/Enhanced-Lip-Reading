# Enhanced-Lip-Reading

Automated Lip Reading (ALR) using **Temporal Convolutional Networks (TCN)** and **ResNet18**, paired with a Django/Wagtail web interface and a pure-Python evaluation/config core.

Based on `mpc001/Lipreading_using_Temporal_Convolutional_Networks` and `treevesy/Linguistic-Learners-Automatic-Lip-Reading`.

## Structure

```text
lip_reader_core/      # Pure Python config, safe path helpers, WER/CER metrics, normalization
tests/                # Offline unit tests for lip_reader_core
lip_reader_ai/        # ResNet18 + TCN model pipeline and landmark weights
lip-reader-website/   # Django/Wagtail web frontend
cam_app/, cam_app2/   # Webcam capture & database helpers
docs/                 # Architecture, background, and contributing guides
scripts/verify.sh     # Layout, docs frontmatter, and script verification
```

## Quick Start

Requires Python >= 3.11 (recommended via [uv](https://docs.astral.sh/uv/)).

```bash
uv sync --extra dev
python3 -m unittest discover -s tests -v
bash scripts/verify.sh
```

For full ML/web runtime dependencies:

```bash
uv sync --extra web --extra ml
python manage.py runserver
```

## Pretrained Models

Place trained LRW model checkpoints into `lip_reader_ai/models/` before running live webcam or video inference.

## Docs

- [docs/ABOUT.md](docs/ABOUT.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)

## License

MIT — see [LICENSE](LICENSE).
