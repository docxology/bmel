# Verification — bmel

Run from a clean checkout with Python 3.11+ and a C compiler:

```bash
python -m pip install cython numpy setuptools
python -m pip install --no-build-isolation -e ".[dev]"
python -m pytest -q
```

Native references and benchmarks live under `benchmarks/`; Sphinx docs build
from `docs/source/` (`pip install -e ".[docs]"` then `make -C docs html`).

| Surface | Verified by |
| --- | --- |
| Python/Cython package | editable install with `--no-build-isolation`, then `python -m pytest -q` |
| Tests | `tests/test_*.py` (7 modules covering BME, NNI, SPR, placement, fusing, DnC, I/O, CLI, workflows) |
| CI | `.github/workflows/ci.yml` matrix on Python 3.11 and 3.12 |
| Manuscript | `docs/manuscript/config.yaml` lists the four placeholder-free sections |
| Versioning | `0.4.0` across `pyproject.toml`, `bmel.__version__`, `CITATION.cff`, and `CHANGELOG.md` |

## Expected results

The test suite passes and `check_compliance.py --root .` reports all required checks passed.
