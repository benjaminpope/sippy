# Development

## Install from a clone

To change the code, clone the repository and install your copy in editable mode:

```bash
git clone https://github.com/benjaminpope/sippy.git
cd sippy
pip install -e .
```

## Tests

```bash
uv venv --python 3.12 .venv
uv pip install -e '.[test]'
.venv/bin/pytest -q
```

The tests take a minute or two on a laptop and use only synthetic data. CI runs them on Python 3.12 with
CPU-only JAX and without k2sc.

## Documentation

These pages are built with [zensical](https://zensical.org) using `mkdocs.yml`:

```bash
pip install -e '.[docs]'
zensical serve
```

The site is not published yet. `docs/index.md`, `docs/example.md`, `docs/nu_indi.md` and
`docs/nu_indi_tests.md` are generated: edit `README.md` or the notebook, then run
`python docs/scripts/sync_docs.py`.
