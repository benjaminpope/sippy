# Development

## Tests

```bash
uv venv --python 3.12 .venv
uv pip install -e '.[test]'
.venv/bin/pytest -q
```

The tests take under a minute and use only synthetic data. CI runs them on Python 3.12 with
CPU-only JAX and without k2sc.

## Documentation

These pages are built with [zensical](https://zensical.org) using `mkdocs.yml`:

```bash
pip install -e '.[docs]'
zensical serve
```

The site is not published yet. `docs/index.md`, `docs/example.md` and `docs/nu_indi.md` are
generated: edit `README.md` or the notebook, then run `python docs/scripts/sync_docs.py`.
