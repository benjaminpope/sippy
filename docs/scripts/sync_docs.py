"""Regenerate the docs pages that come from other files.

* ``docs/index.md`` from ``README.md`` (links to ``docs/*.md`` become links
  between pages; other relative links point at the file on GitHub).
* ``docs/example.md``, ``docs/nu_indi.md``, ``docs/nu_indi_tests.md`` and their figures in
  ``docs/generated/`` from the executed notebooks in ``docs/notebooks/``.

A slimmed-down port of virgil's ``scripts/sync_tutorial_docs.py``. It does
not execute the notebooks: run one first, e.g.

    jupyter execute --inplace docs/notebooks/example.ipynb
    python docs/scripts/sync_docs.py

``nu_indi.ipynb`` and ``nu_indi_tests.ipynb`` use TESS data from MAST, so they need the
network and are run by hand and committed with their outputs.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REPO_FILE_URL = "https://github.com/benjaminpope/sippy/blob/main/"
NOTEBOOKS = {
    "docs/notebooks/example.ipynb": "docs/example.md",
    "docs/notebooks/nu_indi.ipynb": "docs/nu_indi.md",
    "docs/notebooks/nu_indi_tests.ipynb": "docs/nu_indi_tests.md",
}

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
# Machine-specific prefixes in warnings keep only what follows them.
_HOME_PATH = re.compile(r"/(?:Users|home|var/folders|tmp|private)/[^\s:\"'()]*/(?=[^\s/:\"'()]+)")


def _text(value) -> str:
    return "".join(value) if isinstance(value, list) else str(value)


def _sanitize(text: str) -> str:
    return _HOME_PATH.sub("", _ANSI_ESCAPE.sub("", text))


def render_notebook(nb_rel: str) -> str:
    nb_path = REPO / nb_rel
    nb = json.loads(nb_path.read_text("utf-8"))
    generated = REPO / "docs" / "generated"
    generated.mkdir(exist_ok=True)
    for old in generated.glob(f"{nb_path.stem}_cell*_out*.png"):
        old.unlink()
    lines = [f"<!-- AUTO-GENERATED FROM {nb_rel} by docs/scripts/sync_docs.py. -->"]
    for ci, cell in enumerate(nb["cells"], start=1):
        source = _text(cell.get("source", "")).rstrip()
        if not source.strip() or "remove-cell" in cell.get("metadata", {}).get("tags", []):
            continue
        if cell["cell_type"] == "markdown":
            # Links are relative to docs/notebooks/; the page is one level up.
            lines += [re.sub(r"\]\(\.\./", "](", source), ""]
            continue
        lines += ["```python", source, "```", ""]
        for oi, out in enumerate(cell.get("outputs", []), start=1):
            data = out.get("data", {})
            if "image/png" in data:
                name = f"{nb_path.stem}_cell{ci:03d}_out{oi:02d}.png"
                (generated / name).write_bytes(base64.b64decode(_text(data["image/png"]).replace("\n", "")))
                lines += [f"![{nb_path.stem} output {ci}.{oi}](generated/{name})", ""]
                continue
            if out.get("output_type") == "stream":
                text = _text(out.get("text", ""))
            elif out.get("output_type") == "error":
                text = _text(out.get("traceback", ""))
            else:
                text = _text(data.get("text/plain", ""))
            text = _sanitize(text).rstrip()
            if text and not text.startswith("<Figure size"):
                lines += ["```text", text, "```", ""]
    return "\n".join(lines).rstrip() + "\n"


def render_landing_page(readme: str) -> str:
    def link(m: re.Match) -> str:
        target = m.group(1)
        if target.startswith("docs/") and target.split("#")[0].endswith((".md", ".png")):
            return f"]({target[len('docs/'):]})"
        return f"]({REPO_FILE_URL}{target})"

    text = re.sub(r"\]\((?!https?://|#|mailto:)([^)]+)\)", link, readme)
    return ("<!-- AUTO-GENERATED FROM README.md by docs/scripts/sync_docs.py. "
            "Edit README.md, not this file. -->\n" + text)


def _write(rel: str, text: str, source: str) -> None:
    path = REPO / rel
    if path.exists() and path.read_text("utf-8") == text:
        print(f"unchanged {rel}")
    else:
        path.write_text(text, encoding="utf-8")
        print(f"synced {rel} <- {source}")


def main() -> None:
    _write("docs/index.md", render_landing_page((REPO / "README.md").read_text("utf-8")), "README.md")
    for nb_rel, doc_rel in NOTEBOOKS.items():
        _write(doc_rel, render_notebook(nb_rel), nb_rel)


if __name__ == "__main__":
    main()
