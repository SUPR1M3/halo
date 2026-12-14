# ruff: noqa: T201
"""Builds the writeup as a static Hugging Face Space: README.md with the Space's header, index.html rendered from
competition/analysis/gemma-sft/WRITEUP_v7.md with markdown-it, and the figures in assets/. A link into the
repository points at the public fork's branch when REPO_URL is given, else it becomes the plain file path. Nothing is
uploaded. Usage: build_space.py OUT_DIR [--repo-url=https://github.com/<user>/<fork>]"""

import html
import posixpath
import re
import shutil
import sys
from pathlib import Path

from markdown_it import MarkdownIt

REPO = Path(__file__).resolve().parents[3]
SOURCE = "competition/analysis/gemma-sft/WRITEUP_v7.md"
BRANCH = "submission/opt-gemma"
TITLE = "Chunked matmul attention for Gemma 4's global layers in Halo SFT"
SPACE_README = """---
title: Chunked attention for Gemma 4 SFT in Halo
emoji: ⚡
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
---

The writeup of an opt-gemma (sft-step-time) submission to the White Circle Halo Competition. Team lead: @SUPR1M3.
"""
STYLE = """body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;
line-height:1.55;color:#1f2328}h1,h2,h3{line-height:1.25}code{background:#f6f8fa;padding:.1em .3em;border-radius:4px}
pre{background:#f6f8fa;padding:1em;overflow:auto;border-radius:6px}pre code{padding:0}table{border-collapse:collapse;
margin:1em 0;display:block;overflow:auto}th,td{border:1px solid #d0d7de;padding:.35em .6em;text-align:left}
img{max-width:100%;border:1px solid #d0d7de}"""


def _resolve(link: str) -> str:
    """A link relative to the writeup's folder, as a path from the repository's root."""
    return posixpath.normpath(posixpath.join(posixpath.dirname(SOURCE), link))


def build(out: Path, repo_url: str | None) -> None:
    text = (REPO / SOURCE).read_text()
    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)

    def image(match: re.Match) -> str:
        alt, link = match.group(1), match.group(2)
        path = _resolve(link)
        name = path.replace("competition/analysis/", "").replace("/", "-")
        shutil.copy(REPO / path, out / "assets" / name)
        return f"![{alt}](assets/{name})"

    def link(match: re.Match) -> str:
        label, target = match.group(1), match.group(2)
        if re.match(r"[a-z]+://", target) or target.startswith("#"):
            return match.group(0)
        path = _resolve(target)
        if repo_url:
            kind = "tree" if (REPO / path).is_dir() else "blob"
            return f"[{label}]({repo_url.rstrip('/')}/{kind}/{BRANCH}/{path})"
        return f"{label} (`{path}`)" if label.strip("`") != Path(path).name else f"`{path}`"

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", image, text)
    text = re.sub(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)", link, text)
    body = MarkdownIt("commonmark").enable("table").render(text)
    page = (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(TITLE)}</title>'
        f"<style>{STYLE}</style></head><body>{body}</body></html>\n"
    )
    (out / "index.html").write_text(page)
    (out / "README.md").write_text(SPACE_README)
    print(f"wrote {out}: index.html {len(page):,} bytes, {len(list((out / 'assets').iterdir()))} asset(s)")


if __name__ == "__main__":
    url = next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--repo-url=")), None)
    build(Path(sys.argv[1]), url)
