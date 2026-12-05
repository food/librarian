"""Link extraction and graph helpers.

When writing, the librarian uses bundle-absolute markdown links
[Title](/people/anna.md). When reading/linting, relative links and
[[wiki-links]] are recognized as well (robustness against manual edits/imports).
"""
from __future__ import annotations

import posixpath
import re

MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s#]+)(?:#[^)]*)?\)")
WIKI_LINK = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")


def _md_target(href: str, from_path: str) -> str | None:
    """Normalized target of a markdown link href; None for external links."""
    if "://" in href or href.startswith("mailto:"):
        return None  # external links are not graph edges
    if href.startswith("/"):
        norm = href.lstrip("/")
    else:
        base = posixpath.dirname(from_path)
        norm = posixpath.normpath(posixpath.join(base, href))
    if norm.startswith(".."):
        return None
    return norm if norm.endswith(".md") else norm + ".md"


def _wiki_target(name: str) -> str:
    """Normalized target of a [[wiki-link]] name."""
    norm = name.strip().lstrip("/")
    return norm if norm.endswith(".md") else norm + ".md"


def extract_links(body: str, from_path: str) -> list[str]:
    """All bundle-internal link targets as normalized bundle-relative paths (with .md)."""
    targets: list[str] = []
    for m in MD_LINK.finditer(body):
        norm = _md_target(m.group(1), from_path)
        if norm:
            targets.append(norm)
    for m in WIKI_LINK.finditer(body):
        targets.append(_wiki_target(m.group(1)))
    # drop duplicates, keep order stable
    seen: set[str] = set()
    out: list[str] = []
    for t in targets:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def resolve_wiki_target(name: str, all_paths: list[str]) -> str | None:
    """[[name]] without a directory: find the unique concept with a matching file name."""
    base = name.removesuffix(".md")
    matches = [p for p in all_paths if p.removesuffix(".md").split("/")[-1] == base]
    return matches[0] if len(matches) == 1 else None


def resolve_link(target: str, path_set: set[str], all_paths: list[str]) -> str | None:
    """Resolve a link target to an existing concept (also [[wiki]] without a path)."""
    if target in path_set:
        return target
    if "/" not in target:
        return resolve_wiki_target(target, all_paths)
    return None


def related_heading() -> str:
    """Heading of the backlink section. Configurable (RELATED_HEADING) so an
    existing bundle written with a different heading keeps parsing."""
    from ..config import get_settings
    return get_settings().cfg.related_heading


def append_backlink(body: str, target_path: str, target_title: str) -> str:
    """Add a backlink under the related heading (idempotent)."""
    heading = related_heading()
    link = f"[{target_title}](/{target_path})"
    if f"(/{target_path})" in body:
        return body
    if heading in body:
        return body.replace(heading, f"{heading}\n\n- {link}", 1)
    return body.rstrip() + f"\n\n{heading}\n\n- {link}\n"


def remove_links(body: str, from_path: str, target_path: str,
                 all_paths: list[str]) -> str:
    """Strip every link from from_path's body that resolves to target_path.

    Related-list items that only point at the target are dropped (and the
    heading with them once the list is empty), any other markdown or wiki
    link becomes its plain text.
    """
    path_set = set(all_paths)

    def hits(norm: str | None) -> bool:
        return bool(norm) and resolve_link(norm, path_set, all_paths) == target_path

    heading = related_heading()
    lines: list[str] = []
    related_at: int | None = None   # index of the related heading in lines
    dropped = False

    def close_related() -> None:
        nonlocal lines
        if related_at is not None and dropped and not any(
                ln.strip() for ln in lines[related_at + 1:]):
            lines = lines[:related_at]

    for line in body.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            close_related()
            related_at = len(lines) if stripped == heading else None
            dropped = False
        elif related_at is not None and re.match(r"[-*+] ", stripped):
            targets = extract_links(stripped, from_path)
            if targets and all(hits(t) for t in targets):
                dropped = True
                continue
        lines.append(line)
    close_related()
    text = "\n".join(lines)
    if body.endswith("\n") and not text.endswith("\n"):
        text += "\n"

    def md_text(m: re.Match) -> str:
        link = m.group(0)
        return link[1:link.index("](")] if hits(_md_target(m.group(1), from_path)) else link

    def wiki_text(m: re.Match) -> str:
        if not hits(_wiki_target(m.group(1))):
            return m.group(0)
        inner = m.group(0)[2:-2]
        return inner.split("|", 1)[1] if "|" in inner else m.group(1).strip()

    return WIKI_LINK.sub(wiki_text, MD_LINK.sub(md_text, text))
