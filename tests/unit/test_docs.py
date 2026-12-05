from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

LINK = re.compile(r"(?<!!)\[[^\]\n]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
IMAGE = re.compile(r"!\[[^\]\n]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE = re.compile(r"`[^`\n]*`")
BIB_ENTRY = re.compile(r"^@\w+\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)
CITATION_GROUP = re.compile(r"\[(@[^\]]*)\]")
CITATION_KEY = re.compile(r"@([A-Za-z0-9_][A-Za-z0-9_:.-]*[A-Za-z0-9_])")
BIB_FIELD = re.compile(r"^\s*(doi|eprint|url)\s*=\s*\{(.+)\}\s*,?\s*$", re.MULTILINE)
FORBIDDEN = ("claude", "anthropic", "co-authored-by")
# The frozen specification quotes the attribution rules of its section 16 verbatim, so it
# necessarily names the forbidden terms. Every other documentation file must be free of them.
FORBIDDEN_EXEMPT = frozenset({"docs/SPECIFICATION.md"})
ROOT_DOCUMENTS = ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md")
PENDING_CELLS = frozenset({"[pending]", "n/a", ""})


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _markdown_files(root: Path) -> list[Path]:
    files = [root / name for name in ROOT_DOCUMENTS]
    files += sorted((root / "docs").glob("*.md"))
    files += sorted((root / "paper").glob("*.md"))
    return files


def _prose_lines(text: str) -> list[str]:
    lines: list[str] = []
    fenced = False
    for line in text.splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(INLINE_CODE.sub("", line))
    return lines


def _relative_targets(path: Path) -> list[str]:
    targets: list[str] = []
    for line in _prose_lines(_read(path)):
        for pattern in (LINK, IMAGE):
            for target in pattern.findall(line):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                targets.append(target)
    return targets


def test_markdown_files_are_found(repo_root: Path) -> None:
    names = {path.relative_to(repo_root).as_posix() for path in _markdown_files(repo_root)}
    assert {
        "README.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "docs/RELEASE_CHECKLIST.md",
        "docs/ARCHITECTURE.md",
        "docs/REFERENCES.md",
        "docs/REPRODUCIBILITY.md",
        "paper/paper.md",
    } <= names


def test_every_relative_markdown_link_resolves(repo_root: Path) -> None:
    broken: list[str] = []
    for path in _markdown_files(repo_root):
        for target in _relative_targets(path):
            location = target.split("#", 1)[0].split("?", 1)[0]
            if not location:
                continue
            if not (path.parent / location).resolve().exists():
                broken.append(f"{path.relative_to(repo_root).as_posix()} -> {target}")
    assert not broken, broken


def test_link_extraction_ignores_code_and_external_targets(tmp_path: Path) -> None:
    sample = tmp_path / "sample.md"
    sample.write_text(
        "See [a](docs/A.md#top) and [b](https://example.org/x) and [c](#local).\n"
        "Inline `[d](missing.md)` is code.\n"
        "```\n[e](also-missing.md)\n```\n"
        "![f](figures/f.png)\n",
        encoding="utf-8",
    )
    assert _relative_targets(sample) == ["docs/A.md#top", "figures/f.png"]


def test_citation_file_has_the_sole_author_license_and_version(repo_root: Path) -> None:
    data = yaml.safe_load(_read(repo_root / "CITATION.cff"))
    assert data["cff-version"] == "1.2.0"
    assert data["authors"] == [{"family-names": "Shaik", "given-names": "Affan"}]
    assert data["license"] == "MIT"
    project = tomllib.loads(_read(repo_root / "pyproject.toml"))["project"]
    assert data["version"] == project["version"]
    assert data["title"] == "Aero-RLMPC"
    assert project["authors"] == [{"name": "Affan Shaik"}]
    assert project["license"] == "MIT"


def _bib_keys(root: Path) -> list[str]:
    return BIB_ENTRY.findall(_read(root / "paper" / "references.bib"))


def _cited_keys(root: Path) -> set[str]:
    keys: set[str] = set()
    for line in _prose_lines(_read(root / "paper" / "paper.md")):
        for group in CITATION_GROUP.findall(line):
            keys.update(CITATION_KEY.findall(group))
    return keys


def test_bibliography_keys_are_unique(repo_root: Path) -> None:
    keys = _bib_keys(repo_root)
    assert keys
    assert len(keys) == len(set(keys))


def test_cited_keys_exist_in_the_bibliography(repo_root: Path) -> None:
    missing = _cited_keys(repo_root) - set(_bib_keys(repo_root))
    assert not missing, sorted(missing)


def test_every_bibliography_entry_is_cited(repo_root: Path) -> None:
    unused = set(_bib_keys(repo_root)) - _cited_keys(repo_root)
    assert not unused, sorted(unused)


def test_every_bibliography_entry_is_in_the_audit(repo_root: Path) -> None:
    audit = _read(repo_root / "docs" / "REFERENCES.md").lower()
    text = _read(repo_root / "paper" / "references.bib")
    entries = re.split(r"^(?=@\w+\s*\{)", text, flags=re.MULTILINE)[1:]
    assert len(entries) == len(_bib_keys(repo_root))
    unaudited: list[str] = []
    for entry in entries:
        key = BIB_ENTRY.match(entry)
        assert key is not None
        fields = dict(BIB_FIELD.findall(entry))
        identifier = fields.get("doi") or fields.get("eprint") or fields.get("url")
        assert identifier, f"{key.group(1)} has no doi, eprint or url"
        if identifier.lower() not in audit:
            unaudited.append(key.group(1))
    assert not unaudited, unaudited


def test_removed_reference_is_marked_and_absent(repo_root: Path) -> None:
    audit = _read(repo_root / "docs" / "REFERENCES.md")
    row = next(line for line in audit.splitlines() if line.startswith("| R10 "))
    assert "removed" in row.lower()
    for name in ("paper/references.bib", "paper/paper.md"):
        assert "8785" not in _read(repo_root / name)


def test_audit_table_covers_every_original_reference(repo_root: Path) -> None:
    audit = _read(repo_root / "docs" / "REFERENCES.md")
    for number in range(1, 23):
        assert re.search(rf"^\| R{number} \|", audit, re.MULTILINE), f"R{number}"


def _results_section(root: Path) -> list[str]:
    lines = _read(root / "paper" / "paper.md").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("# 7. Results"))
    end = next(i for i, line in enumerate(lines) if line.startswith("# 8. Discussion"))
    return lines[start + 1 : end]


def test_results_tables_contain_only_placeholders(repo_root: Path) -> None:
    offending: list[str] = []
    header = True
    for line in _results_section(repo_root):
        if not line.startswith("|"):
            header = True
            continue
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if header:
            header = False
            continue
        if set(cells[0]) <= set("-: "):
            continue
        offending += [cell for cell in cells[1:] if cell not in PENDING_CELLS]
    assert not offending, offending


def test_results_section_is_marked_pending(repo_root: Path) -> None:
    section = "\n".join(_results_section(repo_root))
    assert "`[pending]`" in section
    assert "All values in this section are `[pending]`" in section


def _forbidden_scan_files(root: Path) -> list[Path]:
    files = _markdown_files(root)
    files += [root / "CITATION.cff", root / "paper" / "references.bib"]
    return [path for path in files if path.relative_to(root).as_posix() not in FORBIDDEN_EXEMPT]


def test_no_forbidden_attribution_strings(repo_root: Path) -> None:
    hits: list[str] = []
    for path in _forbidden_scan_files(repo_root):
        text = _read(path).lower()
        hits += [
            f"{path.relative_to(repo_root).as_posix()}: {term}"
            for term in FORBIDDEN
            if term in text
        ]
    assert not hits, hits


def test_forbidden_scan_covers_the_new_documents(repo_root: Path) -> None:
    names = {path.relative_to(repo_root).as_posix() for path in _forbidden_scan_files(repo_root)}
    assert "docs/SPECIFICATION.md" not in names
    assert {"README.md", "CITATION.cff", "paper/paper.md", "docs/REFERENCES.md"} <= names


def test_changelog_has_an_unreleased_section_and_no_release_yet(repo_root: Path) -> None:
    lines = _read(repo_root / "CHANGELOG.md").splitlines()
    versions = [line for line in lines if line.startswith("## ")]
    assert versions == ["## [Unreleased]"]
    assert {"### Added", "### Fixed", "### Not yet done"} <= set(lines)


def test_release_checklist_names_every_step_that_needs_the_experiments(repo_root: Path) -> None:
    text = _read(repo_root / "docs" / "RELEASE_CHECKLIST.md")
    for term in (
        "RUNNING_EXPERIMENTS.md",
        "FROZEN_CONFIG.md",
        "[pending",
        "pyproject.toml",
        "CITATION.cff",
        "git tag",
    ):
        assert term in text, term
    assert "- [x]" not in text, "the checklist must start unticked"
