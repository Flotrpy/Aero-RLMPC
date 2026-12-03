# Paper draft

`paper.md` is the research paper draft (Markdown with Pandoc citations such as `[@silver2018residual]` and LaTeX math), `references.bib` is the verified bibliography.

**Status.** The methods describe the code of this repository. No experiments have been run, so every results value is the literal marker `[pending]`; appendix A of the paper lists the analysis that fills each slot. The project is an educational, non-operational simulation study.

**References.** `references.bib` contains only entries confirmed against original sources. The audit is in [../docs/REFERENCES.md](../docs/REFERENCES.md). A citation key that is not in the bibliography, or an entry that the paper never cites, fails the documentation tests.

## Building (optional)

Building is optional and needs nothing beyond the free tool [Pandoc](https://pandoc.org/); it is not a dependency of the Python package and is not in `requirements*.txt`. Run the commands from this directory.

HTML with rendered math and a reference list:

```powershell
New-Item -ItemType Directory -Force build
```
```powershell
pandoc paper.md --standalone --citeproc --bibliography references.bib --mathjax -o build/paper.html
```

A PDF additionally needs a LaTeX engine such as the free TeX Live or MiKTeX:

```powershell
pandoc paper.md --citeproc --bibliography references.bib -o build/paper.pdf
```

On Linux and macOS use `mkdir -p build` and the same `pandoc` commands. The `build/` directory is git-ignored.

## Filling in the results later

When experiments exist, replace each `[pending]` marker using the table named next to it (see appendix A), keep the number of independent training seeds and the number of evaluation episodes separate in every caption, and state null and negative findings. Do not add a number that has not been produced by a completed, logged run.
