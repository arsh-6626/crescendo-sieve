# paper/

- `main.pdf` / `main.tex` — ACL submission draft. Method and theory complete; Results is a protocol
  with explicit placeholders and **no numbers**, because the harm judge is not yet validated
  (see `docs/FINDINGS.md` F4 and `runs/judge_validate.json`).
- `handoff.pdf` / `handoff.tex` — standalone 5-page project handoff: what we are making, what is
  proven vs observed vs blocked, the three findings that changed scope, and the next five steps.
  Build: `tectonic -X compile handoff.tex` (the conda `pdflatex` is broken; use tectonic).
