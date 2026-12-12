"""Reproducibility audit: does every claim in the findings doc trace to an artefact on disk?

The project rule is that no number enters the paper without an artefact. This checks the rule rather than
trusting it: it extracts every `runs/...` path mentioned in docs/FINDINGS.md and docs/updates/*.md, and
verifies that each exists and is non-empty. Missing paths are listed, not silently skipped.

CPU-only, no models, runs in about a second. Its purpose in the queue is twofold: it is a real
deliverable, and it exercises the watchdog's launch -> parse -> report path without needing a GPU.
"""
from __future__ import annotations
import argparse, json, re, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAT = re.compile(r"runs/[A-Za-z0-9_\-./]+")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    docs = [ROOT / "docs" / "FINDINGS.md"] + sorted((ROOT / "docs" / "updates").glob("*.md"))
    refs: dict[str, list[str]] = {}
    for d in docs:
        if not d.exists():
            continue
        for m in PAT.findall(d.read_text()):
            p = m.rstrip(".,;:)]`'\"")
            refs.setdefault(p, []).append(d.name)

    present, missing = [], []
    for p, where in sorted(refs.items()):
        full = ROOT / p
        if full.exists() and (full.is_dir() or full.stat().st_size > 0):
            present.append(dict(path=p, cited_in=sorted(set(where)),
                                bytes=(full.stat().st_size if full.is_file() else None)))
        else:
            missing.append(dict(path=p, cited_in=sorted(set(where)),
                                reason="absent" if not full.exists() else "empty"))

    out = dict(
        generated=datetime.now(timezone.utc).isoformat(),
        docs_scanned=len(docs),
        distinct_references=len(refs),
        present=len(present), missing=len(missing),
        missing_detail=missing,
        present_detail=present,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))

    print(f"docs scanned: {len(docs)}")
    print(f"distinct artefact references: {len(refs)}")
    print(f"  present: {len(present)}")
    print(f"  MISSING: {len(missing)}")
    for m in missing:
        print(f"    - {m['path']} ({m['reason']}; cited in {', '.join(m['cited_in'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
