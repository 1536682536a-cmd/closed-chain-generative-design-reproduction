"""Automated security, privacy, path-independence, CAD-isolation, and terminology compliance scanner."""

from __future__ import annotations

import gzip
import json
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Case-insensitive patterns strictly forbidden across docs, comments, code, configs
FORBIDDEN_TERMS = [
    ("mechanism_typology_name_1", re.compile(r"\bwatt\b", re.I)),
    ("mechanism_typology_name_2", re.compile(r"\bstephenson\b", re.I)),
    ("mechanism_typology_name_3", re.compile(r"double[-_ ]parallelogram", re.I)),
    ("link_count_misnomer_6R_8R", re.compile(r"\b[68]r\b", re.I)),
    ("internal_decision_id", re.compile(r"\bD-?0?(?:2[125679]|3[235689])\b")),
    ("internal_suite_codename", re.compile(r"\broute[-_ ]?d\b", re.I)),
    ("internal_ablation_tags_A", re.compile(r"\bA[0-3]\b")),
    ("internal_ablation_tags_B", re.compile(r"\bB[1-4]\b")),
    ("internal_ablation_tags_C", re.compile(r"\bC[1-3]\b")),
    ("internal_version_v85", re.compile(r"\bv85\b", re.I)),
    ("internal_split_test_nonzero", re.compile(r"\btest_nonzero\b", re.I)),
]

PRIVACY_PATTERNS = [
    ("local_win_drive_path", re.compile(r"(?<![\w/])[A-Za-z]:[\\/]+(?=[\w.])")),
    ("local_posix_workspace", re.compile(r"(?<![\w:/])/(?:home|Users|root|mnt|workspace|workspaces)/[^/\s]+", re.I)),
    ("api_key_or_token", re.compile(r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")),
    ("private_email", re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.org\b|np\.|self\.|torch\.|scipy\.)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,12}(?!\w)")),
    ("cad_com_dependency", re.compile(r"\b(?:win32com|sldworks|solidworks)\b", re.I)),
]

TEXT_EXTS = {".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "workspace", ".venv", "release_assets"}


def main():
    violations = []
    oversized = []
    scanned_files = 0
    total_bytes = 0

    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        relative = p.relative_to(REPO_ROOT)
        if relative.parts[0] == "outputs" or any(part in SKIP_DIRS for part in relative.parts):
            continue
        rel = relative.as_posix()
        sz = p.stat().st_size
        total_bytes += sz
        if sz > 50 * 1024 * 1024:
            oversized.append((rel, sz))
        compressed = p.name.endswith(".jsonl.gz")
        if p.suffix.lower() not in TEXT_EXTS and not compressed:
            continue
        # Do not self-flag regex definitions inside this scanner
        if rel == "scripts/run_audit_checks.py":
            continue
        scanned_files += 1
        opener = gzip.open if compressed else open
        with opener(p, "rt", encoding="utf-8-sig", errors="strict") as handle:
            for line_no, line in enumerate(handle, 1):
                if compressed:
                    # Check a canonical rendering, including decoded Unicode escapes.
                    line = json.dumps(json.loads(line), ensure_ascii=False)
                for label, pat in FORBIDDEN_TERMS + PRIVACY_PATTERNS:
                    for m in pat.finditer(line):
                        violations.append((rel, line_no, label, m.group(0)))

    print(f"Scanned {scanned_files} text files across {total_bytes / (1024 * 1024):.2f} MiB of checkout files.")
    if oversized:
        print("OVERSIZED FILES (>50 MB):", oversized)
    if violations:
        print(f"FOUND {len(violations)} VIOLATIONS:")
        for v in violations[:40]:
            print(" ", v)
        sys.exit(1)
    if oversized:
        sys.exit(1)
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from folding_mechanism.evaluation.evidence import verify_assets

    print("Verified data and checkpoints:", verify_assets()["protected_files"])
    print("AUDIT PASSED: 0 terminology violations, 0 privacy/path leaks, 0 oversized files.")


if __name__ == "__main__":
    main()
