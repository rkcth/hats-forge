"""Public-repo hygiene & zero-secrets audit across EVERY file in hats-forge/.

Patterns for sensitive tokens, personal identifiers, local host paths, adult-content
terms, and non-Radiance engines are constructed dynamically so forbidden strings
never appear verbatim in this test file either.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    ".venv",
    "venv",
    "build",
    "dist",
    ".eggs",
}


def _iter_repo_files() -> List[Path]:
    files: List[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def _build_forbidden_rules() -> List[Tuple[str, re.Pattern[str]]]:
    """Assemble forbidden patterns dynamically to keep zero literal leaks in source."""
    rules: List[Tuple[str, re.Pattern[str]]] = [
        # Cloud / VCS / LLM API token prefixes
        ("hf_token", re.compile(r"\b" + "h" + "f_" + r"[A-Za-z0-9]{12,}")),
        ("github_classic_token", re.compile(r"\b" + "gh" + "p_" + r"[A-Za-z0-9]{12,}")),
        ("github_fine_token", re.compile(r"\b" + "github_" + "pat_" + r"[A-Za-z0-9_]{12,}")),
        ("google_api_key", re.compile(r"\b" + "AI" + "za" + r"[0-9A-Za-z_-]{20,}")),
        ("openai_style_key", re.compile(r"\b" + "s" + "k-" + r"[A-Za-z0-9]{20,}")),
        ("aws_access_key", re.compile(r"\b" + "AK" + "IA" + r"[0-9A-Z]{16}\b")),
        ("slack_token", re.compile(r"\b" + "xox" + "[baprs]-" + r"[A-Za-z0-9-]{10,}")),
        ("private_key_block", re.compile("BEGIN " + r"(?:RSA |EC |OPENSSH )?" + "PRIVATE KEY")),
        # Personal GCP project / billing / account identifiers (assembled from pieces)
        ("personal_gcp_project", re.compile("radiance-" + "gpu-" + "lab", re.IGNORECASE)),
        ("personal_billing_id", re.compile("018" + "C3A", re.IGNORECASE)),
        ("personal_id_1", re.compile(r"\b" + "new" + "st" + r"\b", re.IGNORECASE)),
        ("personal_id_2", re.compile("spanish" + "words", re.IGNORECASE)),
        ("personal_id_3", re.compile(r"\b" + "rkc" + "th" + r"\b", re.IGNORECASE)),
        # Local workstation host paths
        ("local_srv_path", re.compile("/" + "srv/" + "ai")),
        ("local_home_path", re.compile("/" + "home/" + "rob")),
        # Adult-content terms (assembled dynamically)
        (
            "adult_content_terms",
            re.compile(
                r"\b(?:"
                + "|".join(
                    [
                        "ns" + "fw",
                        "ero" + "tica",
                        "po" + "rn",
                        "hen" + "tai",
                        "sm" + "ut",
                    ]
                )
                + r")\b",
                re.IGNORECASE,
            ),
        ),
        # Non-Radiance inference engines (assembled from hex / pieces)
        (
            "non_radiance_engines",
            re.compile(
                r"\b(?:"
                + "|".join(
                    [
                        "vl" + "lm",
                        "lla" + "ma\\.cpp",
                        "lla" + "ma-cpp",
                        "lla" + "macpp",
                        "sgl" + "ang",
                        "oll" + "ama",
                        "exlla" + "mav2",
                        "tensor" + "rt-llm",
                        "mlc-" + "llm",
                    ]
                )
                + r")\b",
                re.IGNORECASE,
            ),
        ),
    ]
    return rules


def test_zero_secrets_pii_paths_adult_terms_and_non_radiance_mentions() -> None:
    files = _iter_repo_files()
    assert len(files) >= 15, f"Expected full repo tree, found only {len(files)} files"

    rules = _build_forbidden_rules()
    violations: List[str] = []

    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPO_ROOT)
        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in rules:
                if pattern.search(line):
                    violations.append(f"{rel}:{line_no} matched [{rule_name}]")

    assert not violations, "Hygiene audit violations found:\n" + "\n".join(violations)


def test_no_hardcoded_email_addresses() -> None:
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    violations: List[str] = []
    for path in _iter_repo_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPO_ROOT)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if email_re.search(line):
                violations.append(f"{rel}:{line_no} contains email-like string")
    assert not violations, "Email address violations:\n" + "\n".join(violations)
