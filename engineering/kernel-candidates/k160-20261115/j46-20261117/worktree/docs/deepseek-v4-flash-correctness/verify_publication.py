#!/usr/bin/env python3
"""CPU-only publication integrity, disclosure and local Markdown-link checks."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
SECRET_PATTERNS = {
    "private key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,})",
    "HuggingFace token": r"\bhf_[A-Za-z0-9]{25,}",
    "AWS key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "bearer credential": r"(?i)\bBearer\s+[A-Za-z0-9_-]{20,}(?:\.[A-Za-z0-9_-]+)*",
    "credential URL": r"https?://[^\s/@:]+:[^\s/@]+@",
    "assigned credential": r'''(?i)["']?(?:password|passwd|api_key|api_token|access_token|auth_token|authorization)["']?\s*[:=]\s*["'](?!REDACTED|<|\$|Bearer\s*<|User\s+20\d\d-)[^"'\n]{8,}["']''',
    "environment credential": r'''\b[A-Z_]*(?:TOKEN|PASSWORD|PASSWD|SECRET|API_KEY)\s*=\s*["']?(?!\$|<|REDACTED)[A-Za-z0-9_+/=-]{16,}''',
    "private infrastructure": r"(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|/home/[A-Za-z0-9_-]+/|/mnt/(?!<)[A-Za-z0-9_.-]+/)",
}
FORBIDDEN = {".pt", ".pth", ".npy", ".npz", ".safetensors", ".gguf", ".ckpt", ".bin", ".so", ".o", ".a", ".log", ".zip"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    expected = {entry["published_path"]: entry for entry in manifest["files"]}
    errors = []
    if len(expected) != len(manifest['files']):
        errors.append('duplicate manifest destinations')
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or "cpu-results" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if path.is_symlink() or path.suffix in FORBIDDEN or path.stat().st_size > 2_000_000:
            errors.append(f"forbidden/oversized artifact: {relative}")
        try:
            text = path.read_text()
        except UnicodeError:
            errors.append(f"non-text artifact: {relative}")
            continue
        # The scanner's own expressions deliberately contain detection examples.
        if path.name != Path(__file__).name:
            for label, pattern in SECRET_PATTERNS.items():
                if re.search(pattern, text):
                    errors.append(f"{label}: {relative} (value withheld)")
        if relative not in {"MANIFEST.json", "verify_publication.py", "package_evidence.py", "run_cpu_checks.py", "README.md", "REPRODUCE.md", "EXCLUSIONS.md", "CONTROLS.json"}:
            entry = expected.get(relative)
            if entry is None or entry["published_sha256"] != digest(path):
                errors.append(f"missing/mismatched manifest entry: {relative}")
        if path.suffix == ".json":
            try:
                json.loads(text)
            except ValueError:
                errors.append(f"invalid JSON: {relative}")
        if path.suffix == ".py":
            try:
                ast.parse(text, filename=relative)
            except SyntaxError:
                errors.append(f"invalid Python syntax: {relative}")
        if path.suffix == ".md":
            for target in re.findall(r"\[[^\]]*\]\(([^\s)]+)\)", text):
                if "://" not in target and not target.startswith(("#", "mailto:")):
                    if not (path.parent / target.split("#")[0]).exists():
                        errors.append(f"broken Markdown link: {relative} -> {target}")
        checked += 1
    for relative in expected:
        if not (ROOT / relative).is_file():
            errors.append(f"missing evidence: {relative}")
    print(json.dumps({"files_checked": checked, "manifest_entries": len(expected), "errors": errors}, indent=2))
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
