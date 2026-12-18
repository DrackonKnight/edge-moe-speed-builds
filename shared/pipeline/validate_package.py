#!/usr/bin/env python3
"""Red-team validator for per-device speed/efficiency packages."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "pipeline" / "config.json"

REQUIRED_MANIFEST_FIELDS = [
    "schema_version", "device", "slug", "title", "version", "status",
    "updated", "target_hardware", "metrics", "entrypoint", "rollback",
    "github_path", "drive_folder", "credits",
]
REQUIRED_CREDIT_FIELDS = ["name", "repo_or_url", "role", "license", "used_for"]
VALID_STATUSES = {"scaffolded", "in-progress", "verified", "promoted", "blueprint"}

SECRET_PATTERNS = [
    ("GitHub PAT (classic)", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("GitHub PAT (fine-grained)", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("GitHub OAuth/App token", re.compile(r"gh[ousr]_[A-Za-z0-9]{20,}")),
    ("OpenAI/xAI style API key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("xAI key", re.compile(r"\bxai-[A-Za-z0-9_-]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("Private Key PEM header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("Hardcoded secret assignment", re.compile(r"""(?i)\b(api_key|secret_key|access_token|password|passwd)\s*[:=]\s*['"][^'"\s$]{8,}['"]""")),
]

TEXT_EXTS = {".md", ".json", ".sh", ".ps1", ".py", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
MAX_TEXT_SCAN_BYTES = 2 * 1024 * 1024


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def parse_h2_sections(md_text: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in md_text.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = m.group(1).strip()
            buf = []
        elif current is not None:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    return sections


def validate_one(pkg_dir: Path, cfg: dict) -> list[str]:
    errors: list[str] = []
    pkg_dir = pkg_dir.resolve()
    rel = pkg_dir.relative_to(ROOT)

    if not pkg_dir.is_dir():
        return [f"{rel}: package directory does not exist"]

    root_credits = ROOT / "CREDITS.md"
    if not root_credits.is_file() or root_credits.stat().st_size < 100:
        errors.append("Root CREDITS.md is missing or empty")

    manifest_path = pkg_dir / "manifest.json"
    manifest = None
    if not manifest_path.is_file():
        errors.append(f"{rel}: missing manifest.json")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rel}: invalid JSON in manifest.json ({exc})")

    if isinstance(manifest, dict):
        for field in REQUIRED_MANIFEST_FIELDS:
            if field not in manifest or manifest[field] in (None, ""):
                errors.append(f"{rel}: manifest.json missing required field '{field}'")
        if manifest.get("device") != pkg_dir.parent.name:
            errors.append(f"{rel}: manifest device '{manifest.get('device')}' != folder '{pkg_dir.parent.name}'")
        if manifest.get("slug") != pkg_dir.name:
            errors.append(f"{rel}: manifest slug '{manifest.get('slug')}' != folder '{pkg_dir.name}'")
        if manifest.get("status") not in VALID_STATUSES:
            errors.append(f"{rel}: manifest status '{manifest.get('status')}' not in {sorted(VALID_STATUSES)}")

        credits_list = manifest.get("credits")
        if not isinstance(credits_list, list) or len(credits_list) == 0:
            errors.append(f"{rel}: manifest.json 'credits' must be a non-empty array")
        else:
            for idx, entry in enumerate(credits_list):
                if not isinstance(entry, dict):
                    errors.append(f"{rel}: manifest.json credits[{idx}] must be an object")
                    continue
                for cf in REQUIRED_CREDIT_FIELDS:
                    val = entry.get(cf)
                    if not isinstance(val, str) or not val.strip():
                        errors.append(f"{rel}: manifest.json credits[{idx}] missing non-empty '{cf}'")

        ep = manifest.get("entrypoint")
        if isinstance(ep, str) and ep:
            if ".." in Path(ep).parts or Path(ep).is_absolute():
                errors.append(f"{rel}: manifest entrypoint '{ep}' must be a relative path inside the package")
            else:
                ep_path = (pkg_dir / ep).resolve()
                if pkg_dir not in ep_path.parents or not ep_path.is_file():
                    errors.append(f"{rel}: manifest entrypoint '{ep}' does not exist inside package")

        for k in ("github_path", "drive_folder"):
            v = manifest.get(k, "")
            if isinstance(v, str) and (".." in v.split("/") or v.startswith("/")):
                errors.append(f"{rel}: manifest '{k}' contains unsafe path '{v}'")
    elif manifest is not None:
        errors.append(f"{rel}: manifest.json root must be a JSON object")

    readme_path = pkg_dir / "README.md"
    if not readme_path.is_file():
        errors.append(f"{rel}: missing README.md")
    else:
        md_text = readme_path.read_text(encoding="utf-8")
        if len(md_text.strip()) < 80:
            errors.append(f"{rel}: README.md is too short / empty")
        sections = parse_h2_sections(md_text)
        for req_sec in cfg["required_readme_sections"]:
            if req_sec not in sections:
                errors.append(f"{rel}: README.md missing required section '## {req_sec}'")
            elif len(sections[req_sec].strip()) < 20:
                errors.append(f"{rel}: README.md section '## {req_sec}' is empty or too brief")

    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        for name in list(dirnames) + list(filenames):
            p = Path(dirpath) / name
            if p.is_symlink():
                target = p.resolve()
                if pkg_dir not in target.parents and target != pkg_dir:
                    errors.append(f"{rel}: symlink '{p.relative_to(pkg_dir)}' escapes package directory")
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.stat().st_size > MAX_TEXT_SCAN_BYTES:
                errors.append(f"{rel}: file '{fpath.relative_to(pkg_dir)}' exceeds 2 MiB self-contained package limit")
                continue
            if fpath.suffix.lower() in TEXT_EXTS or fpath.suffix == "":
                try:
                    content = fpath.read_text(encoding="utf-8", errors="ignore")
                except Exception as exc:
                    errors.append(f"{rel}: could not read '{fpath.relative_to(pkg_dir)}' ({exc})")
                    continue
                for label, pat in SECRET_PATTERNS:
                    if pat.search(content):
                        errors.append(f"{rel}: POTENTIAL SECRET ({label}) found in '{fpath.relative_to(pkg_dir)}'")

    return errors


def discover_packages(cfg: dict) -> list[Path]:
    pkgs: list[Path] = []
    for dev in cfg["devices"]:
        dev_dir = ROOT / dev
        if not dev_dir.is_dir():
            continue
        for child in sorted(dev_dir.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                pkgs.append(child)
    return pkgs


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Validate per-device speed packages.")
    parser.add_argument("--all", action="store_true", help="Validate every package under all device folders")
    parser.add_argument("--device", choices=cfg["devices"], help="Target device")
    parser.add_argument("--package", help="Target package slug")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")
    args = parser.parse_args()

    targets: list[Path] = []
    if args.all:
        targets = discover_packages(cfg)
    elif args.device and args.package:
        if ".." in args.package or "/" in args.package or "\\" in args.package:
            print("ERROR: Invalid package slug (path traversal rejected).", file=sys.stderr)
            return 2
        targets = [ROOT / args.device / args.package]
    else:
        parser.error("Specify --all or both --device and --package")

    results = {}
    total_errors = 0
    for t in targets:
        errs = validate_one(t, cfg)
        key = str(t.relative_to(ROOT))
        results[key] = {"ok": len(errs) == 0, "errors": errs}
        total_errors += len(errs)

    if args.as_json:
        print(json.dumps({"ok": total_errors == 0, "checked": len(targets), "results": results}, indent=2))
    else:
        for key, info in results.items():
            status = "PASS" if info["ok"] else "FAIL"
            print(f"[{status}] {key}")
            for e in info["errors"]:
                print(f"   - {e}")
        print(f"\nSummary: {len(targets)} package(s) checked, {total_errors} error(s).")

    return 0 if total_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
