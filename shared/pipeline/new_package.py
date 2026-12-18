#!/usr/bin/env python3
"""Scaffold a new self-contained per-device speed/efficiency win package.

Usage:
  python3 pipeline/new_package.py --device macbook-neo --slug my-win --title "My Win"
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "pipeline" / "config.json"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")

HARDWARE_DEFAULTS = {
    "macbook-neo": "Apple A18 Pro, 5-core Metal 4 GPU, 8 GB Unified RAM, NVMe SSD, macOS",
    "asus-rtx3050ti": "Windows, 4 GB RTX 3050 Ti Laptop GPU, 16 GB RAM, x86 AVX2 CPU",
    "galaxy-s26-ultra": "Android 16 / Termux, Snapdragon 8 Elite Gen 5, Hexagon v81 NPU, Adreno 850 GPU, 11-12 GB RAM",
}

SCRIPT_EXT = {
    "macbook-neo": "reproduce.sh",
    "asus-rtx3050ti": "reproduce.ps1",
    "galaxy-s26-ultra": "reproduce.sh",
}


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    cfg = load_config()
    devices = cfg["devices"]

    parser = argparse.ArgumentParser(description="Scaffold a new per-device speed win package.")
    parser.add_argument("--device", required=True, choices=devices, help="Target device directory")
    parser.add_argument("--slug", required=True, help="Lowercase kebab-case package slug")
    parser.add_argument("--title", required=True, help="Human-readable package title")
    parser.add_argument("--status", default="scaffolded", choices=["scaffolded", "in-progress", "verified", "promoted", "blueprint"])
    parser.add_argument("--force", action="store_true", help="Overwrite existing scaffold files")
    args = parser.parse_args()

    if not SLUG_RE.match(args.slug):
        print(f"ERROR: Invalid slug '{args.slug}'. Must match {SLUG_RE.pattern}", file=sys.stderr)
        return 2

    pkg_dir = (ROOT / args.device / args.slug).resolve()
    if ROOT not in pkg_dir.parents:
        print("ERROR: Path escapes repository root.", file=sys.stderr)
        return 2

    if pkg_dir.exists() and not args.force:
        print(f"ERROR: Package directory already exists: {pkg_dir} (use --force to overwrite)", file=sys.stderr)
        return 1

    (pkg_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    script_name = SCRIPT_EXT[args.device]

    manifest = {
        "schema_version": "1.1",
        "device": args.device,
        "slug": args.slug,
        "title": args.title,
        "version": "0.1.0",
        "status": args.status,
        "updated": today,
        "target_hardware": HARDWARE_DEFAULTS[args.device],
        "intelligence_guardrail": "Full k=8 active experts preserved; zero intelligence lobotomy.",
        "metrics": {
            "baseline_tok_s": None,
            "target_or_measured_tok_s": None,
            "memory_footprint": "TBD",
            "notes": "Populate with exact measured numbers before promotion.",
        },
        "entrypoint": script_name,
        "rollback": "Document exact reversible rollback command/backup path here.",
        "github_path": f"{cfg['github']['target_subdir_prefix']}/{args.device}/{args.slug}",
        "drive_folder": f"Speed_Packages/{args.device}/{args.slug}",
        "credits": [
            {
                "name": "Kenneth Lanham III",
                "repo_or_url": "https://github.com/<GITHUB_ACCOUNT>/Omega-Continuity",
                "role": "Project integration, benchmark harness, and packaging",
                "license": "MIT",
                "used_for": "Device wrapper, verification, and modular handoff packaging",
            }
        ],
    }

    readme = (
        f"# {args.title}\n\n"
        f"- **Device:** `{args.device}`\n"
        f"- **Package Slug:** `{args.slug}`\n"
        f"- **Status:** `{args.status}`\n"
        f"- **Updated:** {today}\n"
        f"- **Target Hardware:** {HARDWARE_DEFAULTS[args.device]}\n\n"
        "## What Was Tried\n"
        "Describe the exact optimization, engine, patch, or parameter sweep attempted and what was measured.\n\n"
        "## Why\n"
        "Explain the concrete bottleneck (VRAM, DMA-BUF, NVMe I/O, host syncs, thermal ceiling) and why this approach fixes it without sacrificing intelligence (full k=8 active experts).\n\n"
        "## Exact Current State\n"
        "Record the exact current status, verified numbers (or blocker), active binary/config path, and exact rollback path so any AI or human can resume cleanly.\n\n"
        "## How to Reproduce / Deploy\n"
        "```bash\n"
        f"# Run the safe, reversible entrypoint inside this package directory:\n./{script_name}\n"
        "```\n\n"
        "## Credits & Attribution\n"
        "Every upstream author, repository, PR, paper, and contributor whose code or ideas this package builds on MUST be listed here and in `manifest.json` (`credits`) as well as the root `CREDITS.md`:\n\n"
        "- **Upstream Projects / PRs:** *(List every upstream repo, PR number, author, and license before promotion)*\n"
        "- **Project Modifications (Kenneth Lanham III / Kenneth Lanham III & project):** Device-specific packaging, benchmark harness, and safe rollback wrapper.\n"
    )

    if script_name.endswith(".ps1"):
        script_body = (
            f"# Safe, reversible reproduce/deploy script for {args.device}/{args.slug}\n"
            '$ErrorActionPreference = "Stop"\n'
            f'Write-Host "[{args.device}/{args.slug}] Dry scaffold script. Populate exact commands before execution."\n'
        )
    else:
        script_body = (
            "#!/usr/bin/env bash\n"
            f"# Safe, reversible reproduce/deploy script for {args.device}/{args.slug}\n"
            "set -euo pipefail\n"
            f'echo "[{args.device}/{args.slug}] Dry scaffold script. Populate exact commands before execution."\n'
        )

    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (pkg_dir / "README.md").write_text(readme, encoding="utf-8")
    script_path = pkg_dir / script_name
    script_path.write_text(script_body, encoding="utf-8")
    if script_name.endswith(".sh"):
        os.chmod(script_path, 0o755)

    print(f"OK: Scaffolded {pkg_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
