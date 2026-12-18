#!/usr/bin/env python3
"""Modular single-package publisher for GitHub and Google Drive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "pipeline" / "config.json"
VALIDATOR_PATH = ROOT / "pipeline" / "validate_package.py"
SAFE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
SAFE_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_package_files(pkg_dir: Path) -> list[Path]:
    files: list[Path] = []
    pkg_dir = pkg_dir.resolve()
    for dirpath, _, filenames in os.walk(pkg_dir):
        for fname in sorted(filenames):
            p = (Path(dirpath) / fname).resolve()
            if pkg_dir not in p.parents:
                raise RuntimeError(f"Isolation violation: {p} is outside {pkg_dir}")
            files.append(p)
    return sorted(files)


def build_attribution_md(manifest: dict) -> str:
    lines = [
        f"# Attribution & Credits — {manifest['title']}",
        "",
        f"- **Package:** {manifest['device']}/{manifest['slug']} (v{manifest['version']})",
        "- **Policy:** Every upstream author, repository, PR, paper, and contributor whose code or ideas are used or adapted here is credited below.",
        "",
        "| Credit / Author | Repository / URL | License | Role / Used For |",
        "|---|---|---|---|",
    ]
    for c in manifest.get("credits", []):
        lines.append(
            f"| {c['name']} | {c['repo_or_url']} | {c['license']} | {c['role']} — {c['used_for']} |"
        )
    lines.append("")
    lines.append("See root CREDITS.md in speed_packages for the full cross-machine attribution ledger.")
    return "\n".join(lines) + "\n"


def run_validation(device: str, package: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(VALIDATOR_PATH), "--device", device, "--package", package],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print("ERROR: Package validation failed. Refusing to export or push.", file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(1)


def export_drive_bundle(pkg_dir: Path, manifest: dict, cfg: dict, dry_run: bool) -> dict:
    files = collect_package_files(pkg_dir)
    staging = Path(cfg["google_drive"]["export_staging_dir"])
    bundle_base = f"{manifest['device']}__{manifest['slug']}__v{manifest['version']}"
    tar_path = staging / f"{bundle_base}.tar.gz"
    attr_md = build_attribution_md(manifest)

    arc_prefix = f"{manifest['device']}/{manifest['slug']}"
    arc_names = [f"{arc_prefix}/{f.relative_to(pkg_dir).as_posix()}" for f in files]
    arc_names.append(f"{arc_prefix}/ATTRIBUTION.md")

    for member in arc_names:
        if not member.startswith(f"{arc_prefix}/"):
            raise RuntimeError(f"Isolation violation in arcmesh member: {member}")

    if dry_run:
        return {
            "mode": "dry-run",
            "tar_path": str(tar_path),
            "drive_target_folder": manifest["drive_folder"],
            "file_count": len(arc_names),
            "members": arc_names,
            "includes_attribution": True,
            "isolation_verified": True,
        }

    staging.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_attr = Path(tmp) / "ATTRIBUTION.md"
        tmp_attr.write_text(attr_md, encoding="utf-8")
        with tarfile.open(tar_path, "w:gz") as tf:
            for f in files:
                rel = f.relative_to(pkg_dir).as_posix()
                tf.add(f, arcname=f"{arc_prefix}/{rel}")
            tf.add(tmp_attr, arcname=f"{arc_prefix}/ATTRIBUTION.md")

    readme_copy = staging / f"{bundle_base}__README.md"
    attr_copy = staging / f"{bundle_base}__ATTRIBUTION.md"
    shutil.copy2(pkg_dir / "README.md", readme_copy)
    attr_copy.write_text(attr_md, encoding="utf-8")

    return {
        "mode": "exported",
        "tar_path": str(tar_path),
        "tar_sha256": sha256_file(tar_path),
        "readme_copy": str(readme_copy),
        "attribution_copy": str(attr_copy),
        "drive_target_folder": manifest["drive_folder"],
        "file_count": len(arc_names),
        "members": arc_names,
        "includes_attribution": True,
        "isolation_verified": True,
    }


def plan_or_push_github(pkg_dir: Path, manifest: dict, cfg: dict, repo: str, branch: str, dry_run: bool) -> dict:
    if not SAFE_REPO_RE.match(repo):
        raise ValueError(f"Unsafe GitHub repo format: {repo}")

    files = collect_package_files(pkg_dir)
    gh_prefix = manifest["github_path"].strip("/")
    planned_paths = [f"{gh_prefix}/{f.relative_to(pkg_dir).as_posix()}" for f in files]
    planned_paths.append(f"{gh_prefix}/ATTRIBUTION.md")

    for p in planned_paths:
        if not p.startswith(f"{gh_prefix}/"):
            raise RuntimeError(f"Isolation violation in GitHub path: {p}")

    credit_names = ", ".join(c["name"] for c in manifest.get("credits", []))
    commit_msg = (
        f"package({manifest['device']}/{manifest['slug']}): v{manifest['version']} — {manifest['title']}\n\n"
        f"Credits: {credit_names}"
    )

    if dry_run:
        return {
            "mode": "dry-run",
            "repo": repo,
            "branch": branch,
            "target_prefix": gh_prefix,
            "file_count": len(planned_paths),
            "planned_paths": planned_paths,
            "commit_message": commit_msg,
            "includes_attribution": True,
            "isolation_verified": True,
        }

    attr_md = build_attribution_md(manifest)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "repo"
        clone_url = f"https://github.com/{repo}.git"
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "--branch", branch, clone_url, str(tmp_path)],
            check=True,
        )
        subprocess.run(["git", "-C", str(tmp_path), "sparse-checkout", "set", gh_prefix], check=True)
        dest_dir = tmp_path / gh_prefix
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            rel = f.relative_to(pkg_dir)
            target = dest_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
        (dest_dir / "ATTRIBUTION.md").write_text(attr_md, encoding="utf-8")

        subprocess.run(["git", "-C", str(tmp_path), "add", "--", gh_prefix], check=True)
        staged = subprocess.run(
            ["git", "-C", str(tmp_path), "diff", "--cached", "--name-only"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()

        for s in staged:
            if not s.startswith(f"{gh_prefix}/"):
                raise RuntimeError(f"ABORT: Unexpected file staged outside {gh_prefix}: {s}")

        if not staged:
            return {"mode": "noop", "repo": repo, "branch": branch, "message": "No changes to push."}

        subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", commit_msg], check=True)
        subprocess.run(["git", "-C", str(tmp_path), "push", "origin", branch], check=True)
        return {
            "mode": "pushed",
            "repo": repo,
            "branch": branch,
            "target_prefix": gh_prefix,
            "pushed_files": staged,
            "includes_attribution": True,
            "isolation_verified": True,
        }


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Push or export a single speed/efficiency package in isolation.")
    parser.add_argument("--device", required=True, choices=cfg["devices"])
    parser.add_argument("--package", required=True, help="Package slug")
    parser.add_argument("--repo", default=cfg["github"]["recommended_public_repo"], help="Target GitHub owner/repo")
    parser.add_argument("--branch", default=cfg["github"]["default_branch"], help="Target GitHub branch")
    parser.add_argument("--dry-run", action="store_true", help="Verify & print isolated plan without pushing")
    parser.add_argument("--export-drive", action="store_true", help="Create single-package .tar.gz + README + ATTRIBUTION bundle for Google Drive")
    parser.add_argument("--push-github", action="store_true", help="Push ONLY this single package to GitHub")
    args = parser.parse_args()

    if not SAFE_NAME_RE.match(args.package):
        print(f"ERROR: Unsafe or invalid package slug '{args.package}'", file=sys.stderr)
        return 2

    pkg_dir = (ROOT / args.device / args.package).resolve()
    if ROOT not in pkg_dir.parents or not pkg_dir.is_dir():
        print(f"ERROR: Package not found: {args.device}/{args.package}", file=sys.stderr)
        return 1

    run_validation(args.device, args.package)
    manifest = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))

    if not args.dry_run and not args.export_drive and not args.push_github:
        args.dry_run = True

    report = {
        "package": f"{args.device}/{args.package}",
        "version": manifest["version"],
        "credits_count": len(manifest.get("credits", [])),
    }

    if args.dry_run:
        report["github"] = plan_or_push_github(pkg_dir, manifest, cfg, args.repo, args.branch, dry_run=True)
        report["google_drive"] = export_drive_bundle(pkg_dir, manifest, cfg, dry_run=True)
    else:
        if args.export_drive:
            report["google_drive"] = export_drive_bundle(pkg_dir, manifest, cfg, dry_run=False)
        if args.push_github:
            report["github"] = plan_or_push_github(pkg_dir, manifest, cfg, args.repo, args.branch, dry_run=False)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
