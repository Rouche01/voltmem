"""Release helper for VoltMem's three independent version lines.

Dry-run is the default. Mutating commands require an explicit flag:
bump --write, tag --apply, push --push. Tag requires the target commit
to already be on origin/main. `push --push` with no versions sends main
only, so tags can be created after remote main contains the bump.
GitHub Releases track Python `vX.Y.Z` tags; `github --apply` creates one
after that tag is on origin.

Surfaces stay independent: python/pypi, client/npm, sidecar. Sidecar has
no version file; the tag is the version.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

SEMVER = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
SURFACES = ("python", "client", "sidecar")
ALIASES = {
    "python": "python",
    "pypi": "python",
    "client": "client",
    "npm": "client",
    "sidecar": "sidecar",
}
TAG_PREFIX = {"python": "v", "client": "client-v", "sidecar": "sidecar-v"}
WORKFLOW = {
    "python": "publish-pypi.yml",
    "client": "publish-npm.yml",
    "sidecar": "publish-sidecar.yml",
}


class ReleaseError(Exception):
    """User-facing release check failed."""


@dataclass
class Plan:
    versions: dict[str, str]
    notes: str = ""
    steps: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[1]


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ReleaseError(f"git {' '.join(args)} failed: {detail}")
    return proc


def parse_semver(version: str) -> tuple[int, int, int]:
    if not SEMVER.match(version):
        raise ReleaseError(f"version must be X.Y.Z, got {version!r}")
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def bump_kind_version(version: str, kind: str) -> str:
    major, minor, patch = parse_semver(version)
    if kind == "major":
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ReleaseError(f"unknown bump kind {kind!r}")


def read_python_version(repo: Path) -> str:
    text = (repo / "pyproject.toml").read_text(encoding="utf-8")
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "[project]":
            in_project = True
            continue
        if in_project and stripped.startswith("["):
            break
        if in_project:
            match = re.match(r'version\s*=\s*"([^"]+)"', stripped)
            if match:
                return match.group(1)
    raise ReleaseError("could not read [project].version from pyproject.toml")


def read_client_version(repo: Path) -> str:
    data = json.loads((repo / "clients/typescript/package.json").read_text(encoding="utf-8"))
    version = data.get("version")
    if not isinstance(version, str) or not version:
        raise ReleaseError("could not read clients/typescript/package.json version")
    return version


def tag_name(surface: str, version: str) -> str:
    return f"{TAG_PREFIX[surface]}{version}"


def list_surface_tags(repo: Path, surface: str) -> list[str]:
    prefix = TAG_PREFIX[surface]
    proc = git(repo, "tag", "-l", f"{prefix}*")
    versions = []
    pattern = re.compile(rf"^{re.escape(prefix)}([0-9]+\.[0-9]+\.[0-9]+)$")
    for line in proc.stdout.splitlines():
        match = pattern.match(line.strip())
        if match:
            versions.append(match.group(1))
    versions.sort(key=parse_semver)
    return versions


def last_tag_version(repo: Path, surface: str) -> str | None:
    versions = list_surface_tags(repo, surface)
    return versions[-1] if versions else None


def current_versions(repo: Path) -> dict[str, str | None]:
    return {
        "python": read_python_version(repo),
        "client": read_client_version(repo),
        "sidecar": last_tag_version(repo, "sidecar"),
    }


def parse_surfaces(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for raw in values:
        key = ALIASES.get(raw.strip().lower())
        if key is None:
            raise ReleaseError(f"unknown surface {raw!r}; use python, client, or sidecar")
        if key not in out:
            out.append(key)
    return out


def requested_versions(args: argparse.Namespace) -> dict[str, str]:
    versions: dict[str, str] = {}
    for surface in SURFACES:
        value = getattr(args, surface, None)
        if value:
            parse_semver(value)
            versions[surface] = value
    if args.surfaces:
        selected = parse_surfaces(args.surfaces)
        missing = [name for name in selected if name not in versions]
        extra = [name for name in versions if name not in selected]
        if missing:
            raise ReleaseError("missing versions for: " + ", ".join(missing))
        if extra:
            raise ReleaseError("versions given for unselected surfaces: " + ", ".join(extra))
    return versions


def porcelain(repo: Path) -> str:
    return git(repo, "status", "--porcelain").stdout


def current_branch(repo: Path) -> str:
    return git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def head_sha(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").stdout.strip()


def ssh_to_https(url: str) -> str | None:
    url = url.strip()
    match = re.match(r"git@([^:]+):(.+?)(?:\.git)?$", url)
    if match:
        return f"https://{match.group(1)}/{match.group(2)}.git"
    match = re.match(r"ssh://git@([^/]+)/(.+?)(?:\.git)?$", url)
    if match:
        return f"https://{match.group(1)}/{match.group(2)}.git"
    return None


def fetch_origin(repo: Path) -> None:
    proc = git(repo, "fetch", "origin", "--tags", check=False)
    if proc.returncode == 0:
        return
    remote = git(repo, "remote", "get-url", "origin", check=False)
    https = ssh_to_https(remote.stdout) if remote.returncode == 0 else None
    if not https:
        detail = (proc.stderr or proc.stdout).strip()
        raise ReleaseError(f"git fetch origin failed: {detail}")
    fallback = git(
        repo,
        "fetch",
        https,
        "+refs/heads/main:refs/remotes/origin/main",
        "+refs/tags/*:refs/tags/*",
        check=False,
    )
    if fallback.returncode != 0:
        detail = (fallback.stderr or fallback.stdout or proc.stderr).strip()
        raise ReleaseError(f"git fetch origin failed: {detail}")


def origin_main_sha(repo: Path) -> str:
    proc = git(repo, "rev-parse", "origin/main", check=False)
    if proc.returncode != 0:
        raise ReleaseError("origin/main is missing; fetch origin first")
    return proc.stdout.strip()


def is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    proc = git(repo, "merge-base", "--is-ancestor", ancestor, descendant, check=False)
    return proc.returncode == 0


def tag_exists(repo: Path, name: str) -> bool:
    proc = git(repo, "rev-parse", "-q", "--verify", f"refs/tags/{name}", check=False)
    return proc.returncode == 0


def remote_tag_exists(repo: Path, name: str) -> bool:
    proc = git(repo, "ls-remote", "--tags", "origin", name, check=False)
    if proc.returncode != 0:
        remote = git(repo, "remote", "get-url", "origin", check=False)
        https = ssh_to_https(remote.stdout) if remote.returncode == 0 else None
        if not https:
            return False
        proc = git(repo, "ls-remote", "--tags", https, name, check=False)
        if proc.returncode != 0:
            return False
    return bool(proc.stdout.strip())


def git_push(repo: Path, *refspecs: str) -> None:
    proc = git(repo, "push", "origin", *refspecs, check=False)
    if proc.returncode == 0:
        return
    remote = git(repo, "remote", "get-url", "origin", check=False)
    https = ssh_to_https(remote.stdout) if remote.returncode == 0 else None
    if https:
        fallback = git(repo, "push", https, *refspecs, check=False)
        if fallback.returncode == 0:
            return
        detail = (fallback.stderr or fallback.stdout or proc.stderr).strip()
        raise ReleaseError(f"git push failed: {detail}")
    detail = (proc.stderr or proc.stdout).strip()
    raise ReleaseError(f"git push origin failed: {detail}")


def require_clean(repo: Path) -> None:
    dirty = porcelain(repo).strip()
    if dirty:
        raise ReleaseError("working tree is dirty:\n" + dirty)


def require_main(repo: Path) -> None:
    branch = current_branch(repo)
    if branch != "main":
        raise ReleaseError(f"releases run from main; current branch is {branch}")


def require_head_on_origin_main(repo: Path) -> None:
    head = head_sha(repo)
    remote = origin_main_sha(repo)
    if head == remote:
        return
    if is_ancestor(repo, remote, head):
        raise ReleaseError(
            "HEAD is not on origin/main. Push main before tagging. "
            f"HEAD={head[:7]} origin/main={remote[:7]}"
        )
    if is_ancestor(repo, head, remote):
        raise ReleaseError(
            "local main is behind origin/main; pull before tagging. "
            f"HEAD={head[:7]} origin/main={remote[:7]}"
        )
    raise ReleaseError("local main has diverged from origin/main")


def changelog_path(repo: Path) -> Path:
    return repo / "clients/typescript/CHANGELOG.md"


def insert_changelog(repo: Path, version: str, notes: str) -> None:
    path = changelog_path(repo)
    text = path.read_text(encoding="utf-8") if path.exists() else "# Changelog\n"
    heading = f"## {version}"
    if re.search(rf"^## {re.escape(version)}\s*$", text, re.M):
        return
    body = notes.strip() or "- Release."
    if not body.startswith("- "):
        body = "- " + body
    block = f"{heading}\n\n{body}\n\n"
    if text.startswith("# Changelog"):
        rest = text[len("# Changelog") :].lstrip("\n")
        text = "# Changelog\n\n" + block + rest
    else:
        text = "# Changelog\n\n" + block + text
    path.write_text(text, encoding="utf-8")


def write_python_version(repo: Path, version: str) -> None:
    path = repo / "pyproject.toml"
    text = path.read_text(encoding="utf-8")
    in_project = False
    lines = text.splitlines(keepends=True)
    replaced = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "[project]":
            in_project = True
            continue
        if in_project and stripped.startswith("["):
            break
        if in_project and re.match(r'version\s*=\s*"[^"]+"', stripped):
            newline = "\n" if line.endswith("\n") else ""
            indent = line[: len(line) - len(line.lstrip())]
            lines[i] = f'{indent}version = "{version}"{newline}'
            replaced = True
            break
    if not replaced:
        raise ReleaseError("could not update [project].version in pyproject.toml")
    path.write_text("".join(lines), encoding="utf-8")

    readme = repo / "README.md"
    if readme.exists():
        badge = readme.read_text(encoding="utf-8")
        updated, count = re.subn(
            r"(badge/version-)[0-9]+\.[0-9]+\.[0-9]+(-blue)",
            rf"\g<1>{version}\2",
            badge,
            count=1,
        )
        if count:
            readme.write_text(updated, encoding="utf-8")


def write_client_version(repo: Path, version: str, notes: str) -> None:
    path = repo / "clients/typescript/package.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = version
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    insert_changelog(repo, version, notes)


def bump_files(repo: Path) -> list[str]:
    files = ["pyproject.toml", "README.md", "clients/typescript/package.json", "clients/typescript/CHANGELOG.md"]
    return [name for name in files if (repo / name).exists()]


def validate_new_version(repo: Path, surface: str, version: str, *, file_version: str | None) -> None:
    parse_semver(version)
    last = last_tag_version(repo, surface)
    if last is not None and parse_semver(version) < parse_semver(last):
        raise ReleaseError(f"{surface} {version} is behind last tag {last}")
    if last is not None and version == last and file_version != version:
        raise ReleaseError(f"{surface} {version} is already tagged")
    if file_version is not None and parse_semver(version) < parse_semver(file_version):
        raise ReleaseError(f"{surface} {version} is behind current file version {file_version}")


def collect_plan(repo: Path, versions: dict[str, str], notes: str) -> Plan:
    if not versions:
        raise ReleaseError("select at least one surface version")
    files = current_versions(repo)
    plan = Plan(versions=versions, notes=notes)
    for surface, version in versions.items():
        file_version = files[surface] if surface != "sidecar" else None
        validate_new_version(repo, surface, version, file_version=file_version)
        name = tag_name(surface, version)
        if tag_exists(repo, name):
            plan.warnings.append(f"local tag {name} already exists")
        if surface == "python" and files["python"] != version:
            plan.steps.append(f"bump pyproject.toml {files['python']} → {version}")
            plan.steps.append("update README version badge")
        if surface == "client" and files["client"] != version:
            if not notes.strip():
                raise ReleaseError("client bumps need --changelog notes")
            plan.steps.append(f"bump clients/typescript/package.json {files['client']} → {version}")
            plan.steps.append(f"add CHANGELOG.md entry for {version}")
        if surface == "python" and files["python"] == version:
            plan.steps.append(f"python file already at {version}")
        if surface == "client" and files["client"] == version:
            plan.steps.append(f"client file already at {version}")
        if surface == "sidecar":
            last = files["sidecar"]
            plan.steps.append(f"sidecar tag {name}" + (f" (last {last})" if last else ""))
        plan.steps.append(f"tag {name} after main is pushed")
        plan.steps.append(f"workflow {WORKFLOW[surface]}")
    if "python" in versions:
        plan.warnings.append("README 'What's new' is editorial; update it by hand if the public notes changed")
    return plan


def print_status(repo: Path) -> None:
    files = current_versions(repo)
    print(f"branch: {current_branch(repo)}")
    dirty = porcelain(repo).strip()
    print("tree: dirty" if dirty else "tree: clean")
    origin = git(repo, "rev-parse", "--short", "origin/main", check=False)
    head = git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
    remote = origin.stdout.strip() if origin.returncode == 0 else "missing"
    print(f"HEAD: {head}")
    print(f"origin/main: {remote}")
    print()
    for surface in SURFACES:
        last = last_tag_version(repo, surface)
        file_version = files[surface]
        last_text = last or "none"
        if surface == "sidecar":
            print(f"{surface}: last tag {last_text}")
        else:
            print(f"{surface}: file {file_version}  last tag {last_text}")
        base = last or file_version
        if base:
            print(
                f"  next patch {bump_kind_version(base, 'patch')}  "
                f"minor {bump_kind_version(base, 'minor')}"
            )


def print_plan(plan: Plan) -> None:
    print("release plan")
    for surface, version in plan.versions.items():
        print(f"  {surface}: {version}  tag {tag_name(surface, version)}")
    print("steps:")
    for step in plan.steps:
        print(f"  - {step}")
    for warning in plan.warnings:
        print(f"warning: {warning}")


def maybe_fetch(repo: Path, offline: bool) -> None:
    if not offline:
        fetch_origin(repo)


def cmd_status(args: argparse.Namespace) -> int:
    maybe_fetch(args.repo, args.offline)
    print_status(args.repo)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    maybe_fetch(args.repo, args.offline)
    versions = requested_versions(args)
    if not versions:
        print_status(args.repo)
        print("\npass --python / --client / --sidecar to plan a release")
        return 0
    plan = collect_plan(args.repo, versions, args.changelog or "")
    print_plan(plan)
    return 0


def cmd_bump(args: argparse.Namespace) -> int:
    versions = requested_versions(args)
    bumpable = {name: ver for name, ver in versions.items() if name != "sidecar"}
    if "sidecar" in versions:
        print("sidecar has no version file; skip bump and use tag after main is pushed")
    if not bumpable:
        raise ReleaseError("bump needs --python and/or --client")
    plan = collect_plan(args.repo, bumpable, args.changelog or "")
    print_plan(plan)
    if not args.write:
        print("dry-run: re-run with --write to edit files")
        return 0
    require_clean(args.repo)
    if "python" in bumpable:
        write_python_version(args.repo, bumpable["python"])
    if "client" in bumpable:
        write_client_version(args.repo, bumpable["client"], args.changelog or "")
    print("wrote version files")
    if args.commit:
        files = [name for name in bump_files(args.repo) if git(args.repo, "status", "--porcelain", "--", name).stdout.strip()]
        if not files:
            print("nothing to commit")
            return 0
        git(args.repo, "add", "--", *files)
        labels = [f"{name} {ver}" for name, ver in bumpable.items()]
        git(args.repo, "commit", "-m", "Bump " + " and ".join(labels))
        print("committed version bump")
    return 0


def matching_file_versions(repo: Path, versions: dict[str, str]) -> None:
    if "python" in versions and read_python_version(repo) != versions["python"]:
        raise ReleaseError(
            f"pyproject.toml is {read_python_version(repo)}, expected {versions['python']}"
        )
    if "client" in versions and read_client_version(repo) != versions["client"]:
        raise ReleaseError(
            f"package.json is {read_client_version(repo)}, expected {versions['client']}"
        )


def selected_tags(versions: dict[str, str]) -> list[str]:
    return [tag_name(surface, version) for surface, version in versions.items()]


def cmd_tag(args: argparse.Namespace) -> int:
    maybe_fetch(args.repo, args.offline)
    versions = requested_versions(args)
    if not versions:
        raise ReleaseError("tag needs at least one surface version")
    collect_plan(args.repo, versions, args.changelog or "")
    matching_file_versions(args.repo, versions)
    require_clean(args.repo)
    require_main(args.repo)
    require_head_on_origin_main(args.repo)
    tags = selected_tags(versions)
    for name in tags:
        if tag_exists(args.repo, name):
            raise ReleaseError(f"tag {name} already exists locally")
        if not args.offline and remote_tag_exists(args.repo, name):
            raise ReleaseError(f"tag {name} already exists on origin")
    print("tags:")
    for name in tags:
        print(f"  {name}")
    if not args.apply:
        print("dry-run: re-run with --apply to create local tags")
        return 0
    for name in tags:
        git(args.repo, "tag", name)
        print(f"created {name}")
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    maybe_fetch(args.repo, args.offline)
    versions = requested_versions(args)
    if versions:
        matching_file_versions(args.repo, versions)
    require_clean(args.repo)
    require_main(args.repo)
    tags = selected_tags(versions)
    for name in tags:
        if not tag_exists(args.repo, name):
            raise ReleaseError(
                f"local tag {name} is missing; push main, then run tag --apply"
            )
    head = head_sha(args.repo)
    remote = origin_main_sha(args.repo)
    ahead = head != remote and is_ancestor(args.repo, remote, head)
    behind = head != remote and is_ancestor(args.repo, head, remote)
    if behind:
        raise ReleaseError("local main is behind origin/main; pull first")
    if head != remote and not ahead:
        raise ReleaseError("local main has diverged from origin/main")
    if not versions and not ahead:
        print("main is already on origin/main")
        return 0
    print("push order:")
    if ahead:
        print("  git push origin main")
    for name in tags:
        print(f"  git push origin {name}")
    if not args.push:
        print("dry-run: re-run with --push to publish")
        return 0
    if ahead:
        git_push(args.repo, "main")
        print("pushed main")
    if tags:
        git_push(args.repo, *tags)
        print("pushed tags")
        if "python" in versions:
            print(
                "next: python scripts/release.py github "
                f"--python {versions['python']} --notes '...' --apply"
            )
    return 0


def github_release_exists(tag: str) -> bool:
    proc = subprocess.run(
        ["gh", "release", "view", tag],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def cmd_github(args: argparse.Namespace) -> int:
    maybe_fetch(args.repo, args.offline)
    versions = requested_versions(args)
    if "python" not in versions:
        raise ReleaseError("github needs --python; GitHub Releases track vX.Y.Z tags")
    extra = [name for name in versions if name != "python"]
    if extra:
        raise ReleaseError("github creates a release for the Python tag only")
    version = versions["python"]
    matching_file_versions(args.repo, {"python": version})
    tag = tag_name("python", version)
    if not tag_exists(args.repo, tag):
        raise ReleaseError(f"local tag {tag} is missing")
    if not args.offline and not remote_tag_exists(args.repo, tag):
        raise ReleaseError(f"tag {tag} is not on origin; push tags first")
    title = args.title or f"v{version}"
    notes = (args.notes or "").strip()
    print("github release:")
    print(f"  tag: {tag}")
    print(f"  title: {title}")
    if notes:
        print("  notes: provided")
    else:
        print("  notes: missing")
    if not args.apply:
        print("dry-run: re-run with --apply --notes ... to create the GitHub Release")
        return 0
    if not notes:
        raise ReleaseError("github --apply needs --notes")
    gh = subprocess.run(["gh", "--version"], capture_output=True, text=True)
    if gh.returncode != 0:
        raise ReleaseError("gh is required to create a GitHub Release")
    if github_release_exists(tag):
        raise ReleaseError(f"GitHub Release {tag} already exists")
    create = [
        "gh",
        "release",
        "create",
        tag,
        "--verify-tag",
        "--title",
        title,
        "--notes",
        notes,
    ]
    if last_tag_version(args.repo, "python") == version:
        create.append("--latest")
    proc = subprocess.run(
        create,
        cwd=args.repo,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ReleaseError(f"gh release create failed: {detail}")
    sys.stdout.write(proc.stdout)
    print(f"created GitHub Release {tag}")
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    versions = requested_versions(args)
    surfaces = list(versions) if versions else list(SURFACES)
    gh = subprocess.run(["gh", "--version"], capture_output=True, text=True)
    if gh.returncode != 0:
        raise ReleaseError("gh is required to watch publish workflows")
    for surface in surfaces:
        print(f"== {WORKFLOW[surface]} ==")
        proc = subprocess.run(
            ["gh", "run", "list", f"--workflow={WORKFLOW[surface]}", "--limit", "3"],
            cwd=args.repo,
            capture_output=True,
            text=True,
        )
        sys.stdout.write(proc.stdout or proc.stderr)
        if proc.returncode != 0:
            raise ReleaseError(f"gh run list failed for {WORKFLOW[surface]}")
    return 0


def add_version_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--python", help="Python package version X.Y.Z")
    parser.add_argument("--client", "--npm", dest="client", help="npm client version X.Y.Z")
    parser.add_argument("--sidecar", help="sidecar image version X.Y.Z")
    parser.add_argument(
        "--surface",
        dest="surfaces",
        action="append",
        help="optional surface filter: python, client, sidecar",
    )
    parser.add_argument("--changelog", default="", help="client changelog notes")
    parser.add_argument("--offline", action="store_true", help="skip git fetch")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=repo_root_from_script())
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="show versions, tags, and git state")
    status.add_argument("--offline", action="store_true")
    status.set_defaults(func=cmd_status)

    plan = sub.add_parser("plan", help="validate versions and print the release steps")
    add_version_flags(plan)
    plan.set_defaults(func=cmd_plan)

    bump = sub.add_parser("bump", help="bump python/client version files")
    add_version_flags(bump)
    bump.add_argument("--write", action="store_true", help="edit files (default is dry-run)")
    bump.add_argument("--commit", action="store_true", help="commit the bump after --write")
    bump.set_defaults(func=cmd_bump)

    tag = sub.add_parser("tag", help="create local version tags")
    add_version_flags(tag)
    tag.add_argument("--apply", action="store_true", help="create tags (default is dry-run)")
    tag.set_defaults(func=cmd_tag)

    push = sub.add_parser("push", help="push main, then version tags")
    add_version_flags(push)
    push.add_argument("--push", action="store_true", help="actually push (default is dry-run)")
    push.set_defaults(func=cmd_push)

    github = sub.add_parser("github", help="create a GitHub Release for a Python tag")
    add_version_flags(github)
    github.add_argument("--title", default="", help="GitHub Release title")
    github.add_argument("--notes", default="", help="GitHub Release notes")
    github.add_argument("--apply", action="store_true", help="create the release (default is dry-run)")
    github.set_defaults(func=cmd_github)

    watch = sub.add_parser("watch", help="list recent publish workflow runs")
    add_version_flags(watch)
    watch.set_defaults(func=cmd_watch)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.repo = args.repo.resolve()
    if getattr(args, "commit", False) and not getattr(args, "write", False):
        raise ReleaseError("--commit requires --write")
    try:
        return args.func(args)
    except ReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
