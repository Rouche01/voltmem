"""Release helper checks. No network; uses a temporary git repo."""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("voltmem_release", ROOT / "scripts" / "release.py")
release = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules["voltmem_release"] = release
SPEC.loader.exec_module(release)


PYPROJECT = """[project]
name = "voltmem"
version = "0.5.0"
"""

PACKAGE = {
    "name": "@voltmem/client",
    "version": "0.6.2",
}

README = (
    "[![Version](https://img.shields.io/badge/version-0.5.0-blue)]"
    "(https://pypi.org/project/voltmem/)\n"
)

CHANGELOG = """# Changelog

## 0.6.2

- Previous.
"""


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return proc


def run_release(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "release.py"), "--repo", str(repo), *args],
        cwd=repo,
        capture_output=True,
        text=True,
    )


def write_tree(repo: Path) -> None:
    (repo / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    client = repo / "clients" / "typescript"
    client.mkdir(parents=True)
    (client / "package.json").write_text(json.dumps(PACKAGE, indent=2) + "\n", encoding="utf-8")
    (client / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    (repo / "README.md").write_text(README, encoding="utf-8")


def init_repo(tmp: Path) -> tuple[Path, Path]:
    origin = tmp / "origin.git"
    repo = tmp / "repo"
    origin.mkdir()
    repo.mkdir()
    git(origin, "init", "--bare")
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release-test@example.com")
    write_tree(repo)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-u", "origin", "main")
    git(repo, "tag", "v0.5.0")
    git(repo, "tag", "client-v0.6.2")
    git(repo, "tag", "sidecar-v0.8.1")
    git(repo, "push", "origin", "v0.5.0", "client-v0.6.2", "sidecar-v0.8.1")
    return repo, origin


def test_parse_semver_and_next():
    assert release.parse_semver("0.5.0") == (0, 5, 0)
    assert release.bump_kind_version("0.5.0", "patch") == "0.5.1"
    assert release.bump_kind_version("0.5.0", "minor") == "0.6.0"
    try:
        release.parse_semver("0.5")
        raise AssertionError("expected invalid semver to fail")
    except release.ReleaseError:
        pass


def test_status_and_plan_dry_run():
    with tempfile.TemporaryDirectory() as raw:
        repo, _origin = init_repo(Path(raw))
        status = run_release(repo, "status", "--offline")
        assert status.returncode == 0, status.stderr
        assert "python: file 0.5.0  last tag 0.5.0" in status.stdout
        assert "client: file 0.6.2  last tag 0.6.2" in status.stdout
        assert "sidecar: last tag 0.8.1" in status.stdout

        plan = run_release(
            repo, "plan", "--offline", "--python", "0.6.0", "--sidecar", "0.9.0"
        )
        assert plan.returncode == 0, plan.stderr
        assert "bump pyproject.toml 0.5.0 → 0.6.0" in plan.stdout
        assert "tag sidecar-v0.9.0 after main is pushed" in plan.stdout
        assert (repo / "pyproject.toml").read_text(encoding="utf-8") == PYPROJECT


def test_bump_write_and_commit():
    with tempfile.TemporaryDirectory() as raw:
        repo, _origin = init_repo(Path(raw))
        dry = run_release(repo, "bump", "--python", "0.6.0")
        assert dry.returncode == 0, dry.stderr
        assert "dry-run" in dry.stdout
        assert 'version = "0.5.0"' in (repo / "pyproject.toml").read_text(encoding="utf-8")

        written = run_release(
            repo,
            "bump",
            "--python",
            "0.6.0",
            "--client",
            "0.6.3",
            "--changelog",
            "Republish after main was pushed first.",
            "--write",
            "--commit",
        )
        assert written.returncode == 0, written.stderr
        assert release.read_python_version(repo) == "0.6.0"
        assert release.read_client_version(repo) == "0.6.3"
        assert "badge/version-0.6.0-blue" in (repo / "README.md").read_text(encoding="utf-8")
        changelog = (repo / "clients/typescript/CHANGELOG.md").read_text(encoding="utf-8")
        assert changelog.index("## 0.6.3") < changelog.index("## 0.6.2")
        assert "Republish after main was pushed first." in changelog
        log = git(repo, "log", "-1", "--pretty=%s").stdout.strip()
        assert log == "Bump python 0.6.0 and client 0.6.3"


def test_client_bump_requires_changelog():
    with tempfile.TemporaryDirectory() as raw:
        repo, _origin = init_repo(Path(raw))
        proc = run_release(repo, "bump", "--client", "0.6.3")
        assert proc.returncode == 1
        assert "changelog" in proc.stderr


def test_rejects_downgrade_and_existing_sidecar_tag():
    with tempfile.TemporaryDirectory() as raw:
        repo, _origin = init_repo(Path(raw))
        down = run_release(repo, "plan", "--offline", "--python", "0.4.0")
        assert down.returncode == 1
        same = run_release(repo, "plan", "--offline", "--sidecar", "0.8.1")
        assert same.returncode == 1


def test_tag_refuses_dirty_non_main_and_unpushed():
    with tempfile.TemporaryDirectory() as raw:
        repo, _origin = init_repo(Path(raw))
        (repo / "README.md").write_text(README + "dirty\n", encoding="utf-8")
        dirty = run_release(repo, "tag", "--offline", "--sidecar", "0.9.0", "--apply")
        assert dirty.returncode == 1
        assert "dirty" in dirty.stderr
        git(repo, "checkout", "--", "README.md")

        git(repo, "checkout", "-b", "release-script")
        branch = run_release(repo, "tag", "--offline", "--sidecar", "0.9.0", "--apply")
        assert branch.returncode == 1
        assert "main" in branch.stderr
        git(repo, "checkout", "main")

        (repo / "note.txt").write_text("ahead\n", encoding="utf-8")
        git(repo, "add", "note.txt")
        git(repo, "commit", "-m", "ahead of origin")
        unpushed = run_release(repo, "tag", "--offline", "--sidecar", "0.9.0", "--apply")
        assert unpushed.returncode == 1
        assert "Push main before tagging" in unpushed.stderr


def test_tag_and_push_order():
    with tempfile.TemporaryDirectory() as raw:
        repo, origin = init_repo(Path(raw))
        bumped = run_release(repo, "bump", "--python", "0.6.0", "--write", "--commit")
        assert bumped.returncode == 0, bumped.stderr

        blocked = run_release(repo, "tag", "--offline", "--python", "0.6.0", "--apply")
        assert blocked.returncode == 1
        assert "Push main before tagging" in blocked.stderr

        pushed_main = run_release(repo, "push", "--offline", "--python", "0.6.0", "--push")
        assert pushed_main.returncode == 1
        assert "missing" in pushed_main.stderr

        main_push = run_release(repo, "push", "--offline", "--push")
        assert main_push.returncode == 0, main_push.stderr
        tagged = run_release(repo, "tag", "--offline", "--python", "0.6.0", "--sidecar", "0.9.0", "--apply")
        assert tagged.returncode == 0, tagged.stderr
        assert git(repo, "tag", "-l", "v0.6.0").stdout.strip() == "v0.6.0"
        assert git(repo, "tag", "-l", "sidecar-v0.9.0").stdout.strip() == "sidecar-v0.9.0"

        dry = run_release(repo, "push", "--offline", "--python", "0.6.0", "--sidecar", "0.9.0")
        assert dry.returncode == 0, dry.stderr
        assert "dry-run" in dry.stdout
        remote_tags = git(origin, "tag", "-l").stdout
        assert "v0.6.0" not in remote_tags

        pushed = run_release(
            repo, "push", "--offline", "--python", "0.6.0", "--sidecar", "0.9.0", "--push"
        )
        assert pushed.returncode == 0, pushed.stderr
        remote_tags = git(origin, "tag", "-l").stdout
        assert "v0.6.0" in remote_tags
        assert "sidecar-v0.9.0" in remote_tags
        assert "github --python 0.6.0" in pushed.stdout


def test_github_release_requires_python_tag_and_notes():
    with tempfile.TemporaryDirectory() as raw:
        repo, _origin = init_repo(Path(raw))
        sidecar_only = run_release(repo, "github", "--offline", "--sidecar", "0.9.0")
        assert sidecar_only.returncode == 1
        assert "needs --python" in sidecar_only.stderr

        missing_tag = run_release(repo, "github", "--offline", "--python", "0.5.0")
        assert missing_tag.returncode == 0, missing_tag.stderr
        assert "dry-run" in missing_tag.stdout
        assert "tag: v0.5.0" in missing_tag.stdout

        apply_without_notes = run_release(
            repo, "github", "--offline", "--python", "0.5.0", "--apply"
        )
        assert apply_without_notes.returncode == 1
        assert "needs --notes" in apply_without_notes.stderr

        unreleased = run_release(repo, "github", "--offline", "--python", "0.6.0")
        assert unreleased.returncode == 1
        assert "pyproject.toml is 0.5.0" in unreleased.stderr


def test_tag_mismatch_with_version_file():
    with tempfile.TemporaryDirectory() as raw:
        repo, _origin = init_repo(Path(raw))
        proc = run_release(repo, "tag", "--offline", "--python", "0.6.0")
        assert proc.returncode == 1
        assert "pyproject.toml is 0.5.0" in proc.stderr


if __name__ == "__main__":
    tests = [
        test_parse_semver_and_next,
        test_status_and_plan_dry_run,
        test_bump_write_and_commit,
        test_client_bump_requires_changelog,
        test_rejects_downgrade_and_existing_sidecar_tag,
        test_tag_refuses_dirty_non_main_and_unpushed,
        test_tag_and_push_order,
        test_github_release_requires_python_tag_and_notes,
        test_tag_mismatch_with_version_file,
    ]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} passed")
