# Cruzi Counter task runner (https://github.com/casey/just)

set positional-arguments
set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

py := if os_family() == "windows" {
    if path_exists(".venv/Scripts/python.exe") == "true" { ".venv/Scripts/python.exe" } else { "python" }
} else {
    if path_exists(".venv/bin/python") == "true" { ".venv/bin/python" } else { "python3" }
}
just_exe := replace(just_executable(), '\', '/')
just_file := replace(justfile(), '\', '/')

# List available recipes
default:
    @just --list

# Sync the Python development environment (.venv)
sync:
    #!{{py}}
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    uv = shutil.which("uv")
    if uv:
        subprocess.run([uv, "sync", "--extra", "dev"], check=True)
    else:
        venv_dir = Path(".venv")
        if not venv_dir.exists():
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
        pip = venv_dir / ("Scripts/pip.exe" if sys.platform == "win32" else "bin/pip")
        subprocess.run([str(pip), "install", "-e", ".[dev]"], check=True)

# Launch the Cruzi Counter desktop GUI
run *args:
    #!{{py}}
    import os
    import subprocess
    import sys
    from pathlib import Path

    venv_py = Path(".venv") / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python_exe = str(venv_py) if venv_py.exists() else sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    raise SystemExit(subprocess.run([python_exe, "launcher.py", *sys.argv[1:]], env=env).returncode)

# Run the automated test suite (offscreen Qt)
test *args:
    #!{{py}}
    import os
    import subprocess
    import sys
    from pathlib import Path

    venv_py = Path(".venv") / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python_exe = str(venv_py) if venv_py.exists() else sys.executable
    check = subprocess.run(
        [python_exe, "-c", "import pytest"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode != 0:
        sys.exit("pytest is not installed in the active environment. Run 'just sync' first.")
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONPATH"] = "src"
    extra = sys.argv[1:] if len(sys.argv) > 1 else ["-v"]
    raise SystemExit(subprocess.run([python_exe, "-m", "pytest", *extra], env=env).returncode)

# Remove PyInstaller build artifacts (build/, dist/, *.spec)
clean:
    #!{{py}}
    import shutil
    from pathlib import Path

    for path in (Path("build"), Path("dist")):
        if path.exists():
            shutil.rmtree(path)
            print(f"Removed {path}")
    for spec in sorted(Path(".").glob("*.spec")):
        spec.unlink()
        print(f"Removed {spec}")

# Build standalone single-file executable for a target OS (currently supported: windows; pass --clean for a fresh rebuild)
build target="windows" *flags:
    #!{{py}}
    import os
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    target = sys.argv[1].strip().lower()
    flags = sys.argv[2:]
    unknown = [flag for flag in flags if flag != "--clean"]
    if unknown:
        sys.exit(f"Unknown build flag(s): {' '.join(unknown)}. Supported: --clean")
    clean_build = "--clean" in flags

    supported = ("windows",)
    planned = ("linux", "macos", "darwin")
    if target in planned:
        sys.exit(
            f"Build target '{target}' is not supported yet. "
            f"Supported targets: {', '.join(supported)}."
        )
    if target not in supported:
        sys.exit(
            f"Unknown build target '{target}'. "
            f"Supported targets: {', '.join(supported)}."
        )
    if sys.platform != "win32":
        sys.exit(
            "Building the Windows executable requires a Windows host "
            "(PyInstaller does not cross-compile)."
        )

    spec_path = Path("packaging/CruziCounter.spec")
    if not spec_path.is_file():
        sys.exit(f"Missing PyInstaller spec file: {spec_path}")

    t0 = time.perf_counter()
    pyi_args = ["--noconfirm"]
    if clean_build:
        pyi_args.append("--clean")
    pyi_args.append(str(spec_path))

    uv = shutil.which("uv")
    if uv:
        # Persistent lean build venv (.venv-build) keeps PyInstaller's bincache/Analysis
        # paths stable across rebuilds while staying isolated from dev/test dependencies.
        build_venv = Path(".venv-build")
        env = os.environ.copy()
        env.pop("VIRTUAL_ENV", None)
        env["UV_PROJECT_ENVIRONMENT"] = str(build_venv)
        print("==> Syncing lean build environment (.venv-build) with uv...")
        subprocess.run(
            [uv, "sync", "--frozen", "--no-dev", "--extra", "build"],
            env=env,
            check=True,
        )
        build_py = build_venv / "Scripts/python.exe"
        if not build_py.is_file():
            sys.exit(f"Expected {build_py} after syncing .venv-build.")
        mode = "clean" if clean_build else "cached"
        print(f"==> Building standalone Windows one-file executable ({mode}, {os.cpu_count() or 1} CPU threads)...")
        cmd = [str(build_py), "-m", "PyInstaller", *pyi_args]
    else:
        venv_py = Path(".venv/Scripts/python.exe")
        has_pyinstaller = (
            venv_py.exists()
            and subprocess.run(
                [str(venv_py), "-c", "import PyInstaller"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
        if not has_pyinstaller:
            print("==> PyInstaller not found in .venv; syncing dev environment...")
            subprocess.run(
                ["{{just_exe}}", "--justfile", "{{just_file}}", "sync"],
                check=True,
            )
            if not venv_py.exists():
                sys.exit("Expected .venv/Scripts/python.exe after 'just sync'.")
        mode = "clean" if clean_build else "cached"
        print(f"==> Building standalone Windows one-file executable ({mode}, {os.cpu_count() or 1} CPU threads)...")
        cmd = [str(venv_py), "-m", "PyInstaller", *pyi_args]

    subprocess.run(cmd, check=True)

    exe_path = Path("dist/CruziCounter.exe")
    if not exe_path.is_file() or exe_path.stat().st_size == 0:
        sys.exit(f"Build failed: expected non-empty executable at {exe_path}")

    elapsed = time.perf_counter() - t0
    exe_mb = exe_path.stat().st_size / (1024 * 1024)
    print(f"Build complete: {exe_path} ({exe_mb:.1f} MiB) in {elapsed:.1f}s")
# Verify git tree, pushed commits, version uniqueness, and GitHub release status
release-check:
    #!{{py}}
    import ast
    import json
    import re
    import shutil
    import subprocess
    import sys
    import tomllib
    from pathlib import Path

    def fail(message: str) -> None:
        sys.exit(f"Release check failed: {message}")

    def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if check and proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            fail(f"command failed ({' '.join(cmd)}): {detail}")
        return proc

    def read_init_version(path: Path) -> str:
        if not path.is_file():
            fail(f"missing {path}")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__version__":
                        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                            return node.value.value.strip()
        fail(f"could not find string literal __version__ in {path}")

    for tool in ("git", "gh"):
        if not shutil.which(tool):
            fail(f"required tool '{tool}' is not on PATH.")

    auth = run(["gh", "auth", "status"], check=False)
    if auth.returncode != 0:
        detail = (auth.stderr or auth.stdout).strip()
        fail(f"GitHub CLI is not authenticated ('gh auth login' required): {detail}")

    status = run(["git", "status", "--porcelain"]).stdout.strip()
    if status:
        fail(f"working tree is not clean. Commit, remove, or ignore changes first:\n{status}")

    branch_proc = run(["git", "symbolic-ref", "--short", "HEAD"], check=False)
    if branch_proc.returncode != 0:
        fail("HEAD is detached; checkout a branch before releasing.")
    branch = branch_proc.stdout.strip()

    upstream_proc = run(
        ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
        check=False,
    )
    if upstream_proc.returncode != 0:
        fail(f"branch '{branch}' has no upstream tracking branch. Push with 'git push -u origin {branch}'.")
    upstream = upstream_proc.stdout.strip()

    remote_proc = run(["git", "config", "--get", f"branch.{branch}.remote"], check=False)
    remote = remote_proc.stdout.strip() if remote_proc.returncode == 0 and remote_proc.stdout.strip() else "origin"

    run(["git", "fetch", "--tags", remote])

    counts = run(["git", "rev-list", "--left-right", "--count", f"{upstream}...HEAD"]).stdout.split()
    if len(counts) != 2:
        fail(f"unexpected ahead/behind output for {upstream}...HEAD: {counts}")
    behind, ahead = int(counts[0]), int(counts[1])
    if ahead > 0:
        fail(f"branch '{branch}' has {ahead} unpushed commit(s). Push to '{upstream}' before releasing.")
    if behind > 0:
        fail(f"branch '{branch}' is {behind} commit(s) behind '{upstream}'. Pull/rebase before releasing.")

    pyproject_path = Path("pyproject.toml")
    if not pyproject_path.is_file():
        fail("missing pyproject.toml")
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version = str(pyproject.get("project", {}).get("version", "")).strip()
    if not version:
        fail("project.version is missing in pyproject.toml.")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+|\.post\d+|\.dev\d+|-[0-9A-Za-z.-]+)?", version):
        fail(f"invalid version '{version}' in pyproject.toml (expected X.Y.Z).")

    init_path = Path("src/cruzi_counter/__init__.py")
    init_version = read_init_version(init_path)
    if init_version != version:
        fail(
            f"version mismatch: pyproject.toml has '{version}' "
            f"but {init_path} has '{init_version}'."
        )

    tag = f"v{version}"
    candidate_tags = [tag, version]

    local_tags = run(["git", "tag", "--list", *candidate_tags]).stdout.splitlines()
    if local_tags:
        fail(
            f"local git tag already exists for version {version}: {', '.join(local_tags)}. "
            "Bump version in pyproject.toml and src/cruzi_counter/__init__.py."
        )

    remote_refs = run(
        ["git", "ls-remote", "--tags", remote, *(f"refs/tags/{t}" for t in candidate_tags)]
    ).stdout.strip()
    if remote_refs:
        fail(
            f"remote git tag already exists on '{remote}' for version {version}:\n{remote_refs}\n"
            "Bump version in pyproject.toml and src/cruzi_counter/__init__.py."
        )

    releases_raw = run(["gh", "release", "list", "--limit", "100", "--json", "tagName"]).stdout.strip()
    releases = json.loads(releases_raw) if releases_raw else []
    existing_tags = [str(item.get("tagName", "")) for item in releases if item.get("tagName")]
    if any(t in existing_tags for t in candidate_tags):
        fail(
            f"GitHub release already exists for version {version} (tag '{tag}'). "
            "Bump version in pyproject.toml and src/cruzi_counter/__init__.py."
        )

    view = run(["gh", "release", "view", tag], check=False)
    if view.returncode == 0:
        fail(f"GitHub release '{tag}' already exists.")
    view_err = (view.stderr or view.stdout).strip()
    if "not found" not in view_err.lower():
        fail(f"could not verify GitHub release absence for '{tag}': {view_err}")

    head_sha = run(["git", "rev-parse", "--short", "HEAD"]).stdout.strip()
    latest = existing_tags[0] if existing_tags else "none"
    print("Release preflight checks passed:")
    print(f"  Branch:          {branch} ({head_sha}, synced with {upstream})")
    print(f"  Version / Tag:   {version} -> {tag}")
    print(f"  Latest GH tag:   {latest}")

# Run preflight checks, tests, Windows build, then tag and publish a GitHub release (pass --dry-run to preview)
release *flags:
    #!{{py}}
    import subprocess
    import sys
    import tomllib
    from pathlib import Path

    flags = sys.argv[1:]
    unknown = [flag for flag in flags if flag != "--dry-run"]
    if unknown:
        sys.exit(f"Unknown release flag(s): {' '.join(unknown)}. Supported: --dry-run")
    dry_run = "--dry-run" in flags

    if sys.platform != "win32":
        sys.exit("Creating a release with the Windows bundle requires a Windows host.")

    just_cmd = ["{{just_exe}}", "--justfile", "{{just_file}}"]
    subprocess.run([*just_cmd, "release-check"], check=True)
    subprocess.run([*just_cmd, "test"], check=True)
    subprocess.run([*just_cmd, "build", "windows", "--clean"], check=True)

    status = subprocess.run(
        ["git", "status", "--porcelain"], text=True, capture_output=True, check=True
    ).stdout.strip()
    if status:
        sys.exit(f"Release aborted: working tree became dirty during test/build:\n{status}")

    exe_path = Path("dist/CruziCounter.exe")
    if not exe_path.is_file() or exe_path.stat().st_size == 0:
        sys.exit(f"Release aborted: expected non-empty executable at {exe_path}")

    version = str(
        tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    ).strip()
    tag = f"v{version}"
    branch = subprocess.run(
        ["git", "symbolic-ref", "--short", "HEAD"], text=True, capture_output=True, check=True
    ).stdout.strip()
    remote_proc = subprocess.run(
        ["git", "config", "--get", f"branch.{branch}.remote"],
        text=True,
        capture_output=True,
    )
    remote = remote_proc.stdout.strip() if remote_proc.returncode == 0 and remote_proc.stdout.strip() else "origin"

    tag_cmd = ["git", "tag", "-a", tag, "-m", f"Release {tag}"]
    push_cmd = ["git", "push", remote, tag]
    gh_cmd = [
        "gh",
        "release",
        "create",
        tag,
        str(exe_path),
        "--title",
        f"Cruzi Counter {tag}",
        "--generate-notes",
        "--verify-tag",
    ]

    if dry_run:
        print("\nDry run complete (no tag or GitHub release created). Would run:")
        for cmd in (tag_cmd, push_cmd, gh_cmd):
            print(f"  {' '.join(cmd)}")
        raise SystemExit(0)

    print(f"\n==> Creating and pushing tag {tag}...")
    subprocess.run(tag_cmd, check=True)
    subprocess.run(push_cmd, check=True)

    print(f"==> Publishing GitHub release {tag}...")
    pub = subprocess.run(gh_cmd)
    if pub.returncode != 0:
        sys.exit(
            f"Tag '{tag}' was pushed to '{remote}', but 'gh release create' failed. "
            f"Retry 'gh release create {tag} {exe_path} --title \"Cruzi Counter {tag}\" --generate-notes --verify-tag' "
            f"or delete the tag before retrying."
        )
    print(f"Release {tag} published successfully.")
