#!/usr/bin/env python3
"""Project-local host runtime setup/preflight. Never opens cameras or services.

Ubuntu supplies GI/GStreamer. Application Python dependencies are pinned and
installed in this checkout's .runtime venv. Native DeepStream owns CUDA/TensorRT;
this Python runtime does not borrow packages from another project checkout.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import site
import subprocess
import sys

RUNTIME_MODULES = ("fastapi", "httpx", "uvicorn", "numpy", "yaml", "dotenv", "gi", "PySide6")


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def no_trash(path: Path) -> None:
    if any(p.lower() == "trash" for p in (*path.parts, *path.resolve().parts)):
        raise ValueError("Trash paths are not valid runtime dependencies")


def pins(root: Path) -> dict[str, str]:
    result = dict(line.split("==", 1) for line in
                  (root / "requirements/runtime-host.lock.txt").read_text().splitlines()
                  if line and not line.startswith("#"))
    for name in result:
        if name.startswith(("cuda", "nvidia", "tensorrt", "pygobject")) or name in (
            "torch", "torchvision", "triton", "pycuda", "pyds", "pyservicemaker"):
            raise ValueError(f"protected platform package cannot be pip-installed: {name}")
    return result


def check_local_package_links(local: Path) -> None:
    """Reject site-package symlinks that escape this project's runtime."""
    local = local.resolve()
    for path in local.rglob("*"):
        if not path.is_symlink():
            continue
        try:
            target = path.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"broken package symlink: {path}") from exc
        if not target.is_relative_to(local):
            raise ValueError(f"package symlink leaves project runtime: {path} -> {target}")


def retire_external_package_bridge(prefix: Path) -> None:
    """Remove exact legacy links from their recorded manifest, preserving it."""
    record = prefix / "platform-libs.json"
    if not record.is_file():
        return
    data = json.loads(record.read_text())
    local = (prefix / "lib/python3.12/site-packages").resolve()
    for link, target in data.get("links", {}).items():
        link_path = Path(link)
        if not link_path.is_absolute():
            link_path = prefix / link_path
        if not link_path.parent.resolve().is_relative_to(local):
            raise ValueError(f"legacy manifest points outside runtime site-packages: {link}")
        if link_path.is_symlink():
            if link_path.resolve(strict=False) != Path(target).resolve(strict=False):
                raise ValueError(f"legacy platform link changed; refusing removal: {link}")
            link_path.unlink()
        elif link_path.exists():
            raise ValueError(f"legacy platform path is not a symlink; refusing removal: {link}")
    retired = prefix / "platform-libs.retired.json"
    if retired.exists():
        raise ValueError(f"retired platform manifest already exists: {retired}")
    record.replace(retired)


def check(root: Path) -> dict:
    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise ValueError("host runtime requires an explicit Ubuntu Python 3.12 venv")
    no_trash(Path(sys.executable))
    if site.ENABLE_USER_SITE:
        raise ValueError("user-site must be disabled: use PYTHONNOUSERSITE=1 or python -I")
    prefix = Path(sys.prefix)
    errors, modules = [], {}
    local = prefix / "lib/python3.12/site-packages"
    check_local_package_links(local)
    # Imports must come from this venv or Ubuntu's ABI-matched GI packages.
    for name in RUNTIME_MODULES:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                module = importlib.import_module(name)
            origin = Path(module.__file__).resolve()
            no_trash(origin)
            system_gi = name == "gi" and origin.is_relative_to(Path("/usr/lib/python3/dist-packages/gi"))
            if not origin.is_relative_to(local.resolve()) and not system_gi:
                raise ValueError(f"undeclared dependency origin: {name} {origin}")
            modules[name] = {"path": str(origin), "version": str(getattr(module, "__version__", "unknown"))}
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    for name, expected in pins(root).items():
        try:
            distribution = metadata.distribution(name)
            actual = distribution.version
            if actual != expected:
                errors.append(f"{name}: expected {expected}, found {actual}")
            origin = Path(distribution._path).resolve()
            if not origin.is_relative_to(local.resolve()):
                errors.append(f"{name}: undeclared distribution origin {origin}")
        except metadata.PackageNotFoundError:
            errors.append(f"{name}: pinned distribution missing")
    gst_version = None
    if "gi" in modules:
        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
            Gst.init(None)  # Plugin discovery only: no pipelines/RTSP/decoders.
            gst_version = Gst.version_string()
        except Exception as exc:
            errors.append(f"gi(Gst): {exc}")
    if errors:
        raise ValueError("runtime preflight failed:\n  " + "\n  ".join(errors))
    return {"python": sys.executable, "version": sys.version.split()[0], "prefix": sys.prefix,
            "system_site_packages": any(p == "/usr/lib/python3/dist-packages" for p in sys.path),
            "user_site_enabled": site.ENABLE_USER_SITE, "modules": modules,
            "gstreamer": gst_version, "python_gpu_bridge": False,
            "requirements_sha256": sha(root / "requirements/runtime-host.lock.txt"),
            "camera_opened": False}


def setup(root: Path) -> Path:
    prefix = root / ".runtime/full-stack-venv"
    python = prefix / "bin/python"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with (prefix.parent / "runtime-setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        retire_external_package_bridge(prefix)
        command = [str(python), "-I", "-B", str(Path(__file__).resolve()), "check", "--root", str(root)]
        if python.is_file() and subprocess.run(command, stdout=subprocess.DEVNULL,
                                                stderr=subprocess.DEVNULL).returncode == 0:
            print("RUNTIME already satisfies pinned requirements; no install", file=sys.stderr)
            return python
        print("RUNTIME explicit setup; NVIDIA/system packages will not be changed", file=sys.stderr)
        if prefix.exists() and not (prefix / "pyvenv.cfg").is_file():
            raise ValueError("refusing to overwrite non-venv runtime directory")
        if (prefix / "pyvenv.cfg").is_file():
            cfg = (prefix / "pyvenv.cfg").read_text()
            if "include-system-site-packages = true" not in cfg or "version = 3.12." not in cfg:
                raise ValueError("existing runtime must be Python 3.12 with system-site-packages; not replaced")
        if not python.exists():
            subprocess.run(["/usr/bin/python3", "-m", "venv", "--system-site-packages", str(prefix)],
                           check=True, stdout=sys.stderr)
        cfg = (prefix / "pyvenv.cfg").read_text()
        if "include-system-site-packages = true" not in cfg or "version = 3.12." not in cfg:
            raise ValueError("existing runtime must be Python 3.12 with system-site-packages; not replaced")
        # Only repair missing/drifted local pins; never reinstall an already
        # satisfied runtime. --no-deps prevents unexpected transitive downloads.
        local = prefix / "lib/python3.12/site-packages"
        installed = {d.metadata["Name"].lower().replace("_", "-"): d.version
                     for d in metadata.distributions(path=[str(local)])}
        missing = [f"{name}=={version}" for name, version in pins(root).items()
                   if installed.get(name) != version]
        if missing:
            subprocess.run([str(python), "-I", "-m", "pip", "install", "--no-deps",
                            "--disable-pip-version-check", "--ignore-installed", *missing],
                           check=True, stdout=sys.stderr)
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        return python


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "setup"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        if args.command == "setup":
            print(setup(args.root.resolve()))
        else:
            print(json.dumps(check(args.root.resolve()), indent=2))
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"RUNTIME FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
