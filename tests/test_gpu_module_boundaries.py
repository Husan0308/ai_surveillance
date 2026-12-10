"""CPU-only architecture and backward-compatibility regression tests."""
from __future__ import annotations

import ast
from pathlib import Path

from src.detection import live_config
from src.runtime import live_launcher


ROOT = Path(__file__).resolve().parents[1]


def test_moved_launcher_locates_repository_root():
    assert live_launcher.ROOT == ROOT
    assert live_launcher.PLATFORM == ROOT / "config/deepstream-platform.json"


def test_gpu_runtime_does_not_import_api_ml_or_qt_frontend():
    prohibited = (
        "src.runtime.api", "src.runtime.ml",
        "src.ui", "PySide6",
    )
    for file in (ROOT / "src/runtime").rglob("*.py"):
        if file.relative_to(ROOT / "src/runtime").parts[0] in {"api", "ml"}:
            continue  # Separate optional HTTP health adapters, not GPU runtime.
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
        for node in ast.walk(tree):
            target = ""
            if isinstance(node, ast.Import):
                names = [x.name for x in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for target in names:
                assert not any(target == name or target.startswith(name + ".")
                               for name in prohibited), f"{file}: forbidden {target}"
                if target.startswith("scripts."):
                    assert target == "scripts.native_shutdown_diagnostics", (
                        f"{file}: unexpected scripts dependency {target}")


def test_ml_api_frontend_have_distinct_existing_entrypoints():
    assert (ROOT / "src/runtime/ml/main.py").is_file()
    assert (ROOT / "src/runtime/api/main.py").is_file()
    assert (ROOT / "src/ui/main.py").is_file()


def test_shared_ownership_lock_contention(tmp_path):
    from src.camera.source_ownership import SourceOwnership

    with SourceOwnership(("CAM-01", "CAM-02"), tmp_path):
        from pytest import raises
        with raises(RuntimeError, match="another camera owner"):
            with SourceOwnership(("CAM-01",), tmp_path):
                pass
    # Existing lockfiles must remain on disk to avoid inode-based races.
    assert (tmp_path / "CAM-01.lock").exists()
    with SourceOwnership(("CAM-01",), tmp_path):
        pass


def test_gpu_launcher_acquires_existing_source_ownership_before_docker():
    file = ROOT / "src/runtime/live_launcher.py"
    source = file.read_text(encoding="utf-8")
    assert 'SourceOwnership(manifest["cameras"]' in source
    assert 'ROOT / ".runtime/camera-owner-locks"' in source
    assert "camera_ownership.__enter__()" in source
    assert "camera_ownership.__exit__(None, None, None)" in source
    assert source.index("camera_ownership.__enter__()") < source.index("proc = subprocess.Popen(")


def test_gpu_live_launcher_keeps_physical_source_and_asset_preflights():
    source = (ROOT / "src/runtime/live_launcher.py").read_text()
    for needle in (
        '"--authorize-physical-rtsp"',
        '"--expected-engine-sha256"',
        '"--network"',
        "checked_network(",
        "display_preflight()",
        "nvr_sessions_preflight(",
    ):
        assert needle in source
    assert source.index("nvr_sessions_preflight(", source.index("def main(")) < source.index(
        "subprocess.Popen(", source.index("def main(")
    )


def test_shared_credential_redaction_is_one_implementation():
    from src.camera import credential_redaction as canonical
    redactor = canonical.CredentialRedactor()
    redactor.add_credentials(
        username="synthetic-user", password="synthetic-private-secret",
        uri="rtsp://synthetic-user:synthetic-private-secret@unit.invalid/stream",
    )
    out = redactor.sanitize("synthetic-private-secret")
    assert "synthetic-private-secret" not in out
