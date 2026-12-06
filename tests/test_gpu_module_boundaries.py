"""CPU-only architecture and backward-compatibility regression tests."""
from __future__ import annotations

import ast
from pathlib import Path

from services.gpu.runtime import live_config, live_launcher


ROOT = Path(__file__).resolve().parents[1]


def test_moved_launcher_locates_repository_root():
    assert live_launcher.ROOT == ROOT
    assert live_launcher.PLATFORM == ROOT / "config/deepstream-platform.json"


def test_gpu_runtime_does_not_import_api_ml_or_qt_frontend():
    prohibited = (
        "services.api_service", "services.ml_service",
        "services.frontend", "PySide6",
    )
    for file in (ROOT / "services/gpu").rglob("*.py"):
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
    assert (ROOT / "services/ml_service/app/main.py").is_file()
    assert (ROOT / "services/api_service/app/main.py").is_file()
    assert (ROOT / "services/frontend/app/main.py").is_file()


def test_shared_ownership_lock_contention(tmp_path):
    from services.shared.source_ownership import SourceOwnership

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
    file = ROOT / "services/gpu/runtime/live_launcher.py"
    source = file.read_text(encoding="utf-8")
    assert 'SourceOwnership(manifest["cameras"]' in source
    assert 'ROOT / ".runtime/camera-owner-locks"' in source
    assert "camera_ownership.__enter__()" in source
    assert "camera_ownership.__exit__(None, None, None)" in source
    assert source.index("camera_ownership.__enter__()") < source.index("proc = subprocess.Popen(")


def test_gpu_live_launcher_keeps_runtime_approval_checks():
    source = (ROOT / "services/gpu/runtime/live_launcher.py").read_text()
    for needle in (
        "args.authorize_physical_rtsp",
        "args.expected_engine_sha256",
        "checked_network(",
        "display_preflight()",
        "nvr_sessions_preflight(",
    ):
        assert needle in source
    assert source.index("if not args.authorize_physical_rtsp:") < source.index("camera_ownership.__enter__()")
    assert source.index("if digest != expected:") < source.index("camera_ownership.__enter__()")
    assert source.index("nvr_sessions_preflight(manifest") < source.index("camera_ownership.__enter__()")
    assert source.index("checked_network(args.network") < source.index("camera_ownership.__enter__()")


def test_shared_credential_redaction_is_one_implementation():
    from services.shared import credential_redaction as canonical
    redactor = canonical.CredentialRedactor()
    redactor.add_credentials(
        username="synthetic-user", password="synthetic-private-secret",
        uri="rtsp://synthetic-user:synthetic-private-secret@unit.invalid/stream",
    )
    out = redactor.sanitize("synthetic-private-secret")
    assert "synthetic-private-secret" not in out
