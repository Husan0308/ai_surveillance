import hashlib
import shutil

import pytest

from src import pipeline


def test_onnx_profile(project):
    text, mounts = pipeline.detector(project, {})
    for value in (
        "network-mode=2",
        "network-type=0",
        "batch-size=6",
        "filter-out-class-ids=1;2",
        "num-detected-classes=3",
        "infer-dims=3;544;960",
    ):
        assert value in text
    assert "model-engine-file" not in text
    assert set(mounts) == {"/models/peoplenet.onnx", "/models/labels.txt"}


@pytest.mark.parametrize(
    "old,new",
    [
        ("network-type=0", "network-type=1"),
        ("network-mode=2", "network-mode=1"),
        ("batch-size=6", "batch-size=2"),
        ("filter-out-class-ids=1;2", "filter-out-class-ids=1"),
        ("num-detected-classes=3", "num-detected-classes=80"),
        ("/models/labels.txt", "/models/../target"),
        ("/models/labels.txt", "/unsafe/path"),
    ],
)
def test_invalid_config(project, old, new):
    path = project / "config/peoplenet.txt"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        pipeline.detector(project, {})


def test_load_existing_tuned_profile_with_pinned_engine(project, monkeypatch):
    old = project / pipeline.PRIOR_MODELS
    old.mkdir(parents=True)
    (project / "models/peoplenet.onnx").rename(old / "peoplenet.onnx")
    shutil.copy(project / "models/labels.txt", old)
    (old / "peoplenet.engine").write_bytes(b"engine")
    path = project / pipeline.PRIOR_INFER
    path.parent.mkdir(parents=True)
    path.write_text((project / "config/peoplenet.txt").read_text().replace("0.23", "0.42"))
    with pytest.raises(ValueError, match="unverified"):
        pipeline.detector(project, {})
    monkeypatch.setattr(pipeline, "PRIOR_ENGINE", hashlib.sha256(b"engine").hexdigest())
    text, mounts = pipeline.detector(project, {})
    assert "pre-cluster-threshold=0.42" in text
    assert mounts["/models/peoplenet.engine"] == old / "peoplenet.engine"
    (old / "peoplenet.engine").unlink()
    with pytest.raises(ValueError, match="missing"):
        pipeline.detector(project, {})


def test_fresh_pinned_engine(project):
    env = {"PEOPLENET_ENGINE_SHA256": hashlib.sha256(b"engine").hexdigest()}
    with pytest.raises(ValueError, match="missing"):
        pipeline.detector(project, env)
    path = project / "models/peoplenet.engine"
    path.write_bytes(b"engine")
    assert pipeline.detector(project, env)[1]["/models/peoplenet.engine"] == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="unverified"):
        pipeline.detector(project, env)


def test_reject_symlink_to_unrelated_file(project):
    path = project / "models/peoplenet.onnx"
    path.unlink()
    path.symlink_to(project / ".env")
    with pytest.raises(ValueError, match="escaped"):
        pipeline.detector(project, {})


@pytest.mark.parametrize("label", ["car\nbag\nface", "Person\nFace", ""])
def test_wrong_labels(project, label):
    (project / "models/labels.txt").write_text(label)
    with pytest.raises(ValueError):
        pipeline.detector(project, {})


def test_lfs_pointer_is_not_a_model(project):
    (project / "models/peoplenet.onnx").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="pointer"):
        pipeline.detector(project, {})
