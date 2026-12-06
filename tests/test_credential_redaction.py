"""Core credential-redaction regressions for live diagnostics."""

import base64

from services.shared.credential_redaction import (
    CredentialRedactor,
    child_environment_without_camera_secrets,
)


def _redactor():
    redactor = CredentialRedactor()
    redactor.add_credentials(
        username="synthetic-user/blue",
        password="synthetic-pass+marker",
        uri=("rtsp://synthetic-user%2Fblue:synthetic-pass%2Bmarker@"
             "example.invalid/secret-channel"),
    )
    return redactor


def _assert_secrets_absent(text):
    for marker in (
        "synthetic-user/blue", "synthetic-user%2Fblue",
        "synthetic-pass+marker", "synthetic-pass%2Bmarker",
        "secret-channel", "example.invalid",
    ):
        assert marker.lower() not in text.lower()


def test_configured_credentials_encoded_forms_and_rtsp_endpoint_are_redacted():
    redactor = _redactor()
    result = redactor.sanitize(
        "auth failed user=synthetic-user/blue password=synthetic-pass+marker "
        "rtsp://synthetic-user%2Fblue:synthetic-pass%2Bmarker@"
        "example.invalid/secret-channel (code 401)"
    )
    _assert_secrets_absent(result)
    assert "auth failed" in result and "(code 401)" in result
    assert "<redacted-rtsp-uri>" in result


def test_unconfigured_rtsp_uri_is_still_removed():
    result = CredentialRedactor().sanitize(
        "failed rtsp://unlisted-user:unlisted-password@camera.invalid/private"
    )
    for marker in ("unlisted-user", "unlisted-password", "camera.invalid", "/private"):
        assert marker not in result
    assert "<redacted-rtsp-uri>" in result


def test_args_exceptions_and_child_output_share_the_redaction_boundary():
    redactor = _redactor()
    args = redactor.sanitize_args([
        "--source",
        "rtsp://synthetic-user/blue:synthetic-pass+marker@host/private",
    ])
    exception = redactor.sanitize_exception(
        RuntimeError("source failed synthetic-user/blue synthetic-pass+marker")
    )
    child = redactor.sanitize_child_output(
        "stdout username=synthetic-user/blue\nstderr password=synthetic-pass+marker"
    )
    _assert_secrets_absent(" ".join(args) + exception + child)
    assert exception.startswith("RuntimeError:")
    assert "stdout username=" in child and "stderr password=" in child


def test_malformed_input_and_unrelated_diagnostic_context_are_preserved():
    redactor = CredentialRedactor([None, "", 7, object()])
    assert redactor.sanitize("decoder warning: frame timeout 17") == (
        "decoder warning: frame timeout 17"
    )
    result = redactor.sanitize("bad URI rtsp://broken-%ZZ/chan error=EINVAL")
    assert "<redacted-rtsp-uri>" in result and "error=EINVAL" in result


def test_basic_auth_representation_is_redacted():
    redactor = CredentialRedactor()
    redactor.add_credentials(username="synthetic-user", password="synthetic-password")
    token = base64.b64encode(b"synthetic-user:synthetic-password").decode("ascii")
    result = redactor.sanitize("WWW-Authenticate Basic " + token)
    assert token not in result
    assert "WWW-Authenticate Basic" in result


def test_child_environment_removes_camera_auth_values_only():
    result = child_environment_without_camera_secrets({
        "CAM_01_RTSP_USERNAME": "synthetic-user",
        "CAM_01_RTSP_PASSWORD": "synthetic-password",
        "RTSP_USERNAME": "synthetic-user",
        "SAFE_SETTING": "kept",
    })
    assert result == {"SAFE_SETTING": "kept"}
