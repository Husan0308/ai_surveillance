"""Resolve the existing six NVR channels without including credentials in logs."""

from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import yaml
from dotenv import dotenv_values

from .redaction import CredentialRedactor

CHANNELS = (101, 201, 301, 601, 501, 401)
IDS = tuple(f"CAM-{n:02}" for n in range(1, len(CHANNELS) + 1))


@dataclass(frozen=True)
class Source:
    name: str
    endpoint: str = field(repr=False)
    uri: str = field(repr=False)
    latency: int
    surfaces: int
    low_latency: bool


def settings(root: Path) -> dict:
    # Don't export .env credentials to Docker or a child shell.
    return {**dotenv_values(root / ".env", interpolate=False), **os.environ}


def endpoint(value: str) -> str:
    if not re.fullmatch(r"[0-9.]+(?::[0-9]{1,5})?", value):
        raise ValueError("set NVR_ENDPOINT in .env to an IPv4 address with optional port")
    host, _, port = value.partition(":")
    try:
        ipaddress.IPv4Address(host)
    except ValueError:
        raise ValueError("invalid NVR address") from None
    if port and not 1 <= int(port) <= 65535:
        raise ValueError("invalid NVR port")
    return f"{host}:{int(port or 554)}"


def sources(root: Path, env: dict, redact: CredentialRedactor) -> list[Source]:
    try:
        rows = yaml.safe_load((root / "config/cameras.yaml").read_text())["cameras"]
    except (yaml.YAMLError, TypeError, KeyError):
        raise ValueError("invalid config/cameras.yaml") from None
    if not isinstance(rows, list) or len(rows) != len(IDS):
        raise ValueError("exactly six cameras required")

    host = endpoint(env.get("NVR_ENDPOINT") or "")
    result = []
    for name, channel, row in zip(IDS, CHANNELS, rows, strict=True):
        if not isinstance(row, dict) or row.get("id") != name:
            raise ValueError("expected CAM-01 through CAM-06 in order")
        path = f"/Streaming/Channels/{channel}"
        if row.get("channel") != channel or "uri" in row:
            raise ValueError(f"{name}: expected NVR channel {channel} without a URI")
        user, password = (
            env.get(name.replace("-", "_") + "_RTSP_" + key) or env.get("SURVEILLANCE_RTSP_" + key)
            for key in ("USERNAME", "PASSWORD")
        )
        if not user or not password:
            raise ValueError(f"{name}: set RTSP credentials in .env")
        if any(c in user + password for c in ("\r", "\n", "\x00")):
            raise ValueError(f"{name}: invalid RTSP credentials")
        latency = row.get("latency_ms")
        surfaces = row.get("decoder_extra_surfaces", 4)
        low = row.get("decoder_low_latency_mode", True)
        if (
            type(latency) is not int
            or latency < 1
            or type(surfaces) is not int
            or not 0 <= surfaces <= 24
            or type(low) is not bool
        ):
            raise ValueError(f"{name}: invalid decoder settings")
        redact.add_credentials(username=user, password=password, uri=f"rtsp://{host}{path}")
        redact.add_secret(host.split(":")[0])
        auth = quote(user, safe="") + ":" + quote(password, safe="")
        result.append(Source(name, host, f"rtsp://{auth}@{host}{path}", latency, surfaces, low))
    return result
