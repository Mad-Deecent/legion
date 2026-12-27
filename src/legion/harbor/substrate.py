"""Agent Substrate (ATE) gVisor sandbox backend for Harbor Trials in Legion.

Each Trial runs in an ephemeral gVisor-isolated ATE Actor spawned from a
golden-snapshot `ActorTemplate` (default: `legion-sandbox-v1`), reached over
an authenticated mTLS loopback tunnel via `kubectl-ate proxy`. Network egress
is enforced at the ATE egress gateway (`EgressPolicy`) with default-deny under
`NetworkMode.NO_NETWORK`, DNS hostname allowlists under `NetworkMode.ALLOWLIST`
(automatically injecting short-lived ATE Actor JWTs toward
`agent-router-actors`), and explicit wildcard rules under `NetworkMode.PUBLIC`.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import os
import re
import select
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.tar_transfer import (
    extract_dir_from_bytes,
    pack_dir_to_bytes,
    remote_pack_command,
)
from harbor.models.task.config import NetworkMode, NetworkPolicy

from .envs import _RetryTransfer

DEFAULT_ATESPACE = "default"
DEFAULT_TEMPLATE = "legion-sandbox-v1"
DEFAULT_JWT_EXPIRATION_SECONDS = 900
_PROXY_READY_RE = re.compile(rb"Proxying 127\.0\.0\.1:(\d+) ->")


def default_ate_bin() -> str:
    return os.environ.get("KUBECTL_ATE_BIN") or shutil.which("kubectl-ate") or "kubectl-ate"


def default_kube_context() -> str:
    return os.environ.get("SUBSTRATE_KUBE_CONTEXT", "")


def default_actor_router_host() -> str:
    return os.environ.get("SUBSTRATE_ACTOR_ROUTER_HOST", "")


def _ate_prefix(ate_bin: str, context: str) -> list[str]:
    return [ate_bin, f"--context={context}"] if context else [ate_bin]


def actor_name_for_session(session_id: str) -> str:
    """RFC-1123 lowercase actor name (<= 48 chars) derived from a Trial session ID."""
    slug = re.sub(r"[^a-z0-9-]+", "-", session_id.lower()).strip("-")[:28] or "trial"
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8]
    nonce = uuid.uuid4().hex[:6]
    return f"legion-{slug}-{digest}-{nonce}"[:48].rstrip("-")


def _parse_allowed_host(entry: str) -> tuple[str, str | None, int | None]:
    """Parse a Harbor `allowed_hosts` entry into `(hostname, scheme, port)`.

    ATE `EgressPolicy` matches DNS hostnames only (not raw IP addresses or CIDRs).
    """
    raw = entry.strip()
    if not raw:
        raise ValueError("Empty allowed_hosts entry")
    if "://" in raw:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").lower().rstrip(".")
        scheme = (parsed.scheme or "").lower() or None
        port = parsed.port
    else:
        scheme = None
        if "/" in raw:
            raise ValueError(f"Agent Substrate EgressPolicy does not support CIDR entry {entry!r}")
        if ":" in raw and raw.count(":") == 1:
            host_part, port_part = raw.rsplit(":", 1)
            host = host_part.lower().rstrip(".")
            port = int(port_part)
        else:
            host = raw.lower().rstrip(".")
            port = None
    if not host:
        raise ValueError(f"Could not extract hostname from {entry!r}")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"Agent Substrate EgressPolicy requires DNS hostnames, not raw IP {entry!r}"
        )
    return host, scheme, port


def build_egress_policy(
    network_policy: NetworkPolicy | None,
    *,
    actor_router_host: str = "",
    jwt_expiration_seconds: int = DEFAULT_JWT_EXPIRATION_SECONDS,
) -> dict[str, Any] | None:
    """Translate Harbor `NetworkPolicy` into an ATE `EgressPolicy` document.

    Returns `None` for `NO_NETWORK` (or empty allowlist), which leaves the actor
    without an `EgressPolicy` (ATE default-deny zero egress).
    """
    if network_policy is None or network_policy.network_mode == NetworkMode.NO_NETWORK:
        return None

    if network_policy.network_mode == NetworkMode.PUBLIC:
        rules: list[dict[str, Any]] = [
            {"http": {"hostnames": ["*"], "ports": {"all": {}}}},
            {"tlsPassthrough": {"hostnames": ["*"], "ports": {"all": {}}}},
        ]
        if actor_router_host:
            rules.append(
                {
                    "http": {
                        "hostnames": [actor_router_host],
                        "ports": {"numbers": [80]},
                        "effects": {
                            "replaceHeaders": [
                                {
                                    "header": "Authorization",
                                    "prefix": "Bearer ",
                                    "actorJwt": {
                                        "audiences": [f"http://{actor_router_host}"],
                                        "expirationSeconds": jwt_expiration_seconds,
                                    },
                                }
                            ]
                        },
                    }
                }
            )
        return {"rules": rules}

    if network_policy.network_mode != NetworkMode.ALLOWLIST:
        raise ValueError(f"Unsupported Agent Substrate network mode: {network_policy.network_mode}")

    if not network_policy.allowed_hosts:
        return None

    http_ports_by_host: dict[str, set[int]] = {}
    http_all_ports: set[str] = set()
    tls_ports_by_host: dict[str, set[int]] = {}

    for entry in network_policy.allowed_hosts:
        host, scheme, port = _parse_allowed_host(entry)
        if scheme == "https":
            tls_ports_by_host.setdefault(host, set()).add(port or 443)
        elif scheme == "http":
            http_ports_by_host.setdefault(host, set()).add(port or 80)
        elif port is not None:
            if port == 443:
                tls_ports_by_host.setdefault(host, set()).add(443)
            else:
                http_ports_by_host.setdefault(host, set()).add(port)
        else:
            if actor_router_host and host == actor_router_host:
                http_ports_by_host.setdefault(host, set()).add(80)
            else:
                http_all_ports.add(host)
                http_ports_by_host.setdefault(host, set())
            tls_ports_by_host.setdefault(host, set()).add(443)

    rules = []
    for host, ports in sorted(http_ports_by_host.items()):
        ports_spec: dict[str, Any] = (
            {"all": {}} if host in http_all_ports else {"numbers": sorted(ports)}
        )
        rule: dict[str, Any] = {
            "hostnames": [host],
            "ports": ports_spec,
        }
        if actor_router_host and host == actor_router_host:
            rule["effects"] = {
                "replaceHeaders": [
                    {
                        "header": "Authorization",
                        "prefix": "Bearer ",
                        "actorJwt": {
                            "audiences": [f"http://{actor_router_host}"],
                            "expirationSeconds": jwt_expiration_seconds,
                        },
                    }
                ]
            }
        rules.append({"http": rule})

    for host, ports in sorted(tls_ports_by_host.items()):
        rules.append(
            {
                "tlsPassthrough": {
                    "hostnames": [host],
                    "ports": {"numbers": sorted(ports)},
                }
            }
        )

    return {"rules": rules} if rules else None


class SubstrateEnvironment(_RetryTransfer, BaseEnvironment):
    """Harbor `BaseEnvironment` running each Trial in an Agent Substrate gVisor actor."""

    @staticmethod
    def type() -> str:
        return "substrate"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(
            disable_internet=True,
            network_allowlist=True,
            network_allowlist_hostnames=True,
            network_allowlist_ipv4_addresses=False,
            network_allowlist_ipv6_addresses=False,
            network_allowlist_ipv4_cidrs=False,
            network_allowlist_ipv6_cidrs=False,
            dynamic_network_policy=True,
        )

    def __init__(
        self,
        *args: Any,
        atespace: str | None = None,
        template: str | None = None,
        ate_bin: str | None = None,
        context: str | None = None,
        actor_router_host: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._atespace = atespace or os.environ.get("SUBSTRATE_ATESPACE", DEFAULT_ATESPACE)
        self._template = template or os.environ.get("SUBSTRATE_TEMPLATE", DEFAULT_TEMPLATE)
        self._ate_bin = ate_bin or default_ate_bin()
        self._context = default_kube_context() if context is None else context
        self._actor_router_host = (
            default_actor_router_host() if actor_router_host is None else actor_router_host
        )
        self._actor_name: str | None = None
        self._actor_created = False
        self._policy_created = False
        self._proxy_proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._client: httpx.AsyncClient | None = None
        self._boot_ms: float | None = None
        super().__init__(*args, **kwargs)

    def _validate_definition(self) -> None:
        if not self._atespace:
            raise ValueError("SubstrateEnvironment requires a non-empty atespace")
        if not self._template:
            raise ValueError("SubstrateEnvironment requires a non-empty template")

    def _run_ate(self, *args: str, check: bool = True, timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
        cmd = [*_ate_prefix(self._ate_bin, self._context), *args]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if check and res.returncode != 0:
            raise RuntimeError(
                f"kubectl-ate {' '.join(args)} failed (rc={res.returncode}): "
                f"{(res.stderr or res.stdout).strip()}"
            )
        return res

    def _start_proxy_sync(self, actor_name: str) -> tuple[subprocess.Popen[bytes], int]:
        proc = subprocess.Popen(
            [
                *_ate_prefix(self._ate_bin, self._context),
                "proxy",
                "actor",
                actor_name,
                "0:80",
                "-a",
                self._atespace,
                "--address=127.0.0.1",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert proc.stderr is not None
        deadline = time.monotonic() + 30.0
        seen: list[str] = []
        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            ready, _, _ = select.select([proc.stderr], [], [], remaining)
            if not ready:
                break
            line = proc.stderr.readline()
            if not line:
                break
            seen.append(line.decode("utf-8", errors="replace").rstrip())
            m = _PROXY_READY_RE.search(line)
            if m:
                return proc, int(m.group(1))
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise RuntimeError(
            f"kubectl-ate proxy for {actor_name} did not report a local port; stderr={seen}"
        )

    def _apply_policy_sync(self, actor_name: str, policy: dict[str, Any] | None) -> None:
        if self._policy_created:
            self._run_ate(
                "delete",
                "egress-policy",
                actor_name,
                "-a",
                self._atespace,
                check=False,
            )
            self._policy_created = False
        if policy is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                json.dump(policy, tf)
                tf_path = tf.name
            try:
                self._run_ate(
                    "create",
                    "egress-policy",
                    actor_name,
                    "-a",
                    self._atespace,
                    "-f",
                    tf_path,
                )
                self._policy_created = True
            finally:
                Path(tf_path).unlink(missing_ok=True)

    def _start_actor_sync(self, actor_name: str, policy: dict[str, Any] | None) -> tuple[subprocess.Popen[bytes], int, float]:
        t0 = time.monotonic()
        self._run_ate(
            "create",
            "actor",
            actor_name,
            "-a",
            self._atespace,
            f"--template={self._template}",
        )
        self._actor_created = True
        self._apply_policy_sync(actor_name, policy)
        self._run_ate("resume", "actor", actor_name, "-a", self._atespace)
        proc, port = self._start_proxy_sync(actor_name)
        return proc, port, (time.monotonic() - t0) * 1000.0

    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        if not self._actor_name or not self._actor_created:
            return
        policy = build_egress_policy(
            network_policy, actor_router_host=self._actor_router_host
        )
        await asyncio.to_thread(self._apply_policy_sync, self._actor_name, policy)

    def _teardown_actor_sync(self) -> None:
        if self._proxy_proc is not None:
            self._proxy_proc.terminate()
            try:
                self._proxy_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proxy_proc.kill()
            self._proxy_proc = None
        self._port = None
        if self._actor_name and self._actor_created:
            self._run_ate(
                "suspend",
                "actor",
                self._actor_name,
                "-a",
                self._atespace,
                "--mode=sync",
                check=False,
            )
            if self._policy_created:
                self._run_ate(
                    "delete",
                    "egress-policy",
                    self._actor_name,
                    "-a",
                    self._atespace,
                    check=False,
                )
                self._policy_created = False
            self._run_ate(
                "delete",
                "actor",
                self._actor_name,
                "-a",
                self._atespace,
                check=False,
            )
            self._actor_created = False

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None or self._port is None:
            raise RuntimeError("SubstrateEnvironment is not started")
        return self._client

    async def start(self, force_build: bool) -> None:
        del force_build  # golden-snapshot ActorTemplate images are prebuilt in Harbor
        actor_name = actor_name_for_session(self.session_id)
        self._actor_name = actor_name
        policy = build_egress_policy(
            self.network_policy, actor_router_host=self._actor_router_host
        )
        try:
            proc, port, boot_ms = await asyncio.to_thread(
                self._start_actor_sync, actor_name, policy
            )
            self._proxy_proc = proc
            self._port = port
            self._boot_ms = boot_ms
            self._client = httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                timeout=httpx.Timeout(connect=15.0, read=None, write=120.0, pool=15.0),
            )
            # Confirm sandbox daemon responds over the tunnel
            resp = await self._client.get("/health", timeout=15.0)
            resp.raise_for_status()
            if self.task_env_config.workdir:
                await self.exec(f"mkdir -p {shlex.quote(self.task_env_config.workdir)}")
            result = await self.ensure_dirs(
                self._mount_targets(writable_only=True), chmod=False
            )
            if result and result.return_code:
                raise RuntimeError(
                    "SubstrateEnvironment needs writable Harbor log dirs: "
                    f"{result.stderr or result.stdout}"
                )
            await self._upload_environment_dir_after_start()
        except Exception:
            await self.stop(delete=True)
            raise

    async def stop(self, delete: bool) -> None:
        del delete  # ephemeral actors are always suspended and deleted cleanly
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        await asyncio.to_thread(self._teardown_actor_sync)

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        del user  # single-uid gVisor sandbox; Harbor's root aliases run directly
        client = self._require_client()
        merged_env: dict[str, str] = {}
        if self._persistent_env:
            merged_env.update(self._persistent_env)
        if env:
            merged_env.update(env)
        payload: dict[str, Any] = {
            "command": command,
            "cwd": cwd or self.task_env_config.workdir or "/workspace",
            "env": merged_env,
        }
        if timeout_sec is not None:
            payload["timeout_sec"] = timeout_sec
        http_timeout = (float(timeout_sec) + 30.0) if timeout_sec is not None else None
        resp = await client.post("/exec", json=payload, timeout=http_timeout)
        resp.raise_for_status()
        data = resp.json()
        return ExecResult(
            stdout=data.get("stdout") or "",
            stderr=data.get("stderr") or "",
            return_code=int(data.get("return_code", 1)),
        )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        client = self._require_client()
        src = Path(source_path)
        data = await asyncio.to_thread(src.read_bytes)
        mode = src.stat().st_mode & 0o777
        resp = await client.post(
            "/write_file",
            json={
                "path": target_path,
                "content_b64": base64.b64encode(data).decode("ascii"),
                "mode": mode,
            },
            timeout=120.0,
        )
        resp.raise_for_status()

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        client = self._require_client()
        resp = await client.post("/read_file", json={"path": source_path}, timeout=120.0)
        if resp.status_code == 404:
            raise FileNotFoundError(source_path)
        resp.raise_for_status()
        data = base64.b64decode(resp.json()["content_b64"])
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(dst.write_bytes, data)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        client = self._require_client()
        remote_tar = f"/tmp/.hb-upload-{uuid.uuid4().hex[:8]}.tar.gz"
        buf = await asyncio.to_thread(pack_dir_to_bytes, source_dir, compress=True)
        resp = await client.post(
            "/write_file",
            json={
                "path": remote_tar,
                "content_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        tar_q, target_q = shlex.quote(remote_tar), shlex.quote(target_dir)
        result = await self.exec(
            f"mkdir -p {target_q} && tar --no-same-owner --no-overwrite-dir "
            f"--strip-components=1 -xzf {tar_q} -C {target_q} && rm -f {tar_q}",
            timeout_sec=120,
        )
        if result.return_code != 0:
            raise RuntimeError(
                f"Failed to extract upload archive into {target_dir!r}: "
                f"{result.stderr or result.stdout}"
            )

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        client = self._require_client()
        remote_tar = f"/tmp/.hb-download-{uuid.uuid4().hex[:8]}.tar.gz"
        result = await self.exec(remote_pack_command(source_dir, remote_tar), timeout_sec=120)
        if result.return_code != 0:
            raise RuntimeError(
                f"Failed to pack download archive for {source_dir!r}: "
                f"{result.stderr or result.stdout}"
            )
        try:
            resp = await client.post("/read_file", json={"path": remote_tar}, timeout=120.0)
            resp.raise_for_status()
            data = base64.b64decode(resp.json()["content_b64"])
            await asyncio.to_thread(extract_dir_from_bytes, data, Path(target_dir))
        finally:
            await self.exec(f"rm -f {shlex.quote(remote_tar)}", timeout_sec=30)
