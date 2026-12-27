"""Unit tests for the Agent Substrate (ATE) Harbor environment backend."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest
from harbor.models.task.config import EnvironmentConfig as TaskEnvConfig
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths
from pydantic import ValidationError

from legion.harbor.config import Config, EnvironmentSettings
from legion.harbor.envs import ENVIRONMENTS, resolve_environment
from legion.harbor.launch import environment_config
from legion.harbor.substrate import (
    SubstrateEnvironment,
    actor_name_for_session,
    build_egress_policy,
)

SAMPLE_ROUTER_HOST = "agent-router.inference.svc.cluster.local"


def test_environment_registry_resolves_substrate():
    assert ENVIRONMENTS["substrate"] == "legion.harbor.substrate:SubstrateEnvironment"
    assert resolve_environment("substrate") == "legion.harbor.substrate:SubstrateEnvironment"


def test_environment_settings_validation():
    s = EnvironmentSettings(backend="substrate", atespace="ate-research", template="legion-sandbox-v1")
    assert s.backend == "substrate"
    assert s.atespace == "ate-research"
    assert s.template == "legion-sandbox-v1"

    with pytest.raises(ValidationError, match="only valid with substrate"):
        EnvironmentSettings(backend="podman", atespace="ate-research")


def test_environment_config_builds_import_path_for_substrate():
    cfg = Config.model_validate(
        {
            "model": "qwen4-35b-a3b",
            "task": {"repo": "HuggingFaceSwarms/mini-swarm", "selector": "mini-swarm"},
            "environment": {
                "backend": "substrate",
                "atespace": "ate-research",
                "template": "legion-sandbox-v1",
            },
        }
    )
    ec = environment_config(cfg)
    assert ec.type is None
    assert ec.import_path == "legion.harbor.substrate:SubstrateEnvironment"
    assert ec.kwargs == {"atespace": "ate-research", "template": "legion-sandbox-v1"}
    assert ec.delete is True


def test_actor_name_is_rfc1123_and_bounded():
    name = actor_name_for_session("Agent_001/Very_Long_Session_Name_With_Caps_1234567890")
    assert len(name) <= 48
    assert name.startswith("legion-")
    assert name == name.lower()


def test_build_egress_policy_modes():
    assert build_egress_policy(None) is None
    assert build_egress_policy(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)) is None
    assert build_egress_policy(NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=[])) is None

    allow = build_egress_policy(
        NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST,
            allowed_hosts=[
                f"http://{SAMPLE_ROUTER_HOST}:80",
                "http://worker-gw.agents.svc.cluster.local:8790",
                "https://api.openai.com",
            ],
        ),
        actor_router_host=SAMPLE_ROUTER_HOST,
    )
    assert allow is not None
    http_rules = [r["http"] for r in allow["rules"] if "http" in r]
    tls_rules = [r["tlsPassthrough"] for r in allow["rules"] if "tlsPassthrough" in r]
    assert len(http_rules) == 2
    router_rule = next(r for r in http_rules if r["hostnames"] == [SAMPLE_ROUTER_HOST])
    assert router_rule["ports"] == {"numbers": [80]}
    assert router_rule["effects"]["replaceHeaders"][0]["actorJwt"]["audiences"] == [
        f"http://{SAMPLE_ROUTER_HOST}"
    ]
    gw_rule = next(r for r in http_rules if r["hostnames"] == ["worker-gw.agents.svc.cluster.local"])
    assert gw_rule["ports"] == {"numbers": [8790]}
    assert "effects" not in gw_rule
    assert tls_rules == [{"hostnames": ["api.openai.com"], "ports": {"numbers": [443]}}]

    with pytest.raises(ValueError, match="DNS hostnames"):
        build_egress_policy(
            NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["192.0.2.10:8790"])
        )


def test_substrate_environment_capabilities(tmp_path: Path):
    env = SubstrateEnvironment(
        environment_dir=tmp_path,
        environment_name="test",
        session_id="trial-1",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=TaskEnvConfig(),
        atespace="ate-research",
        template="legion-sandbox-v1",
    )
    caps = env.capabilities
    assert caps.disable_internet is True
    assert caps.network_allowlist_hostnames is True
    assert caps.network_allowlist_ipv4_addresses is False
    assert env.is_path_mounted("/logs/agent", tmp_path) is False
    assert env.type() == "substrate"


def test_substrate_environment_teardown_cleans_up_on_start_failure(tmp_path: Path):
    env = SubstrateEnvironment(
        environment_dir=tmp_path,
        environment_name="test",
        session_id="trial-fail",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=TaskEnvConfig(),
        atespace="ate-research",
        template="legion-sandbox-v1",
        ate_bin="/bin/true",
        context="",
    )
    calls: list[tuple[str, ...]] = []

    def fake_run_ate(*args: str, check: bool = True, timeout: float = 180.0):
        calls.append(args)
        if args[0] == "resume":
            raise RuntimeError("injected resume error")

    with (
        patch.object(env, "_run_ate", side_effect=fake_run_ate),
        pytest.raises(RuntimeError, match="injected resume error"),
    ):
        asyncio.run(env.start(force_build=False))

    actions = [(c[0], c[1]) for c in calls]
    assert actions == [
        ("create", "actor"),
        ("create", "egress-policy"),
        ("resume", "actor"),
        ("suspend", "actor"),
        ("delete", "egress-policy"),
        ("delete", "actor"),
    ]


def test_agent_url_rewrites_substrate_router_host(monkeypatch: pytest.MonkeyPatch):
    from legion.harbor.launch import agent_url

    monkeypatch.setenv("SUBSTRATE_ACTOR_ROUTER_HOST", "actors.inference.svc.cluster.local")
    assert (
        agent_url("http://host.inference.svc.cluster.local/v1", "substrate")
        == "http://actors.inference.svc.cluster.local/v1"
    )
    monkeypatch.delenv("SUBSTRATE_ACTOR_ROUTER_HOST", raising=False)
    assert (
        agent_url("http://host.inference.svc.cluster.local/v1", "substrate")
        == "http://host.inference.svc.cluster.local/v1"
    )


def test_build_egress_policy_bare_hostname_uses_all_http_ports_except_router():
    allow = build_egress_policy(
        NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST,
            allowed_hosts=[SAMPLE_ROUTER_HOST, "board.agents.svc.cluster.local"],
        ),
        actor_router_host=SAMPLE_ROUTER_HOST,
    )
    assert allow is not None
    http_rules = {r["http"]["hostnames"][0]: r["http"] for r in allow["rules"] if "http" in r}
    assert http_rules[SAMPLE_ROUTER_HOST]["ports"] == {"numbers": [80]}
    assert "effects" in http_rules[SAMPLE_ROUTER_HOST]
    assert http_rules["board.agents.svc.cluster.local"]["ports"] == {"all": {}}
    assert "effects" not in http_rules["board.agents.svc.cluster.local"]


def test_substrate_environment_dynamic_network_policy_replaces_policy(tmp_path: Path):
    env = SubstrateEnvironment(
        environment_dir=tmp_path,
        environment_name="test",
        session_id="trial-dyn",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=TaskEnvConfig(),
        atespace="ate-research",
        template="legion-sandbox-v1",
        ate_bin="/bin/true",
        context="",
        actor_router_host=SAMPLE_ROUTER_HOST,
    )
    assert env.capabilities.dynamic_network_policy is True
    env._actor_name = "legion-trial-dyn"
    env._actor_created = True
    env._policy_created = True

    calls: list[tuple[str, ...]] = []
    with patch.object(env, "_run_ate", side_effect=lambda *a, **kw: calls.append(a)):
        asyncio.run(
            env.set_network_policy(
                NetworkPolicy(
                    network_mode=NetworkMode.ALLOWLIST,
                    allowed_hosts=[SAMPLE_ROUTER_HOST],
                )
            )
        )
    assert [(c[0], c[1]) for c in calls] == [
        ("delete", "egress-policy"),
        ("create", "egress-policy"),
    ]


def test_image_pi_merges_extra_env_into_exec_as_agent():
    from harbor.agents.installed.pi import Pi

    from legion.harbor.harnesses.pi import ImagePi

    agent = ImagePi(logs_dir=Path("/tmp"))
    agent._extra_env["LEGION_TOOLS_MANIFEST"] = "/opt/legion-tools/manifest.json"
    agent._extra_env["MSGBOARD_URL"] = "http://board.example:8765"
    captured: dict = {}

    async def fake_exec(self, environment, command, *args, **kwargs):
        captured["env"] = kwargs.get("env")
        return None

    with patch.object(Pi, "exec_as_agent", fake_exec):
        asyncio.run(agent.exec_as_agent(object(), "pi --print", env={"OPENAI_API_KEY": "k"}))

    assert captured["env"] == {
        "LEGION_TOOLS_MANIFEST": "/opt/legion-tools/manifest.json",
        "MSGBOARD_URL": "http://board.example:8765",
        "OPENAI_API_KEY": "k",
    }
