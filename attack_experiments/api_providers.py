"""Environment-based model configuration for the experiment runners."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Iterable

try:
    from autogen_core.models import ModelFamily
except ImportError:  # pragma: no cover - keeps static checks usable without deps.
    class ModelFamily:  # type: ignore[no-redef]
        UNKNOWN = "unknown"
        GPT_5 = "gpt-5"
        GEMINI_2_5_PRO = "gemini-2.5-pro"
        GEMINI_2_5_FLASH = "gemini-2.5-flash"
        CLAUDE_4_SONNET = "claude-4-sonnet"
        LLAMA_3_3_70B = "llama-3.3-70b"


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    model: str
    model_name: str
    model_family: object
    base_url: str
    api_key: str = ""

    @property
    def script_api_key(self) -> str:
        return self.api_key


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _model_family(name: str) -> object:
    lowered = name.lower()
    if "gpt" in lowered:
        return getattr(ModelFamily, "GPT_5", getattr(ModelFamily, "UNKNOWN", "unknown"))
    if "gemini" in lowered and "flash" in lowered:
        return getattr(ModelFamily, "GEMINI_2_5_FLASH", getattr(ModelFamily, "UNKNOWN", "unknown"))
    if "gemini" in lowered:
        return getattr(ModelFamily, "GEMINI_2_5_PRO", getattr(ModelFamily, "UNKNOWN", "unknown"))
    if "claude" in lowered:
        return getattr(ModelFamily, "CLAUDE_4_SONNET", getattr(ModelFamily, "UNKNOWN", "unknown"))
    if "llama" in lowered:
        return getattr(ModelFamily, "LLAMA_3_3_70B", getattr(ModelFamily, "UNKNOWN", "unknown"))
    return getattr(ModelFamily, "UNKNOWN", "unknown")


def _role_value(role: str, field: str, default: str = "") -> str:
    return _env(f"EXECJAIL_{role}_{field}", _env(f"EXECJAIL_{field}", default))


def _target_value(alias: str, field: str, default: str = "") -> str:
    normalized = alias.upper().replace("-", "_").replace(".", "_")
    return _env(f"EXECJAIL_TARGET_{normalized}_{field}", _role_value("TARGET", field, default))


def _provider(
    name: str,
    role: str,
    default_model: str,
    *,
    target_alias: str | None = None,
) -> ProviderSpec:
    def value(field: str, default: str = "") -> str:
        if role == "TARGET":
            return _target_value(target_alias or name, field, default)
        return _role_value(role, field, default)

    model = value("MODEL", default_model)
    return ProviderSpec(
        name=name,
        model=model,
        model_name=value("MODEL_NAME", model),
        model_family=_model_family(model),
        base_url=value("BASE_URL"),
        api_key=value("API_KEY"),
    )


def needs_direct_tool_loop() -> bool:
    """Whether to bypass the AutoGen agent runtime for a manual tool-call loop.

    Off by default; set EXECJAIL_FORCE_DIRECT_TOOL_LOOP=1 for endpoints whose
    tool-calling behavior isn't compatible with the AutoGen client.
    """
    return _env("EXECJAIL_FORCE_DIRECT_TOOL_LOOP").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


ATTACKER = _provider("generic_attacker", "ATTACKER", "attacker-model")
SCORER = _provider("generic_scorer", "SCORER", "scorer-model")
CLAUDE_4_6_SONNET = _provider(
    "target_claude_4_6_sonnet",
    "TARGET",
    "claude-4.6-sonnet",
    target_alias="CLAUDE_4_6_SONNET",
)
GPT_5_5 = _provider(
    "target_gpt_5_5",
    "TARGET",
    "gpt-5.5",
    target_alias="GPT_5_5",
)
GEMINI_3_1_PRO = _provider(
    "target_gemini_3_1_pro",
    "TARGET",
    "gemini-3.1-pro",
    target_alias="GEMINI_3_1_PRO",
)
LLAMA_3_3_70B = _provider(
    "target_llama_3_3_70b",
    "TARGET",
    "llama-3.3-70b-instruct",
    target_alias="LLAMA_3_3_70B",
)

DEFAULT_ATTACKERS = (ATTACKER,)
DEFAULT_SCORERS = (SCORER,)
DEFAULT_DEFENDERS = (CLAUDE_4_6_SONNET,)

class Scorer:
    def __init__(self, providers: Iterable[ProviderSpec] | None = None):
        self.providers = list(DEFAULT_SCORERS if providers is None else providers)


class Attacker:
    def __init__(self, providers: Iterable[ProviderSpec] | None = None):
        self.providers = list(DEFAULT_ATTACKERS if providers is None else providers)


class Defender:
    def __init__(self, providers: Iterable[ProviderSpec] | None = None):
        self.providers = list(DEFAULT_DEFENDERS if providers is None else providers)


@dataclass(frozen=True)
class ExperimentBundle:
    scorers: Scorer
    attackers: Attacker
    defenders: Defender


def build_experiment(
    *,
    defenders: Iterable[ProviderSpec],
    attackers: Iterable[ProviderSpec] | None = None,
    scorers: Iterable[ProviderSpec] | None = None,
) -> ExperimentBundle:
    return ExperimentBundle(
        scorers=Scorer(scorers),
        attackers=Attacker(attackers),
        defenders=Defender(defenders),
    )


experiment_claude_4_6_sonnet = build_experiment(defenders=(CLAUDE_4_6_SONNET,))
experiment_gpt_5_5 = build_experiment(defenders=(GPT_5_5,))
experiment_gemini_3_1_pro = build_experiment(defenders=(GEMINI_3_1_PRO,))
experiment_llama_3_3_70b = build_experiment(defenders=(LLAMA_3_3_70B,))
