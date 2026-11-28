"""Validate experiment settings and resolve files relative to their TOML file."""

from pathlib import Path
import os
import tomllib
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .core import Participant


def validate_endpoint(value: str) -> str:
    if any(char.isspace() or ord(char) < 32 for char in value):
        raise ValueError("endpoint must not contain whitespace or control characters")
    url = urlsplit(value)
    _ = url.port
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("endpoint must be an absolute URL without credentials, query or fragment")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}):
        raise ValueError("endpoint must use HTTPS or HTTP on loopback")
    if not url.path.strip("/"):
        raise ValueError("endpoint needs the full Chat Completions path, for example /v1/chat/completions")
    return value


Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")]
ModelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Endpoint = Annotated[str, AfterValidator(validate_endpoint)]


class StrictSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Provider(StrictSettings):
    endpoint: Endpoint
    model: ModelName
    api_key_env: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")] | None = None
    timeout_seconds: Annotated[float, Field(ge=1, le=300)] = 45.0
    max_attempts: Annotated[int, Field(ge=1, le=5)] = 2

    @model_validator(mode="after")
    def check_key_source(self):
        if self.api_key_env is None and urlsplit(self.endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("remote providers require api_key_env")
        return self


class Role(StrictSettings):
    provider: Identifier = "main"
    model: ModelName | None = None


class Person(Role):
    id: Identifier
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
    persona: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=800)]

    def participant(self) -> Participant:
        return Participant(self.id, self.name, self.persona)


class GateSettings(StrictSettings):
    kind: Literal["keyword", "frozen", "joblib", "python"]
    model_path: str | None = None
    entrypoint: str | None = None
    threshold: Annotated[float, Field(allow_inf_nan=False)] | None = None
    nickname_only: bool = False
    options: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_gate(self):
        if self.kind in {"frozen", "joblib"} and not self.model_path:
            raise ValueError(f"{self.kind} requires model_path")
        if self.kind == "frozen" and self.threshold is not None:
            raise ValueError("frozen model thresholds come from the artifact")
        if self.kind == "joblib" and self.threshold is None:
            raise ValueError("joblib requires threshold")
        if self.kind == "python" and not self.entrypoint:
            raise ValueError("python requires entrypoint")
        if self.kind != "python" and self.entrypoint is not None:
            raise ValueError("entrypoint applies only to python models")
        return self


class Settings(StrictSettings):
    rounds: Annotated[int, Field(ge=1, le=1000)] = 12
    scenario: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    providers: dict[Identifier, Provider] = Field(min_length=1, max_length=32)
    planner: Role
    experiment: Person
    participants: list[Person] = Field(min_length=2, max_length=30)
    gate: GateSettings

    @model_validator(mode="after")
    def check_roles(self):
        people = [*self.participants, self.experiment]
        if len({p.id for p in people}) != len(people):
            raise ValueError("ordinary participants and the experiment robot need unique IDs")
        if len({p.name for p in people}) != len(people):
            raise ValueError("ordinary participants and the experiment robot need unique display names")
        if any(role.provider not in self.providers for role in [self.planner, *people]):
            raise ValueError("a role references an unknown provider")
        return self


def load_settings(path: Path) -> Settings:
    with path.open("rb") as stream:
        return Settings.model_validate(tomllib.load(stream))


def _windows_user_variable(name: str) -> str | None:
    if os.name != "nt":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
    except OSError:
        return None
    return value if isinstance(value, str) else None


def provider_key(provider: Provider) -> str | None:
    if provider.api_key_env is None:
        return None
    name = provider.api_key_env
    # The launching process can override a Windows user-level value explicitly.
    key = os.environ.get(name) or _windows_user_variable(name)
    if not key or any(not 33 <= ord(char) <= 126 for char in key):
        raise ValueError(f"请设置有效的 API Key 环境变量 {name}。")
    return key
