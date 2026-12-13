"""Runtime configuration, read from environment variables (and from `.env` in development)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_env() -> None:
    env_file = Path(os.environ.get("ASSISTANT_ENV_FILE", PROJECT_ROOT / ".env"))
    if env_file.is_file():
        load_dotenv(env_file, override=False)


def _str(name: str, default: str | None = None) -> str | None:
    # strip(): a .env written on Windows ends lines with \r, which breaks HTTP headers (and the SDK
    # error message would then echo the Authorization header).
    value = os.environ.get(name)
    value = value.strip() if value is not None else None
    return value if value not in (None, "") else default


def _float(name: str, default: float) -> float:
    return float(_str(name, str(default)))


def _int(name: str, default: int) -> int:
    return int(_str(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return _str(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: Path) -> Path:
    return Path(_str(name, str(default))).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    mistral_api_key: str | None
    embed_model: str
    chat_model: str
    chat_fallback_model: str | None
    judge_model: str
    indexes_dir: Path
    data_dir: Path
    corpus_dir: Path
    top_k: int
    max_question_chars: int
    rate_per_minute: int
    rate_per_day: int
    daily_budget_eur: float
    retention_days: int
    admin_token: str | None
    ip_hash_salt: str
    cors_origins: list[str] = field(default_factory=list)
    trust_proxy: bool = False
    llm_timeout_s: float = 15.0
    max_answer_tokens: int = 350
    low_score_threshold: float = 0.72
    serve_prototype: bool = False
    site_base_url: str = "https://gregoryhostin.com"
    answer_cache_ttl_s: int = 3600
    # tried in order when the judge model is rate-limited or not in the plan (one probe call each)
    judge_fallback_models: tuple[str, ...] = ()

    @property
    def db_path(self) -> Path:
        return self.data_dir / "assistant.sqlite"

    @property
    def embed_cache_path(self) -> Path:
        return self.data_dir / "embed_cache.sqlite"

    def contact_url(self, lang: str) -> str:
        return f"{self.site_base_url}/{lang}/contact/"


def load_settings() -> Settings:
    _load_env()
    salt = _str("IP_HASH_SALT")
    if not salt:
        # A random salt per process is privacy-friendly; production sets a stable secret
        # so that the per-day rate limit survives restarts.
        salt = secrets.token_hex(16)
    origins = _str(
        "CORS_ORIGINS",
        "https://gregoryhostin.com,https://www.gregoryhostin.com,http://localhost:3100",
    )
    return Settings(
        mistral_api_key=_str("MISTRAL_API_KEY"),
        embed_model=_str("EMBED_MODEL", "mistral-embed"),
        chat_model=_str("CHAT_MODEL", "ministral-14b-latest"),
        chat_fallback_model=_str("CHAT_FALLBACK_MODEL", "ministral-8b-latest"),
        judge_model=_str("JUDGE_MODEL", "mistral-medium-latest"),
        judge_fallback_models=tuple(
            m.strip() for m in _str("JUDGE_FALLBACK_MODELS", "ministral-14b-latest").split(",") if m.strip()
        ),
        indexes_dir=_path("ASSISTANT_INDEXES_DIR", PROJECT_ROOT / "indexes"),
        data_dir=_path("ASSISTANT_DATA_DIR", PROJECT_ROOT / "data"),
        corpus_dir=_path("ASSISTANT_CORPUS_DIR", PROJECT_ROOT.parent / "content"),
        top_k=_int("TOP_K", 5),
        max_question_chars=_int("MAX_QUESTION_CHARS", 500),
        rate_per_minute=_int("RATE_PER_MINUTE", 10),
        rate_per_day=_int("RATE_PER_DAY", 60),
        daily_budget_eur=_float("DAILY_BUDGET_EUR", 0.15),
        retention_days=_int("RETENTION_DAYS", 90),
        admin_token=_str("ADMIN_TOKEN"),
        ip_hash_salt=salt,
        cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
        trust_proxy=_bool("TRUST_PROXY", False),
        llm_timeout_s=_float("LLM_TIMEOUT_S", 15.0),
        max_answer_tokens=_int("MAX_ANSWER_TOKENS", 350),
        low_score_threshold=_float("LOW_SCORE_THRESHOLD", 0.72),
        serve_prototype=_bool("SERVE_PROTOTYPE", False),
        site_base_url=_str("SITE_BASE_URL", "https://gregoryhostin.com").rstrip("/"),
        answer_cache_ttl_s=_int("ANSWER_CACHE_TTL_S", 3600),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
