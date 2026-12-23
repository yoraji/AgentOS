from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_tts_voice: str = "onyx"

    # Text LLM provider: auto | anthropic | openai | gemini | offline
    # auto -> the first of Claude, OpenAI and Gemini that has a key, else offline.
    llm_provider: str = "auto"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-5-5"
    # Claude effort: low | medium | high | xhigh | max (lower = faster/cheaper)
    anthropic_effort: str = "medium"
    # Google Gemini (has a free tier). Text only: images and voice never use this key.
    gemini_api_key: str | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_model: str = "gemini-3.5-flash-lite"
    # Fallback text providers, tried in this order when the main one is unavailable (location refused, outage,
    # rate limit or spent quota). Comma-separated; only those with a key are used. Example: "groq,openrouter".
    # A request the provider rejects as invalid is never moved: it would fail everywhere.
    llm_fallback_providers: str = ""
    # Groq (free tier, OpenAI-compatible): https://console.groq.com/keys
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    # "low" keeps gpt-oss reasoning inside the free tier's per-minute token limit; "" sends no setting.
    # "low" made gpt-oss end its turn inside the reasoning with no answer (live, 23 Dec 2026: 4 of 4 tries on the
    # first ReAct step); "medium" answered 2 of 2.
    groq_reasoning_effort: str = "medium"
    # OpenRouter (free models, OpenAI-compatible): https://openrouter.ai/keys
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openrouter/free"
    # Mistral (free "Experiment" plan, OpenAI-compatible): https://console.mistral.ai/api-keys
    mistral_api_key: str | None = None
    mistral_base_url: str = "https://api.mistral.ai/v1"
    mistral_model: str = "mistral-small-latest"
    # Topic discovery. content_focus: the pillar discovery searches when none is asked for
    # (psychology_discipline | ai_technology_future | science_discoveries), or "all" for the three-pillar mix.
    content_focus: str = "ai_technology_future"
    # Rising Wikipedia reading as a curiosity signal, and an OpenAlex evidence-depth check on the shortlist.
    discovery_live_signals: bool = True
    # False: topics already produced in output/ are left out of the shortlist.
    discovery_allow_repeats: bool = False
    # Optional contact (a URL or email you choose) added to the Wikipedia User-Agent, as Wikimedia's policy asks.
    # Clients without one may be rate-limited sooner. Never filled in automatically.
    wikimedia_contact: str = ""
    # After a provider fails in a way that waiting fixes, it goes to the end of the order for this long.
    llm_provider_cooldown_seconds: float = 120.0
    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 2
    # False: a missing provider or a failed model call stops the run with an error naming the agent.
    # True: agents silently substitute templates/heuristics (the test suite relies on this).
    allow_offline_fallback: bool = False

    # Free key from https://help.openalex.org/api/authentication/ - without it, requests share a
    # small per-IP daily budget and research fails with 429 once it is spent.
    openalex_api_key: str | None = None
    # Optional free key; without it Semantic Scholar shares one global rate limit and often answers 429.
    semantic_scholar_api_key: str | None = None
    # Successful discovery searches are reused from output/.discovery_cache for this long; 0 disables the cache.
    discovery_cache_hours: float = 24.0
    # Encyclopedia and open-textbook sources (no key needed). MEDIAWIKI_API_URL may point at any MediaWiki
    # api.php; the default is Wikibooks, whose open textbooks explain foundational topics.
    wikipedia_api_url: str = "https://en.wikipedia.org/w/api.php"
    mediawiki_api_url: str = "https://en.wikibooks.org/w/api.php"
    # Optional Hugging Face token; the public papers and models search works without one.
    huggingface_token: str | None = None

    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str | None = None
    # Free built-in narration on Windows when no voice API is configured; leave empty to disable.
    windows_tts_voice: str = "Microsoft Zira Desktop"

    image_provider: str = "auto"
    openai_image_model: str = "gpt-image-1"
    pollinations_base_url: str = "https://image.pollinations.ai/prompt"
    pollinations_model: str = "flux"
    pollinations_enhance: bool = False
    image_timeout_seconds: float = 45.0
    image_total_budget_seconds: float = 105.0
    # Concurrent scene-image requests. Keep 1 for anonymous Pollinations (1 request/IP); 3-4 with OpenAI images.
    image_concurrency: int = 1

    sensei_character_image: Path = Path("assets/character/sensei.png")
    output_dir: Path = Path("output")

    video_width: int = 1080
    video_height: int = 1920
    video_fps: int = 24

    tiktok_safe_left: int = 64
    tiktok_safe_right: int = 960
    tiktok_safe_top: int = 250
    tiktok_safe_bottom: int = 1560

    font_black_path: Path = Path("/usr/share/fonts/truetype/lato/Lato-Black.ttf")
    font_bold_path: Path = Path("/usr/share/fonts/truetype/lato/Lato-Bold.ttf")
    font_regular_path: Path = Path("/usr/share/fonts/truetype/lato/Lato-Regular.ttf")

    creative_vision_model: str | None = None
    creative_asr_model: str | None = None
    creative_policy_path: Path | None = None
    creative_auto_improve: bool = False

    control_center_token: str | None = None
    control_center_db_path: Path | None = None
    control_center_host: str = "127.0.0.1"
    control_center_port: int = 8000
    control_center_max_body_bytes: int = 1_048_576
    control_center_rate_limit_per_minute: int = 30

    @property
    def active_llm_provider(self) -> str | None:
        """Resolved main text-LLM provider ("anthropic" | "openai" | "gemini" | "groq" | "openrouter" | "mistral") or None (offline)."""
        choice = (self.llm_provider or "auto").strip().lower()
        if choice == "anthropic":
            # Explicit opt-in: the SDK may also resolve credentials from ANTHROPIC_AUTH_TOKEN or an `ant auth` profile.
            return "anthropic"
        if choice == "openai":
            return "openai" if self.openai_api_key else None
        if choice == "gemini":
            return "gemini" if self.gemini_api_key else None
        if choice in ("groq", "openrouter", "mistral"):
            return choice if self.provider_has_key(choice) else None
        if choice == "offline":
            return None
        if self.anthropic_api_key:
            return "anthropic"
        if self.openai_api_key:
            return "openai"
        if self.gemini_api_key:
            return "gemini"
        return None

    @property
    def active_llm_model(self) -> str | None:
        return self.model_for(self.active_llm_provider)

    def model_for(self, provider: str | None) -> str | None:
        if provider == "anthropic":
            return self.anthropic_model
        if provider == "openai":
            return self.openai_model
        if provider == "gemini":
            return self.gemini_model
        if provider == "groq":
            return self.groq_model
        if provider == "openrouter":
            return self.openrouter_model
        if provider == "mistral":
            return self.mistral_model
        return None

    def provider_has_key(self, provider: str) -> bool:
        return bool({
            "anthropic": self.anthropic_api_key, "openai": self.openai_api_key, "gemini": self.gemini_api_key,
            "groq": self.groq_api_key, "openrouter": self.openrouter_api_key, "mistral": self.mistral_api_key,
        }.get(provider))

    @property
    def llm_provider_chain(self) -> list[str]:
        """The main text provider, then each configured fallback that has a key, without repeats."""
        chain: list[str] = []
        if (self.llm_provider or "").strip().lower() == "offline":
            return chain  # Offline means no model at all, fallbacks included.
        if self.active_llm_provider:
            chain.append(self.active_llm_provider)
        for name in (x.strip().lower() for x in self.llm_fallback_providers.split(",")):
            if name and name not in chain and self.provider_has_key(name):
                chain.append(name)
        return chain


@lru_cache
def get_settings() -> Settings:
    return Settings()
