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
        """Resolved text-LLM provider ("anthropic" | "openai" | "gemini") or None when running offline."""
        choice = (self.llm_provider or "auto").strip().lower()
        if choice == "anthropic":
            # Explicit opt-in: the SDK may also resolve credentials from ANTHROPIC_AUTH_TOKEN or an `ant auth` profile.
            return "anthropic"
        if choice == "openai":
            return "openai" if self.openai_api_key else None
        if choice == "gemini":
            return "gemini" if self.gemini_api_key else None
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
        provider = self.active_llm_provider
        if provider == "anthropic":
            return self.anthropic_model
        if provider == "openai":
            return self.openai_model
        if provider == "gemini":
            return self.gemini_model
        return None


@lru_cache
def get_settings() -> Settings:
    return Settings()
