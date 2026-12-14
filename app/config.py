from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_tts_voice: str = "onyx"

    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str | None = None

    image_provider: str = "auto"
    openai_image_model: str = "gpt-image-1"
    pollinations_base_url: str = "https://image.pollinations.ai/prompt"
    pollinations_model: str = "flux"
    pollinations_enhance: bool = False
    image_timeout_seconds: float = 45.0
    image_total_budget_seconds: float = 105.0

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
