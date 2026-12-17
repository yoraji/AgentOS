import os

# Keep the suite offline and free even when a developer's .env/env holds a real Claude key:
# env vars take precedence over .env in pydantic-settings, and "" resolves to "no key".
# Tests that need Claude pass anthropic_api_key=... explicitly (and mock the SDK client).
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ.pop("LLM_PROVIDER", None)
# Real speech would make render tests slow and dependent on the machine.
os.environ["WINDOWS_TTS_VOICE"] = ""
