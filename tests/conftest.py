import os

# Keep the suite offline and free even when a developer's .env/env holds a real Claude key:
# env vars take precedence over .env in pydantic-settings, and "" resolves to "no key".
# Tests that need Claude pass anthropic_api_key=... explicitly (and mock the SDK client).
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["GEMINI_API_KEY"] = ""
# Fallback providers stay off too, so no test can reach Groq, OpenRouter or Mistral through a developer's .env.
os.environ["GROQ_API_KEY"] = ""
os.environ["OPENROUTER_API_KEY"] = ""
os.environ["MISTRAL_API_KEY"] = ""
os.environ["LLM_FALLBACK_PROVIDERS"] = ""
# Paid image and voice services stay off as well: a real OpenAI or ElevenLabs key in .env must not be billed by a test.
# Tests that exercise them pass openai_api_key=... explicitly and mock the HTTP calls.
os.environ["OPENAI_API_KEY"] = ""
os.environ["ELEVENLABS_API_KEY"] = ""
# Topic discovery: no Wikipedia or OpenAlex probes from a test, and the three-pillar mix unless a test asks.
os.environ["DISCOVERY_LIVE_SIGNALS"] = "false"
os.environ["CONTENT_FOCUS"] = "all"
# Pin the default so a local .env (e.g. LLM_PROVIDER=offline) cannot leak into provider tests.
os.environ["LLM_PROVIDER"] = "auto"
# The suite runs without Claude on purpose, so let agents use their offline paths here only.
# Production defaults to ALLOW_OFFLINE_FALLBACK=false (missing/failed model calls stop the run).
os.environ["ALLOW_OFFLINE_FALLBACK"] = "true"
# Real speech would make render tests slow and dependent on the machine.
os.environ["WINDOWS_TTS_VOICE"] = ""
