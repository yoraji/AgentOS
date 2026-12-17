"""Offline speech synthesis using the Windows built-in voices (System.Speech / SAPI).

Gives real spoken narration with no API key on Windows. On other platforms, or if
PowerShell/System.Speech is unavailable, ``available()`` returns False and callers fall back.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg

SAMPLE_RATE = 24000
# The desktop voices are natively 16 kHz and report word positions at that rate whatever the
# output format, so record at 16 kHz (marks stay exact) and resample afterwards.
NATIVE_RATE = 16000

_PS_SCRIPT = r"""
param([string]$JobPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$job = Get-Content -Raw -Encoding UTF8 -LiteralPath $JobPath | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($job.voice) { try { $s.SelectVoice([string]$job.voice) } catch { } }
$s.Rate = [int]$job.rate
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo($job.sample_rate, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$null = Register-ObjectEvent -InputObject $s -EventName SpeakProgress -SourceIdentifier progress
foreach ($item in $job.items) {
    $s.SetOutputToWaveFile([string]$item.out, $fmt)
    $s.Speak([string]$item.text)
    $s.SetOutputToNull()
    Start-Sleep -Milliseconds 120
    $marks = @(Get-Event -SourceIdentifier progress -ErrorAction SilentlyContinue | ForEach-Object {
        $e = $_.SourceEventArgs
        [string]$e.CharacterPosition + ',' + $e.AudioPosition.TotalSeconds.ToString([Globalization.CultureInfo]::InvariantCulture)
    })
    Remove-Event -SourceIdentifier progress -ErrorAction SilentlyContinue
    [IO.File]::WriteAllLines([string]$item.marks, [string[]]$marks)
}
Unregister-Event -SourceIdentifier progress
$s.Dispose()
exit 0  # Reached only on success: ErrorActionPreference=Stop exits 1 on any error above.
"""


def _powershell() -> str | None:
    if sys.platform != "win32":
        return None
    return shutil.which("powershell.exe") or shutil.which("powershell")


@lru_cache(maxsize=1)
def available() -> bool:
    ps = _powershell()
    if not ps:
        return False
    try:
        result = subprocess.run(
            [ps, "-NoProfile", "-NonInteractive", "-Command",
             "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices().Count"],
            capture_output=True, text=True, timeout=30,
        )
        return result.returncode == 0 and result.stdout.strip().isdigit() and int(result.stdout.strip()) > 0
    except (OSError, subprocess.SubprocessError):
        return False


def synthesize(texts: list[str], out_paths: list[Path], voice: str | None = None, rate: int = 1) -> list[list[tuple[int, float]]]:
    """Speak each text into the matching WAV (24 kHz mono 16-bit). One PowerShell process for all.

    Returns, per text, the voice's own word marks as ``(character_position, seconds)``.
    """
    ps = _powershell()
    if not ps:
        raise RuntimeError("Windows speech is not available on this platform")
    job = {
        "voice": voice or "",
        "rate": max(-10, min(10, int(rate))),
        "sample_rate": NATIVE_RATE,
        "items": [{"text": t, "out": str(p.resolve().with_suffix(".native.wav")), "marks": str(p.resolve().with_suffix(".marks"))} for t, p in zip(texts, out_paths, strict=True)],
    }
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "speak.ps1"
        job_path = Path(tmp) / "job.json"
        script.write_text(_PS_SCRIPT, encoding="utf-8")
        job_path.write_text(json.dumps(job), encoding="utf-8")
        result = subprocess.run(
            [ps, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), str(job_path)],
            capture_output=True, text=True, timeout=60 + 20 * len(texts),
        )
    if result.returncode != 0:
        raise RuntimeError(f"Windows speech failed: {result.stderr.strip()[:400]}")
    for path in out_paths:
        native = path.resolve().with_suffix(".native.wav")
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(native),
             "-ar", str(SAMPLE_RATE), "-ac", "1", "-acodec", "pcm_s16le", str(path)],
            check=True,
        )
        native.unlink()
    missing = [str(p) for p in out_paths if not p.exists() or p.stat().st_size < 100]
    if missing:
        raise RuntimeError(f"Windows speech produced no audio for: {missing}")
    return [_read_marks(p.resolve().with_suffix(".marks")) for p in out_paths]


def _read_marks(path: Path) -> list[tuple[int, float]]:
    """Events can arrive out of order and repeat for numbers; keep the earliest mark per position."""
    marks: dict[int, float] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            pos, _, sec = line.partition(",")
            if sec:
                marks[int(pos)] = min(float(sec), marks.get(int(pos), float("inf")))
        path.unlink()
    return sorted(marks.items())
