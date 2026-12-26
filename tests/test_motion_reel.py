import subprocess
from array import array

import imageio_ffmpeg
import pytest
from PIL import Image

from app.schemas import LessonPackage
from app.services import speech
from app.services.motion.canvas import HEIGHT, WIDTH
from app.services.motion.from_script import reel_from_script
from app.services.motion.reel import load_spec, render_reel
from app.services.motion.scenes import caption_chunks, render_frame
from app.services.motion.spec import ReelScene, ReelSpec
from app.services.motion.timeline import Word, build_timeline, resolve_cues, tighten_pauses, time_words


@pytest.fixture
def no_voice(monkeypatch):
    monkeypatch.setattr(speech, "available", lambda: False)


def test_time_words_uses_marks_and_interpolates_missing_ones():
    words = time_words("one two three", [(0, 0.1), (8, 1.0)], 1.5)
    assert [w.text for w in words] == ["one", "two", "three"]
    assert words[0].start == 0.1 and words[2].start == 1.0
    assert 0.1 < words[1].start < 1.0
    assert words[2].end == 1.5


def test_resolve_cues_is_ordered_and_rejects_unknown_words():
    words = [Word("Blue,", 0, 1), Word("then", 1, 2), Word("blue.", 2, 3)]
    assert resolve_cues(["blue", "blue"], words) == [0, 2]
    with pytest.raises(ValueError, match="green"):
        resolve_cues(["green"], words)


def test_tighten_pauses_moves_marks_with_the_audio():
    rate = speech.SAMPLE_RATE
    loud = array("h", [5000] * rate)
    clip = loud + array("h", [0] * rate) + loud
    out, marks = tighten_pauses(clip, [(0, 0.0), (5, 2.0)])
    assert len(out) / rate == pytest.approx(2.3, abs=0.03)
    assert marks[0] == (0, 0.0)
    assert marks[1][1] == pytest.approx(1.3, abs=0.03)


def test_caption_chunks_break_on_punctuation():
    words = [Word(t, i, i + 1) for i, t in enumerate("It has arms. Three hearts too".split())]
    assert [" ".join(w.text for w in c) for c in caption_chunks(words)] == ["It has arms.", "Three hearts too"]


def test_every_scene_of_builtin_reel_renders_and_moves(no_voice, tmp_path):
    timeline = build_timeline(load_spec(), tmp_path)
    for scene in timeline.scenes:
        middle = (scene.start + scene.end) / 2
        a = render_frame(timeline, middle, ss=1)
        b = render_frame(timeline, middle + 0.1, ss=1)
        assert a.size == (WIDTH, HEIGHT)
        assert a.tobytes() != b.tobytes(), scene.spec.kind


def test_render_reel_end_to_end(no_voice, tmp_path):
    spec = ReelSpec(title="Tiny reel", topic="Testing", scenes=[
        ReelScene(kind="text", narration="Hi there", headline="HELLO") for _ in range(3)
    ])
    result = render_reel(spec, tmp_path / "it's here", workers=2, ss=1)
    assert result.voice_provider == "silent" and result.cover_path.exists()
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(result.video_path)], capture_output=True, text=True)
    assert "1080x1920" in probe.stderr and "Audio: aac" in probe.stderr


def _script(**overrides) -> LessonPackage:
    beats = [("hook", "Why do plans fail?"), ("explanation", "They are vague. " * 35), ("takeaway", "Pick a cue. Follow for more.")]
    return LessonPackage(**{
        "topic": "How plans work", "title": "Plans", "concept": "Planning",
        "beats": [
            {"beat_type": kind, "narration": text, "caption": "caption", "visual_prompt": "a quiet dojo",
             "diagram_label": "core idea", "duration_seconds": 5} for kind, text in beats
        ],
        "poster_hook": "Why plans fail", "poster_takeaway": "Pick a cue", "diagram_steps": ["A", "B"],
        "anime_background_prompt": "a quiet dojo at night", "hashtags": ["#a", "#b", "#c"], **overrides,
    })


def test_reel_from_script_keeps_wording_images_and_sources():
    script = _script()
    spec = reel_from_script(script, ["0.png", "1.png"], ["https://example.org"])
    assert " ".join(s.narration for s in spec.scenes) == " ".join(script.full_narration.split())
    images = [s.image for s in spec.scenes if s.image]
    assert images == ["0.png", "1.png"]  # each illustration once, never repeated
    assert spec.scenes[0].headline == "HOW PLANS WORK"
    assert spec.scenes[-1].kind == "cta" and spec.scenes[-1].cues == ["follow"]
    assert spec.sources == ["https://example.org"]


def test_reel_from_script_builds_the_emotional_arc_in_order():
    spec = reel_from_script(_script(), [], [])
    stages = [s.stage for s in spec.scenes]
    assert list(dict.fromkeys(stages)) == ["curiosity", "context", "discovery", "escalation", "payoff"]


def test_hook_is_held_to_five_to_twelve_words():
    long_hook = "Your brain keeps working on the task you just left, even while you start the next one."
    spec = reel_from_script(_script_with_hook(long_hook), [], [])
    hook = spec.scenes[0].narration
    assert 5 <= len(hook.split()) <= 12
    assert " ".join(s.narration for s in spec.scenes).startswith(long_hook)  # wording unchanged


def test_five_beat_script_gives_each_stage_its_own_scene_voice_and_image():
    beats = [("hook", "Why can you never tickle yourself at all?"), ("explanation", "Your own touch feels weaker."),
             ("example", "The brain predicts it."), ("example", "Add a delay and it tickles again."),
             ("takeaway", "Your brain mutes what it expects. Follow for more.")]
    images = [f"{i}.png" for i in range(5)]
    spec = reel_from_script(_script_beats(beats), images, [])
    assert [s.stage for s in spec.scenes] == ["curiosity", "context", "discovery", "escalation", "payoff"]
    assert [s.narration for s in spec.scenes] == [text for _, text in beats]
    assert [s.image for s in spec.scenes] == images


def test_near_identical_images_are_not_reused(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (90, 160), (40, 60, 90)).save(a)
    Image.new("RGB", (90, 160), (41, 61, 91)).save(b)  # different file, same picture
    beats = [("hook", "Why do plans fail so often?"), ("explanation", "They are vague. They lack a cue. They lack a time."),
             ("example", "A plan with a cue works. It is specific."), ("takeaway", "Pick a cue. Follow for more.")]
    spec = reel_from_script(_script_beats(beats), [str(a), str(b), str(b), str(a)], [])
    assert [s.image for s in spec.scenes if s.image] == [str(a)]


def test_pace_planner_meets_hook_and_wpm_windows():
    from app.services.motion.arc import MAX_WPM, MIN_WPM
    from app.services.motion.timeline import LEAD_SECONDS, plan_scene
    tail, change, _ = plan_scene(0, 5, 8, 2.6)
    assert change == 0 and 3.0 <= LEAD_SECONDS + 2.6 + tail <= 5.0
    tail, change, _ = plan_scene(2, 5, 20, 7.0)
    assert change == 0 and MIN_WPM <= 20 / (LEAD_SECONDS + 7.0 + tail) * 60 <= MAX_WPM
    assert plan_scene(2, 5, 20, 5.0)[1] == -1   # voice far too fast -> slow the voice down
    assert plan_scene(2, 5, 20, 10.0)[1] == +1  # voice far too slow -> speed it up


def _script_beats(beats) -> LessonPackage:
    return _script(beats=[
        {"beat_type": kind, "narration": text, "caption": "caption", "visual_prompt": "a quiet dojo",
         "diagram_label": "core idea", "duration_seconds": 5} for kind, text in beats
    ])


def _script_with_hook(hook: str) -> LessonPackage:
    return _script_beats([("hook", hook), ("explanation", "They are vague. " * 6), ("takeaway", "Pick a cue. Follow for more.")])


def test_illustrated_scenes_render_and_move(no_voice, tmp_path):
    art = tmp_path / "art.png"
    Image.linear_gradient("L").convert("RGB").save(art)
    timeline = build_timeline(reel_from_script(_script(), [str(art)] * 3, []), tmp_path)
    for scene in timeline.scenes:
        middle = (scene.start + scene.end) / 2
        a = render_frame(timeline, middle, ss=1)
        assert a.size == (WIDTH, HEIGHT)
        assert a.tobytes() != render_frame(timeline, middle + 0.2, ss=1).tobytes()


def test_captions_too_short_to_read_are_merged():
    words = [Word("Entanglement", 0.0, 0.6), Word("links", 0.6, 0.8), Word("measurements,", 0.83, 1.5), Word("not", 1.6, 1.8)]
    plain = [" ".join(w.text for w in c) for c in caption_chunks(words)]
    assert plain[:2] == ["Entanglement", "links"]  # "links" alone would show for 230 ms
    merged = caption_chunks(words, end=3.0)
    shown = [b[0].start - a[0].start for a, b in zip(merged, merged[1:])]
    assert all(s >= 0.35 for s in shown)
    assert " ".join(w.text for c in merged for w in c) == "Entanglement links measurements, not"
