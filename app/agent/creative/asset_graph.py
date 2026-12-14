import hashlib
import json
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field

from app.schemas import LessonPackage, Storyboard


class AssetNode(BaseModel):
    key: str
    sha256: str
    path: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    created_in_version: int = Field(default=1, ge=1)


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def hash_file(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class AssetGraph(BaseModel):
    video_id: str
    version: int = Field(default=1, ge=1)
    nodes: dict[str, AssetNode] = Field(default_factory=dict)
    invalidated: set[str] = Field(default_factory=set)

    @classmethod
    def from_lesson(
        cls,
        video_id: str,
        lesson: LessonPackage,
        run_dir: Path,
        storyboard: Storyboard | None = None,
        version: int = 1,
        video_rel: str = "final.mp4",
        audio_rel: str = "voiceover.wav",
    ) -> "AssetGraph":
        graph = cls(video_id=video_id, version=version)
        motion_sha = hash_text("dynamic_cut_v2")
        graph.nodes["motion_profile"] = AssetNode(
            key="motion_profile",
            sha256=motion_sha,
            created_in_version=version,
        )
        for idx, beat in enumerate(lesson.beats):
            b = f"{idx:02d}"
            script_key = f"script:beat_{b}"
            vp_key = f"visual_prompt:beat_{b}"
            img_key = f"image:scene_{b}"
            ov_key = f"overlay:scene_{b}"
            aud_key = f"audio:scene_{b}"
            seg_key = f"segment:scene_{b}"

            graph.nodes[script_key] = AssetNode(
                key=script_key,
                sha256=hash_text(f"{beat.beat_type.value}|{beat.narration}|{beat.caption}|{beat.duration_seconds}"),
                path=str(run_dir / "lesson.json"),
                created_in_version=version,
            )
            vp_sha = hash_text(beat.visual_prompt)
            graph.nodes[vp_key] = AssetNode(
                key=vp_key,
                sha256=vp_sha,
                path=str(run_dir / "storyboard.json"),
                depends_on=[script_key],
                created_in_version=version,
            )
            img_path = run_dir / "frames" / f"scene_{idx}.png"
            img_sha = hash_file(img_path) or hash_text(f"image|{vp_sha}")
            graph.nodes[img_key] = AssetNode(
                key=img_key,
                sha256=img_sha,
                path=str(img_path) if img_path.exists() else None,
                depends_on=[vp_key],
                created_in_version=version,
            )
            ov_sha = hash_text(f"{beat.caption}|{beat.diagram_label}|{lesson.concept}")
            graph.nodes[ov_key] = AssetNode(
                key=ov_key,
                sha256=ov_sha,
                path=str(run_dir / "frames" / "video" / f"overlay_{idx}.png"),
                depends_on=[script_key],
                created_in_version=version,
            )
            scene_wav = run_dir / f"scene_{idx}.wav"
            aud_sha = hash_file(scene_wav) or hash_text(f"audio|{beat.narration}|{beat.duration_seconds}")
            graph.nodes[aud_key] = AssetNode(
                key=aud_key,
                sha256=aud_sha,
                path=str(scene_wav) if scene_wav.exists() else None,
                depends_on=[script_key],
                created_in_version=version,
            )
            seg_path = run_dir / "frames" / "video" / f"segment_{idx}.mp4"
            seg_sha = hash_file(seg_path) or hash_text(f"segment|{img_sha}|{ov_sha}|{aud_sha}|{motion_sha}")
            graph.nodes[seg_key] = AssetNode(
                key=seg_key,
                sha256=seg_sha,
                path=str(seg_path) if seg_path.exists() else None,
                depends_on=[img_key, ov_key, aud_key, "motion_profile"],
                created_in_version=version,
            )
        graph.nodes["audio:voiceover"] = AssetNode(
            key="audio:voiceover",
            sha256=hash_file(run_dir / audio_rel),
            path=str(run_dir / audio_rel) if (run_dir / audio_rel).exists() else None,
            depends_on=[k for k in graph.nodes if k.startswith("audio:scene_")],
            created_in_version=version,
        )
        final_path = run_dir / video_rel
        graph.nodes["video:final"] = AssetNode(
            key="video:final",
            sha256=hash_file(final_path),
            path=str(final_path) if final_path.exists() else None,
            depends_on=[k for k in graph.nodes if k.startswith("segment:scene_")] + ["audio:voiceover"],
            created_in_version=version,
        )
        return graph

    def dependents_of(self, key: str) -> set[str]:
        out: set[str] = set()
        frontier = [key]
        while frontier:
            current = frontier.pop()
            for node in self.nodes.values():
                if current in node.depends_on and node.key not in out:
                    out.add(node.key)
                    frontier.append(node.key)
        return out

    def invalidate(self, keys: Iterable[str]) -> set[str]:
        newly: set[str] = set()
        for key in keys:
            if key == "segment:*":
                targets = [k for k in self.nodes if k.startswith("segment:scene_")]
            else:
                targets = [key]
            for target in targets:
                affected = {target} | self.dependents_of(target)
                newly.update(affected - self.invalidated)
                self.invalidated.update(affected)
        return newly

    def is_reusable(self, key: str) -> bool:
        if key in self.invalidated or key not in self.nodes:
            return False
        node = self.nodes[key]
        if not node.sha256:
            return False
        if node.path and not Path(node.path).exists():
            return False
        return True

    def reusable_indexed_paths(self, prefix: str) -> dict[int, Path]:
        out: dict[int, Path] = {}
        for key, node in self.nodes.items():
            if key.startswith(prefix) and node.path and self.is_reusable(key):
                suffix = key[len(prefix):]
                if suffix.isdigit():
                    out[int(suffix)] = Path(node.path)
        return out

    def record(self, key: str, path: Path | None, sha256: str, depends_on: list[str] | None = None) -> None:
        self.nodes[key] = AssetNode(
            key=key,
            sha256=sha256,
            path=str(path) if path else None,
            depends_on=depends_on if depends_on is not None else (self.nodes[key].depends_on if key in self.nodes else []),
            created_in_version=self.version,
        )
        self.invalidated.discard(key)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AssetGraph":
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))
