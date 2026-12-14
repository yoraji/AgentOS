import csv
import difflib
import json
import os
import re
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.audience_intelligence import PILLAR_TARGETS, classify_pillar
from app.config import Settings, get_settings
from app.schemas import (
    ContentExperiment,
    ContentPillar,
    ExperimentType,
    ExperimentVariant,
    HookType,
    PerformanceInsights,
    VideoPerformance,
)

MIN_SAMPLE_DEFAULT = 5
MIN_BUCKET_DEFAULT = 3
PRIOR_STRENGTH = 3.0

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "video_id": ("video_id", "id", "video id", "aweme_id", "item_id"),
    "title": ("title", "video_title", "video title", "caption", "description"),
    "published_at": ("published_at", "publish_time", "publish time", "published", "date", "create_time"),
    "views": ("views", "total_views", "video_views", "video views", "view_count", "plays"),
    "average_watch_time_seconds": (
        "average_watch_time_seconds", "avg_watch_time", "average_watch_time",
        "average watch time", "average watch time (seconds)", "avg_watch_time_seconds",
    ),
    "completion_rate": (
        "completion_rate", "watched_full_video", "watched full video", "full_video_watched",
        "completion_rate_pct", "finished_watching", "watched_full_video_rate",
    ),
    "likes": ("likes", "total_likes", "like_count"),
    "shares": ("shares", "total_shares", "share_count"),
    "saves": ("saves", "total_favorites", "favorites", "favorite_count", "bookmarks", "collects"),
    "comments": ("comments", "total_comments", "comment_count"),
    "profile_visits": ("profile_visits", "profile visits", "profile_views", "homepage_visits"),
    "new_followers": ("new_followers", "new followers", "followers_gained", "followers", "net_followers"),
    "duration_seconds": ("duration_seconds", "duration", "video_duration", "video duration", "length"),
    "traffic_source": ("traffic_source", "traffic source", "traffic_sources"),
    "run_id": ("run_id", "run id", "agentos_run_id"),
    "content_pillar": ("content_pillar", "pillar", "content pillar"),
    "hook_type": ("hook_type", "hook type", "hook"),
    "experiment_id": ("experiment_id", "experiment id"),
    "variant_id": ("variant_id", "variant id"),
}


def _norm_key(key: str) -> str:
    return re.sub(r"\s+", " ", key.strip().lower().replace("_", " ")).strip()


def _to_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return max(0, int(value))
    cleaned = re.sub(r"[^0-9.-]", "", str(value).replace(",", ""))
    if not cleaned or cleaned in ("-", "."):
        return None
    return max(0, int(float(cleaned)))


def _to_seconds(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value).strip().lower()
    if ":" in text:
        parts = [float(p) for p in text.split(":") if p != ""]
        seconds = 0.0
        for p in parts:
            seconds = seconds * 60.0 + p
        return max(0.0, seconds)
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
    return max(0.0, float(match.group(1))) if match else None


def _to_rate(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, str) and "%" in value:
        num = _to_seconds(value)
        return round(min(1.0, max(0.0, num / 100.0)), 4) if num is not None else None
    num = _to_seconds(value)
    if num is None:
        return None
    if num > 1.0:
        return round(min(1.0, num / 100.0), 4)
    return round(max(0.0, num), 4)


def _to_traffic(value: Any) -> dict[str, float]:
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items() if isinstance(v, (int, float))}
    text = str(value).strip()
    if text.startswith("{"):
        try:
            return _to_traffic(json.loads(text))
        except Exception:
            return {}
    out: dict[str, float] = {}
    for part in re.split(r"[;,|]", text):
        if ":" in part:
            k, v = part.split(":", 1)
            pct = _to_rate(v.strip())
            if pct is not None:
                out[k.strip()] = pct
    return out


def _canonical_row(raw: dict[str, Any]) -> dict[str, Any]:
    lookup = {_norm_key(str(k)): v for k, v in raw.items() if k is not None}
    mapped: dict[str, Any] = {}
    for field, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = _norm_key(alias)
            if key in lookup and lookup[key] not in (None, ""):
                mapped[field] = lookup[key]
                break
    return mapped


def row_to_performance(raw: dict[str, Any]) -> VideoPerformance:
    row = _canonical_row(raw)
    if "video_id" not in row and "title" in row:
        row["video_id"] = "title-" + re.sub(r"[^a-z0-9]+", "-", str(row["title"]).lower()).strip("-")[:50]
    if "video_id" not in row:
        raise ValueError("Analytics row is missing video_id / Video ID")
    if "views" not in row:
        raise ValueError(f"Analytics row {row['video_id']} is missing views")
    views = _to_int(row["views"])
    if views is None:
        raise ValueError(f"Analytics row {row['video_id']} has invalid views")

    duration = _to_seconds(row.get("duration_seconds")) or 30.0
    pillar_raw = row.get("content_pillar")
    pillar = ContentPillar(str(pillar_raw)) if pillar_raw and str(pillar_raw) in ContentPillar._value2member_map_ else None
    if pillar is None:
        pillar = classify_pillar(f"{row.get('title', '')} {row.get('topic', '')}")

    hook_raw = row.get("hook_type")
    hook = HookType(str(hook_raw)) if hook_raw and str(hook_raw) in HookType._value2member_map_ else None

    return VideoPerformance(
        video_id=str(row["video_id"]).strip(),
        run_id=str(row["run_id"]).strip() if row.get("run_id") else None,
        title=str(row.get("title", ""))[:200],
        topic=str(row.get("topic", row.get("title", "")))[:300],
        published_at=str(row["published_at"]) if row.get("published_at") else None,
        views=views,
        average_watch_time_seconds=_to_seconds(row.get("average_watch_time_seconds")),
        completion_rate=_to_rate(row.get("completion_rate")),
        likes=_to_int(row.get("likes")) or 0,
        shares=_to_int(row.get("shares")) or 0,
        saves=_to_int(row.get("saves")) or 0,
        comments=_to_int(row.get("comments")) or 0,
        profile_visits=_to_int(row.get("profile_visits")),
        new_followers=_to_int(row.get("new_followers")),
        traffic_source=_to_traffic(row.get("traffic_source")),
        duration_seconds=duration,
        content_pillar=pillar,
        hook_type=hook,
        experiment_id=str(row["experiment_id"]).strip() if row.get("experiment_id") else None,
        variant_id=str(row["variant_id"]).strip() if row.get("variant_id") else None,
    )


def parse_performance_file(path: Path) -> list[VideoPerformance]:
    suffix = path.suffix.lower()
    rows: list[dict[str, Any]] = []
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
    elif suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            rows = raw
        elif isinstance(raw, dict):
            rows = raw.get("videos") or raw.get("data") or raw.get("analytics") or []
    else:
        raise ValueError(f"Unsupported analytics format: {suffix} (use .csv or .json)")
    return [row_to_performance(r) for r in rows if isinstance(r, dict) and any(v not in (None, "") for v in r.values())]


def _atomic_write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def video_growth_index(video: VideoPerformance) -> float:
    components: list[tuple[float, float]] = []
    watch = video.watch_ratio
    if watch is not None or video.completion_rate is not None:
        retention_parts = []
        if watch is not None:
            retention_parts.append(min(1.0, watch / 0.85))
        if video.completion_rate is not None:
            retention_parts.append(min(1.0, video.completion_rate / 0.55))
        components.append((0.40, sum(retention_parts) / len(retention_parts)))
    components.append((0.25, min(1.0, video.shares_per_1k / 25.0)))
    components.append((0.15, min(1.0, video.saves_per_1k / 30.0)))
    if video.new_followers is not None:
        components.append((0.20, min(1.0, video.follows_per_1k / 15.0)))
    total_weight = sum(w for w, _ in components)
    return round(10.0 * sum(w * v for w, v in components) / max(1e-9, total_weight), 3)


class PerformanceIntelligence:
    def __init__(self, settings: Settings | None = None, store_dir: Path | None = None) -> None:
        self.settings = settings or get_settings()
        self.store_dir = store_dir or (self.settings.output_dir / "performance")
        self.videos_path = self.store_dir / "videos.jsonl"
        self.experiments_path = self.store_dir / "experiments.json"

    def import_file(self, path: Path, link_runs: bool = True) -> dict[str, int]:
        imported = parse_performance_file(path)
        existing = {v.video_id: v for v in self.load_videos()}
        run_index = self._load_run_index() if link_runs else []
        linked = 0
        for video in imported:
            if link_runs:
                matched = self._match_run(video, run_index)
                if matched:
                    video = self._enrich_from_run(video, matched)
                    linked += 1
            existing[video.video_id] = video
            if video.experiment_id and video.variant_id:
                try:
                    self.attach_video(video.experiment_id, video.variant_id, video.video_id)
                except Exception:
                    pass
        self._save_videos(list(existing.values()))
        return {"imported": len(imported), "total_stored": len(existing), "linked_to_runs": linked}

    def load_videos(self) -> list[VideoPerformance]:
        if not self.videos_path.exists():
            return []
        out: list[VideoPerformance] = []
        for lineno, line in enumerate(self.videos_path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip():
                try:
                    out.append(VideoPerformance.model_validate_json(line))
                except Exception as exc:
                    raise ValueError(
                        f"Corrupt analytics record at {self.videos_path}:{lineno}; refusing to overwrite stored metrics."
                    ) from exc
        return out

    def _save_videos(self, videos: list[VideoPerformance]) -> None:
        payload = "\n".join(v.model_dump_json() for v in videos) + ("\n" if videos else "")
        _atomic_write_text(self.videos_path, payload)

    def _load_run_index(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.settings.output_dir.exists():
            return runs
        for result_file in self.settings.output_dir.glob("*/orchestrator_result.json"):
            try:
                data = json.loads(result_file.read_text(encoding="utf-8"))
                script = data.get("script") or {}
                audience = data.get("audience") or {}
                runs.append(
                    {
                        "run_id": result_file.parent.name,
                        "run_dir": str(result_file.parent.resolve()),
                        "title": script.get("title", ""),
                        "topic": script.get("topic", ""),
                        "poster_hook": script.get("poster_hook", ""),
                        "duration_seconds": script.get("target_duration_seconds") or data.get("target_duration_seconds"),
                        "content_pillar": script.get("content_pillar") or audience.get("content_pillar"),
                        "hook_type": script.get("hook_type") or audience.get("hook_type"),
                    }
                )
            except Exception:
                continue
        return runs

    @staticmethod
    def _match_run(video: VideoPerformance, runs: list[dict[str, Any]]) -> dict[str, Any] | None:
        if video.run_id:
            exact = next((r for r in runs if r["run_id"] == video.run_id), None)
            if exact:
                return exact
        if not video.title:
            return None
        target = re.sub(r"[^a-z0-9]+", " ", video.title.lower()).strip()
        best: dict[str, Any] | None = None
        best_score = 0.0
        for run in runs:
            cand = re.sub(r"[^a-z0-9]+", " ", f"{run['title']} {run['poster_hook']}".lower()).strip()
            ratio = difflib.SequenceMatcher(None, target, cand).ratio()
            hook_ratio = difflib.SequenceMatcher(
                None, target, re.sub(r"[^a-z0-9]+", " ", run["poster_hook"].lower()).strip()
            ).ratio()
            score = max(ratio, hook_ratio)
            if score > best_score:
                best_score = score
                best = run
        return best if best_score >= 0.72 else None

    @staticmethod
    def _enrich_from_run(video: VideoPerformance, run: dict[str, Any]) -> VideoPerformance:
        updates: dict[str, Any] = {"run_id": run["run_id"]}
        if video.hook_type is None and run.get("hook_type"):
            updates["hook_type"] = HookType(run["hook_type"])
        if run.get("content_pillar") and (not video.title or video.content_pillar == classify_pillar(video.title)):
            updates["content_pillar"] = ContentPillar(run["content_pillar"])
        if run.get("topic") and not video.topic:
            updates["topic"] = run["topic"]
        if run.get("duration_seconds") and video.duration_seconds == 30.0:
            updates["duration_seconds"] = float(run["duration_seconds"])
        return video.model_copy(update=updates)

    def _bucket_stats(self, videos: list[VideoPerformance]) -> dict[str, Any]:
        n = len(videos)
        watch_values = [v.watch_ratio for v in videos if v.watch_ratio is not None]
        comp_values = [v.completion_rate for v in videos if v.completion_rate is not None]
        views = sum(v.views for v in videos)
        return {
            "videos": n,
            "views": views,
            "avg_watch_ratio": round(statistics.mean(watch_values), 4) if watch_values else None,
            "avg_completion_rate": round(statistics.mean(comp_values), 4) if comp_values else None,
            "shares_per_1k": round(1000.0 * sum(v.shares for v in videos) / max(1, views), 3),
            "saves_per_1k": round(1000.0 * sum(v.saves for v in videos) / max(1, views), 3),
            "follows_per_1k": (
                round(1000.0 * sum(v.new_followers or 0 for v in videos) / max(1, views), 3)
                if any(v.new_followers is not None for v in videos)
                else None
            ),
            "mean_growth_index": round(statistics.mean(video_growth_index(v) for v in videos), 3) if n else 0.0,
        }

    @staticmethod
    def _shrunk_score(bucket: dict[str, Any], global_median: float, prior: float = PRIOR_STRENGTH) -> float:
        n = bucket["videos"]
        return round((bucket["mean_growth_index"] * n + global_median * prior) / (n + prior), 3)

    def analyze(
        self,
        min_sample_size: int = MIN_SAMPLE_DEFAULT,
        min_bucket_size: int = MIN_BUCKET_DEFAULT,
    ) -> PerformanceInsights:
        videos = self.load_videos()
        total_views = sum(v.views for v in videos)
        baseline = {p.value: w for p, w in PILLAR_TARGETS.items()}
        notes: list[str] = []

        if not videos:
            return PerformanceInsights(
                total_videos=0,
                total_views=0,
                min_sample_size=min_sample_size,
                sufficient_data=False,
                recommended_pillar_weights=baseline,
                notes=["No TikTok analytics imported yet. Import a CSV/JSON export from TikTok Studio to begin learning."],
            )

        global_median = statistics.median(video_growth_index(v) for v in videos)

        def group_by(key_fn) -> list[dict[str, Any]]:
            groups: dict[str, list[VideoPerformance]] = {}
            for v in videos:
                groups.setdefault(key_fn(v), []).append(v)
            rows = []
            for name, members in groups.items():
                stats = self._bucket_stats(members)
                stats["key"] = name
                stats["shrunk_growth_index"] = self._shrunk_score(stats, global_median)
                stats["reliable"] = len(members) >= min_bucket_size
                rows.append(stats)
            return sorted(rows, key=lambda r: r["shrunk_growth_index"], reverse=True)

        def duration_bucket(v: VideoPerformance) -> str:
            d = v.duration_seconds
            if 16 <= d <= 24:
                return "20s"
            if 25 <= d <= 36:
                return "30s"
            if 37 <= d <= 52:
                return "45s"
            if 53 <= d <= 70:
                return "60s"
            return f"{int(round(d))}s"

        pillar_rows = group_by(lambda v: v.content_pillar.value)
        hook_rows = group_by(lambda v: v.hook_type.value if v.hook_type else "unknown")
        duration_rows = group_by(duration_bucket)
        topic_rows = group_by(lambda v: v.topic or v.title or "untitled")

        converting = sorted(
            [r for r in topic_rows if r["follows_per_1k"] is not None and r["videos"] >= min_bucket_size],
            key=lambda r: (r["follows_per_1k"], r["shrunk_growth_index"]),
            reverse=True,
        )[:5]
        underperforming = [
            r for r in sorted(topic_rows, key=lambda r: r["shrunk_growth_index"])
            if r["videos"] >= min_bucket_size and r["shrunk_growth_index"] < global_median * 0.75
        ][:5]

        sufficient = len(videos) >= min_sample_size
        weights = dict(baseline)
        preferred_hooks: list[str] = []

        if not sufficient:
            notes.append(
                f"Insufficient sample ({len(videos)}/{min_sample_size} videos): keeping initial 40/35/25 testing mix and avoiding overreaction."
            )
        else:
            reliable_pillars = {r["key"]: r for r in pillar_rows if r["reliable"]}
            if reliable_pillars:
                raw_weights: dict[str, float] = {}
                growth_total = sum(max(0.1, r["shrunk_growth_index"]) for r in reliable_pillars.values())
                for p, base in baseline.items():
                    if p in reliable_pillars:
                        growth_share = max(0.1, reliable_pillars[p]["shrunk_growth_index"]) / max(1e-9, growth_total)
                        blended = 0.70 * base + 0.30 * growth_share
                        raw_weights[p] = min(base + 0.10, max(base - 0.10, 0.15, blended))
                    else:
                        raw_weights[p] = base
                total_w = sum(raw_weights.values())
                weights = {k: round(v / total_w, 4) for k, v in raw_weights.items()}
                notes.append("Pillar weights adjusted modestly (max +/-10 points from 40/35/25) using shrunk performance.")
            else:
                notes.append(f"Have {len(videos)} videos, but no pillar has {min_bucket_size}+ samples yet; keeping baseline weights.")
            preferred_hooks = [
                r["key"] for r in hook_rows if r["reliable"] and r["shrunk_growth_index"] > global_median
            ][:3]

        return PerformanceInsights(
            total_videos=len(videos),
            total_views=total_views,
            min_sample_size=min_sample_size,
            sufficient_data=sufficient,
            pillar_ranking=pillar_rows,
            hook_ranking=hook_rows,
            duration_ranking=duration_rows,
            top_converting_topics=converting,
            underperforming_subjects=underperforming,
            recommended_pillar_weights=weights,
            preferred_hooks=preferred_hooks,
            notes=notes,
        )

    def feedback_context(self) -> dict[str, Any]:
        insights = self.analyze()
        hook_prior = {h: 0.8 for h in insights.preferred_hooks}
        return {
            "pillar_weights": {ContentPillar(k): v for k, v in insights.recommended_pillar_weights.items()},
            "hook_prior": hook_prior,
            "sufficient_data": insights.sufficient_data,
            "notes": insights.notes,
        }

    def create_experiment(
        self,
        name: str,
        experiment_type: ExperimentType,
        hypothesis: str,
        variants: list[ExperimentVariant],
        topic: str | None = None,
        min_views_per_variant: int = 500,
    ) -> ContentExperiment:
        experiments = self.load_experiments()
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32] or "experiment"
        exp_id = f"exp-{slug}-{len(experiments) + 1}"
        exp = ContentExperiment(
            experiment_id=exp_id,
            name=name,
            experiment_type=experiment_type,
            hypothesis=hypothesis,
            topic=topic,
            variants=variants,
            status="planned",
            min_views_per_variant=min_views_per_variant,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        experiments.append(exp)
        self._save_experiments(experiments)
        return exp

    def attach_video(self, experiment_id: str, variant_id: str, video_id: str) -> ContentExperiment:
        experiments = self.load_experiments()
        for idx, exp in enumerate(experiments):
            if exp.experiment_id != experiment_id:
                continue
            variants = []
            for var in exp.variants:
                if var.variant_id == variant_id and video_id not in var.video_ids:
                    var = var.model_copy(update={"video_ids": var.video_ids + [video_id]})
                variants.append(var)
            experiments[idx] = exp.model_copy(update={"variants": variants, "status": "running"})
            self._save_experiments(experiments)
            return experiments[idx]
        raise KeyError(f"Unknown experiment_id: {experiment_id}")

    def evaluate_experiment(self, experiment_id: str) -> ContentExperiment:
        experiments = self.load_experiments()
        videos = {v.video_id: v for v in self.load_videos()}
        for idx, exp in enumerate(experiments):
            if exp.experiment_id != experiment_id:
                continue
            variant_summaries: list[dict[str, Any]] = []
            all_ready = True
            for var in exp.variants:
                members = [videos[vid] for vid in var.video_ids if vid in videos]
                views = sum(v.views for v in members)
                ready = bool(members) and views >= exp.min_views_per_variant
                all_ready = all_ready and ready
                stats = self._bucket_stats(members) if members else {"videos": 0, "views": 0, "mean_growth_index": 0.0}
                variant_summaries.append(
                    {
                        "variant_id": var.variant_id,
                        "label": var.label,
                        "ready": ready,
                        **stats,
                    }
                )
            if not all_ready:
                updated = exp.model_copy(
                    update={
                        "status": "inconclusive",
                        "winner_variant_id": None,
                        "conclusion": f"Insufficient views: each variant needs at least {exp.min_views_per_variant} views across its videos.",
                    }
                )
            else:
                ranked = sorted(variant_summaries, key=lambda s: s["mean_growth_index"], reverse=True)
                winner = ranked[0]
                runner_up = ranked[1]
                delta = round(winner["mean_growth_index"] - runner_up["mean_growth_index"], 3)
                updated = exp.model_copy(
                    update={
                        "status": "completed",
                        "winner_variant_id": winner["variant_id"],
                        "conclusion": (
                            f"Variant '{winner['label']}' ({winner['variant_id']}) led with growth index "
                            f"{winner['mean_growth_index']} vs {runner_up['mean_growth_index']} (+{delta}). "
                            f"Views: {winner['views']} vs {runner_up['views']}."
                        ),
                    }
                )
            experiments[idx] = updated
            self._save_experiments(experiments)
            return updated
        raise KeyError(f"Unknown experiment_id: {experiment_id}")

    def load_experiments(self) -> list[ContentExperiment]:
        if not self.experiments_path.exists():
            return []
        try:
            raw = json.loads(self.experiments_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("expected a JSON array")
            return [ContentExperiment.model_validate(item) for item in raw]
        except Exception as exc:
            raise ValueError(
                f"Corrupt experiments store at {self.experiments_path}; refusing to overwrite stored experiments."
            ) from exc

    def _save_experiments(self, experiments: list[ContentExperiment]) -> None:
        payload = "[" + ",\n".join(e.model_dump_json(indent=2) for e in experiments) + "\n]\n"
        _atomic_write_text(self.experiments_path, payload)
