import asyncio
import json
import logging
import re
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Any

from fastapi import Request

from app.control_center.database import ControlCenterDB
from app.control_center.contracts import RunEvent

RUN_ID_PATTERN = re.compile(r"\b(20\d{6}-\d{6}-[a-z0-9-]+)\b")


class EventBus:
    def __init__(self, db: ControlCenterDB, main_loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.db = db
        self.main_loop = main_loop
        self._subscribers: dict[str | None, set[asyncio.Queue[RunEvent]]] = defaultdict(set)
        self._lock = asyncio.Lock()

    def publish_sync(
        self,
        *,
        run_id: str,
        event_type: str,
        agent_id: str | None = None,
        status: str = "info",
        severity: str = "info",
        data: dict[str, Any] | None = None,
        correlation_id: str | None = None,
        provenance: str = "live",
        timestamp: str | None = None,
        event_id: str | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> RunEvent:
        event = self.db.append_event(
            run_id=run_id,
            event_type=event_type,
            agent_id=agent_id,
            status=status,
            severity=severity,
            data=data,
            correlation_id=correlation_id,
            provenance=provenance,
            timestamp=timestamp,
            event_id=event_id,
        )
        target_loop = loop or self.main_loop
        if target_loop is not None and target_loop.is_running():
            target_loop.call_soon_threadsafe(self._fanout, event)
        else:
            self._fanout(event)
        return event

    async def publish(
        self,
        *,
        run_id: str,
        event_type: str,
        agent_id: str | None = None,
        status: str = "info",
        severity: str = "info",
        data: dict[str, Any] | None = None,
        correlation_id: str | None = None,
        provenance: str = "live",
        timestamp: str | None = None,
        event_id: str | None = None,
    ) -> RunEvent:
        event = self.db.append_event(
            run_id=run_id,
            event_type=event_type,
            agent_id=agent_id,
            status=status,
            severity=severity,
            data=data,
            correlation_id=correlation_id,
            provenance=provenance,
            timestamp=timestamp,
            event_id=event_id,
        )
        self._fanout(event)
        return event

    def publish_threadsafe(self, loop: asyncio.AbstractEventLoop, **kwargs: Any) -> None:
        self.publish_sync(loop=loop, **kwargs)

    def _fanout(self, event: RunEvent) -> None:
        targets = set(self._subscribers.get(event.run_id, ())) | set(self._subscribers.get(None, ()))
        for queue in targets:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def add_subscriber(self, run_id: str | None = None, *, maxsize: int = 1000) -> asyncio.Queue[RunEvent]:
        queue: asyncio.Queue[RunEvent] = asyncio.Queue(maxsize=maxsize)
        self._subscribers[run_id].add(queue)
        return queue

    def remove_subscriber(self, run_id: str | None, queue: asyncio.Queue[RunEvent]) -> None:
        self._subscribers[run_id].discard(queue)
        if not self._subscribers[run_id]:
            self._subscribers.pop(run_id, None)

    async def subscribe(self, run_id: str | None = None, *, maxsize: int = 1000) -> AsyncIterator[RunEvent]:
        queue = self.add_subscriber(run_id, maxsize=maxsize)
        try:
            while True:
                yield await queue.get()
        finally:
            self.remove_subscriber(run_id, queue)


def format_sse(event: RunEvent) -> str:
    payload = event.model_dump(mode="json")
    return f"id: {event.seq}\nevent: {event.event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def sse_event_generator(
    *,
    db: ControlCenterDB,
    bus: EventBus,
    request: Request,
    run_id: str | None = None,
    last_event_id: int = 0,
    heartbeat_seconds: float = 15.0,
) -> AsyncIterator[str]:
    current_seq = max(0, last_event_id)
    queue = bus.add_subscriber(run_id)
    try:
        while True:
            if await request.is_disconnected():
                break
            backlog = db.count_events_after(current_seq, run_id=run_id)
            for event in backlog:
                current_seq = max(current_seq, event.seq)
                yield format_sse(event)
            try:
                event = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                if event.seq <= current_seq:
                    continue
                current_seq = event.seq
                yield format_sse(event)
            except TimeoutError:
                yield ": heartbeat\n\n"
    finally:
        bus.remove_subscriber(run_id, queue)


class DBLogHandler(logging.Handler):
    def __init__(self, db: ControlCenterDB) -> None:
        super().__init__(level=logging.INFO)
        self.db = db

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
            match = RUN_ID_PATTERN.search(message)
            run_id = getattr(record, "run_id", None) or (match.group(1) if match else None)
            tb = self.formatException(record.exc_info) if record.exc_info else None
            self.db.append_log(
                level=record.levelname,
                logger=record.name,
                message=message,
                run_id=run_id,
                traceback=tb,
            )
        except Exception:
            self.handleError(record)
