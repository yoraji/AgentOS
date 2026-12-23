import asyncio
import logging

from fastapi import Request

from app.config import Settings, get_settings
from app.control_center.agent_registry import AgentRegistry
from app.control_center.approval_service import ApprovalService
from app.control_center.database import ControlCenterDB
from app.control_center.evaluation_service import EvaluationService
from app.control_center.events import DBLogHandler, EventBus
from app.control_center.indexer import ArtifactIndexer
from app.control_center.investigations import InvestigationService
from app.control_center.run_service import RunService
from app.control_center.scouts import ScoutService
from app.control_center.security import Authenticator, RateLimiter, resolve_token
from app.control_center.system_service import SystemService


class ControlCenterContainer:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        db_path = self.settings.control_center_db_path or (self.settings.output_dir / "control_center.db")
        self.db = ControlCenterDB(db_path)
        self.bus = EventBus(self.db)
        self.indexer = ArtifactIndexer(self.db, self.settings)
        self.registry = AgentRegistry(self.db, self.settings)
        self.evaluations = EvaluationService(self.db, self.bus, self.settings)
        self.runs = RunService(self.db, self.bus, self.indexer, self.evaluations, self.settings)
        self.approvals = ApprovalService(self.db, self.bus, self.settings)
        self.investigations = InvestigationService(self.db, self.bus, self.settings)
        self.scouts = ScoutService(self.db, self.bus, self.settings)
        self.system = SystemService(self.db, self.registry, self.runs, self.settings)
        self.authenticator = Authenticator(resolve_token(self.settings))
        self.rate_limiter = RateLimiter(self.settings.control_center_rate_limit_per_minute)
        self._log_handler = DBLogHandler(self.db)
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return
        try:
            self.bus.main_loop = asyncio.get_running_loop()
        except RuntimeError:
            self.bus.main_loop = None
        recovered = self.db.recover_interrupted_runs()
        for run_id in recovered:
            self.bus.publish_sync(
                run_id=run_id,
                event_type="run.failed",
                status="failed",
                severity="error",
                data={"error": "interrupted_by_restart"},
            )
        self.indexer.scan_all()
        root_logger = logging.getLogger("agentos")
        if not any(isinstance(h, DBLogHandler) for h in root_logger.handlers):
            root_logger.addHandler(self._log_handler)
            root_logger.setLevel(logging.INFO)
        self._initialized = True


def get_container(request: Request) -> ControlCenterContainer:
    return request.app.state.control_center
