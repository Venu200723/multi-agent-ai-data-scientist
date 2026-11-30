"""Base classes shared by every agent in the AI Data Scientist."""
from __future__ import annotations
import logging, time, uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(name)-12s | %(message)s",
                    datefmt="%H:%M:%S")


@dataclass
class Message:
    """Unit of communication on the agent message bus."""
    sender: str
    receiver: str
    task: str
    payload: Dict[str, Any] = field(default_factory=dict)
    status: str = "PENDING"            # PENDING | OK | FAILED
    msg_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


class SharedContext(dict):
    """Blackboard memory that all agents read from and write to."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.history: List[Dict[str, Any]] = []

    def log(self, agent: str, event: str, **info):
        self.history.append({"agent": agent, "event": event,
                             "time": round(time.time(), 3), **info})


class BaseAgent:
    """Every agent implements `act`; `handle` adds timing, logging and retries."""
    name = "base"
    max_retries = 2

    def __init__(self, context: SharedContext):
        self.ctx = context
        self.logger = logging.getLogger(self.name)

    def act(self, msg: Message) -> Dict[str, Any]:          # pragma: no cover
        raise NotImplementedError

    def handle(self, msg: Message) -> Message:
        error, last_exc = "unknown error", None
        for attempt in range(1, self.max_retries + 2):
            start = time.perf_counter()
            try:
                result = self.act(msg)
                secs = time.perf_counter() - start
                self.ctx.log(self.name, "done", task=msg.task, seconds=round(secs, 3))
                self.logger.info("%s finished in %.2fs", msg.task, secs)
                return Message(self.name, msg.sender, msg.task, result, "OK")
            except Exception as exc:                          # noqa: BLE001
                error, last_exc = f"{type(exc).__name__}: {exc}", exc
                self.logger.warning("attempt %d failed: %s", attempt, exc)
                self.ctx.log(self.name, "error", task=msg.task, error=str(exc))
                if isinstance(exc, ValueError):  # bad data: retrying gives the same result
                    break
        return Message(self.name, msg.sender, msg.task,
                       {"error": error, "exception": last_exc}, "FAILED")
