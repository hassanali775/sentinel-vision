"""Read models for the response, alarm and audit tables (ADR-0013 section 6).

Unlike ``Incident`` and ``Event`` these are not domain contracts with
invariants: they are immutable facts about what happened, written by the
recorder and read back by the API. ``incident_id`` is the per-run id used by the
domain, not the surrogate row id.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class GuardResponseRecord:
    incident_id: int
    action: str  # 'RESPOND' or 'RESOLVE'
    guard_name: str
    frame_id: int
    reported_at: datetime
    note: str | None


@dataclass(frozen=True)
class AlarmEventRecord:
    incident_id: int
    action: str  # 'ACTIVATED' or 'DEACTIVATED'
    frame_id: int
    occurred_at: datetime


@dataclass(frozen=True)
class AuditRecord:
    id: int
    occurred_at: datetime
    run_id: int | None
    frame_id: int | None
    actor: str
    action: str
    subject_type: str
    subject_id: str | None
    details: dict[str, Any] | None
