"""
twin/event_store.py -- the ordered, per-patient event log.

Append-only. Events are ordered by (timestamp, insertion sequence): ties on
the timestamp (several events in one second) are broken deterministically by
insertion order, so replaying a log always reproduces the same sequence.

Two interchangeable backends behind one interface:

  InMemoryEventStore  -- dict of patient -> ordered entries; tests, replay
  JsonlEventStore     -- one JSON-lines file per patient under a directory;
                         survives restarts, still no database required
                         (build README Stage 2: "no database required yet")

Rejection rule: an event dated EARLIER than the patient's newest stored event
is refused (per-patient ordering, build README Stage 1). Equal timestamps are
accepted and ordered by insertion.

Nothing in here knows what an event MEANS -- it stores typed events from
twin/state_schema.py and hands them back in order.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, Iterable, List, Optional

from twin.state_schema import Event, event_from_dict

# Filenames derived from patient ids: keep only filesystem-safe characters
# and never allow path separators. The original id always stays inside the
# record itself, so the mapping only has to be collision-free, not reversible.
_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")


def _filename_for(patient_id: str) -> str:
    if not isinstance(patient_id, str) or not patient_id.strip():
        raise ValueError(f"patient_id must be a non-empty string, got {patient_id!r}")
    cleaned = _SAFE_ID.sub("_", patient_id.strip()).strip("._") or "patient"
    return f"{cleaned}.jsonl"


class EventStore:
    """Interface. Both backends implement exactly this."""

    def append(self, event: Event) -> int:
        """Store `event`, returning its per-patient sequence number (0-based).

        Raises ValueError if the event is older than the newest one already
        stored for that patient.
        """
        raise NotImplementedError

    def all(self, patient_id: str) -> List[Event]:
        raise NotImplementedError

    def events_since(self, patient_id: str, since_ts: float,
                     inclusive: bool = True) -> List[Event]:
        raise NotImplementedError

    def latest(self, patient_id: str, event_type: str) -> Optional[Event]:
        """Newest event of `event_type`, or None if the patient has none."""
        raise NotImplementedError

    def last_timestamp(self, patient_id: str) -> Optional[float]:
        """Newest stored timestamp for the patient, or None if empty."""
        raise NotImplementedError

    def count(self, patient_id: str) -> int:
        raise NotImplementedError

    def patients(self) -> List[str]:
        raise NotImplementedError

    def clear(self, patient_id: Optional[str] = None) -> None:
        """Drop one patient's log, or everything (test convenience)."""
        raise NotImplementedError

    # -- shared helpers ----------------------------------------------------
    @staticmethod
    def _check_order(event: Event, previous_last: Optional[float]) -> None:
        if previous_last is None:
            return
        if event.timestamp < previous_last:
            raise ValueError(
                f"out-of-order event for patient {event.patient_id!r}: "
                f"{event.timestamp} < newest stored {previous_last}"
            )


class InMemoryEventStore(EventStore):
    """Pure in-memory log. Deterministic, no I/O."""

    def __init__(self):
        # patient_id -> list of (seq, Event) kept in insertion order
        self._log: Dict[str, List[tuple]] = {}

    def append(self, event: Event) -> int:
        if not isinstance(event, Event):
            raise ValueError(f"expected an Event, got {type(event).__name__}")
        entries = self._log.setdefault(event.patient_id, [])
        previous_last = entries[-1][1].timestamp if entries else None
        self._check_order(event, previous_last)
        seq = len(entries)
        entries.append((seq, event))
        return seq

    def _entries(self, patient_id: str) -> List[tuple]:
        return list(self._log.get(patient_id, []))

    def all(self, patient_id: str) -> List[Event]:
        return [event for _, event in self._entries(patient_id)]

    def events_since(self, patient_id: str, since_ts: float,
                     inclusive: bool = True) -> List[Event]:
        ts = float(since_ts)
        out = []
        for _, event in self._entries(patient_id):
            if (event.timestamp >= ts) if inclusive else (event.timestamp > ts):
                out.append(event)
        return out

    def latest(self, patient_id: str, event_type: str) -> Optional[Event]:
        found = None
        for _, event in self._entries(patient_id):
            if event.event_type == event_type:
                found = event
        return found

    def last_timestamp(self, patient_id: str) -> Optional[float]:
        entries = self._entries(patient_id)
        return entries[-1][1].timestamp if entries else None

    def count(self, patient_id: str) -> int:
        return len(self._log.get(patient_id, []))

    def patients(self) -> List[str]:
        return sorted(self._log)

    def clear(self, patient_id: Optional[str] = None) -> None:
        if patient_id is None:
            self._log.clear()
        else:
            self._log.pop(patient_id, None)


class JsonlEventStore(EventStore):
    """File-backed log: one `<patient>.jsonl` file per patient.

    Lines are written immediately (append-only, crash-safe enough for this
    stage) and the whole directory is loaded into memory on first use, which
    keeps the query API identical to InMemoryEventStore.
    """

    def __init__(self, root_dir: str):
        if not isinstance(root_dir, str) or not root_dir:
            raise ValueError("root_dir must be a non-empty string")
        self.root_dir = root_dir
        os.makedirs(self.root_dir, exist_ok=True)
        self._memory = InMemoryEventStore()
        self._loaded = False

    # -- persistence -------------------------------------------------------
    def _path(self, patient_id: str) -> str:
        return os.path.join(self.root_dir, _filename_for(patient_id))

    def _load_all(self) -> None:
        if self._loaded:
            return
        for name in sorted(os.listdir(self.root_dir)):
            if not name.endswith(".jsonl"):
                continue
            with open(os.path.join(self.root_dir, name), "r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        event = event_from_dict(record)
                    except (ValueError, KeyError) as exc:
                        raise ValueError(
                            f"corrupt event log {name}:{line_no}: {exc}"
                        ) from exc
                    # bypass ordering check: file order is authoritative
                    self._memory._log.setdefault(event.patient_id, []).append(
                        (record.get("seq", self._memory.count(event.patient_id)), event)
                    )
        self._memory._log = {
            pid: sorted(entries, key=lambda pair: (pair[1].timestamp, pair[0]))
            for pid, entries in self._memory._log.items()
        }
        self._loaded = True

    def _persist_line(self, patient_id: str, seq: int, event: Event) -> None:
        record = {"seq": seq, **event.to_dict()}
        with open(self._path(patient_id), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    # -- EventStore API ------------------------------------------------------
    def append(self, event: Event) -> int:
        self._load_all()
        seq = self._memory.append(event)
        self._persist_line(event.patient_id, seq, event)
        return seq

    def all(self, patient_id: str) -> List[Event]:
        self._load_all()
        return self._memory.all(patient_id)

    def events_since(self, patient_id: str, since_ts: float,
                     inclusive: bool = True) -> List[Event]:
        self._load_all()
        return self._memory.events_since(patient_id, since_ts, inclusive)

    def latest(self, patient_id: str, event_type: str) -> Optional[Event]:
        self._load_all()
        return self._memory.latest(patient_id, event_type)

    def last_timestamp(self, patient_id: str) -> Optional[float]:
        self._load_all()
        return self._memory.last_timestamp(patient_id)

    def count(self, patient_id: str) -> int:
        self._load_all()
        return self._memory.count(patient_id)

    def patients(self) -> List[str]:
        self._load_all()
        return self._memory.patients()

    def clear(self, patient_id: Optional[str] = None) -> None:
        self._load_all()
        if patient_id is None:
            for pid in list(self._memory.patients()):
                path = self._path(pid)
                if os.path.exists(path):
                    os.remove(path)
            self._memory.clear()
        else:
            path = self._path(patient_id)
            if os.path.exists(path):
                os.remove(path)
            self._memory.clear(patient_id)

    def reload(self) -> None:
        """Re-read every file from disk (drops the in-memory cache)."""
        self._memory = InMemoryEventStore()
        self._loaded = False
        self._load_all()


def replay_sequence(events: Iterable[Event]) -> List[Event]:
    """Deterministic replay order: (timestamp, then original insertion order).

    `events` must already be in stored order; this validates that a sequence
    can be replayed without violating per-patient ordering, which is what
    makes a replayed state byte-identical to the live one.
    """
    last_seen: Dict[str, float] = {}
    ordered: List[Event] = []
    for event in events:
        previous = last_seen.get(event.patient_id)
        if previous is not None and event.timestamp < previous:
            raise ValueError(
                f"cannot replay out-of-order sequence for {event.patient_id!r}"
            )
        last_seen[event.patient_id] = event.timestamp
        ordered.append(event)
    return ordered
