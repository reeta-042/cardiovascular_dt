"""
twin/engine.py -- Layer 3's event dispatcher (build README Stage 9).

One function per event type, one deterministic order:

    event arrives -> order check -> predict forward to event.timestamp
                  -> dispatch (Layer 1 / Layer 2 / dynamics)
                  -> new State (+ optional append to the audit store)

THE CUFF RULE, ENFORCED HERE
A CuffEvent is EHR data. It is merged into the patient's record and
re-runs Layer 1 (prior_model.compute_prior), exactly like an EHRUpdateEvent;
the raw number never reaches the filter as an observation. state_filter's
update_cuff() is unreachable from this module -- tests/twin/test_engine.py
patches it to prove it is never called during a full replay. This is not a
convenience: counting a cuff reading once as a prior and again as an
observation would double-count the same information
(EVENT_TWIN_ARCHITECTURE.md, "Cuff rule").

INITIALIZATION
A calibrated EHR or cuff prior, or an accepted sensor estimate, can
initialize the state. Legacy raw windows still require an existing state.

DETERMINISM
No RNG, no wall clock, no I/O in the update path: every timestamp comes
from the event. Replaying the same events through a fresh engine gives a
bit-identical State, which is what makes the log reproducible.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, Iterable, Optional, Type

from twin import prior_model, sensor_observation, state_filter, state_transition
from twin.event_store import EventStore
from twin.sensor_observation import ObservationError
from twin.state_schema import (
    CuffEvent,
    EHRUpdateEvent,
    Event,
    MedicationEvent,
    SensorEstimateEvent,
    SensorWindowEvent,
    State,
    state_from_prior,
)

__all__ = ["TwinEngine", "OutOfOrderError"]


class OutOfOrderError(ValueError):
    """An event older than the patient's current state was presented."""


class TwinEngine:
    """Dispatches events for ONE patient into that patient's State.

    Parameters
    ----------
    patient_id : every event must carry the same id.
    static, rule_derived, context : the patient's EHR record as it stands
        BEFORE any event is applied (onboarding state). Newer events merge
        into it field by field, so a lab-only update does not erase the
        demographics recorded earlier.
    initial_state : an already-built State (resume from a snapshot). When
        None the state is seeded from the first Layer-1 event.
    store : optional audit log; events are appended only after they have
        been applied successfully, so a rejected event never lands in it.
    """

    _HANDLERS: ClassVar[Dict[Type[Event], str]] = {
        EHRUpdateEvent: "_apply_ehr",
        CuffEvent: "_apply_cuff",
        SensorWindowEvent: "_apply_sensor",
        SensorEstimateEvent: "_apply_estimate",
        MedicationEvent: "_apply_medication",
    }

    def __init__(self, patient_id: str,
                 static: Optional[Dict[str, Any]] = None,
                 rule_derived: Optional[Dict[str, Any]] = None,
                 context: Optional[Dict[str, Any]] = None,
                 initial_state: Optional[State] = None,
                 store: Optional[EventStore] = None):
        self.patient_id = str(patient_id)
        self.static: Dict[str, Any] = dict(static or {})
        self.rule_derived: Dict[str, Any] = dict(rule_derived or {})
        self.context: Dict[str, Any] = dict(context or {})
        self.state: Optional[State] = initial_state
        self.store = store
        self.stats: Dict[str, int] = {
            "sensor_window": 0,
            "cuff_event": 0,
            "medication_event": 0,
            "ehr_update": 0,
            "observation_skipped": 0,
        }
        self.last_observation_error: Optional[str] = None
        self.last_window_quality: Optional[float] = None

    # -- public API -------------------------------------------------------
    def apply(self, event: Event) -> State:
        """Apply one event, returning the patient's new State."""
        if not isinstance(event, Event):
            raise ValueError(f"expected an Event, got {type(event).__name__}")
        if event.patient_id != self.patient_id:
            raise ValueError(
                f"event for patient {event.patient_id!r} presented to the "
                f"engine for {self.patient_id!r}")
        last = self.state.last_updated if self.state is not None else None
        if last is not None and event.timestamp < last:
            raise OutOfOrderError(
                f"out-of-order event: timestamp {event.timestamp} precedes "
                f"the state's last_updated {last}")

        handler_name = self._HANDLERS.get(type(event))
        if handler_name is None:
            raise ValueError(
                f"unsupported event type {event.event_type!r} for the "
                "hypertension twin")

        if self.state is None and isinstance(event, SensorEstimateEvent):
            state = State(patient_id=self.patient_id, last_updated=event.timestamp,
                          theta_mean=event.theta_mean, theta_cov=event.theta_cov,
                          model_version="cardiosynx_sensor.ckpt")
        elif self.state is None:
            if not isinstance(event, (EHRUpdateEvent, CuffEvent)):
                raise ValueError(
                    "the twin's first event must be an ehr_update, a "
                    "cuff_event or an accepted sensor_estimate")
            state = self._seed(event)
        else:
            state = state_filter.predict_to(self.state, event.timestamp)
            state = getattr(self, handler_name)(state, event)
        self.state = state

        self.stats[event.event_type] = self.stats.get(event.event_type, 0) + 1
        if self.store is not None:
            self.store.append(event)
        return state

    def replay(self, events: Iterable[Event]) -> State:
        """Apply `events` in order and return the final State."""
        for event in events:
            self.apply(event)
        if self.state is None:
            raise ValueError("replay() of an empty event sequence")
        return self.state

    # -- Layer 1 ----------------------------------------------------------
    def _merge_ehr(self, event: EHRUpdateEvent) -> None:
        """Newest record wins, field by field (no silent data loss)."""
        self.static.update(event.static)
        self.rule_derived.update(event.rule_derived)
        self.context.update(event.context)

    def _merge_cuff(self, event: CuffEvent) -> None:
        """Cuff -> record -> (later) prior. Never cuff -> observation."""
        self.static, self.rule_derived = prior_model.merge_cuff(
            self.static, self.rule_derived, event.sbp, event.dbp)

    def _compute_prior(self, timestamp: float):
        return prior_model.compute_prior(
            self.static, self.rule_derived, self.context,
            timestamp=timestamp, as_of=timestamp)

    def _seed(self, event: Event) -> State:
        """Build the patient's first State from a Layer-1 record."""
        if isinstance(event, EHRUpdateEvent):
            self._merge_ehr(event)
        else:
            self._merge_cuff(event)        # CuffEvent
        prior = self._compute_prior(event.timestamp)
        return state_from_prior(self.patient_id, prior, event.timestamp)

    def _apply_ehr(self, state: State, event: EHRUpdateEvent) -> State:
        self._merge_ehr(event)
        prior = self._compute_prior(event.timestamp)
        # once per event, as an identity observation whose noise IS the
        # prior covariance -- an unvalidated prior can nudge, never dominate
        return state_filter.update_prior(state, prior, event.timestamp)

    def _apply_cuff(self, state: State, event: CuffEvent) -> State:
        self._merge_cuff(event)
        prior = self._compute_prior(event.timestamp)
        return state_filter.update_prior(state, prior, event.timestamp)

    # -- Layer 2 ----------------------------------------------------------
    def _apply_estimate(self, state: State, event: SensorEstimateEvent) -> State:
        self.last_window_quality = event.quality["feature_quality"]
        return state_filter.update_sensor(state, event.theta_mean, event.theta_cov,
                                          timestamp=event.timestamp)

    def _apply_sensor(self, state: State, event: SensorWindowEvent) -> State:
        try:
            theta, obs_cov, quality = sensor_observation.observe(
                event.ecg, event.ppg, event.fs, return_quality=True)
        except ObservationError as exc:
            # A window that cannot be trusted is dropped, not approximated:
            # the state has still been predicted to this timestamp.
            self.last_observation_error = str(exc)
            self.stats["observation_skipped"] += 1
            return state
        self.last_window_quality = float(quality)
        event.quality["ptt_strength"] = float(quality)   # audit on the event
        return state_filter.update_sensor(state, theta, obs_cov,
                                          timestamp=event.timestamp)

    # -- dynamics ---------------------------------------------------------
    def _apply_medication(self, state: State,
                          event: MedicationEvent) -> State:
        if not event.antihypertensive:
            return state        # recorded (and counted), deliberately inert
        if state.active_dynamic_state is None:
            state.set_dynamic_state("medication")
        # a dose adds to the effect variable E; it never jumps R or C
        # directly (state_transition.add_dose / medication_r_rescale)
        state.med_effect = state_transition.add_dose(state.med_effect,
                                                     event.dose)
        return state
