# CardioSynx

CardioSynx is a cardiovascular digital-twin system designed to make
patient-specific cardiovascular state estimation more continuous, explainable,
and useful between clinical measurements.

## Why a cardiovascular digital twin is needed

Blood pressure and cardiovascular risk can change between clinic visits, while
many decisions are still based on occasional cuff readings and incomplete
records. A digital twin provides a structured representation of a patient's
current cardiovascular state and updates it as new sensor observations,
clinical records, and measurements arrive.

The goal is not to replace clinical assessment. It is to provide a traceable
state estimate, uncertainty, and longitudinal context that can support earlier
review and more informed monitoring.

## How CardioSynx helps

CardioSynx combines:

- ECG and PPG observations from short sensor windows;
- EHR-derived clinical context and confidence;
- a physiological Windkessel model;
- quality-aware Bayesian state updates; and
- an event-based patient history.

The main prediction flow is:

```text
ECG/PPG window
    -> sensor features
    -> CardioSynx prior-aware model
    -> cardiovascular state [R, C, HR, SV]

EHR record
    -> validated clinical prior
    -> prior mean, uncertainty, and quality
    -> guidance for the CardioSynx prediction

fused state
    -> Windkessel solver
    -> SBP, DBP, MAP, and pulse pressure
    -> analysis report and longitudinal twin state
```

When an EHR prior is unavailable, the service can fall back to the sensor
observation path. When evidence quality is weak, uncertainty is widened and
the system can refuse to produce a misleading posterior.

The service accepts repeated timestamped sensor windows, allowing a client or
device gateway to update the same patient's twin over time. Each response can
include the estimated pressures, state uncertainty, provenance, analysis
report, and longitudinal prognosis output.

CardioSynx is intended as a research and clinical decision-support system.
Its outputs are designed to remain traceable to their sensor, EHR, and
physiological inputs.

The current prototype is based on synthetic training data and is not yet
clinically validated.
