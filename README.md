# Two Agent Spacecraft Thermal Monitoring
## Estimation, Health, and Response for Spacecraft Temperature Sensors

This example shows a small agentic workflow built on top of a radiation-model Kalman filter. Three agents cooperate:

1. **Estimation agent** — runs the Kalman filter (temperature + residual lag).
2. **Health agent** — monitors innovations, lag stability, uncertainty, and performs change-point detection.
3. **Response agent** — turns health reports into concrete actions.

The same pattern can sit inside a larger autonomy stack (for example Solo): physics-based estimation stays trustworthy while higher-level agents decide when the estimate is usable and what to do next.

---

## Architecture

```
Sensors + heat input
        │
        ▼
┌───────────────────┐
│ Estimation Agent  │  Kalman filter
│ (temperature,     │  radiation process model
│  residual lag)    │  innovation gating
└─────────┬─────────┘
          │ EstimateMsg
          ▼
┌───────────────────┐
│   Health Agent    │  innovation / lag / uncertainty checks
│                   │  CUSUM change-point detection
└─────────┬─────────┘
          │ HealthReport
          ▼
┌───────────────────┐
│  Response Agent   │  fallback, recalibrate, log, alert, …
└───────────────────┘
```

---

## Estimation Agent

State:

```
x = [temperature (°C), residual_lag (samples)]
```

Process model (radiation, no convection):

```
C * dT/dt = P(t) - epsilon * sigma * A * (T^4 - T_inf^4)
```

- Sensor 1 updates the temperature directly.
- Sensor 2 is compared with a delayed value taken from a short history buffer; the residual lag is corrected only when `|dT/dt|` is large enough to be observable.
- Measurements whose innovation exceeds a gate (multiple of the predicted standard deviation) are rejected.

Each step the agent emits an `EstimateMsg` containing time, temperature estimate, lag estimate, uncertainty, innovation, and accept/reject flag.

---

## Health Agent

Consumes the stream of `EstimateMsg`s and maintains a sliding window. It raises one of three statuses:

- **nominal** — everything within bounds
- **watch** — elevated innovations, lag drift, or a change point
- **alert** — high reject rate or rapidly growing uncertainty

### Change-point detection
A simple CUSUM detector runs on the absolute innovation series. A sustained shift in the mean innovation (for example when a heat-input pulse ends and `dT/dt` drops) produces a change-point flag even if no outlier is present. Detected change points are attached to the `HealthReport`.

---

## Response Agent

Maps each `HealthReport` to a command:

| Condition | Command | Meaning |
|-----------|---------|---------|
| alert + high reject rate | `fallback_to_model` | Ignore sensors; propagate the radiation model open-loop |
| alert + uncertainty growing | `request_calibration_pulse` | Command a small heat pulse so lag becomes observable again |
| alert (other) | `raise_alert` | Notify operators / autonomy layer |
| watch + change point | `log_regime_change` | Record the time for later analysis |
| watch + lag drifting | `reestimate_lag` | Schedule a fresh cross-correlation on the next dynamic segment |
| watch (other) | `increase_monitoring` | Tighten thresholds temporarily |

---

## Example Output

![Three-agent thermal monitor](two_agent_thermal.png)

*Placeholder: replace with the generated figure `two_agent_thermal.png`.*

Typical console summary:

```
Change points detected: 2
Watch steps: …
Alert steps: …
Response actions issued: …
```

The figure shows:
- Net heat input
- True temperature, sensor readings, and Estimation-agent output
- Lag estimate versus true lag
- Health status (colored background) and change-point markers; Response-agent actions appear as dots

---

## How to Run

```bash
python two_agent_thermal.py
```

Produces `two_agent_thermal.png` and prints change-point and action counts.

---

## Design Notes

- Estimation remains a standard augmented-state Kalman filter; the agent wrapper only adds a clean message interface.
- Health and Response agents are deliberately lightweight so they can run on-board or in a ground segment.
- Change-point detection on innovations catches both sensor problems and legitimate regime changes (pulse on/off), giving the Response agent context.
- The three-agent split maps directly onto autonomy discussions: one agent estimates, one judges trustworthiness, one acts.

---

## Files

- `two_agent_thermal.py` — complete three-agent demonstration
- `two_agent_thermal.png` — example output figure

---

