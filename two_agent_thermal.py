#!/usr/bin/env python3
"""
Two-agent thermal monitoring demo
- Estimation agent: runs the radiation-model Kalman filter
- Health agent: monitors innovations, lag, uncertainty + change-point detection

Suitable for discussing autonomy / Solo-style agent workflows.
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List, Dict

SIGMA = 5.670374419e-8

# ---------------------------------------------------------------------------
# Shared radiation model
# ---------------------------------------------------------------------------
def radiation_rhs(T_K, P, eps, area, C, T_inf):
    T_clip = np.clip(T_K, 1.0, 12000.0)
    rad = eps * SIGMA * area * (T_clip**4 - T_inf**4)
    return (P - rad) / C

# ---------------------------------------------------------------------------
# Messages passed between agents
# ---------------------------------------------------------------------------
@dataclass
class EstimateMsg:
    time: float
    T_est: float
    lag_est: float
    uncertainty: float
    innovation: float
    accepted: bool

@dataclass
class HealthReport:
    time: float
    status: str                  # "nominal", "watch", "alert"
    change_points: List[float] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

# ---------------------------------------------------------------------------
# Estimation Agent
# ---------------------------------------------------------------------------
class EstimationAgent:
    def __init__(self, dt, eps, area, C, T_inf, noise_std, is_reentry=False):
        self.dt = dt
        self.eps = eps
        self.area = area
        self.C = C
        self.T_inf = T_inf
        self.R = noise_std**2
        q_t = (noise_std * 4.0)**2 if is_reentry else (noise_std * 0.5)**2
        self.Q = np.diag([q_t, 0.003**2])
        self.gate = 8.0 if is_reentry else 4.5
        self.x = None
        self.P = None
        self.buf_len = 25
        self.T_buffer = None
        self.time_buffer = None
        self.initialized = False

    def initialize(self, T0, lag0=0.0):
        self.x = np.array([T0, lag0])
        p0 = (np.sqrt(self.R) * 8)**2
        self.P = np.diag([p0, 0.4**2])
        self.T_buffer = np.full(self.buf_len, T0)
        self.time_buffer = np.arange(-self.buf_len, 0) * self.dt
        self.initialized = True

    def step(self, t, heat, z1, z2) -> EstimateMsg:
        if not self.initialized:
            self.initialize(z1)

        # Predict
        dTdt = radiation_rhs(self.x[0] + 273.15, heat, self.eps, self.area, self.C, self.T_inf)
        T_pred = self.x[0] + self.dt * dTdt
        T_K_pred = np.clip(T_pred + 273.15, 1, 12000)
        d_rad_dT = 4 * self.eps * SIGMA * self.area * T_K_pred**3
        F00 = np.clip(1.0 - self.dt * d_rad_dT / self.C, 0.3, 1.7)
        F = np.array([[F00, 0.0], [0.0, 1.0]])
        self.x = np.array([T_pred, self.x[1]])
        self.P = F @ self.P @ F.T + self.Q

        # Buffer update
        self.T_buffer = np.roll(self.T_buffer, -1)
        self.T_buffer[-1] = self.x[0]
        self.time_buffer = np.roll(self.time_buffer, -1)
        self.time_buffer[-1] = 0.0

        accepted = True
        innov = 0.0

        # Sensor 1
        innov1 = z1 - self.x[0]
        S1 = float(self.P[0, 0] + self.R)
        if abs(innov1) < self.gate * np.sqrt(max(S1, 1.0)):
            K1 = self.P[:, 0] / S1
            self.x = self.x + K1 * innov1
            self.P = self.P - np.outer(K1, self.P[0, :])
            innov = innov1
        else:
            accepted = False

        # Sensor 2 + residual lag
        tau = self.x[1]
        delay_time = -tau * self.dt
        T_delayed = np.interp(delay_time, self.time_buffer, self.T_buffer) if delay_time >= self.time_buffer[0] else self.T_buffer[0]
        innov2 = z2 - T_delayed
        dTdt_now = radiation_rhs(self.x[0] + 273.15, heat, self.eps, self.area, self.C, self.T_inf)
        if abs(dTdt_now) > 1.0 and abs(innov2) < self.gate * np.sqrt(max(S1, 1.0)):
            H_tau = -dTdt_now * self.dt
            S_tau = H_tau**2 * self.P[1, 1] + self.R
            if S_tau > 1e-3:
                K_tau = self.P[1, 1] * H_tau / S_tau
                self.x[1] += K_tau * innov2
                self.P[1, 1] = max(self.P[1, 1] * (1 - K_tau * H_tau), 1e-4)
        elif abs(innov2) >= self.gate * np.sqrt(max(S1, 1.0)):
            accepted = False

        self.x[1] = np.clip(self.x[1], -2.0, 3.0)

        return EstimateMsg(
            time=t,
            T_est=float(self.x[0]),
            lag_est=float(self.x[1]),
            uncertainty=float(np.sqrt(self.P[0, 0])),
            innovation=float(innov),
            accepted=accepted
        )

# ---------------------------------------------------------------------------
# Health Agent (with simple change-point detection)
# ---------------------------------------------------------------------------
class HealthAgent:
    def __init__(self, window=40, innov_thresh=3.5, lag_jump=0.8):
        self.window = window
        self.innov_thresh = innov_thresh
        self.lag_jump = lag_jump
        self.history: List[EstimateMsg] = []
        self.change_points: List[float] = []

    def _cusum(self, series, threshold):
        """Simple CUSUM change-point detector."""
        if len(series) < self.window:
            return []
        s = np.array(series)
        mu = np.mean(s[:self.window//2])
        cps = []
        pos, neg = 0.0, 0.0
        for i in range(self.window//2, len(s)):
            pos = max(0, pos + s[i] - mu - threshold)
            neg = min(0, neg + s[i] - mu + threshold)
            if pos > threshold * 5 or neg < -threshold * 5:
                cps.append(i)
                pos = neg = 0.0
                mu = np.mean(s[max(0, i-10):i+1])
        return cps

    def update(self, msg: EstimateMsg) -> HealthReport:
        self.history.append(msg)
        notes = []
        status = "nominal"

        if len(self.history) < 10:
            return HealthReport(msg.time, "nominal", notes=["warming up"])

        recent = self.history[-self.window:]
        innovs = [m.innovation for m in recent if m.accepted]
        lags = [m.lag_est for m in recent]
        uncerts = [m.uncertainty for m in recent]

        # Innovation health
        if innovs and np.mean(np.abs(innovs)) > self.innov_thresh * np.median(uncerts):
            status = "watch"
            notes.append("elevated innovations")

        # Lag stability
        if len(lags) > 5 and abs(lags[-1] - lags[0]) > self.lag_jump:
            status = "watch"
            notes.append("lag drifting")

        # Uncertainty growth
        if uncerts[-1] > 2.5 * np.median(uncerts):
            status = "alert"
            notes.append("uncertainty growing")

        # Change-point detection on innovation magnitude
        abs_innov = [abs(m.innovation) for m in recent]
        cps_idx = self._cusum(abs_innov, threshold=np.std(abs_innov) + 1e-6)
        new_cps = []
        for idx in cps_idx:
            t_cp = recent[idx].time
            if t_cp not in self.change_points:
                self.change_points.append(t_cp)
                new_cps.append(t_cp)
                notes.append(f"change point at t={t_cp:.1f}s")
                if status == "nominal":
                    status = "watch"

        # Rejected measurements
        reject_frac = 1.0 - np.mean([m.accepted for m in recent])
        if reject_frac > 0.3:
            status = "alert"
            notes.append(f"high reject rate ({reject_frac:.0%})")

        return HealthReport(msg.time, status, self.change_points.copy(), notes)

# ---------------------------------------------------------------------------
# Response Agent
# ---------------------------------------------------------------------------
class ResponseAgent:
    def __init__(self):
        self.actions: List[Dict] = []

    def act(self, report: HealthReport, estimate: EstimateMsg) -> Dict:
        action = {"time": report.time, "command": "none", "reason": ""}
        notes = " ".join(report.notes)

        if report.status == "alert":
            if "high reject rate" in notes:
                action = {"time": report.time, "command": "fallback_to_model",
                          "reason": "sensors unreliable — open-loop radiation model"}
            elif "uncertainty growing" in notes:
                action = {"time": report.time, "command": "request_calibration_pulse",
                          "reason": "uncertainty high — command heat pulse"}
            else:
                action = {"time": report.time, "command": "raise_alert",
                          "reason": notes or "alert"}
        elif report.status == "watch":
            if "change point" in notes:
                action = {"time": report.time, "command": "log_regime_change",
                          "reason": "change point — log for analysis"}
            elif "lag drifting" in notes:
                action = {"time": report.time, "command": "reestimate_lag",
                          "reason": "lag drift — schedule cross-correlation"}
            else:
                action = {"time": report.time, "command": "increase_monitoring",
                          "reason": notes}

        if action["command"] != "none":
            self.actions.append(action)
        return action

# ---------------------------------------------------------------------------
# Demo runner
# ---------------------------------------------------------------------------
def run_demo():
    # Cruise-like data
    dt = 0.5
    t = np.arange(0, 400, dt)
    heat = np.ones_like(t) * 30.0
    heat[(t >= 80) & (t < 160)] = 110
    heat[(t >= 250) & (t < 300)] = 90

    # Synthetic truth
    T_K = 280.0
    T_true = []
    for h in heat:
        T_K += dt * radiation_rhs(T_K, h, 0.85, 0.08, 60.0, 50.0)
        T_true.append(T_K - 273.15)
    T_true = np.array(T_true)

    rng = np.random.default_rng(42)
    lag = 4
    s1 = np.concatenate([np.full(1, T_true[0]), T_true[:-1]]) + rng.normal(0, 5, len(t))
    s2 = np.concatenate([np.full(lag+1, T_true[0]), T_true[:-(lag+1)]]) + rng.normal(0, 5, len(t))
    # inject a few outliers and a mild change in noise later
    s1[100:110] += 40
    s2[220:230] -= 35

    est_agent = EstimationAgent(dt, 0.85, 0.08, 60.0, 50.0, noise_std=5.0)
    health_agent = HealthAgent()
    response_agent = ResponseAgent()

    estimates = []
    reports = []
    actions = []
    for k in range(len(t)):
        msg = est_agent.step(t[k], heat[k], s1[k], s2[k])
        estimates.append(msg)
        rep = health_agent.update(msg)
        reports.append(rep)
        act = response_agent.act(rep, msg)
        if act["command"] != "none":
            actions.append(act)

    # Plot
    T_est = [m.T_est for m in estimates]
    lag_est = [m.lag_est + lag for m in estimates]
    status_colors = {"nominal": "green", "watch": "orange", "alert": "red"}

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(t, heat, "k-")
    axes[0].set_ylabel("Net Heat Input (W)")
    axes[0].set_title("Two-Agent Thermal Monitor (Estimation + Health)")

    axes[1].plot(t, T_true, "k-", lw=2, label="True")
    axes[1].plot(t, s1, ".", ms=2, alpha=0.3, label="Sensor 1")
    axes[1].plot(t, T_est, "g-", lw=1.4, label="Estimation agent")
    axes[1].legend(fontsize=8)
    axes[1].set_ylabel("Temp (°C)")

    axes[2].plot(t, lag_est, "b-", label="Lag estimate")
    axes[2].axhline(lag, color="r", ls="--", label="True lag")
    axes[2].set_ylabel("Lag (samples)")
    axes[2].legend(fontsize=8)

    # Health status as colored background
    for i, rep in enumerate(reports):
        if rep.status != "nominal":
            axes[3].axvspan(t[i]-dt/2, t[i]+dt/2, color=status_colors[rep.status], alpha=0.4)
    for cp in health_agent.change_points:
        axes[3].axvline(cp, color="purple", ls=":", lw=1.5)
    # Response actions as markers
    cmd_colors = {
        "fallback_to_model": "red",
        "request_calibration_pulse": "darkred",
        "raise_alert": "red",
        "log_regime_change": "purple",
        "reestimate_lag": "blue",
        "increase_monitoring": "orange"
    }
    for act in actions:
        c = cmd_colors.get(act["command"], "gray")
        axes[3].plot(act["time"], 0.5, "o", color=c, ms=5)
    axes[3].set_ylabel("Health")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_yticks([])
    axes[3].set_title("Health agent status (green=nominal, orange=watch, red=alert) + change points (purple)")

    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("/workspace/artifacts/two_agent_thermal.png", dpi=140)

    # Summary
    n_watch = sum(1 for r in reports if r.status == "watch")
    n_alert = sum(1 for r in reports if r.status == "alert")
    print(f"Change points detected: {len(health_agent.change_points)}")
    print(f"Watch steps: {n_watch}, Alert steps: {n_alert}")
    print(f"Response actions issued: {len(actions)}")
    for a in actions[:8]:
        print(f"  t={a['time']:.1f}s  {a['command']}: {a['reason']}")
    print("Saved two_agent_thermal.png")

if __name__ == "__main__":
    run_demo()
