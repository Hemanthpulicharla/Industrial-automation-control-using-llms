"""Phase 2 Task 2: Continuous NMPC Oracle Calibration (CasADi + IPOPT).

Quantifies the exact 'quantization penalty' of restricting the supervisory
control menu to 5 discrete classical modes versus unconstrained continuous
nonlinear optimal control u*(t) under identical dynamics, faults, bounds,
and cost functional (lam = 0.01).
"""

import json
import os
import time
import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

from src.core_math.dynamics import TankParams, steady_state
from src.core_math.linearization import get_linearized_matrices
from src.controllers.baselines import simc_pi_tuning, bryson_weights, design_lqr
from src.controllers.oracle import ACTION_MENU, select_action, rollout_cost
from src.simulation.faults import FaultEvent, fault_severity, plant_dynamics_with_faults


def solve_continuous_nmpc(
    params: TankParams,
    faults: list[FaultEvent],
    x0: np.ndarray,
    nominal_setpoint: float,
    horizon: float = 100.0,
    n_intervals: int = 100,
    substeps: int = 5,
    qin_max: float = 0.0004,
    h_max: float = 1.0,
    lam: float = 0.01,
) -> dict:
    """Solve continuous-input NMPC over [0, horizon] via CasADi direct multiple shooting."""
    t_start = time.perf_counter()
    dt_c = horizon / n_intervals
    dt_sub = dt_c / substeps
    eps = 1e-8  # Smooth sqrt guard at h=0 for IPOPT derivatives

    opti = ca.Opti()
    X = opti.variable(2, n_intervals + 1)
    U = opti.variable(1, n_intervals)

    opti.subject_to(X[:, 0] == x0)
    opti.subject_to(opti.bounded(0.0, X[0, :], h_max))
    opti.subject_to(opti.bounded(0.0, X[1, :], h_max))
    opti.subject_to(opti.bounded(0.0, U, qin_max))

    def ca_rhs(t_val: float, state_sym, u_sym):
        a1_eff, a2_eff = params.a1, params.a2
        qin_eff = u_sym
        leak1_area, leak2_area = 0.0, 0.0
        for f in faults:
            s = fault_severity(f, t_val)
            if s == 0.0:
                continue
            if f.kind == "pump_degradation":
                qin_eff = qin_eff * (1.0 - s)
            elif f.kind == "blockage_a1":
                a1_eff *= (1.0 - s)
            elif f.kind == "blockage_a2":
                a2_eff *= (1.0 - s)
            elif f.kind == "leak_tank1":
                leak1_area = s
            elif f.kind == "leak_tank2":
                leak2_area = s

        h1 = ca.fmax(state_sym[0], 0.0)
        h2 = ca.fmax(state_sym[1], 0.0)
        sq1 = ca.sqrt(2.0 * params.g * (h1 + eps))
        sq2 = ca.sqrt(2.0 * params.g * (h2 + eps))
        q1 = a1_eff * sq1
        q2 = a2_eff * sq2
        l1 = leak1_area * sq1
        l2 = leak2_area * sq2
        dh1 = (qin_eff - q1 - l1) / params.A1
        dh2 = (q1 - q2 - l2) / params.A2
        return ca.vertcat(dh1, dh2)

    cost_expr = 0.0
    for k in range(n_intervals):
        xk = X[:, k]
        uk = U[0, k]
        tk = k * dt_c
        for m in range(substeps):
            tm = tk + m * dt_sub
            k1 = ca_rhs(tm, xk, uk)
            k2 = ca_rhs(tm + 0.5 * dt_sub, xk + 0.5 * dt_sub * k1, uk)
            k3 = ca_rhs(tm + 0.5 * dt_sub, xk + 0.5 * dt_sub * k2, uk)
            k4 = ca_rhs(tm + dt_sub, xk + dt_sub * k3, uk)
            xk = xk + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        opti.subject_to(X[:, k + 1] == xk)

        e0 = nominal_setpoint - X[1, k]
        e1 = nominal_setpoint - X[1, k + 1]
        cost_expr += (0.5 * (e0 ** 2 + e1 ** 2) + lam * (uk ** 2)) * dt_c

    opti.minimize(cost_expr)

    # Warm start near equilibrium
    h10, h20, qin0 = steady_state(nominal_setpoint, params)
    opti.set_initial(X[0, :], np.linspace(x0[0], min(h10, h_max * 0.9), n_intervals + 1))
    opti.set_initial(X[1, :], np.linspace(x0[1], nominal_setpoint, n_intervals + 1))
    opti.set_initial(U, min(qin0, qin_max * 0.5))

    opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0, "ipopt.max_iter": 400, "ipopt.tol": 1e-6})

    try:
        sol = opti.solve()
        u_opt = np.asarray(sol.value(U)).reshape(-1)
        x_opt = np.asarray(sol.value(X))
        converged = True
    except RuntimeError:
        u_opt = np.asarray(opti.debug.value(U)).reshape(-1)
        x_opt = np.asarray(opti.debug.value(X))
        converged = False

    solve_ms = (time.perf_counter() - t_start) * 1000.0

    # Verify exact cost on a 0.1s fine grid matching oracle.py's trapezoid integral
    dt_fine = 0.1
    n_fine = int(round(horizon / dt_fine))
    t_fine = np.linspace(0.0, horizon, n_fine + 1)
    h1_fine = np.zeros(n_fine + 1)
    h2_fine = np.zeros(n_fine + 1)
    u_fine = np.zeros(n_fine)
    x_curr = x0.astype(float).copy()
    h1_fine[0], h2_fine[0] = x_curr

    for i in range(n_fine):
        idx = min(int((i * dt_fine) // dt_c), n_intervals - 1)
        u_i = float(np.clip(u_opt[idx], 0.0, qin_max))
        u_fine[i] = u_i
        ti = i * dt_fine
        k1 = plant_dynamics_with_faults(ti, x_curr, u_i, params, faults)
        k2 = plant_dynamics_with_faults(ti + 0.5 * dt_fine, np.maximum(x_curr + 0.5 * dt_fine * k1, 0.0), u_i, params, faults)
        k3 = plant_dynamics_with_faults(ti + 0.5 * dt_fine, np.maximum(x_curr + 0.5 * dt_fine * k2, 0.0), u_i, params, faults)
        k4 = plant_dynamics_with_faults(ti + dt_fine, np.maximum(x_curr + dt_fine * k3, 0.0), u_i, params, faults)
        x_curr = np.maximum(x_curr + (dt_fine / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 0.0)
        h1_fine[i + 1], h2_fine[i + 1] = x_curr

    err_fine = nominal_setpoint - h2_fine[1:]
    verified_cost = float(np.trapezoid(err_fine ** 2, t_fine[1:]) + lam * np.trapezoid(u_fine ** 2, t_fine[1:]))
    feasible = bool(np.all(h1_fine <= h_max + 1e-3) and np.all(h2_fine <= h_max + 1e-3))

    return {
        "cost": verified_cost,
        "feasible": feasible,
        "converged": converged,
        "solve_ms": solve_ms,
        "t": t_fine,
        "h1": h1_fine,
        "h2": h2_fine,
        "u": u_fine,
    }


def evaluate_scenario(label: str, params: TankParams, x0: np.ndarray, setpoint: float, faults: list[FaultEvent]):
    h10, h20, _ = steady_state(setpoint, params)
    A, B = get_linearized_matrices(params, h10, h20)
    pi_nom = simc_pi_tuning(A, B, lam=15.0)
    Q, R = bryson_weights(np.array([0.05, 0.05]), np.array([0.0004]))
    lqr_K = design_lqr(A, B, Q, R)["K"]

    # 1. Discrete 5-action oracle
    t0 = time.perf_counter()
    disc = select_action(params, faults, x0, 0.1, 100.0, setpoint, pi_nom, lqr_K, 0.0004, ACTION_MENU)
    disc_ms = (time.perf_counter() - t0) * 1000.0
    disc_action = disc["chosen_action"]
    disc_cost, disc_feas, disc_roll = rollout_cost(
        disc_action, params, faults, x0, 0.1, 100.0, setpoint, pi_nom, lqr_K, 0.0004
    )

    # 2. Continuous NMPC oracle
    nmpc = solve_continuous_nmpc(params, faults, x0, setpoint)

    abs_pen = max(0.0, disc_cost - nmpc["cost"])
    rel_pen = (abs_pen / max(nmpc["cost"], 1e-9)) * 100.0

    return {
        "scenario": label,
        "disc_action": disc_action.name,
        "disc_cost": float(disc_cost),
        "nmpc_cost": float(nmpc["cost"]),
        "abs_penalty": float(abs_pen),
        "rel_penalty_pct": float(rel_pen),
        "disc_feasible": bool(disc_feas),
        "nmpc_feasible": bool(nmpc["feasible"]),
        "disc_ms": float(disc_ms),
        "nmpc_ms": float(nmpc["solve_ms"]),
        "disc_roll": disc_roll,
        "nmpc_traj": nmpc,
    }


def main():
    params = TankParams.from_yaml("configs/system_params.yaml")
    sp = 0.12
    h10, h20, _ = steady_state(sp, params)

    # Part A: 6 Canonical Engineering Scenarios
    canonical = [
        ("No Fault (Step 0.06->0.12)", np.array([0.06, 0.06]), sp, []),
        ("Blockage a1 (40%, ID)", np.array([0.25, 0.09]), sp, [FaultEvent("blockage_a1", 0.0, 0.40, "abrupt")]),
        ("Blockage a1 (60%, Bench)", np.array([0.45, 0.07]), sp, [FaultEvent("blockage_a1", 0.0, 0.60, "abrupt")]),
        ("Blockage a2 (40%, Outlet)", np.array([h10, 0.16]), sp, [FaultEvent("blockage_a2", 0.0, 0.40, "abrupt")]),
        ("Leak Tank 2 (2.5e-5 m2)", np.array([h10, 0.07]), sp, [FaultEvent("leak_tank2", 0.0, 2.5e-5, "abrupt")]),
        ("Pump Degrad (50%)", np.array([0.08, 0.07]), sp, [FaultEvent("pump_degradation", 0.0, 0.50, "abrupt")]),
    ]

    header = (
        f"{'Scenario':<28} {'5-Act Best':<16} {'J_NMPC':>9} {'J_5Act':>9} "
        f"{'DeltaJ':>9} {'Penalty%':>9} {'NMPC(ms)':>9} {'5Act(ms)':>9}"
    )
    print("\n" + "=" * len(header))
    print("PART A: CANONICAL FAULT SCENARIOS (CONTINUOUS NMPC vs 5-ACTION DISCRETE ORACLE)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    canon_results = []
    bench_pair = None
    for lbl, x0, target, flts in canonical:
        r = evaluate_scenario(lbl, params, x0, target, flts)
        canon_results.append({k: v for k, v in r.items() if k not in ("disc_roll", "nmpc_traj")})
        if "60%" in lbl:
            bench_pair = r
        print(
            f"{r['scenario']:<28} {r['disc_action']:<16} {r['nmpc_cost']:>9.5f} {r['disc_cost']:>9.5f} "
            f"{r['abs_penalty']:>9.5f} {r['rel_penalty_pct']:>8.1f}% {r['nmpc_ms']:>9.1f} {r['disc_ms']:>9.1f}"
        )
    print("=" * len(header))

    # Part B: Stratified sample from id_test.jsonl (10) + ood_test.jsonl (10)
    rng = np.random.default_rng(42)
    sample_summary = {}
    for split_name, path in [("id_test", "data/processed/id_test.jsonl"), ("ood_test", "data/processed/ood_test.jsonl")]:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            recs = [json.loads(l) for l in f if l.strip()]
        safe_recs = [r for r in recs if 0.0 <= r["measured_h1"] <= 1.0 and 0.0 <= r["measured_h2"] <= 1.0]
        chosen_idx = rng.choice(len(safe_recs), size=min(10, len(safe_recs)), replace=False)

        abs_pens, rel_pens, nmpc_times, disc_times = [], [], [], []
        for idx in chosen_idx:
            rec = safe_recs[int(idx)]
            x0 = np.array([rec["measured_h1"], rec["measured_h2"]], dtype=float)
            flts = [FaultEvent(rec["fault_kind"], 0.0, float(rec["fault_magnitude"]), rec["fault_onset_type"])] if rec["fault_kind"] != "none" else []
            r = evaluate_scenario(f"{split_name}_{rec['sample_id']}", params, x0, float(rec["setpoint"]), flts)
            if r["nmpc_feasible"] and r["disc_feasible"]:
                abs_pens.append(r["abs_penalty"])
                rel_pens.append(r["rel_penalty_pct"])
                nmpc_times.append(r["nmpc_ms"])
                disc_times.append(r["disc_ms"])

        sample_summary[split_name] = {
            "n_evaluated": len(abs_pens),
            "median_abs_penalty": float(np.median(abs_pens)),
            "mean_abs_penalty": float(np.mean(abs_pens)),
            "median_rel_penalty_pct": float(np.median(rel_pens)),
            "mean_rel_penalty_pct": float(np.mean(rel_pens)),
            "mean_nmpc_ms": float(np.mean(nmpc_times)),
            "mean_5act_ms": float(np.mean(disc_times)),
        }

    print("\nPART B: DATASET SAMPLE SUMMARY (10 ID + 10 OOD INITIALLY SAFE SCENARIOS)")
    for k, v in sample_summary.items():
        print(
            f"  {k:<10} (n={v['n_evaluated']:>2}) | Med DeltaJ={v['median_abs_penalty']:.5f} | "
            f"Med Penalty={v['median_rel_penalty_pct']:.1f}% | Mean Penalty={v['mean_rel_penalty_pct']:.1f}% | "
            f"NMPC={v['mean_nmpc_ms']:.1f} ms vs 5-Act={v['mean_5act_ms']:.1f} ms"
        )

    # Save JSON report
    os.makedirs("reports", exist_ok=True)
    with open("reports/nmpc_calibration_results.json", "w") as f:
        json.dump({"canonical": canon_results, "dataset_sample": sample_summary}, f, indent=2)
    print("\nSaved JSON to reports/nmpc_calibration_results.json")

    # Plot 60% Blockage Benchmark: Continuous NMPC vs 5-Action Discrete Oracle
    if bench_pair is not None:
        h_disc = bench_pair["disc_roll"]["history"]
        nmpc_t = bench_pair["nmpc_traj"]

        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        axes[0].plot(nmpc_t["t"], nmpc_t["h2"], "-", color="tab:blue", linewidth=2, label=f"Continuous NMPC (J={bench_pair['nmpc_cost']:.4f})")
        axes[0].plot(h_disc["t"], h_disc["h2_true"], "--", color="tab:orange", linewidth=2, label=f"5-Action Oracle: {bench_pair['disc_action']} (J={bench_pair['disc_cost']:.4f})")
        axes[0].axhline(sp, color="k", linestyle=":", label=f"Nominal SP ({sp:.2f} m)")
        axes[0].set_ylabel("Tank 2 Level h2 (m)")
        axes[0].set_title("Continuous NMPC vs. 5-Action Discrete Menu (60% Blockage a1)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True)

        axes[1].plot(nmpc_t["t"], nmpc_t["h1"], "-", color="tab:blue", linewidth=2, label="Continuous NMPC h1")
        axes[1].plot(h_disc["t"], h_disc["h1_true"], "--", color="tab:orange", linewidth=2, label="5-Action Oracle h1")
        axes[1].axhline(1.0, color="darkred", linestyle=":", linewidth=2, label="Overflow Limit (1.0 m)")
        axes[1].set_ylabel("Tank 1 Buffer h1 (m)")
        axes[1].legend(fontsize=8)
        axes[1].grid(True)

        axes[2].plot(nmpc_t["t"][1:], nmpc_t["u"] * 1e4, "-", color="tab:blue", linewidth=2, label="Continuous NMPC q_in")
        axes[2].plot(h_disc["t"][1:], np.asarray(h_disc["q_in"]) * 1e4, "--", color="tab:orange", linewidth=2, label="5-Action Oracle q_in")
        axes[2].set_ylabel("Pump Inflow (x10^-4 m3/s)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(fontsize=8)
        axes[2].grid(True)

        plt.tight_layout()
        plt.savefig("reports/nmpc_calibration.png", dpi=150)
        print("Saved plot to reports/nmpc_calibration.png")


if __name__ == "__main__":
    main()
