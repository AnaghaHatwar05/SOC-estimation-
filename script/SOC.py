import pybamm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator, interp1d
from pathlib import Path

# Resolve project root directory relative to this script's location
BASE_DIR = Path(__file__).resolve().parent.parent

# 1. Inspect your loaded tables first to confirm Chen2020 alignment
ocv_lut = pd.read_csv(BASE_DIR / "ocv_soc_table.csv").sort_values("soc")       # Load & sort OCV vs. SOC lookup table
params_df = pd.read_csv(BASE_DIR / "params_1rc.csv").sort_values("soc")          # Load & sort 1-RC parameters vs. SOC
params_2rc_df = pd.read_csv(BASE_DIR / "params_2rc.csv").sort_values("soc")      # Load & sort 2-RC parameters vs. SOC

# Print loaded tables to console for sanity checking before running simulations
print("--- Loaded OCV Table ---")
print(ocv_lut.to_string(index=False))
print("\n--- Loaded 1-RC Parameters ---")
print(params_df.to_string(index=False))
print("\n--- Loaded 2-RC Parameters ---")
print(params_2rc_df.to_string(index=False))

# Build smooth monotonic interpolation for V_OCV(SOC) and its exact derivative d(OCV)/d(SOC)
ocv_fn = PchipInterpolator(ocv_lut["soc"], ocv_lut["ocv"], extrapolate=True)
docv_fn = ocv_fn.derivative()

# Build linear parameter interpolation functions across SOC for 1-RC and 2-RC models
R0_fn = interp1d(params_df["soc"], params_df["R0"], kind="linear", fill_value="extrapolate")
RTh_fn = interp1d(params_df["soc"], params_df["RTh"], kind="linear", fill_value="extrapolate")
CTh_fn = interp1d(params_df["soc"], params_df["CTh"], kind="linear", fill_value="extrapolate")
R1_fn = interp1d(params_2rc_df["soc"], params_2rc_df["R1"], kind="linear", fill_value="extrapolate")
C1_fn = interp1d(params_2rc_df["soc"], params_2rc_df["C1"], kind="linear", fill_value="extrapolate")
R2_fn = interp1d(params_2rc_df["soc"], params_2rc_df["R2"], kind="linear", fill_value="extrapolate")
C2_fn = interp1d(params_2rc_df["soc"], params_2rc_df["C2"], kind="linear", fill_value="extrapolate")

# 2. Simulate Chen2020 Dynamic Drive Cycle
model = pybamm.lithium_ion.SPM()                 # Single Particle Model (ground-truth electrochemical reference)
param = pybamm.ParameterValues("Chen2020")       # Load Chen2020 lithium-ion cell parameter set
q_nom_ah = param["Nominal cell capacity [A.h]"]  # Extract nominal cell capacity (5.0 Ah)

# Exact 1,369-second UDDS-representative urban driving experiment (in C-rates for Chen2020)
udds_steps = [
    # Initial idle & Micro-trip 1 (0 - 163 s)
    "Rest for 20 seconds",
    "Discharge at 1.2C for 15 seconds",
    "Discharge at 0.5C for 65 seconds",
    "Charge at 0.6C for 18 seconds",
    "Rest for 45 seconds",

    # Micro-trip 2: Major urban arterial segment (163 - 347 s)
    "Discharge at 1.8C for 22 seconds",
    "Discharge at 0.8C for 95 seconds",
    "Discharge at 1.4C for 20 seconds",
    "Charge at 0.8C for 25 seconds",
    "Rest for 22 seconds",

    # Micro-trips 3 & 4: Stop-and-go city blocks (347 - 510 s)
    "Discharge at 1.1C for 14 seconds",
    "Discharge at 0.4C for 45 seconds",
    "Charge at 0.5C for 12 seconds",
    "Rest for 35 seconds",
    "Discharge at 1.3C for 15 seconds",
    "Discharge at 0.5C for 30 seconds",
    "Charge at 0.6C for 12 seconds",

    # Micro-trips 5, 6 & 7: Heavy traffic congestion (510 - 765 s)
    "Rest for 40 seconds",
    "Discharge at 0.9C for 12 seconds",
    "Discharge at 0.3C for 48 seconds",
    "Charge at 0.4C for 10 seconds",
    "Rest for 28 seconds",
    "Discharge at 1.2C for 15 seconds",
    "Discharge at 0.5C for 52 seconds",
    "Charge at 0.6C for 15 seconds",
    "Rest for 35 seconds",

    # Micro-trips 8, 9 & 10: Mid-cycle cruising & stops (765 - 1052 s)
    "Discharge at 1.4C for 18 seconds",
    "Discharge at 0.6C for 72 seconds",
    "Charge at 0.7C for 18 seconds",
    "Rest for 32 seconds",
    "Discharge at 1.0C for 14 seconds",
    "Discharge at 0.4C for 58 seconds",
    "Charge at 0.5C for 14 seconds",
    "Rest for 61 seconds",

    # Micro-trips 11 - 18: Final urban approach & stops (1052 - 1369 s)
    "Discharge at 1.3C for 16 seconds",
    "Discharge at 0.5C for 68 seconds",
    "Charge at 0.6C for 16 seconds",
    "Rest for 25 seconds",
    "Discharge at 1.1C for 14 seconds",
    "Discharge at 0.4C for 62 seconds",
    "Charge at 0.5C for 14 seconds",
    "Rest for 30 seconds",
    "Discharge at 0.9C for 12 seconds",
    "Discharge at 0.3C for 35 seconds",
    "Charge at 0.4C for 10 seconds",
    "Rest for 15 seconds",
] * 2  # Repeat cycle twice (~45.6 min total) for a wider SOC swing

# Solve PyBaMM simulation starting at 80% true SOC
sol = pybamm.Simulation(
    model, experiment=pybamm.Experiment(udds_steps), parameter_values=param
).solve(initial_soc=0.80)

Ts = 1.0                                         # EKF discrete sampling period (1.0 second)
t_raw = sol["Time [s]"].entries                  # Solver time stamps (variable step sizes)
t_grid = np.arange(0, t_raw[-1], Ts)             # Uniform 1-second time grid for EKF

# Interpolate ground-truth voltage, current, and SOC onto the uniform time grid
V_true = np.interp(t_grid, t_raw, sol["Terminal voltage [V]"].entries)
I_true = np.interp(t_grid, t_raw, sol["Current [A]"].entries)
soc_true = 0.80 - (np.interp(t_grid, t_raw, sol["Discharge capacity [A.h]"].entries) / q_nom_ah)

# Simulate noisy sensor readings with a fixed random seed for reproducibility
rng = np.random.default_rng(42)
V_meas = V_true + rng.normal(0, 0.003, size=len(t_grid))  # Add ~3 mV zero-mean voltage noise
I_meas = I_true + rng.normal(0, 0.015, size=len(t_grid))  # Add ~15 mA zero-mean current noise


# 3A. 1-RC EKF (Coulomb counting + voltage correction)
def run_ekf_soc(time, current, voltage, q_nom_ah, soc_guess_init):
    n = len(time)
    soc_est = np.zeros(n)                        # Store estimated SOC at each step
    x = np.array([soc_guess_init, 0.0])          # State vector: [SOC, V_rc]
    soc_est[0] = x[0]

    P = np.diag([2e-2, 1e-4])                    # Initial estimation error covariance
    Q = np.diag([1e-7, 1e-5])                    # Process noise covariance
    R = np.array([[1e-3]])                       # Measurement noise variance on terminal voltage
    q_nom_coulombs = q_nom_ah * 3600.0           # Convert nominal capacity from Ah to Coulombs

    for k in range(1, n):
        dt = time[k] - time[k - 1]               # Time step duration (seconds)
        soc_prev, v_rc_prev = x[0], x[1]         # Unpack previous state estimates

        # Look up 1-RC circuit parameters at previous SOC and clip to safe physical bounds
        R0 = float(np.clip(R0_fn(soc_prev), 1e-4, 1.0))
        RTh = float(np.clip(RTh_fn(soc_prev), 1e-4, 1.0))
        CTh = float(np.clip(CTh_fn(soc_prev), 10.0, 1e5))
        tau = RTh * CTh                          # RC time constant (seconds)
        alpha = np.exp(-dt / tau)                # Discrete exponential decay factor for RC voltage

        # --- Prediction Step ---
        soc_pred = float(np.clip(soc_prev - (dt / q_nom_coulombs) * current[k - 1], 0.01, 0.99))  # Coulomb counting step
        v_rc_pred = alpha * v_rc_prev + RTh * (1.0 - alpha) * current[k - 1]                      # RC voltage step
        x_pred = np.array([soc_pred, v_rc_pred])                                                  # Predicted state vector

        A = np.array([[1.0, 0.0], [0.0, alpha]])  # Linear state transition matrix
        P_pred = A @ P @ A.T + Q                 # Predicted state error covariance

        # --- Correction (Update) Step ---
        V_hat = float(ocv_fn(soc_pred)) - current[k] * R0 - v_rc_pred  # Predicted terminal voltage from 1-RC model
        dOCV = float(np.clip(docv_fn(soc_pred), 0.1, 5.0))               # Partial derivative d(OCV)/d(SOC)
        H = np.array([[dOCV, -1.0]])                                     # Output Jacobian matrix dg/dx (1x2)

        y_err = voltage[k] - V_hat               # Innovation (measured minus predicted voltage)
        S = H @ P_pred @ H.T + R                 # Innovation covariance (1x1 scalar)
        K = (P_pred @ H.T) / S[0, 0]             # Kalman gain vector (2x1)

        x = x_pred + (K.flatten() * y_err)       # Correct state estimate using weighted voltage innovation
        x[0] = float(np.clip(x[0], 0.01, 0.99))  # Keep estimated SOC inside valid [1%, 99%] range
        P = (np.eye(2) - K @ H) @ P_pred         # Update estimation error covariance

        soc_est[k] = x[0]                        # Record updated SOC estimate

    return soc_est


# 3B. 2-RC EKF (Coulomb counting + voltage correction with two RC branches)
def run_2rc_ekf_soc(time, current, voltage, q_nom_ah, soc_guess_init):
    n = len(time)
    soc_est = np.zeros(n)                        # Store 2-RC EKF estimated SOC at each step
    x = np.array([soc_guess_init, 0.0, 0.0])     # State vector: [SOC, V1, V2]
    soc_est[0] = x[0]

    P = np.diag([2e-2, 1e-4, 1e-4])              # Initial covariance for [SOC, V1, V2]
    Q = np.diag([1e-7, 1e-5, 1e-5])              # Process noise covariance for [SOC, V1, V2]
    R = np.array([[1e-3]])                       # Terminal voltage measurement noise variance
    q_nom_coulombs = q_nom_ah * 3600.0           # Convert capacity from Ah to Coulombs

    for k in range(1, n):
        dt = time[k] - time[k - 1]               # Time step duration (seconds)
        soc_prev, v1_prev, v2_prev = x           # Unpack previous SOC and both RC branch voltages

        # Look up both RC branches (R1/C1 and R2/C2) plus series resistance R0 at previous SOC
        R0 = float(np.clip(R0_fn(soc_prev), 1e-4, 1.0))
        R1 = float(np.clip(R1_fn(soc_prev), 1e-4, 1.0))
        C1 = float(np.clip(C1_fn(soc_prev), 10.0, 1e5))
        R2 = float(np.clip(R2_fn(soc_prev), 1e-4, 1.0))
        C2 = float(np.clip(C2_fn(soc_prev), 10.0, 1e5))
        alpha1 = np.exp(-dt / (R1 * C1))         # Decay factor for first RC branch (charge transfer)
        alpha2 = np.exp(-dt / (R2 * C2))         # Decay factor for second RC branch (diffusion)

        # --- Prediction Step ---
        current_prev = current[k - 1]
        soc_pred = float(np.clip(
            soc_prev - (dt / q_nom_coulombs) * current_prev, 0.01, 0.99
        ))                                       # Predict SOC via Coulomb counting
        v1_pred = alpha1 * v1_prev + R1 * (1.0 - alpha1) * current_prev  # Predict first RC branch voltage
        v2_pred = alpha2 * v2_prev + R2 * (1.0 - alpha2) * current_prev  # Predict second RC branch voltage
        x_pred = np.array([soc_pred, v1_pred, v2_pred])                  # Predicted 3-element state vector

        A = np.diag([1.0, alpha1, alpha2])       # Diagonal 3x3 state transition matrix
        P_pred = A @ P @ A.T + Q                 # Propagate state covariance and add process noise

        # --- Correction (Update) Step ---
        V_hat = (
            float(ocv_fn(soc_pred))
            - current[k] * R0
            - v1_pred
            - v2_pred
        )                                        # Predicted terminal voltage subtracting R0, V1, and V2 drops
        dOCV = float(np.clip(docv_fn(soc_pred), 0.1, 5.0))               # Slope of OCV curve at predicted SOC
        H = np.array([[dOCV, -1.0, -1.0]])                               # Output Jacobian matrix dg/dx (1x3)

        y_err = voltage[k] - V_hat               # Voltage innovation (measured minus model-predicted voltage)
        S = H @ P_pred @ H.T + R                 # Innovation covariance scalar (1x1)
        K = (P_pred @ H.T) / S[0, 0]             # Kalman gain vector (3x1)

        x = x_pred + (K.flatten() * y_err)       # Update [SOC, V1, V2] using Kalman gain * voltage error
        x[0] = float(np.clip(x[0], 0.01, 0.99))  # Enforce valid SOC bounds
        P = (np.eye(3) - K @ H) @ P_pred         # Update 3x3 error covariance matrix
        soc_est[k] = x[0]                        # Store updated SOC estimate

    return soc_est


# Run both 1-RC and 2-RC EKFs starting from an intentionally wrong 65% SOC guess (true SOC starts at 80%)
soc_estimated = run_ekf_soc(t_grid, I_meas, V_meas, q_nom_ah, soc_guess_init=0.65)
soc_estimated_2rc = run_2rc_ekf_soc(
    t_grid, I_meas, V_meas, q_nom_ah, soc_guess_init=0.65
)

# Compute percentage SOC estimation errors relative to PyBaMM ground truth
soc_err_pct = (soc_estimated - soc_true) * 100.0
soc_err_2rc_pct = (soc_estimated_2rc - soc_true) * 100.0

# Calculate steady-state RMSE after the first 2 minutes (120 s)
ss_rmse = np.sqrt(np.mean(soc_err_pct[t_grid >= 120]**2))
ss_rmse_2rc = np.sqrt(np.mean(soc_err_2rc_pct[t_grid >= 120]**2))

# Print summary accuracy metrics
print(
    f"\n1-RC Steady-State SOC RMSE (>2 min): {ss_rmse:.3f}% "
    f"| Final Error: {soc_err_pct[-1]:+.3f}%"
)
print(
    f"2-RC Steady-State SOC RMSE (>2 min): {ss_rmse_2rc:.3f}% "
    f"| Final Error: {soc_err_2rc_pct[-1]:+.3f}%"
)

# 4. Plot results across three stacked subplots sharing the time axis (in minutes)
fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# Top subplot: True vs. 1-RC and 2-RC EKF estimated SOC
axs[0].plot(t_grid / 60.0, soc_true * 100.0, "k-", lw=2.2, label="PyBaMM Ground-Truth SOC")
axs[0].plot(t_grid / 60.0, soc_estimated * 100.0, "r--", lw=2.0, label="1-RC EKF Estimated SOC (RMSE: {:.2f}%)".format(ss_rmse))
axs[0].plot(t_grid / 60.0, soc_estimated_2rc * 100.0, "b:", lw=2.0, label="2-RC EKF Estimated SOC (RMSE: {:.2f}%)".format(ss_rmse_2rc))
axs[0].set_ylabel("SOC (%)")
axs[0].set_title(
    f"Chen2020 UDDS EKF SOC Estimation — 1-RC RMSE: {ss_rmse:.2f}%, "
    f"2-RC RMSE: {ss_rmse_2rc:.2f}%"
)
axs[0].grid(True, alpha=0.6)
axs[0].legend()

# Middle subplot: Percentage SOC estimation error for both filters
axs[1].plot(t_grid / 60.0, soc_err_pct, color="tab:purple", lw=1.5, label="1-RC SOC Error")
axs[1].plot(t_grid / 60.0, soc_err_2rc_pct, color="tab:blue", lw=1.5, ls=":", label="2-RC SOC Error")
axs[1].axhline(0, color="black", ls=":", lw=1)     # Reference zero-error line
axs[1].set_ylabel("SOC Error (%)")
axs[1].grid(True, alpha=0.6)
axs[1].legend()

# Bottom subplot: Ground-truth drive cycle current profile over time
axs[2].plot(t_grid / 60.0, I_true, color="tab:green", lw=1.3, label="UDDS Drive Cycle Current")
axs[2].set_ylabel("Current (A)")
axs[2].set_xlabel("Time (minutes)")
axs[2].grid(True, alpha=0.6)
axs[2].legend()

plt.tight_layout()                               # Prevent overlapping labels between subplots
plt.savefig(BASE_DIR / "soc_estimation_verification.png", dpi=300)  # Save high-resolution figure
print(f"Plot saved to: {BASE_DIR / 'soc_estimation_verification.png'}")
plt.show()                                       # Display interactive plot window