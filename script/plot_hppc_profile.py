from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
data_path = BASE_DIR / "hppc_data.csv"
data = pd.read_csv(data_path)

required_columns = {"time", "voltage", "current", "soc_point"}
missing_columns = required_columns.difference(data.columns)
if missing_columns:
    raise ValueError(f"{data_path} is missing columns: {sorted(missing_columns)}")

target_soc_points = [0.1, 0.3, 0.6, 0.9]
available_soc_points = data["soc_point"].dropna().unique()
missing_soc_points = [
    soc for soc in target_soc_points
    if not np.isclose(available_soc_points, soc, atol=0.01).any()
]
if missing_soc_points:
    raise ValueError(f"Missing requested SOC points in {data_path}: {missing_soc_points}")

fig, axs = plt.subplots(
    len(target_soc_points),
    2,
    figsize=(13, 12),
    sharex="row",
)

for row, soc_point in enumerate(target_soc_points):
    profile = data[np.isclose(data["soc_point"], soc_point)].sort_values("time")
    pulse_rows = profile["current"].abs() > 0.01
    if not pulse_rows.any():
        raise ValueError(f"No current pulse found for SOC {soc_point:.1%}")

    pulse_start = profile.loc[pulse_rows, "time"].iloc[0]
    profile = profile[profile["time"] >= pulse_start]
    time_from_pulse = profile["time"] - pulse_start

    voltage_ax, current_ax = axs[row]
    voltage_ax.plot(
        time_from_pulse,
        profile["voltage"],
        color="tab:blue",
        linewidth=1.6,
    )
    current_ax.plot(
        time_from_pulse,
        profile["current"],
        color="tab:orange",
        linewidth=1.4,
    )

    voltage_ax.set_title(f"SOC {soc_point:.0%} — Voltage")
    current_ax.set_title(f"SOC {soc_point:.0%} — Current")
    voltage_ax.set_ylabel("Voltage (V)")
    current_ax.set_ylabel("Current (A)")
    voltage_ax.grid(True, alpha=0.35)
    current_ax.grid(True, alpha=0.35)
    if row == len(target_soc_points) - 1:
        voltage_ax.set_xlabel("Time from first pulse (s)")
        current_ax.set_xlabel("Time from first pulse (s)")

fig.suptitle("Generated HPPC Current and Voltage Profiles", fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.96))

output_path = BASE_DIR / "hppc_current_voltage_profiles.png"
fig.savefig(output_path, dpi=300)
print(f"Saved current and voltage profiles to: {output_path}")
plt.show()
