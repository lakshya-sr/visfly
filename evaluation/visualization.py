"""Optional plots rendered to files with the Matplotlib Agg backend."""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from evaluation.metrics import EvaluationResult


def save_plots(result: EvaluationResult, directory: Path) -> None:
    rows = [row for row in result.measurements if row.expected_timestamp_s is not None]
    dimensions = result.summary["dimensions"]
    indices = (1, 0) if dimensions == 2 else (1, 0, 2)
    truth = [[row.truth_position_m[index] for row in rows] for index in indices]
    estimated = [[row.estimate.position_m[index] if row.status == "valid" else math.nan for row in rows]
                 for index in indices]

    figure = plt.figure(figsize=(7.5, 5.5), layout="constrained")
    try:
        axis = figure.add_subplot(projection="3d" if dimensions == 3 else None)
        axis.plot(*truth, label="Ground truth", color="tab:blue")
        if result.summary["counts"]["valid"]:
            axis.plot(*estimated, label="Estimates", color="tab:orange", linestyle="--", marker=".", markersize=3)
        if dimensions == 3:
            axis.set_zlabel("Down (m)")
            axis.invert_zaxis()
        else:
            axis.set_aspect("equal", adjustable="datalim")
        axis.set(xlabel="East (m)", ylabel="North (m)", title=f"{dimensions}D trajectory")
        axis.grid(alpha=0.3)
        axis.legend()
        figure.savefig(directory / "trajectory.png", dpi=150)
    finally:
        plt.close(figure)

    failures = [(status, [row.expected_timestamp_s for row in rows if row.status == status])
                for status in ("invalid", "missing") if result.summary["counts"][status]]
    if failures:
        figure, (axis, status_axis) = plt.subplots(
            2, 1, sharex=True, height_ratios=(5, 1), figsize=(8, 4.6), layout="constrained",
        )
    else:
        figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        status_axis = None
    try:
        times = [row.expected_timestamp_s for row in rows]
        errors = [row.position_error_m if row.position_error_m is not None else math.nan for row in rows]
        if result.summary["counts"]["valid"]:
            axis.plot(times, errors, marker=".", markersize=4)
        else:
            axis.text(0.5, 0.5, "No valid matched estimates", ha="center", va="center", transform=axis.transAxes)
        if status_axis is not None:
            for index, (status, flagged) in enumerate(failures):
                color, marker = ("tab:red", "x") if status == "invalid" else ("0.35", "|")
                status_axis.scatter(flagged, [index] * len(flagged), color=color, marker=marker)
            status_axis.set_yticks(range(len(failures)), [status.capitalize() for status, _ in failures])
            status_axis.set_ylim(len(failures) - 0.5, -0.5)
            status_axis.grid(axis="x", alpha=0.3)
            status_axis.set_xlabel("Simulation time (s)")
        else:
            axis.set_xlabel("Simulation time (s)")
        axis.set(ylabel="Position error (m)", title="Position error over time")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.3)
        figure.savefig(directory / "position_error.png", dpi=150)
    finally:
        plt.close(figure)
