"""Score a waypoint experiment against separately recorded simulator truth."""

import csv
import math
from pathlib import Path


def score_route(dataset: Path, controls: Path, waypoints, target_down_m: float, capture_radius_m: float,
                plot: bool = False) -> dict:
    with (dataset / "ground_truth.csv").open(newline="", encoding="utf-8") as stream:
        truth = {float(row["timestamp_s"]): tuple(float(row[key]) for key in ("north_m", "east_m", "down_m"))
                 for row in csv.DictReader(stream)}
    with controls.open(newline="", encoding="utf-8") as stream:
        commands = list(csv.DictReader(stream))
    captures = {int(row["reached_waypoint"]): float(row["timestamp_s"]) for row in commands if row["reached_waypoint"]}
    scores = [
        {
            "waypoint": index,
            "capture_time_s": captures.get(index),
            "true_distance_at_capture_m": math.dist(point, truth[captures[index]][:2]) if index in captures else None,
            "minimum_true_distance_m": min(math.dist(point, position[:2]) for position in truth.values()),
        }
        for index, point in enumerate(waypoints)
    ]
    position_errors = []
    for row in commands:
        if row["north_m"]:
            estimated = tuple(float(row[key]) for key in ("north_m", "east_m", "down_m"))
            position_errors.append(math.dist(estimated, truth[float(row["timestamp_s"])]))
    if plot:
        _plot_route(dataset / "route.png", truth.values(), commands, waypoints, capture_radius_m)
    return {
        "completed_in_estimator": len(captures) == len(waypoints),
        "waypoints": scores,
        "truth_visited_waypoints": sum(score["minimum_true_distance_m"] <= capture_radius_m for score in scores),
        "truth_confirmed_captures": sum(
            score["true_distance_at_capture_m"] is not None and score["true_distance_at_capture_m"] <= capture_radius_m
            for score in scores
        ),
        "max_abs_height_error_m": max(abs(position[2] - target_down_m) for position in truth.values()),
        "navigation_position_rmse_m": (math.sqrt(sum(error**2 for error in position_errors) / len(position_errors))
                                      if position_errors else None),
    }


def _plot_route(path: Path, truth, commands: list[dict], waypoints, capture_radius_m: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle

    figure, axes = plt.subplots(figsize=(7, 7), layout="constrained")
    try:
        north, east, _ = zip(*truth)
        axes.plot(east, north, color="0.35", linewidth=3, label="JSBSim ground truth")
        estimates = [(float(row["east_m"]), float(row["north_m"])) for row in commands if row["north_m"]]
        if estimates:
            axes.plot(*zip(*estimates), color="#2f7abd", linestyle="--", label="Camera–IMU estimate")
        for i, (n, e) in enumerate(waypoints, 1):
            axes.add_patch(Circle((e, n), capture_radius_m, edgecolor="#9a5a1d", facecolor="none"))
            axes.annotate(str(i), (e, n), ha="center", va="center", color="#9a5a1d")
        axes.set(xlabel="East (m)", ylabel="North (m)", aspect="equal", title="Closed-loop waypoint simulation")
        axes.grid(alpha=0.25)
        axes.legend()
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)
