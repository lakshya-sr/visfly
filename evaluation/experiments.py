"""Run one-factor camera odometry experiments using the existing stage entry points."""

import argparse
import csv
import json
import logging
import math
import re
import shlex
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp

from configuration import load_config, read_json_object


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
_IMAGE_EFFECTS = {"noise_std_dn", "gaussian_sigma_px", "brightness_range_dn"}
_FACTORS = _IMAGE_EFFECTS | {"camera_resolution_px", "aileron_schedule", "duration_s"}
_SUMMARY_FIELDS = (
    "name", "factor", "value", "result", "expected", "valid", "invalid", "missing", "unmatched",
    "success_rate", "position_rmse_m", "final_error_m", "final_drift_m", "last_valid_time_s",
    "relative_rmse_m", "runtime_mean_ms", "runtime_p95_ms", "max_roll_change_deg", "error",
)


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _variant_settings(simulation: dict, camera: dict, variant: dict) -> tuple[dict, dict]:
    simulation, camera = deepcopy(simulation), deepcopy(camera)
    factor, value = variant["factor"], variant["value"]
    if factor in _IMAGE_EFFECTS:
        simulation["dataset"].setdefault("imperfections", {})[factor] = value
    elif factor == "camera_resolution_px":
        if not isinstance(value, list) or len(value) != 2 or any(type(size) is not int or size <= 0 for size in value):
            raise ValueError("camera_resolution_px must contain a positive integer width and height")
        width, height = value
        if "intrinsic_matrix" in camera:
            x_scale = width / camera["width_px"]
            y_scale = height / camera["height_px"]
            matrix = camera["intrinsic_matrix"]
            matrix[0] = [matrix[0][0] * x_scale, matrix[0][1] * x_scale, (matrix[0][2] + 0.5) * x_scale - 0.5]
            matrix[1] = [0, matrix[1][1] * y_scale, (matrix[1][2] + 0.5) * y_scale - 0.5]
        camera["width_px"], camera["height_px"] = width, height
    elif factor == "aileron_schedule":
        simulation["aircraft"]["aileron_schedule"] = value
    elif factor == "duration_s":
        simulation["duration_s"] = value
    elif factor != "baseline":
        raise ValueError(f"unsupported experiment factor '{factor}'")
    return simulation, camera


def _load_plan(path: Path) -> dict:
    plan = read_json_object(path, "experiment plan")
    if plan.keys() != {"simulation_config", "odometry_config", "dimensions", "relative_step", "variants"}:
        raise ValueError("plan requires simulation_config, odometry_config, dimensions, relative_step and variants")
    for name in ("simulation_config", "odometry_config"):
        if not isinstance(plan[name], str) or not plan[name].strip():
            raise ValueError(f"'{name}' must be a config path")
    if type(plan["dimensions"]) is not int or plan["dimensions"] not in (2, 3):
        raise ValueError("'dimensions' must be 2 or 3")
    if type(plan["relative_step"]) is not int or plan["relative_step"] <= 0:
        raise ValueError("'relative_step' must be a positive integer")
    if not isinstance(plan["variants"], list) or not plan["variants"]:
        raise ValueError("'variants' must be a non-empty array")
    names = {"baseline"}
    for variant in plan["variants"]:
        if not isinstance(variant, dict) or variant.keys() != {"name", "factor", "value"}:
            raise ValueError("each variant requires one name, factor and value")
        name, factor = variant["name"], variant["factor"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name in names:
            raise ValueError(f"invalid or duplicate experiment name {name!r}")
        if not isinstance(factor, str) or factor not in _FACTORS:
            raise ValueError(f"unsupported factor {factor!r} in '{name}'")
        names.add(name)
    return plan


def _output(directory: Path, prefix: str) -> Path:
    outputs = list(directory.glob(f"{prefix}_*"))
    if len(outputs) != 1:
        raise RuntimeError(f"expected one {prefix} output in {directory}, found {len(outputs)}")
    return outputs[0]


def _run(command: list[str], cwd: Path, log) -> None:
    log.write(f"\n$ {shlex.join(command)}\n")
    log.flush()
    result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"{shlex.join(command)} exited {result.returncode}; see {log.name}")


def _max_roll_change(path: Path) -> float:
    with path.open(newline="", encoding="utf-8") as stream:
        truth = csv.DictReader(stream)
        initial = float(next(truth)["roll_rad"])
        return math.degrees(max((abs(math.remainder(float(row["roll_rad"]) - initial, math.tau)) for row in truth), default=0))


def _run_case(suite: Path, case: Path, scenario: dict, plan: dict) -> dict:
    with (case / "run.log").open("x", encoding="utf-8") as log:
        _run([sys.executable, str(ROOT / "main.py"), "--config", "simulation.json"], case, log)
        dataset = _output(case, "run")
        _run([sys.executable, "-m", "localization", "--dataset", str(dataset), "--config", str(case / "odometry.json"),
              "--output-dir", str(case)], ROOT, log)
        odometry = _output(case, "odometry")
        _run([sys.executable, "-m", "evaluation", "--ground-truth", str(dataset / "ground_truth.csv"),
              "--expected-timestamps", str(dataset / "camera.csv"), "--estimates", str(odometry / "estimates.csv"),
              "--dimensions", str(plan["dimensions"]), "--relative-step", str(plan["relative_step"]),
              "--output-dir", str(case)], ROOT, log)
    evaluation = _output(case, "evaluation")
    metrics = read_json_object(evaluation / "summary.json", "evaluation summary")
    capture = read_json_object(dataset / "metadata.json", "dataset metadata")
    estimates = read_json_object(odometry / "metadata.json", "odometry metadata")
    return {
        **scenario,
        "result": "full_tracking" if metrics["success_rate"] == 1.0 else "tracking_loss",
        "expected": metrics["expected_count"],
        **metrics["counts"],
        "success_rate": metrics["success_rate"],
        "position_rmse_m": metrics["position_error"]["rmse_m"],
        "final_error_m": metrics["final_position_error_m"],
        "final_drift_m": metrics["final_position_drift_m"],
        "last_valid_time_s": metrics["last_valid_timestamp_s"],
        "relative_rmse_m": metrics["relative_translation_error"]["rmse_m"],
        "runtime_mean_ms": metrics["runtime_ms"]["mean"],
        "runtime_p95_ms": metrics["runtime_ms"]["p95"],
        "max_roll_change_deg": _max_roll_change(dataset / "ground_truth.csv"),
        "camera_status_counts": capture["camera"]["status_counts"],
        "odometry_status_counts": estimates["status_counts"],
        "artifacts": {"dataset": str(dataset.relative_to(suite)), "odometry": str(odometry.relative_to(suite)),
                      "evaluation": str(evaluation.relative_to(suite))},
    }


def run_baselines(plan_path: Path, output_dir: Path) -> tuple[Path, list[dict]]:
    plan = _load_plan(plan_path)
    source_simulation = plan_path.parent / plan["simulation_config"]
    config = load_config(source_simulation)
    if config.dataset is None or not config.dataset.record_frames:
        raise ValueError("baseline simulation must record lossless camera frames")
    simulation = read_json_object(source_simulation, "baseline simulation")
    camera = read_json_object(config.dataset.camera_config, "baseline camera")
    odometry = read_json_object(plan_path.parent / plan["odometry_config"], "baseline odometry")
    output_dir.mkdir(parents=True, exist_ok=True)
    suite = Path(mkdtemp(prefix="baselines_", dir=output_dir.absolute()))
    inputs = suite / "inputs"
    inputs.mkdir()
    image_name = f"terrain{config.dataset.terrain_image.suffix}"
    shutil.copyfile(config.dataset.terrain_image, inputs / image_name)
    shutil.copyfile(config.dataset.terrain_metadata, inputs / "terrain.json")
    simulation["output_dir"] = "."
    simulation["dataset"].update(terrain_image=image_name, terrain_metadata="terrain.json", camera_config="camera.json")
    _write_json(inputs / "simulation.json", simulation)
    _write_json(inputs / "camera.json", camera)
    _write_json(inputs / "odometry.json", odometry)
    _write_json(suite / "plan.json", {**plan, "simulation_config": "inputs/simulation.json", "odometry_config": "inputs/odometry.json"})
    LOGGER.info("Writing baseline experiments to %s", suite)

    results = []
    baseline = {"name": "baseline", "factor": "baseline", "value": None}
    for variant in (baseline, *plan["variants"]):
        case = suite / variant["name"]
        case.mkdir()
        LOGGER.info("Running %s", variant["name"])
        try:
            case_simulation, case_camera = _variant_settings(simulation, camera, variant)
            case_simulation["dataset"].update(terrain_image=f"../inputs/{image_name}", terrain_metadata="../inputs/terrain.json")
            _write_json(case / "simulation.json", case_simulation)
            _write_json(case / "camera.json", case_camera)
            _write_json(case / "odometry.json", odometry)
            result = _run_case(suite, case, variant, plan)
            LOGGER.info("%s: %d/%d valid", variant["name"], result["valid"], result["expected"])
        except (OSError, RuntimeError, ValueError) as exc:
            result = {**variant, "result": "pipeline_error", "error": str(exc)}
            LOGGER.error("%s: %s", variant["name"], exc)
        _write_json(case / "summary.json", result)
        results.append(result)

    with (suite / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, _SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "value": json.dumps(row["value"], separators=(",", ":"))} for row in results)
    _write_json(suite / "summary.json", {"dimensions": plan["dimensions"], "relative_step": plan["relative_step"], "cases": results})
    return suite, results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one-factor visual odometry baseline experiments.")
    parser.add_argument("--plan", type=Path, required=True, help="experiment plan JSON")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="parent directory for the suite")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        suite, results = run_baselines(args.plan, args.output_dir)
    except (OSError, ValueError) as exc:
        LOGGER.error("Experiment setup failed: %s", exc)
        return 1
    LOGGER.info("Experiment summary at %s", suite / "summary.csv")
    return int(any(row["result"] == "pipeline_error" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
