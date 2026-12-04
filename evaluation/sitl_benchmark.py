"""Run and score repeatable Visfly SITL camera benchmarks."""

import csv
import hashlib
from itertools import product
import json
import logging
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import mkdtemp

from cli_options import ARDUPLANE, CONFIG, IMAGERY_PAIRS, PUNE_MAPS, RASCAL_PROFILE, ROOT, ROUTES
from configuration import finite_number, load_config, read_json_object
from evaluation.sitl_metrics import score_run


LOGGER = logging.getLogger(__name__)
_DELTAS = ("timely_fix_rate_pct", "horizontal_rmse_m", "longest_fix_gap_s", "worker_p95_ms")
_FIELDS = (
    "case", "route", "pairing", "shutter_ms", "source", "vision_method", "result", "stop_reason", "waypoints_reached",
    "waypoints_planned", "minimum_clearance_m", "real_time_factor", "seconds_after_gps_loss", "capture_slots",
    "timely_fixes", "timely_fix_rate_pct", "horizontal_rmse_m", "longest_fix_gap_s", "worker_p95_ms", "busy_skips",
    "missed_deadlines", "invalid", "run_ended", "baseline_run", "baseline_result",
    *(f"delta_{field}" for field in _DELTAS), "run", "log", "error",
)


def _plan(args) -> dict:
    if args.plan is not None:
        if any(value is not None for value in (args.route, args.pairing, args.shutter_ms, args.source, args.config, args.binary)):
            raise ValueError("--plan supplies routes, imagery, shutters, flight source, profile and binary")
        plan = read_json_object(args.plan, "SITL benchmark plan")
        if (plan.keys() != {"version", "profile", "binary", "source", "base_port", "cases"}
                or type(plan["version"]) is not int or plan["version"] != 1
                or not isinstance(plan["profile"], str) or not isinstance(plan["binary"], str)):
            raise ValueError("invalid SITL benchmark plan")
        for name in ("profile", "binary"):
            plan[name] = str((args.plan.resolve().parent / plan[name]).resolve())
    else:
        plan = {
            "version": 1, "profile": str((args.config or RASCAL_PROFILE).resolve()),
            "binary": str((args.binary or ARDUPLANE).resolve()), "source": args.source or "gps", "base_port": 5990,
            "cases": [
                {"route": route, "pairing": pair, "shutter_ms": shutter}
                for route, pair, shutter in product(
                    args.route or ("straight", "left"), args.pairing or ("esri-google", "google-esri"),
                    args.shutter_ms or (0.0, 16.667),
                )
            ],
        }
    if args.base_port is not None:
        plan["base_port"] = args.base_port
    if (plan["source"] not in ("gps", "vision") or type(plan["base_port"]) is not int
            or not 1024 <= plan["base_port"] <= 65530):
        raise ValueError("invalid benchmark flight source or base port")
    if not isinstance(plan["cases"], list) or not plan["cases"]:
        raise ValueError("the benchmark plan requires at least one case")
    seen = set()
    for case in plan["cases"]:
        if (not isinstance(case, dict) or case.keys() != {"route", "pairing", "shutter_ms"}
                or case["route"] not in ROUTES or case["pairing"] not in IMAGERY_PAIRS):
            raise ValueError("invalid benchmark case")
        shutter = finite_number("shutter_ms", case["shutter_ms"])
        key = (case["route"], case["pairing"], shutter)
        if shutter < 0 or key in seen:
            raise ValueError("benchmark cases require non-negative shutter durations and must be unique")
        seen.add(key)
    return plan


def _input_hashes(plan) -> dict:
    profile, binary = Path(plan["profile"]), Path(plan["binary"])
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"ArduPlane executable unavailable at {binary}")
    dataset = load_config(profile).dataset
    if dataset is None:
        raise ValueError("the benchmark requires a camera dataset profile")
    paths = {profile, binary, dataset.camera_config, CONFIG / "sitl_realtime.json", CONFIG / "sitl_plane.parm",
             CONFIG / "sitl_rascal.parm"}
    if plan["source"] == "vision":
        paths.add(CONFIG / "sitl_externalnav.parm")
    for case in plan["cases"]:
        paths.add(CONFIG / f"sitl_route_{case['route']}.json")
        camera, reference = case["pairing"].split("-")
        for provider in (camera, reference):
            paths.update(PUNE_MAPS / provider / name for name in ("map.png", "metadata.json"))
        paths.add(CONFIG / ("satellite_localization.json" if camera == reference else "satellite_gradient.json"))
        if plan["source"] == "vision" and camera == reference:
            paths.add(CONFIG / "sitl_externalnav_velocity.parm")
    digests = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            digests[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _flight_result(summary: dict) -> str:
    if summary["safety_stop"]:
        return "safety_stop"
    if not summary["mission_complete"]:
        return "incomplete"
    if summary["source"] == "vision" and not summary["vision_handoff_ok"]:
        return "handoff_failed"
    return "complete"


def _key(row: dict, shutter: float | None = None) -> tuple:
    return (row["route"], row["pairing"], row["source"], round(row["shutter_ms"] if shutter is None else shutter, 6))


def _baseline_runs(path: Path) -> dict:
    """Accept either an earlier suite or a directory of standalone SITL runs."""
    if (path / "runs").is_dir():
        path = path / "runs"
    guides = [(name, read_json_object(CONFIG / f"sitl_route_{name}.json", "benchmark route")) for name in ROUTES]
    rows = {}
    for run in sorted(path.iterdir()):
        if not (run / "physics.csv").is_file() or not (run / "summary.json").is_file():
            continue
        summary = read_json_object(run / "summary.json", "baseline flight summary")
        imagery = summary.get("imagery", {})
        camera, reference = imagery.get("camera"), imagery.get("reference")
        if not camera or not reference:
            continue
        guidance = read_json_object(run / "guidance.json", "baseline guidance")
        route = next((name for name, guide in guides if guide == guidance), None)
        if route is None:
            continue
        pairing = f"{camera.get('provider')}-{reference.get('provider')}"
        if pairing not in IMAGERY_PAIRS:
            continue
        shutter = summary.get("shutter_exposure_ms", 0.0)
        row = {"route": route, "pairing": pairing, "source": summary["source"], "shutter_ms": shutter,
               "result": _flight_result(summary), "run": str(run.resolve()), **score_run(run, summary)}
        if _key(row) in rows:
            raise ValueError(f"multiple baseline runs match {route}, {pairing}, {shutter:g} ms and {summary['source']}")
        rows[_key(row)] = row
    if not rows:
        raise ValueError(f"no compatible recorded flights found under {path}")
    return rows


def _write_results(suite: Path, rows: list[dict], baseline: dict | None) -> None:
    clean = {_key(row): row for row in rows if row["shutter_ms"] == 0 and row["result"] != "pending"}
    for row in rows:
        reference = baseline.get(_key(row)) if baseline is not None else clean.get(_key(row, 0))
        row["baseline_run"] = reference["run"] if reference is not None and reference is not row else None
        row["baseline_result"] = reference["result"] if row["baseline_run"] else None
        for field in _DELTAS:
            old = reference.get(field) if row["baseline_run"] else None
            new = row.get(field)
            row[f"delta_{field}"] = new - old if old is not None and new is not None else None
    _write_json(suite / "summary.json", {"cases": rows})
    temp = suite / "summary.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, _FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(suite / "summary.csv")


def run(args) -> int:
    plan = _plan(args)
    baseline = _baseline_runs(args.baseline) if args.baseline else None
    inputs = _input_hashes(plan)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suite = Path(mkdtemp(prefix="sitl_benchmark_", dir=args.output_dir.resolve()))
    (suite / "runs").mkdir()
    _write_json(suite / "plan.json", plan)
    _write_json(suite / "inputs.json", {"sha256": inputs, "baseline": str(args.baseline.resolve()) if args.baseline else None})
    rows = []
    for index, case in enumerate(plan["cases"], 1):
        name = f"{index:02d}_{case['route']}_{case['pairing']}"
        rows.append({"case": name, **case, "source": plan["source"], "result": "pending",
                     "run": f"runs/{name}", "log": f"runs/{name}.log"})
    _write_results(suite, rows, baseline)
    LOGGER.info("Benchmark results at %s", suite / "summary.csv")
    for row in rows:
        camera, reference = row["pairing"].split("-")
        directory = suite / row["run"]
        command = [
            sys.executable, "-m", "visfly", "fly", "--config", plan["profile"], "--binary", plan["binary"],
            "--base-port", str(plan["base_port"]), "--route", row["route"], "--imagery", camera,
            "--reference-imagery", reference, "--shutter-ms", str(row["shutter_ms"]), "--source", row["source"],
            "--run-directory", str(directory),
        ]
        if row["source"] == "gps":
            command.append("--measure-vision")
        LOGGER.info("%s · %.3g ms", row["case"], row["shutter_ms"])
        try:
            with (suite / row["log"]).open("x", encoding="utf-8") as log:
                log.write(shlex.join(command) + "\n")
                log.flush()
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                raise RuntimeError(f"flight exited with status {result.returncode}")
            summary = read_json_object(directory / "summary.json", "SITL flight summary")
            row.update(score_run(directory, summary), result=_flight_result(summary))
            LOGGER.info("%s · %d/%d timely vision fixes", row["result"], row["timely_fixes"], row["capture_slots"])
        except KeyboardInterrupt:
            row.update(result="cancelled", error="benchmark interrupted")
            for remaining in rows:
                if remaining["result"] == "pending":
                    remaining["result"] = "not_run"
            _write_results(suite, rows, baseline)
            return 130
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, csv.Error) as exc:
            row.update(result="failed", error=str(exc))
            LOGGER.error("%s; see %s", exc, suite / row["log"])
        _write_results(suite, rows, baseline)
    return int(any(row["result"] != "complete" for row in rows))
