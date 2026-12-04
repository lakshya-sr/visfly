"""Cross-check SITL behavior against ArduPlane telemetry and onboard logs."""

import csv
import json
import math
from collections import Counter
from statistics import fmean


# ArduPlane 4.7.3's AP_Logger event for selecting EKF3 source set 2.
_EKF3_SECONDARY_SOURCE_EVENT = 86
_CLOCK_TOLERANCE_MS = 0.001


def timing_statistics(samples) -> dict:
    samples = sorted(samples)
    if not samples:
        return {"count": 0, "mean_ms": None, "p95_ms": None, "max_ms": None}
    return {"count": len(samples), "mean_ms": fmean(samples),
            "p95_ms": samples[math.ceil(0.95 * len(samples)) - 1], "max_ms": samples[-1]}


def vision_timing(path, delay_ms) -> tuple[dict, set[int]]:
    """Validate the capture-to-delivery contract and retain the published capture IDs."""
    ticks = set()
    published = set()
    counts = Counter()
    stages = {name: [] for name in ("worker", "matcher", "collection_age", "delivery_age",
                                   "worker_queue", "render", "preview", "position_prior_age", "attitude_prior_age")}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            tick = int(row["tick"])
            capture = float(row["timestamp_s"])
            if tick in ticks or tick < 0 or not math.isfinite(capture) or capture < 0:
                raise ValueError(f"invalid or duplicate camera capture on tick {tick}")
            ticks.add(tick)
            disposition = row["disposition"]
            counts[disposition] += 1

            def number(name):
                raw = row.get(name)
                value = float(raw) if raw else None
                if value is not None and (not math.isfinite(value) or value < 0):
                    raise ValueError(f"invalid {name} on camera tick {tick}")
                return value

            available = number("available_s")
            sent = number("published_s")
            worker = number("worker_latency_ms")
            capture_us = round(capture * 1e6)
            is_published = disposition == "published"
            if is_published != (sent is not None) or row["sent"] != str(is_published):
                raise ValueError(f"inconsistent camera publication on tick {tick}")
            if available is not None:
                if available < capture:
                    raise ValueError(f"camera result collected before capture on tick {tick}")
                stages["collection_age"].append((available - capture) * 1000)
            if disposition in {"published", "measured"}:
                if (delay_ms is None or row["status"] != "valid" or worker is None or available is None
                        or max(worker, (available - capture) * 1000) > delay_ms + _CLOCK_TOLERANCE_MS):
                    raise ValueError(f"timely camera result violates the deadline on tick {tick}")
            if is_published:
                age_ms = (sent - capture) * 1000
                if sent < available or abs(age_ms - delay_ms) > _CLOCK_TOLERANCE_MS or capture_us in published:
                    raise ValueError(f"camera estimate published at the wrong age on tick {tick}")
                stages["delivery_age"].append(age_ms)
                published.add(capture_us)
            for name, column in (
                ("worker", "worker_latency_ms"), ("matcher", "processing_ms"), ("worker_queue", "worker_queue_ms"),
                ("render", "render_ms"), ("preview", "preview_ms"), ("position_prior_age", "position_prior_age_ms"),
                ("attitude_prior_age", "attitude_prior_age_ms"),
            ):
                value = number(column)
                if value is not None:
                    stages[name].append(value)
    return {"capture_count": len(ticks), "dispositions": dict(counts),
            **{name: timing_statistics(values) for name, values in stages.items()}}, published


def audit(output, mavutil, gps_disable_s, vision_delay_ms=None) -> dict:
    timing, published = vision_timing(output / "vision.csv", vision_delay_ms)
    first_gps_loss = None
    with (output / "mavlink.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if (gps_disable_s is not None and record["simulation_s"] >= gps_disable_s
                    and record["mavpackettype"] == "GPS_RAW_INT" and record["fix_type"] < 3):
                first_gps_loss = record["simulation_s"]
                break

    guided_after_loss = 0
    peak_bank_deg = 0.0
    min_altitude = None
    end = 0.0
    with (output / "physics.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            end = float(row["timestamp_s"])
            if row["guided"] != "True":
                continue
            height = float(row["altitude_m"])
            min_altitude = height if min_altitude is None else min(min_altitude, height)
            peak_bank_deg = max(peak_bank_deg, abs(math.degrees(float(row["roll_rad"]))))
            guided_after_loss += first_gps_loss is not None and end >= first_gps_loss

    source_event = False
    accepted = accepted_after_loss = 0
    residual_ms = []
    logged = set()
    unmatched = 0
    for path in sorted((output / "logs").glob("*.BIN")):
        with_data = mavutil.mavlink_connection(str(path))
        try:
            while (record := with_data.recv_match(type=["EV", "VISP"])) is not None:
                if record.get_type() == "EV":
                    source_event |= record.Id == _EKF3_SECONDARY_SOURCE_EVENT
                else:
                    if record.RTimeUS in published:
                        logged.add(record.RTimeUS)
                    else:
                        unmatched += 1
                    if not record.Ign:
                        accepted += 1
                        accepted_after_loss += first_gps_loss is not None and record.RTimeUS >= round(first_gps_loss * 1e6)
                        if vision_delay_ms is not None:
                            # The onboard clock corrects transport first. EKF3 subtracts the sensor delay separately.
                            residual_ms.append(record.CTimeMS - vision_delay_ms - record.RTimeUS / 1000)
        finally:
            with_data.close()

    return {
        "gps_loss_observed_s": first_gps_loss,
        "seconds_after_gps_loss": end - first_gps_loss if first_gps_loss is not None else None,
        "guided_control_steps_after_gps_loss": guided_after_loss,
        "onboard_secondary_source_event": source_event,
        "onboard_vision_poses_accepted": accepted,
        "onboard_vision_poses_accepted_after_gps_loss": accepted_after_loss,
        "onboard_vision_mean_capture_time_residual_ms": fmean(residual_ms) if residual_ms else None,
        "vision_timing": {
            **timing, "onboard_logged_captures": len(logged),
            "published_without_onboard_log": len(published - logged), "onboard_unmatched_records": unmatched,
            "onboard_absolute_capture_time_residual": timing_statistics(abs(value) for value in residual_ms),
        },
        "guided_peak_absolute_bank_deg": peak_bank_deg,
        "guided_min_altitude_msl_m": min_altitude,
    }
