"""Compatibility launcher for existing Visfly commands."""

import sys


def main():
    args = sys.argv[1:]
    if args and args[0] in {"demo", "mission", "fly", "fetch-map", "benchmark", "inspect"}:
        from visfly.__main__ import main as commands

        return commands(prog="python main.py")
    if any(arg.split("=", 1)[0] in {"--replay", "--replay-imu"} for arg in args):
        from visualization.flight_replay import main as dispatch
    else:
        from simulation.__main__ import main as dispatch
    return dispatch()


if __name__ == "__main__":
    raise SystemExit(main())
