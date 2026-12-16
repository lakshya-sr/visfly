"""Launch the Visfly dashboard and control program."""

import argparse

from cli_options import add_mission_arguments
from control.server import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mission_arguments(parser)
    return serve(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
