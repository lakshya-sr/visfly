"""Launch and stop independent Visfly commands on each supported platform."""

import logging
import os
import signal
import subprocess
import sys


LOG = logging.getLogger(__name__)
_PROGRESS_LEVELS = {"INFO": logging.INFO, "WARNING": logging.WARNING, "ERROR": logging.ERROR}
_LOG_CHUNK_BYTES = 64 * 1024


class ChildProgress:
    """Relay progress lines while keeping the complete child log on disk."""

    def __init__(self, label, path):
        self.label = label
        self.path = path
        self.offset = 0
        self.failed = False

    def relay(self, *, finished=False):
        if self.failed:
            return
        try:
            with self.path.open("rb") as stream:
                skipped = 0
                if finished:
                    skipped = max(0, stream.seek(0, os.SEEK_END) - self.offset - _LOG_CHUNK_BYTES)
                    self.offset += skipped
                stream.seek(self.offset)
                chunk = stream.read(_LOG_CHUNK_BYTES)
        except OSError as exc:
            LOG.warning("%s | Cannot read progress log %s: %s", self.label, self.path, exc)
            self.failed = True
            return
        complete = len(chunk) if finished else chunk.rfind(b"\n") + 1
        # Retain partial lines for the next poll, except for unbounded lines from a child tool.
        self.offset += complete or (_LOG_CHUNK_BYTES if len(chunk) == _LOG_CHUNK_BYTES else 0)
        messages = chunk[:complete]
        if skipped:
            messages = messages.partition(b"\n")[2]
        for line in messages.decode("utf-8", errors="replace").splitlines():
            level, _, message = line.partition(" ")
            if level in _PROGRESS_LEVELS:
                LOG.log(_PROGRESS_LEVELS[level], "%s | %s", self.label, message)


def launch_command(command, directory, log_path):
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
             else {"start_new_session": True})
    with log_path.open("wb") as log:
        return subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **group)


def request_stop(process):
    if sys.platform == "win32":
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        except OSError:
            kill_tree(process)
    else:
        process.terminate()


def kill_tree(process) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        # Terminate the Python runner and its ArduPlane child together.
        result = subprocess.run(
            ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if result.returncode and process.poll() is None:
            raise OSError(f"Could not stop flight process tree {process.pid} (taskkill exit {result.returncode})")
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
