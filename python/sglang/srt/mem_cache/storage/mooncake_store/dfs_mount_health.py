"""POSIX DFS mount inspection and one launcher-owned service for all ranks.

Only the service reads procfs. Subscribers exchange control/state messages over
an authenticated loopback socket; they never inspect the filesystem themselves.
No mount/proc records survive an inspection round.
"""

import atexit
import json
import logging
import os
import posixpath
import re
import secrets
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)
PRESENT = "PRESENT"
MISSING = "MISSING"
ERROR = "ERROR"
_FILESYSTEMS = {"parastor", "storage", "kingstorage", "hdcfs", "storage_uni"}
_EXCLUDED = {"dcache", "icache", "param", "pgcache"}
_ESCAPE = re.compile(r"\\([0-7]{3})")
_MAX_MESSAGE = 65536


def mount_check_enabled(disabled: bool = False) -> bool:
    return not disabled and os.environ.get("MOONCAKE_DFS_FS_ADAPTER") == "posix"


def split_dfs_path(root: str) -> tuple[str, ...]:
    if not root or not root.startswith("/"):
        raise ValueError("MOONCAKE_DFS_ROOT_DIR must be a nonempty absolute path")
    root = posixpath.normpath("/" + root.lstrip("/"))
    parts = root.strip("/").split("/") if root != "/" else []
    return tuple("/" + "/".join(parts[:i]) for i in range(1, len(parts) + 1))


@dataclass(frozen=True)
class MountCheckResult:
    status: str
    reason: str


def check_mount_once(
    directories: tuple[str, ...],
    mounts_path: str = "/proc/mounts",
    storage_path: str = "/proc/storage",
) -> MountCheckResult:
    """Inspect fresh inputs, accepting any matching ancestor target mount."""
    try:
        candidates = set()
        with open(mounts_path, encoding="utf-8") as mounts:
            for line in mounts:
                fields = line.split()
                if len(fields) < 6:
                    raise ValueError("Malformed mount record")
                source, point, fs_type = (
                    _ESCAPE.sub(lambda m: chr(int(m[1], 8)), f) for f in fields[:3]
                )
                if point in directories and fs_type in _FILESYSTEMS:
                    candidates.add((source, point, fs_type))
        if not candidates:
            return MountCheckResult(MISSING, "No target ancestor mount in mount table")
        sources = {candidate[0] for candidate in candidates}
        enumeration_failed = False
        try:
            numbers = list(os.scandir(storage_path))
        except FileNotFoundError:
            return MountCheckResult(MISSING, "proc storage directory is missing")
        for number in numbers:
            if not re.fullmatch(r"[0-9]+", number.name):
                continue
            try:
                if not number.is_dir(follow_symlinks=False):
                    continue
                with os.scandir(number.path) as entries:
                    children = list(entries)
            except FileNotFoundError:
                continue
            except OSError as exc:
                enumeration_failed = True
                logger.debug(
                    "DFS mount proc enumeration skipped: %s: %s", number.path, exc
                )
                continue
            for child in children:
                if child.name in _EXCLUDED:
                    continue
                try:
                    if not child.is_dir(follow_symlinks=False):
                        continue
                    sysname_path = os.path.join(child.path, "sysname")
                    with open(sysname_path, encoding="utf-8") as stream:
                        sysname = stream.read().strip()
                    if not sysname:
                        logger.debug(
                            "DFS mount sysname skipped: %s: empty content", sysname_path
                        )
                        continue
                except (OSError, UnicodeError) as exc:
                    logger.debug("DFS mount sysname skipped: %s: %s", child.path, exc)
                    continue
                source = sysname + "_" + child.name
                if source in sources:
                    point, fs_type = next(
                        (p, f) for s, p, f in candidates if s == source
                    )
                    return MountCheckResult(
                        PRESENT,
                        f"mount={point} type={fs_type} source={source} proc={child.path}",
                    )
        if enumeration_failed:
            return MountCheckResult(
                ERROR, "Unable to enumerate all proc storage directories"
            )
        return MountCheckResult(
            MISSING, "No matching proc source evidence (unreadable sysname skipped)"
        )
    except Exception as exc:
        return MountCheckResult(
            ERROR, f"Mount inspection failed: {type(exc).__name__}: {exc}"
        )


def _mount_view() -> str:
    # This stat is on procfs, never on the DFS data path.
    try:
        return str(os.stat("/proc/self/ns/mnt").st_ino)
    except FileNotFoundError:
        return "unavailable"


def _receive(stream: socket.socket) -> dict:
    data = bytearray()
    while b"\n" not in data:
        block = stream.recv(4096)
        if not block:
            raise ConnectionError("Mount service closed the connection")
        data.extend(block)
        if len(data) > _MAX_MESSAGE:
            raise ValueError("Mount service message exceeds size limit")
    return json.loads(data.split(b"\n", 1)[0])


def _send(stream: socket.socket, message: dict) -> None:
    stream.sendall(json.dumps(message).encode() + b"\n")


class MountHealthService:
    """One instance owned by the launcher, not by an individual subscriber.

    The first subscriber supplies the already-resolved shared probe settings.
    Later subscribers must agree, rather than silently using different limits.
    The same thread handles registrations, inspections and state publication.
    """

    def __init__(self):
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(128)
        self._listener.settimeout(0.2)
        self._token = secrets.token_hex(32)
        self.endpoint = json.dumps([self._listener.getsockname()[1], self._token])
        self._view = _mount_view()
        self._stop = threading.Event()
        self._thread = None
        self._config = None
        self._directories = ()
        self._root = ""
        self.mount_present = False
        self._successes = 0
        self._failures = 0
        self._first = True
        self._next_check = 0.0
        self._last_diagnostic = 0.0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="mooncake-dfs-mount-check", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._listener.close()

    def _configure(self, request: dict) -> None:
        if request["view"] != self._view:
            raise ValueError(
                "DFS mount service and subscriber have different mount views"
            )
        root = request["root"]
        directories = split_dfs_path(root)
        config = {
            key: int(request["config"][key])
            for key in ("probe_interval_s", "failure_threshold", "success_threshold")
        }
        if any(value <= 0 for value in config.values()):
            raise ValueError("DFS mount health settings must be positive")
        if self._config is not None:
            if self._directories != directories or config != self._config:
                raise ValueError(
                    "DFS mount subscribers must share a root and health settings"
                )
            return
        self._root = root
        self._directories = directories
        self._config = config
        logger.info(
            "DFS mount service initial state=false root=%s config=%s", root, config
        )
        self._inspect()

    def _inspect(self) -> None:
        try:
            result = check_mount_once(self._directories)
        except Exception as exc:
            result = MountCheckResult(ERROR, f"Unexpected inspection failure: {exc}")
        self._record_result(result)
        self._next_check = time.monotonic() + self._config["probe_interval_s"]

    def _record_result(self, result: MountCheckResult) -> None:
        old = self.mount_present
        first = self._first
        self._first = False
        if result.status == PRESENT:
            self._successes = min(
                self._successes + 1, self._config["success_threshold"]
            )
            self._failures = 0
            if first or self._successes >= self._config["success_threshold"]:
                self.mount_present = True
        else:
            self._successes = 0
            self._failures = min(self._failures + 1, self._config["failure_threshold"])
            if self._failures >= self._config["failure_threshold"]:
                self.mount_present = False
            now = time.monotonic()
            if now - self._last_diagnostic >= 60:
                logger.warning(
                    "DFS mount inspection root=%s result=%s reason=%s",
                    self._root,
                    result.status,
                    result.reason,
                )
                self._last_diagnostic = now
        if old != self.mount_present:
            logger.warning(
                "DFS mount state changed: %s -> %s root=%s result=%s reason=%s "
                "successes=%s failures=%s success_threshold=%s failure_threshold=%s first_success_bypass=%s",
                old,
                self.mount_present,
                self._root,
                result.status,
                result.reason,
                self._successes,
                self._failures,
                self._config["success_threshold"],
                self._config["failure_threshold"],
                first and result.status == PRESENT,
            )

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if self._config is not None and time.monotonic() >= self._next_check:
                    self._inspect()
                try:
                    connection, _ = self._listener.accept()
                except socket.timeout:
                    continue
                with connection:
                    connection.settimeout(0.5)
                    request = _receive(connection)
                    if not secrets.compare_digest(
                        request.get("token", ""), self._token
                    ):
                        continue
                    try:
                        self._configure(request)
                        response = {"present": self.mount_present}
                    except (ValueError, KeyError, TypeError) as exc:
                        response = {"error": str(exc)}
                    _send(connection, response)
            except Exception:
                if not self._stop.is_set():
                    logger.exception("DFS mount service iteration failed")


def start_mount_service(server_args):
    """Called once by the launcher, before rank processes are spawned."""
    if not mount_check_enabled(
        getattr(server_args, "disable_mooncake_dfs_mount_check", False)
    ):
        return None
    if (
        os.environ.get("MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR")
        != "distributed_storage_backend"
    ):
        return None
    if getattr(server_args, "nnodes", 1) != 1:
        raise ValueError(
            "Global DFS mount inspection requires a shared local mount view; multi-node coverage is not configured"
        )
    service = MountHealthService()
    service.start()
    atexit.register(service.close)
    return service


class MountHealthSubscriber:
    """A rank-local IPC subscriber; this thread performs no mount inspection."""

    def __init__(
        self, endpoint: str, root: str, config: dict, on_state: Callable[[bool], None]
    ):
        split_dfs_path(root)
        self._port, self._token = json.loads(endpoint)
        self._request = {
            "token": self._token,
            "view": _mount_view(),
            "root": root,
            "config": config,
        }
        self._on_state = on_state
        self._stop = threading.Event()
        self._thread = None
        self._last_diagnostic = 0.0

    def _fetch(self) -> bool:
        with socket.create_connection(("127.0.0.1", self._port), timeout=1.0) as stream:
            _send(stream, self._request)
            response = _receive(stream)
        if "error" in response:
            raise ValueError(response["error"])
        return response["present"] is True

    def start(self) -> None:
        if self._thread is not None:
            return
        # Registration errors (including mismatched config) must fail startup.
        self._on_state(self._fetch())
        self._thread = threading.Thread(
            target=self._run, name="mooncake-dfs-mount-subscriber", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)

    def _run(self) -> None:
        while not self._stop.wait(0.2):
            try:
                present = self._fetch()
            except Exception:
                present = False
                now = time.monotonic()
                if now - self._last_diagnostic >= 60:
                    logger.warning(
                        "DFS mount service unavailable; closing mount permission",
                        exc_info=True,
                    )
                    self._last_diagnostic = now
            try:
                self._on_state(present)
            except Exception:
                # Retry policy application even when the state did not change.
                logger.exception("DFS mount subscriber policy application failed")


_standalone_lock = threading.Lock()
_standalone_service = None


def standalone_mount_endpoint() -> str:
    """Single-process integrations share a service until process shutdown."""
    global _standalone_service
    with _standalone_lock:
        if _standalone_service is None:
            _standalone_service = MountHealthService()
            _standalone_service.start()
            atexit.register(_standalone_service.close)
        return _standalone_service.endpoint
