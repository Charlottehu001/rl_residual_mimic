"""Dependency-free newline-delimited JSON transport for the WP1 bridge.

Isaac Lab runs on Python 3.11 while the installed ROS2 Rolling runtime uses
system Python.  Keeping this tiny protocol in the standard library prevents
either process from importing packages from the other environment.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


def encode_message(message: dict[str, Any]) -> bytes:
    """Encode one protocol message as a UTF-8 JSON line."""
    return (json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


@dataclass
class JsonLineDecoder:
    """Incrementally decode complete JSON objects from a TCP byte stream."""

    _buffer: bytearray = field(default_factory=bytearray)

    def feed(self, payload: bytes) -> list[dict[str, Any]]:
        self._buffer.extend(payload)
        messages: list[dict[str, Any]] = []
        while b"\n" in self._buffer:
            line, _, rest = self._buffer.partition(b"\n")
            self._buffer = bytearray(rest)
            if not line.strip():
                continue
            parsed = json.loads(line.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Bridge messages must be JSON objects.")
            messages.append(parsed)
        return messages


class JsonLineServer:
    """One-client non-blocking TCP server used by the Isaac Lab process."""

    def __init__(self, host: str, port: int):
        self._listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listen.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listen.bind((host, port))
        self._listen.listen(1)
        self._listen.setblocking(False)
        self._client: socket.socket | None = None
        self._decoder = JsonLineDecoder()

    @property
    def connected(self) -> bool:
        return self._client is not None

    def poll(self) -> list[dict[str, Any]]:
        """Accept/read all currently available commands without blocking."""
        if self._client is None:
            try:
                self._client, _ = self._listen.accept()
                self._client.setblocking(False)
                self._decoder = JsonLineDecoder()
            except BlockingIOError:
                return []

        messages: list[dict[str, Any]] = []
        while self._client is not None:
            try:
                chunk = self._client.recv(65_536)
            except BlockingIOError:
                break
            except OSError:
                self._drop_client()
                break
            if not chunk:
                self._drop_client()
                break
            messages.extend(self._decoder.feed(chunk))
        return messages

    def send(self, message: dict[str, Any]) -> None:
        """Best-effort state publication; a missed state is preferable to sim stall."""
        if self._client is None:
            return
        try:
            self._client.send(encode_message(message))
        except (BlockingIOError, BrokenPipeError, ConnectionResetError, OSError):
            self._drop_client()

    def _drop_client(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None

    def close(self) -> None:
        self._drop_client()
        self._listen.close()


class JsonLineClient:
    """Non-blocking TCP client used by the ROS2 process."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._socket: socket.socket | None = None
        self._decoder = JsonLineDecoder()

    @property
    def connected(self) -> bool:
        return self._socket is not None

    def connect(self) -> bool:
        if self._socket is not None:
            return True
        try:
            client = socket.create_connection((self.host, self.port), timeout=0.2)
            client.setblocking(False)
        except OSError:
            return False
        self._socket = client
        self._decoder = JsonLineDecoder()
        return True

    def send(self, message: dict[str, Any]) -> bool:
        if self._socket is None:
            return False
        try:
            self._socket.sendall(encode_message(message))
            return True
        except OSError:
            self.close()
            return False

    def poll(self) -> Iterable[dict[str, Any]]:
        if self._socket is None:
            return []
        messages: list[dict[str, Any]] = []
        while self._socket is not None:
            try:
                chunk = self._socket.recv(65_536)
            except BlockingIOError:
                break
            except OSError:
                self.close()
                break
            if not chunk:
                self.close()
                break
            messages.extend(self._decoder.feed(chunk))
        return messages

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
        self._socket = None
