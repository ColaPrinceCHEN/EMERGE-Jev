"""Retry truncated transfers with the system curl and a loopback-only fixture."""
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock

import pytest


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    import setup_robotwin2
    return setup_robotwin2


DATA = b"1234567890" * 5000
SPEC = dict(bytes=len(DATA), sha256=sha256(DATA).hexdigest())


def test_real_curl_recovers_existing_partial_after_repeated_disconnects(setup, tmp_path):
    offsets = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/resolve":
                self.send_response(302)
                self.send_header("Location", "/archive")
                self.end_headers()
                return
            offset = int(self.headers["Range"].split("=")[1].rstrip("-"))
            offsets.append(offset)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {offset}-{len(DATA)-1}/{len(DATA)}")
            self.send_header("Content-Length", str(len(DATA)-offset))
            self.end_headers()
            self.wfile.write(DATA[offset:offset + 12000])

    target = tmp_path / "demo.zip"
    partial = tmp_path / "demo.zip.partial"
    partial.write_bytes(DATA[:3000])
    stop = Event()
    stop.wait = Mock()
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            setup.download(f"http://127.0.0.1:{server.server_port}/resolve", target, SPEC, stop)
        finally:
            server.shutdown()
            thread.join()
    assert offsets == [3000, 15000, 27000, 39000]
    assert target.read_bytes() == DATA and not partial.exists()
    assert stop.wait.call_count == 3
    # No server is listening now. A verified file must be reusable offline.
    setup.download("http://127.0.0.1:1/unreachable", target, SPEC, stop)


@pytest.mark.parametrize("code,status,attempts", [(22, "404", 1), (22, "429", 3), (28, "000", 3),
                                                   (23, "200", 1), (33, "200", 1)])
def test_stalled_and_permanent_errors_preserve_partial(setup, tmp_path, monkeypatch, code, status, attempts):
    stop = Event()
    stop.wait = Mock()
    monkeypatch.setattr(setup, "STALL_LIMIT", 3)
    run = Mock(return_value=setup.subprocess.CompletedProcess([], code, stdout=status, stderr="failure"))
    monkeypatch.setattr(setup.subprocess, "run", run)
    partial = tmp_path / "demo.zip.partial"
    partial.write_bytes(DATA[:20])
    with pytest.raises(RuntimeError, match="stopped at 20/50000"):
        setup.download("unused", tmp_path / "demo.zip", SPEC, stop)
    assert run.call_count == attempts
    assert partial.read_bytes() == DATA[:20]
    assert not (tmp_path / "demo.zip").exists()


def test_checksum_before_promotion_and_cancellation(setup, tmp_path, monkeypatch):
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected network request"))
    partial = tmp_path / "demo.zip.partial"
    target = tmp_path / "demo.zip"
    partial.write_bytes(b"x" * len(DATA))
    with pytest.raises(ValueError, match="SHA-256"):
        setup.download("unused", target, SPEC, Event())
    assert not target.exists() and partial.exists()
    partial.write_bytes(DATA)
    stop = Event()
    stop.set()
    setup.download("unused", target, SPEC, stop)
    assert not target.exists()
    setup.download("unused", target, SPEC, Event())
    assert target.read_bytes() == DATA
