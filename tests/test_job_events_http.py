"""Exercise the actual ASGI/SSE connection with temporary state, without SDKs."""

import importlib.util
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

from pdse.runtime.jobs import JobManager

HAS_HTTP = all(importlib.util.find_spec(name) for name in ("fastapi", "uvicorn", "httpx"))


@unittest.skipUnless(HAS_HTTP, "Install pdse[api] and httpx to test streamed HTTP")
class JobEventsHTTPTests(unittest.TestCase):
    def test_allowed_browser_receives_progress_and_completion_on_one_connection(self):
        import httpx
        import uvicorn
        from pdse.api.app import create_app

        with tempfile.TemporaryDirectory() as temporary, socket.socket() as listener:
            base = Path(temporary)
            manager = JobManager(base / "model.onnx")
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            app = create_app(base, [base], manager=manager)
            server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 3
                while not server.started and time.monotonic() < deadline:
                    threading.Event().wait(0.01)
                self.assertTrue(server.started)
                with httpx.Client(base_url="http://127.0.0.1:{}".format(port), timeout=3, trust_env=False) as client:
                    with client.stream("GET", "/api/v1/jobs/events", headers={"Origin": "http://localhost:3000"}) as response:
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:3000")
                        self.assertIn("text/event-stream", response.headers["content-type"])
                        lines = response.iter_lines()
                        self.assertEqual(next(lines), "retry: 15000")

                        def next_event():
                            for line in lines:
                                if line.startswith("event:"):
                                    return line, next(lines)
                            self.fail("SSE stream ended before the event")

                        manager._publish({"id": "test", "status": "running", "captures_read": 30})
                        event, data = next_event()
                        self.assertEqual(event, "event: job-update")
                        self.assertIn('"captures_read": 30', data)
                        # An open stream must not block ordinary API requests.
                        self.assertEqual(client.get("/api/v1/jobs").status_code, 200)
                        manager._publish({"id": "test", "status": "completed"}, finished=True)
                        self.assertEqual(next_event()[0], "event: jobs-finished")
            finally:
                manager.close()
                server.should_exit = True
                thread.join(3)
            self.assertFalse(thread.is_alive(), "Test server did not shut down")
