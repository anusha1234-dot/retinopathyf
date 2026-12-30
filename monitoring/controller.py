"""
Phase 10: Receives Grafana alert webhooks and decides what the trainer should do.

Standard library only. Endpoints (all but /healthz and /metrics need `Authorization: Bearer $CONTROLLER_TOKEN`):
    POST /alert    Grafana webhook          GET /actions   trainer collects pending actions
    POST /inject   {"name": "chaos_lr_spike" | "restore"}, used by make chaos / make recover
"""

import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The whole decision table: alert name -> action. Alerts not listed here are only recorded.
POLICY = {
    "Validation loss rising": {"name": "reduce_lr", "factor": 0.5},
    "Learning rate too high": {"name": "reduce_lr", "factor": 0.1},
    "Gradient instability": {"name": "stabilise"},
    "Possible overfitting": {"name": "flag_overfitting"},
}
INJECTABLE = {"chaos_lr_spike", "restore"}
MAX_BODY = 1_000_000


class Controller:
    def __init__(self, cooldown=60, expiry=600, clock=time.time):
        self.cooldown, self.expiry, self.clock = cooldown, expiry, clock
        self.pending, self.last, self.decisions = [], {}, {}
        self.lock = threading.Lock()

    def _count(self, alert, decision):
        self.decisions[(alert, decision)] = self.decisions.get((alert, decision), 0) + 1

    def on_alert(self, payload):
        """Handle one webhook. Returns the decisions, for the log."""
        out = []
        with self.lock:
            for alert in payload.get("alerts", []):
                title = alert.get("labels", {}).get("alertname", "unknown")
                action = POLICY.get(title)
                if alert.get("status") != "firing":
                    decision = "resolved"
                elif action is None:
                    decision = "recorded"
                # WHY a cooldown? Grafana repeats an alert until it resolves, and a new LR needs
                # time to show an effect. Without this the LR would collapse to zero in minutes.
                elif self.clock() - self.last.get(action["name"], -1e9) < self.cooldown:
                    decision = "cooldown"
                else:
                    decision = action["name"]
                    self.last[action["name"]] = self.clock()
                    self.pending.append({**action, "reason": title, "created": self.clock()})
                # Only known titles become label values, so outsiders cannot inflate cardinality
                self._count(title if title in POLICY else "other", decision)
                out.append({"alert": title, "decision": decision})
        return out

    def inject(self, name):
        with self.lock:
            self.pending.append({"name": name, "reason": "manual", "created": self.clock()})
            self._count("manual", name)

    def take(self):
        """Hand over pending actions once; drop any that waited too long to still be relevant."""
        with self.lock:
            fresh = [a for a in self.pending if self.clock() - a["created"] < self.expiry]
            self.pending = []
            return fresh

    def metrics(self):
        with self.lock:
            lines = ["# TYPE dr_controller_decisions_total counter"]
            lines += [f'dr_controller_decisions_total{{alert="{a}",decision="{d}"}} {n}'
                      for (a, d), n in sorted(self.decisions.items())]
            lines += ["# TYPE dr_controller_pending_actions gauge",
                      f"dr_controller_pending_actions {len(self.pending)}"]
        return "\n".join(lines) + "\n"


def make_handler(controller, token):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status, body, kind="application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorised(self):
            sent = self.headers.get("Authorization", "")
            if hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
                return True
            self._reply(401, {"error": "unauthorised"})
            return False

        def do_GET(self):
            if self.path == "/healthz":
                self._reply(200, {"status": "ok"})
            elif self.path == "/metrics":
                self._reply(200, controller.metrics(), "text/plain; version=0.0.4")
            elif self.path == "/actions":
                if self._authorised():
                    self._reply(200, {"actions": controller.take()})
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorised():
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > MAX_BODY:
                    return self._reply(413, {"error": "too large"})
                payload = json.loads(self.rfile.read(length))
                if self.path == "/alert":
                    result = controller.on_alert(payload)
                elif self.path == "/inject" and payload.get("name") in INJECTABLE:
                    controller.inject(payload["name"])
                    result = {"queued": payload["name"]}
                else:
                    return self._reply(404, {"error": "unknown path or action"})
            except (ValueError, AttributeError, TypeError):
                return self._reply(400, {"error": "invalid JSON"})
            print(json.dumps({"level": "INFO", "message": "controller decision", "result": result}), flush=True)
            self._reply(200, {"result": result})

        def log_message(self, *args):
            pass  # polling every few seconds would drown out the decisions

    return Handler


if __name__ == "__main__":
    secret = os.environ["CONTROLLER_TOKEN"]
    if len(secret) < 16:
        raise SystemExit("CONTROLLER_TOKEN must be at least 16 characters (run `make up` to create one)")
    server = ThreadingHTTPServer(
        ("0.0.0.0", 8008), make_handler(Controller(int(os.getenv("COOLDOWN_SECONDS", "60"))), secret))
    print(json.dumps({"level": "INFO", "message": "controller listening on 8008"}), flush=True)
    server.serve_forever()
