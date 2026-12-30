"""Wait for every service, then (with --telemetry) prove real data arrived in each backend."""

import json
import sys
import time
import urllib.parse
import urllib.request

READY = {
    "Prometheus": "http://localhost:9090/-/ready",
    "Loki": "http://localhost:3100/ready",
    "Tempo": "http://localhost:3200/ready",
    "Controller": "http://localhost:8008/healthz",
    "Grafana": "http://localhost:3000/api/health",
    "Collector": "http://localhost:4318/",  # any HTTP answer means the receiver is listening
}


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.read().decode()


def wait_ready(name, url, seconds=120):
    deadline = time.time() + seconds
    while True:
        try:
            get(url)
            return
        except urllib.error.HTTPError as error:
            if name == "Collector" and error.code < 500:
                return
            reason = error
        except OSError as error:
            reason = error
        if time.time() > deadline:
            sys.exit(f"[!] {name} is not ready: {reason}. Try: docker compose logs {name.lower()}")
        time.sleep(2)


def check_telemetry():
    quote = urllib.parse.quote
    now = int(time.time())
    checks = {
        "Prometheus metrics": lambda: json.loads(get(
            "http://localhost:9090/api/v1/query?query=" + quote("last_over_time(dr_val_loss[1h])")))["data"]["result"],
        "Prometheus exemplars": lambda: json.loads(get(
            f"http://localhost:9090/api/v1/query_exemplars?query=dr_batch_duration_seconds_bucket&start={now - 3600}&end={now}"))["data"],
        "Loki logs": lambda: json.loads(get(
            "http://localhost:3100/loki/api/v1/query_range?since=1h&query=" + quote('{service_name="dr-trainer"} | trace_id != ""')))["data"]["result"],
        "Tempo traces": lambda: json.loads(get(
            f"http://localhost:3200/api/search?start={now - 3600}&end={now}&q=" + quote('{name="epoch"}')))["traces"],
    }
    failed = False
    for name, fetch in checks.items():
        count = len(fetch() or [])
        failed |= count == 0
        print(f"{'[OK]' if count else '[!] '} {name}: {count} result(s)")
    if failed:
        sys.exit("Some backends are empty. Is a training run active? (make load)")


if __name__ == "__main__":
    for service, address in READY.items():
        wait_ready(service, address)
        print(f"[OK] {service}")
    if "--telemetry" in sys.argv:
        check_telemetry()
