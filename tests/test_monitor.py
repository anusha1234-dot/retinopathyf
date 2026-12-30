"""Tests for the monitoring + adaptive control loop. No Docker needed."""

import json
import os
import random
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "monitoring"))

import controller as ctl  # noqa: E402
from hybrid_monitor import (  # noqa: E402
    ControllerClient,
    EpochHealth,
    TrainingMonitor,
)
from telemetry import MainProcessMetricExporter, UnseededIds  # noqa: E402

TOKEN = "test-token-1234567890"


def firing(title, status="firing"):
    return {"alerts": [{"status": status, "labels": {"alertname": title}}]}


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture()
def server():
    controller = ctl.Controller(cooldown=60)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ctl.make_handler(controller, TOKEN))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", controller
    httpd.shutdown()


@pytest.fixture()
def setup(tmp_path):
    """A tiny model, its optimizer and a monitor whose telemetry goes nowhere."""
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "best.pt"
    torch.save({"model_state_dict": {k: v.clone() for k, v in model.state_dict().items()}}, path)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    monitor = TrainingMonitor("hybrid", str(path), endpoint="http://127.0.0.1:9")
    monitor.start_stage(optimizer)
    return monitor, model, optimizer


# ---------- warning signs ----------

def test_health_counts_consecutive_epochs():
    h = EpochHealth()
    for train_loss, train_acc, val_loss, val_acc in [(1, .5, 1, .5), (.9, .6, 1.1, .4), (.8, .7, 1.2, .3)]:
        h.update(train_loss, train_acc, val_loss, val_acc)
    assert h.val_loss_rising == 2 and h.overfitting == 2
    h.update(1.6, .7, 1.0, .5)
    assert h.val_loss_rising == 0 and h.overfitting == 0 and h.train_loss_change == pytest.approx(1.0)


def test_gradient_explosion_and_nan_are_detected(setup):
    monitor, model, _ = setup
    params = list(model.parameters())

    def check(size):
        for p in params:
            p.grad = torch.full_like(p, size)
        return monitor.check_gradients(params)

    assert all(check(1.0) for _ in range(15))
    assert max(monitor._ratios) < 2
    assert check(100.0) and max(monitor._ratios) > 10
    assert not check(float("nan"))  # unusable: the caller must skip the weight update


def test_trace_ids_differ_between_runs_with_the_same_seed():
    ids = []
    for _ in range(2):
        random.seed(42)
        ids.append(UnseededIds().generate_trace_id())
    assert ids[0] != ids[1]


def test_forked_dataloader_workers_do_not_send_metrics(monkeypatch):
    sent = []
    monkeypatch.setattr(MainProcessMetricExporter.__bases__[0], "export", lambda self, *a, **k: sent.append(1))
    exporter = MainProcessMetricExporter("http://127.0.0.1:9/v1/metrics")
    exporter.export(None)
    assert len(sent) == 1
    exporter._owner = -1  # pretend we are a forked worker
    exporter.export(None)
    assert len(sent) == 1


# ---------- controller decisions ----------

@pytest.mark.parametrize("title,action", [(t, a["name"]) for t, a in ctl.POLICY.items()])
def test_each_alert_leads_to_its_action(title, action):
    c = ctl.Controller()
    c.on_alert(firing(title))
    assert [a["name"] for a in c.take()] == [action]
    assert c.take() == []  # handed over once only


def test_cooldown_resolved_unknown_and_expired():
    clock = Clock()
    c = ctl.Controller(cooldown=60, expiry=600, clock=clock)
    decide = lambda *a: c.on_alert(firing(*a))[0]["decision"]  # noqa: E731
    assert decide("Validation loss rising") == "reduce_lr"
    assert decide("Validation loss rising") == "cooldown"
    assert decide("Learning rate too high") == "cooldown"  # same action, so never cut twice at once
    assert decide("Gradient instability", "resolved") == "resolved"
    assert decide("Something else") == "recorded"
    clock.now += 61
    assert decide("Validation loss rising") == "reduce_lr"
    clock.now += 601
    assert c.take() == []


def test_every_policy_alert_is_provisioned_in_grafana():
    with open(os.path.join(ROOT, "grafana", "provisioning", "alerting", "rules.json")) as f:
        titles = {r["title"] for r in json.load(f)["groups"][0]["rules"]}
    assert set(ctl.POLICY) <= titles


def test_webhook_needs_the_token(server):
    url, controller = server
    body = json.dumps(firing("Gradient instability")).encode()
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(f"{url}/alert", body, headers))
        assert error.value.code == 401
    assert controller.pending == []
    urllib.request.urlopen(urllib.request.Request(f"{url}/alert", body, {"Authorization": f"Bearer {TOKEN}"}))
    assert [a["name"] for a in ControllerClient(url, TOKEN).poll()] == ["stabilise"]


def test_unreachable_controller_does_not_break_training():
    client = ControllerClient("http://127.0.0.1:9", TOKEN)
    assert client.poll() == [] and not client.reachable


# ---------- what the trainer does ----------

def test_reduce_lr_and_factor_limits(setup):
    monitor, model, opt = setup
    monitor.apply({"name": "reduce_lr", "factor": 0.5}, model, opt)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.005)
    monitor.apply({"name": "reduce_lr", "factor": 50}, model, opt)  # a "reduction" that would raise it
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0045)


def test_stabilise_rolls_back_weights_and_clips(setup):
    monitor, model, opt = setup
    good = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.fill_(float("nan"))
    opt.param_groups[0]["lr"] = 1.0  # after a 100x spike
    monitor.apply({"name": "stabilise"}, model, opt)
    assert torch.equal(model.weight, good)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.005) and monitor.clip_norm == 1.0


def test_overfitting_flag_changes_no_weights_or_lr(setup):
    monitor, model, opt = setup
    before = model.weight.detach().clone()
    monitor.apply({"name": "flag_overfitting"}, model, opt)
    assert torch.equal(model.weight, before) and opt.param_groups[0]["lr"] == 0.01


def test_faults_are_refused_outside_demo_mode(setup):
    monitor, model, opt = setup
    assert not monitor.apply({"name": "chaos_lr_spike"}, model, opt)
    assert not monitor.apply({"name": "delete_everything"}, model, opt)
    assert opt.param_groups[0]["lr"] == 0.01
