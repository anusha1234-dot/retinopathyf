"""
Phase 10: Live training monitoring + adaptive control.

    training loop --OTLP--> Collector --> Prometheus / Loki / Tempo --> Grafana --> alert rules
         ^                                                                             |
         +------ reduce LR / stabilise / flag <------ monitoring/controller.py <-------+ webhook

WHY does the trainer *ask* the controller for actions instead of being called by it? The trainer
applies changes only between batches, never in the middle of a weight update, and it checks every
action against its own limits first. If monitoring is down, training simply carries on.
"""

import json
import logging
import os
import secrets
import socket
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone

import torch
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.logs import SeverityNumber
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricExportResult, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.id_generator import IdGenerator
from opentelemetry.trace import Status, StatusCode

SERVICE = "dr-trainer"
MIN_LR = 1e-7
UNSTABLE_GRAD_RATIO = 10.0


class UnseededIds(IdGenerator):
    """Trace ids that ignore random.seed()."""

    # WHY? The default generator uses Python's `random`, which training seeds with 42. Every run
    # would then produce the same trace ids, and logs would link to another run's traces.
    def generate_trace_id(self):
        return secrets.randbits(128) or 1

    def generate_span_id(self):
        return secrets.randbits(64) or 1


class MainProcessMetricExporter(OTLPMetricExporter):
    """Sends metrics from the training process only."""

    # WHY? DataLoader workers are forked copies of this process, and OpenTelemetry restarts its
    # export thread in each copy. They would keep re-sending outdated values next to the real ones.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._owner = os.getpid()

    def export(self, *args, **kwargs):
        if os.getpid() != self._owner:
            return MetricExportResult.SUCCESS
        return super().export(*args, **kwargs)


class EpochHealth:
    """Turns raw epoch results into the warning signs that Grafana alerts on."""

    # WHY count epochs here and not in PromQL? An epoch may take 20 s or 5 min. "Rising for 2
    # epochs" is meaningful at any speed; "rising for 2 minutes" is not.
    def __init__(self):
        self.previous = None
        self.reset()

    def reset(self):
        """Clear warnings after we have acted on them, so the alert can resolve."""
        self.val_loss_rising = 0
        self.overfitting = 0
        self.train_loss_change = 0.0

    def update(self, train_loss, train_acc, val_loss, val_acc):
        if self.previous:
            p_loss, p_acc, p_vloss, p_vacc = self.previous
            self.val_loss_rising = self.val_loss_rising + 1 if val_loss > p_vloss else 0
            self.overfitting = self.overfitting + 1 if train_acc > p_acc and val_acc < p_vacc else 0
            self.train_loss_change = train_loss / p_loss - 1 if p_loss else 0.0
        self.previous = (train_loss, train_acc, val_loss, val_acc)


class ControllerClient:
    """Fetches pending actions. Never raises: a broken controller must not stop training."""

    def __init__(self, url, token):
        self.url, self.token = url.rstrip("/"), token
        self.reachable = False
        self._retry_at = 0.0

    def poll(self):
        if time.monotonic() < self._retry_at:
            return []
        request = urllib.request.Request(f"{self.url}/actions", headers={"Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                actions = json.load(response)["actions"]
            self.reachable = True
            return actions
        except (urllib.error.URLError, OSError, ValueError, KeyError) as error:
            if self.reachable or not self._retry_at:
                print(f"[monitor] controller unavailable ({error}); using ReduceLROnPlateau instead")
            self.reachable = False
            self._retry_at = time.monotonic() + 30
            return []


class TrainingMonitor:
    def __init__(self, model_name, checkpoint, controller=None, allow_chaos=False,
                 endpoint="http://localhost:4318", run_id=None):
        self.labels = {"model": model_name}  # low cardinality only; run_id stays on traces and logs
        self.checkpoint, self.controller, self.allow_chaos = checkpoint, controller, allow_chaos
        self.health = EpochHealth()
        self.clip_norm = float("inf")  # no clipping until a stability response asks for it
        self._norm_average, self._ratios, self._seen = None, deque(maxlen=20), 0
        self.base_lrs = []

        resource = Resource.create({
            "service.name": SERVICE,
            "service.instance.id": socket.gethostname(),
            "run.id": run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        })
        self._tracing = TracerProvider(resource=resource, id_generator=UnseededIds())
        self._tracing.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(f"{endpoint}/v1/traces")))
        self.tracer = self._tracing.get_tracer(SERVICE)
        self._logging = LoggerProvider(resource=resource)
        self._logging.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter(f"{endpoint}/v1/logs")))
        self._logger = self._logging.get_logger(SERVICE)
        reader = PeriodicExportingMetricReader(
            MainProcessMetricExporter(f"{endpoint}/v1/metrics"), export_interval_millis=5000)
        buckets = ExplicitBucketHistogramAggregation([0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 30, 60])
        self._metering = MeterProvider(
            metric_readers=[reader], resource=resource,
            views=[View(instrument_name="dr_batch_duration", aggregation=buckets)])
        meter = self._metering.get_meter(SERVICE)
        self._gauges, self._meter = {}, meter
        self._duration = meter.create_histogram("dr_batch_duration", unit="s")
        self._batches = meter.create_counter("dr_batches")
        self._images = meter.create_counter("dr_images")
        self._applied = meter.create_counter("dr_actions_applied")
        # Exporters report every failed push at ERROR; one unreachable collector would flood the log
        logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)
        self.set("dr_run_active", 1)
        self.set("dr_overfitting_flag", 0)
        self._publish_health()
        if controller:
            controller.poll()  # throw away actions meant for an earlier run

    # ---------- telemetry ----------

    def set(self, name, value, **labels):
        if name not in self._gauges:
            self._gauges[name] = self._meter.create_gauge(name)
        self._gauges[name].set(float(value), {**self.labels, **labels})

    def log(self, message, level="INFO", **fields):
        """Structured JSON log carrying the current trace_id/span_id."""
        context = trace.get_current_span().get_span_context()
        record = {"level": level, "message": message, **self.labels, **fields}
        if context.is_valid:
            record["trace_id"] = trace.format_trace_id(context.trace_id)
            record["span_id"] = trace.format_span_id(context.span_id)
        line = json.dumps(record)
        print(line, file=sys.stderr if level == "ERROR" else sys.stdout, flush=True)
        self._logger.emit(body=line, severity_text=level, severity_number=SeverityNumber[level])

    @contextmanager
    def span(self, name, **attributes):
        with self.tracer.start_as_current_span(name, attributes=attributes) as span:
            yield span

    @contextmanager
    def batch(self, size):
        start = time.perf_counter()
        with self.span("train_batch", batch_size=size):
            yield
            # Recorded inside the span so the histogram gets an exemplar pointing at this trace
            self._duration.record(time.perf_counter() - start, self.labels)
        self._images.add(size, self.labels)

    # ---------- gradients ----------

    def check_gradients(self, parameters):
        """Measure (and, after a stability response, clip) gradients. Returns False if unusable."""
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, self.clip_norm))
        finite = norm == norm and norm != float("inf")
        self._seen += 1
        if finite:
            ratio = norm / self._norm_average if self._norm_average and self._seen > 10 else 1.0
            # Clamp what enters the average so one explosion does not become the new normal
            capped = min(norm, 3 * self._norm_average) if self._norm_average else norm
            self._norm_average = capped if self._norm_average is None else 0.9 * self._norm_average + 0.1 * capped
            self.set("dr_grad_norm", norm)
        else:
            ratio = 1000.0  # NaN/Inf cannot be plotted or compared, so use an obviously bad value
        self._ratios.append(ratio)
        self.set("dr_grad_norm_ratio_max", max(self._ratios))
        stable = finite and ratio < UNSTABLE_GRAD_RATIO
        self._batches.add(1, {**self.labels, "result": "stable" if stable else "unstable"})
        if not stable:
            trace.get_current_span().set_status(Status(StatusCode.ERROR, "unstable gradients"))
            self.log("unstable gradients", "ERROR", grad_norm=str(norm), ratio=round(ratio, 2))
        return finite

    # ---------- epochs ----------

    def start_stage(self, optimizer):
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self._norm_average, self._seen = None, 0  # different layers train now: new normal
        self._ratios.clear()
        self._publish_lr(optimizer)

    def end_epoch(self, stage, epoch, train, val, best_qwk, sensitivity):
        self.health.update(train[0], train[1], val[0], val[1])
        for name, value in (
            ("dr_stage", stage), ("dr_epoch", epoch), ("dr_train_loss", train[0]),
            ("dr_train_accuracy", train[1]), ("dr_val_loss", val[0]), ("dr_val_accuracy", val[1]),
            ("dr_val_qwk", val[2]), ("dr_best_val_qwk", best_qwk),
        ):
            self.set(name, value)
        for grade, value in enumerate(sensitivity):
            self.set("dr_val_sensitivity", value, grade=str(grade))
        self.set("dr_overfitting_flag", 0)
        self._publish_health()
        self.log("epoch finished", stage=stage, epoch=epoch, train_loss=round(train[0], 4),
                 val_loss=round(val[0], 4), val_accuracy=round(val[1], 4), val_qwk=round(val[2], 4))

    def _publish_health(self):
        self.set("dr_val_loss_rising_epochs", self.health.val_loss_rising)
        self.set("dr_overfitting_epochs", self.health.overfitting)
        self.set("dr_train_loss_change_ratio", self.health.train_loss_change)

    def _publish_lr(self, optimizer):
        names = ("heads", "backbone")
        for name, group, base in zip(names, optimizer.param_groups, self.base_lrs):
            self.set("dr_learning_rate", group["lr"], group=name)
            self.set("dr_learning_rate_vs_planned", group["lr"] / base, group=name)

    # ---------- adaptive control ----------

    def control(self, model, optimizer):
        """Fetch pending actions and apply them. Call between batches only."""
        if self.controller:
            for action in self.controller.poll():
                with self.span("apply_action", action=str(action.get("name"))):
                    self.apply(action, model, optimizer)

    def apply(self, action, model, optimizer):
        name, before = action.get("name"), [g["lr"] for g in optimizer.param_groups]
        if name == "reduce_lr":
            # Never trust a number from the network: a "reduction" must really reduce
            factor = min(max(float(action.get("factor", 0.5)), 0.01), 0.9)
            self._set_lr(optimizer, [lr * factor for lr in before])
        elif name == "stabilise":
            # Predefined response: smaller steps, clipped gradients, last good weights
            self._set_lr(optimizer, [min(lr * 0.1, base * 0.5) for lr, base in zip(before, self.base_lrs)])
            self.clip_norm = 1.0
            self._rollback(model, optimizer)
        elif name == "flag_overfitting":
            self.set("dr_overfitting_flag", 1)
        elif name == "restore" and self.allow_chaos:
            self._set_lr(optimizer, self.base_lrs)
            self.clip_norm = float("inf")
            self._rollback(model, optimizer)
        elif name == "chaos_lr_spike" and self.allow_chaos:
            self._set_lr(optimizer, [lr * 100 for lr in before], floor=False)
        else:
            self.log("controller action refused", "WARN", action=str(name))
            return False
        if name != "chaos_lr_spike":
            self.health.reset()
            self._ratios.clear()
            self.set("dr_grad_norm_ratio_max", 1)
            self._publish_health()
        self._publish_lr(optimizer)
        self._applied.add(1, {**self.labels, "action": name})
        self.log("controller action applied", "WARN", action=name, reason=action.get("reason", ""),
                 lr_before=before, lr_after=[g["lr"] for g in optimizer.param_groups])
        return True

    def _set_lr(self, optimizer, values, floor=True):
        for group, lr in zip(optimizer.param_groups, values):
            group["lr"] = max(lr, MIN_LR) if floor else lr

    def _rollback(self, model, optimizer):
        if os.path.exists(self.checkpoint):
            device = next(model.parameters()).device
            state = torch.load(self.checkpoint, map_location=device, weights_only=True)["model_state_dict"]
            model.load_state_dict(state)
            optimizer.state.clear()  # Adam's running averages belong to the bad weights

    def close(self):
        self.set("dr_run_active", 0)
        self.log("training finished")
        for provider in (self._tracing, self._logging, self._metering):
            provider.shutdown()
