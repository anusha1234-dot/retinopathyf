"""Shared OpenTelemetry setup: metrics, traces and JSON logs for the trainer and the user app."""

import json
import logging
import os
import secrets
import socket
import sys
from contextlib import contextmanager
from datetime import datetime, timezone

from opentelemetry import trace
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

DURATION_BUCKETS = [0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 30, 60]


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


class Telemetry:
    def __init__(self, service, endpoint="http://localhost:4318", labels=None, run_id=None):
        self.labels = labels or {}  # low cardinality only: these become Prometheus labels
        resource = Resource.create({
            "service.name": service,
            # One id per process: two processes sharing counters would look like constant resets
            "service.instance.id": f"{socket.gethostname()}-{os.getpid()}",
            "run.id": run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        })
        self._tracing = TracerProvider(resource=resource, id_generator=UnseededIds())
        self._tracing.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(f"{endpoint}/v1/traces")))
        self.tracer = self._tracing.get_tracer(service)
        self._logging = LoggerProvider(resource=resource)
        self._logging.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter(f"{endpoint}/v1/logs")))
        self._logger = self._logging.get_logger(service)
        reader = PeriodicExportingMetricReader(
            MainProcessMetricExporter(f"{endpoint}/v1/metrics"), export_interval_millis=5000)
        buckets = ExplicitBucketHistogramAggregation(DURATION_BUCKETS)
        self._metering = MeterProvider(
            metric_readers=[reader], resource=resource,
            views=[View(instrument_name="*_duration", aggregation=buckets)])
        self.meter = self._metering.get_meter(service)
        self._gauges = {}
        # Exporters report every failed push at ERROR; one unreachable collector would flood the log
        logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)

    def set(self, name, value, **labels):
        if name not in self._gauges:
            self._gauges[name] = self.meter.create_gauge(name)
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

    def shutdown(self):
        for provider in (self._tracing, self._logging, self._metering):
            provider.shutdown()
