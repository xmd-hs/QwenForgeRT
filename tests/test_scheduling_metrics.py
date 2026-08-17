import threading

import pytest

from aicraft.admission import FifoAdmissionController
from aicraft.generation import GenerationConfig
from aicraft.server import Handler


class SuccessfulGenerator:
    def generate(self, prompt, config): return "ok"
    def usage(self): return {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def test_queue_and_execution_metrics_are_recorded():
    handler = object.__new__(Handler)
    handler.inference_slots = FifoAdmissionController(1); handler.queue_timeout = 1
    Handler.cancellable_requests = {}
    Handler.waiting_generations = Handler.active_generations = 0
    Handler.queue_wait_seconds_sum = Handler.queue_wait_seconds_max = 0.0
    Handler.queue_wait_seconds_count = 0
    Handler.generation_duration_seconds_sum = 0.0
    Handler.generation_duration_seconds_count = 0
    Handler.prompt_tokens_total = Handler.completion_tokens_total = Handler.tokens_total = 0
    handler._generate(SuccessfulGenerator(), "prompt", GenerationConfig(request_id="metrics"), "model")
    assert Handler.queue_wait_seconds_count == 1
    assert Handler.queue_wait_seconds_sum >= 0
    assert Handler.queue_wait_seconds_max >= 0
    assert Handler.generation_duration_seconds_count == 1
    assert Handler.generation_duration_seconds_sum >= 0
    assert Handler.prompt_tokens_total == 3
    assert Handler.completion_tokens_total == 2
    assert Handler.tokens_total == 5


def test_queue_timeout_is_included_in_wait_metrics():
    handler = object.__new__(Handler)
    handler.inference_slots = FifoAdmissionController(1); handler.queue_timeout = 0.01
    handler.inference_slots.acquire()
    Handler.cancellable_requests = {}; Handler.waiting_generations = Handler.active_generations = 0
    Handler.queue_wait_seconds_sum = Handler.queue_wait_seconds_max = 0.0
    Handler.queue_wait_seconds_count = 0
    Handler.generation_failures = Handler.queue_timeouts = 0
    with pytest.raises(TimeoutError):
        handler._generate(SuccessfulGenerator(), "prompt", GenerationConfig(request_id="timeout-metrics"), "model")
    handler.inference_slots.release()
    assert Handler.queue_wait_seconds_count == 1
    assert Handler.queue_wait_seconds_sum > 0
    assert Handler.queue_timeouts == 1
    assert Handler.generation_failures == 0


def test_invalid_usage_does_not_fail_successful_generation():
    class InvalidUsageGenerator(SuccessfulGenerator):
        def usage(self): return {"prompt_tokens": "invalid"}
    handler = object.__new__(Handler)
    handler.inference_slots = FifoAdmissionController(1); handler.queue_timeout = 1
    Handler.cancellable_requests = {}; Handler.waiting_generations = Handler.active_generations = 0
    Handler.prompt_tokens_total = Handler.completion_tokens_total = Handler.tokens_total = 0
    assert handler._generate(InvalidUsageGenerator(), "prompt", GenerationConfig(request_id="invalid-usage"), "model") == "ok"
    assert Handler.tokens_total == 0
