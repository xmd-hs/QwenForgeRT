import threading
import time

import pytest

from aicraft.cuda_generator import GenerationCancelled
from aicraft.generation import GenerationConfig
from aicraft.server import Handler, RequestConflict
from aicraft.admission import FifoAdmissionController


class Generator:
    def generate(self, prompt, config):
        raise AssertionError("cancelled queued request must not execute")

    def cancel(self, request_id):
        return False


def test_queued_request_can_be_cancelled_before_execution():
    handler = object.__new__(Handler)
    handler.generator = Generator()
    handler.registry = None
    handler.inference_slots = FifoAdmissionController(1)
    handler.queue_timeout = 2.0
    Handler.cancellable_requests = {}
    Handler.waiting_generations = Handler.active_generations = 0
    Handler.generation_cancellations = 0
    handler.inference_slots.acquire()
    result = {}

    def run():
        try:
            handler._generate(handler.generator, "prompt", GenerationConfig(request_id="queued"), "qwen")
        except Exception as error:
            result["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    deadline = time.monotonic() + 1
    while "queued" not in Handler.cancellable_requests and time.monotonic() < deadline:
        time.sleep(0.01)
    assert handler._cancel_request("queued", "qwen") is True
    thread.join(timeout=1)
    handler.inference_slots.release()
    assert isinstance(result.get("error"), GenerationCancelled)
    assert Handler.waiting_generations == 0
    assert Handler.active_generations == 0
    assert Handler.generation_cancellations == 1


def test_queue_cancel_respects_model_name():
    handler = object.__new__(Handler)
    handler.registry = None
    handler.generator = Generator()
    event = threading.Event()
    Handler.cancellable_requests = {"request": (event, "model-a", "anonymous")}
    assert handler._cancel_request("request", "model-b") is False
    assert event.is_set() is False


def test_queue_cancel_respects_tenant_boundary():
    handler = object.__new__(Handler)
    handler.registry = None
    handler.generator = Generator()
    handler._tenant = "tenant-b"
    event = threading.Event()
    Handler.cancellable_requests = {"request": (event, "model-a", "tenant-a")}
    assert handler._cancel_request("request", "model-a") is False
    assert event.is_set() is False


def test_duplicate_active_request_id_is_rejected():
    handler = object.__new__(Handler)
    Handler.cancellable_requests = {}
    handler._register_request("duplicate", "model-a")
    with pytest.raises(RequestConflict):
        handler._register_request("duplicate", "model-a")
