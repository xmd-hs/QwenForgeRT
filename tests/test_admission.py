import threading
import time

from aicraft.admission import FifoAdmissionController


def test_admission_is_fifo():
    controller = FifoAdmissionController(1)
    controller.acquire()
    order = []

    def enter(name):
        assert controller.acquire(timeout=1)
        order.append(name)
        controller.release()

    first = threading.Thread(target=enter, args=("first",)); first.start()
    deadline = time.monotonic() + 1
    while controller.waiting < 1 and time.monotonic() < deadline: time.sleep(0.005)
    second = threading.Thread(target=enter, args=("second",)); second.start()
    while controller.waiting < 2 and time.monotonic() < deadline: time.sleep(0.005)
    controller.release(); first.join(timeout=1); second.join(timeout=1)
    assert order == ["first", "second"]


def test_cancelled_ticket_does_not_block_following_request():
    controller = FifoAdmissionController(1); controller.acquire()
    cancelled = threading.Event(); results = []
    first = threading.Thread(target=lambda: results.append(controller.acquire(cancelled, 1))); first.start()
    deadline = time.monotonic() + 1
    while controller.waiting < 1 and time.monotonic() < deadline: time.sleep(0.005)
    cancelled.set(); first.join(timeout=1)
    controller.release()
    assert results == [False]
    assert controller.acquire(timeout=0.1) is True
    controller.release()


def test_admission_timeout_removes_ticket():
    controller = FifoAdmissionController(1); controller.acquire()
    assert controller.acquire(timeout=0.01) is False
    assert controller.waiting == 0
    controller.release()
