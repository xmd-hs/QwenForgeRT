import sys
sys.path.insert(0, "python")
from aicraft.scheduler import Request, ContinuousBatchScheduler

def test_scheduler_lifecycle():
    s = ContinuousBatchScheduler(2)
    s.submit(Request("a", [1, 2], 2)); s.submit(Request("b", [3], 1))
    batch = s.next_batch(); assert len(batch) == 2
    s.complete("a", [9]); assert s.active["a"].state == "queued"
    s.complete("b", [7]); assert s.completed["b"].state == "finished"
    assert [request.request_id for request in s.next_batch()] == ["a"]
    s.complete("a", [8]); assert s.completed["a"].state == "finished"


def test_new_request_joins_next_decode_round():
    s = ContinuousBatchScheduler(2); s.submit(Request("long", [1], 3))
    assert [request.request_id for request in s.next_batch()] == ["long"]
    s.complete("long", [10]); s.submit(Request("late", [2], 1))
    assert [request.request_id for request in s.next_batch()] == ["long", "late"]


def test_cancelled_request_is_skipped_and_reclaimed():
    s = ContinuousBatchScheduler(2); s.submit(Request("a", [1], 2)); s.submit(Request("b", [2], 1))
    assert s.cancel("a").state == "cancelled"
    assert [request.request_id for request in s.next_batch()] == ["b"]
    assert s.snapshot() == {"queued":0,"active":1,"completed":1}
    assert s.cancel("missing") is None
