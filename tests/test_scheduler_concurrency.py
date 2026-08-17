import threading

from aicraft.scheduler import ContinuousBatchScheduler, Request


def test_concurrent_submissions_keep_unique_requests():
    scheduler = ContinuousBatchScheduler(16)
    threads = [threading.Thread(target=scheduler.submit, args=(Request(f"r{i}", [i], 1),)) for i in range(50)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    seen = []
    while True:
        batch = scheduler.next_batch()
        if not batch: break
        seen.extend(request.request_id for request in batch)
        for request in batch: scheduler.complete(request.request_id, [1])
    assert len(seen) == 50 and len(set(seen)) == 50
    assert scheduler.snapshot() == {"queued":0,"active":0,"completed":50}
