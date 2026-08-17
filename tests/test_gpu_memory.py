from unittest.mock import patch

from aicraft.gpu_memory import CudaMemoryProbe


def test_cuda_memory_probe_selects_requested_device():
    class Completed:
        stdout = "0, 1234, 8192\n1, 4567, 16384\n"
    with patch("aicraft.gpu_memory.subprocess.run", return_value=Completed()) as run:
        snapshot = CudaMemoryProbe(device=1).snapshot()
    assert (snapshot.device, snapshot.free_mib, snapshot.total_mib) == (1, 4567, 16384)
    assert run.call_args.args[0][1] == "--query-gpu=index,memory.free,memory.total"


def test_cuda_memory_probe_degrades_when_command_fails():
    with patch("aicraft.gpu_memory.subprocess.run", side_effect=OSError):
        assert CudaMemoryProbe().snapshot() is None


def test_cuda_memory_probe_uses_lowest_free_tensor_parallel_device():
    class Completed:
        stdout = "0, 4000, 8192\n1, 1200, 8192\n2, 6000, 8192\n"
    with patch("aicraft.gpu_memory.subprocess.run", return_value=Completed()):
        snapshot = CudaMemoryProbe((0, 1)).snapshot()
    assert (snapshot.device, snapshot.free_mib) == (1, 1200)


def test_cuda_memory_probe_requires_every_requested_device():
    class Completed:
        stdout = "0, 4000, 8192\n"
    with patch("aicraft.gpu_memory.subprocess.run", return_value=Completed()):
        assert CudaMemoryProbe((0, 1)).snapshot() is None
