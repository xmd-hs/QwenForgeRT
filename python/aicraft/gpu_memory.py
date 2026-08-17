"""CUDA memory inspection without adding a CUDA Python dependency."""

from dataclasses import dataclass
import subprocess


@dataclass(frozen=True)
class CudaMemorySnapshot:
    device: int
    free_mib: float
    total_mib: float


class CudaMemoryProbe:
    """Reads one or more CUDA devices; a group reports its lowest-free device."""

    def __init__(self, device=0, executable="nvidia-smi", timeout_seconds=2.0):
        raw_devices = device if isinstance(device, (tuple, list, set)) else (device,)
        try:
            devices = tuple(int(value) for value in raw_devices)
        except (TypeError, ValueError) as error:
            raise ValueError("CUDA devices must be integers") from error
        if not devices or any(value < 0 for value in devices) or len(set(devices)) != len(devices):
            raise ValueError("CUDA devices must be unique non-negative integers")
        if float(timeout_seconds) <= 0:
            raise ValueError("CUDA memory probe timeout must be positive")
        self.devices = devices
        self.device = devices[0]
        self.executable = executable
        self.timeout_seconds = float(timeout_seconds)

    def snapshot(self):
        try:
            completed = subprocess.run(
                [self.executable, "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
                check=True,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        snapshots = {}
        for line in completed.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 3:
                continue
            try:
                device, free_mib, total_mib = int(fields[0]), float(fields[1]), float(fields[2])
            except ValueError:
                continue
            if device in self.devices and free_mib >= 0 and total_mib > 0:
                snapshots[device] = CudaMemorySnapshot(device, free_mib, total_mib)
        if len(snapshots) != len(self.devices):
            return None
        return min((snapshots[device] for device in self.devices), key=lambda snapshot: snapshot.free_mib)
