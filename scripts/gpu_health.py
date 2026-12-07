"""Read physical GPU memory and recovery status from NVIDIA's local driver."""

import csv
from dataclasses import dataclass
import subprocess


@dataclass(frozen=True)
class GpuStatus:
    index: int
    uuid: str
    name: str
    free_mib: int | None
    utilization: float | None
    recovery_action: str

    @property
    def unavailable_reason(self):
        if self.recovery_action.strip("[]").casefold() not in {"none", "n/a", "not supported"}:
            return f"NVIDIA recovery action: {self.recovery_action}"
        if self.free_mib is None or self.utilization is None:
            return "NVIDIA memory or utilization reading unavailable"
        return None


def _number(value, convert):
    try:
        return convert(value)
    except ValueError:
        return None


def query_gpus(indices, *, timeout=8):
    fields = "index,uuid,name,memory.free,utilization.gpu"
    command = [
        "nvidia-smi", f"--id={','.join(map(str, indices))}",
        f"--query-gpu={fields},gpu_recovery_action", "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    message = (result.stdout + result.stderr).casefold()
    older_driver = result.returncode and "gpu_recovery_action" in message and "valid field" in message
    if older_driver:
        command[2] = f"--query-gpu={fields}"
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    result.check_returncode()
    statuses = {}
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if older_driver:
            row.append("N/A")
        index, uuid, name, free, utilization, recovery_action = (item.strip() for item in row)
        gpu = GpuStatus(int(index), uuid, name, _number(free, int), _number(utilization, float), recovery_action)
        statuses[gpu.index] = gpu
    if statuses.keys() != set(map(int, indices)):
        raise ValueError("NVIDIA query did not return the requested physical GPU indices")
    return statuses
