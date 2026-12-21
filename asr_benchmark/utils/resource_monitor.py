"""Memory monitoring of a process tree, and check that the machine is not used by other jobs.

GPU memory is read per process with NVML (the memory of the processes of our tree), which
works on discrete GPUs (A100, H100...) and on unified-memory devices such as the DGX Spark
(GB10), where NVML reports no device-wide memory ("Not Supported") but does report the
memory of each GPU process. On these devices, the GPU allocations are not counted in the
resident memory of the processes, so the RAM and GPU figures do not overlap; both come out
of the same physical memory, though.

RAM is the proportional set size (PSS) of the processes of the tree: pages shared between
them (libraries loaded by the main process and by a vLLM server) count once.

The sampling runs in a separate process, so that it does not compete with the measured
inference for the Python interpreter lock.

GPU processes outside our process tree (a server run in a Docker container, or NVML process
IDs that do not match ours in a container run without --pid=host): when none of the GPU
processes is ours, the GPU processes that appeared since the baseline (taken before loading
the model, on a machine checked to be idle) are counted as ours.
"""

import logging
import multiprocessing
import os
import time

import psutil

logger = logging.getLogger(__name__)

GIB = 1024 ** 3

# Thresholds of an idle machine (see busy_reasons)
DEFAULT_IDLE_THRESHOLDS = dict(max_gpu_memory_gb=1.0, max_gpu_utilization=10.0,
                               max_cpu_utilization=25.0, max_ram_used_gb=16.0)


# --- NVML -------------------------------------------------------------------------------------

def _nvml():
    """The NVML module (py3nvml), initialized, or None if NVML is unavailable."""
    try:
        import py3nvml.py3nvml as nvml
        nvml.nvmlInit()
        return nvml
    except Exception as e:  # no driver, no package, no GPU
        logger.debug(f"NVML unavailable: {e}")
        return None


def gpu_processes(nvml):
    """{pid: used GPU memory in bytes} of the compute processes on all the GPUs (None: not
    reported, as under WSL)."""
    procs = {}
    for i in range(nvml.nvmlDeviceGetCount()):
        handle = nvml.nvmlDeviceGetHandleByIndex(i)
        for p in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
            used = p.usedGpuMemory if isinstance(p.usedGpuMemory, int) else None
            previous = procs.get(p.pid, 0)
            procs[p.pid] = None if used is None or previous is None else previous + used
    return procs


def _sum(values):
    """Sum of the values, None if one of them is unknown."""
    values = list(values)
    return None if any(v is None for v in values) else sum(values)


def device_info(nvml=None):
    """Name, memory and memory kind ("unified" or "dedicated") of each GPU."""
    nvml = nvml or _nvml()
    if nvml is None:
        return []
    devices = []
    for i in range(nvml.nvmlDeviceGetCount()):
        handle = nvml.nvmlDeviceGetHandleByIndex(i)
        name = nvml.nvmlDeviceGetName(handle)
        name = name.decode() if isinstance(name, bytes) else name
        try:
            total = nvml.nvmlDeviceGetMemoryInfo(handle).total
            kind = "dedicated"
        except nvml.NVMLError:
            # Unified memory (e.g. GB10): the GPU uses the system memory
            total = psutil.virtual_memory().total
            kind = "unified"
        devices.append({"name": name, "memory_gb": round(total / GIB, 1), "memory": kind})
    return devices


def _gpu_utilization(nvml):
    """Highest utilization (%) over the GPUs, or None if NVML does not report it."""
    values = []
    for i in range(nvml.nvmlDeviceGetCount()):
        try:
            values.append(nvml.nvmlDeviceGetUtilizationRates(nvml.nvmlDeviceGetHandleByIndex(i)).gpu)
        except nvml.NVMLError:
            pass
    return max(values) if values else None


# --- Is the machine used by other jobs? -------------------------------------------------------

def machine_activity(seconds=5.0, exclude_pids=()):
    """Snapshot of what other jobs use, over *seconds*: GPU processes and their memory, GPU
    utilization, CPU utilization and used RAM. The processes of *exclude_pids* are left out,
    their RAM included (and their GPU memory, part of the RAM with unified memory)."""
    nvml = _nvml()
    exclude = set(exclude_pids)
    gpu_util = []
    start = time.time()
    psutil.cpu_percent(interval=None)
    while True:
        if nvml is not None:
            util = _gpu_utilization(nvml)
            if util is not None:
                gpu_util.append(util)
        if time.time() - start >= seconds:
            break
        time.sleep(0.5)
    cpu = psutil.cpu_percent(interval=None)
    all_procs = gpu_processes(nvml) if nvml else {}
    procs = {pid: mem for pid, mem in all_procs.items() if pid not in exclude}
    vm = psutil.virtual_memory()
    excluded_ram = 0
    if exclude:
        excluded = []
        for pid in exclude:
            try:
                excluded.append(psutil.Process(pid))
            except psutil.NoSuchProcess:
                pass
        excluded_ram = _ram_bytes(excluded)
        if nvml is not None and any(d["memory"] == "unified" for d in device_info(nvml)):
            excluded_ram += sum(mem or 0 for pid, mem in all_procs.items() if pid in exclude)
    return {
        "gpu_processes": {str(pid): None if mem is None else round(mem / GIB, 2) for pid, mem in procs.items()},
        # Unknown memory (not reported): counted as busy as soon as there is a GPU process
        "gpu_memory_gb": round(sum(m if m is not None else float("inf") for m in procs.values()) / GIB, 2),
        "gpu_utilization": round(sum(gpu_util) / len(gpu_util), 1) if gpu_util else None,
        "cpu_utilization": cpu,
        "ram_used_gb": round((vm.total - vm.available - excluded_ram) / GIB, 1),
        "excluded_ram_gb": round(excluded_ram / GIB, 1),
    }


def busy_reasons(activity, max_gpu_memory_gb=1.0, max_gpu_utilization=10.0,
                 max_cpu_utilization=25.0, max_ram_used_gb=16.0):
    """Why the machine is considered busy (empty list: idle). A threshold set to None is not checked."""
    reasons = []
    if max_gpu_memory_gb is not None and activity["gpu_memory_gb"] > max_gpu_memory_gb:
        reasons.append(f"GPU processes use {activity['gpu_memory_gb']} GB "
                       f"(processes and GB: {activity['gpu_processes']})")
    if (max_gpu_utilization is not None and activity["gpu_utilization"] is not None
            and activity["gpu_utilization"] > max_gpu_utilization):
        reasons.append(f"GPU utilization {activity['gpu_utilization']}%")
    if max_cpu_utilization is not None and activity["cpu_utilization"] > max_cpu_utilization:
        reasons.append(f"CPU utilization {activity['cpu_utilization']}%")
    if max_ram_used_gb is not None and activity["ram_used_gb"] > max_ram_used_gb:
        reasons.append(f"{activity['ram_used_gb']} GB of RAM used")
    return reasons


def wait_until_idle(thresholds, wait=False, wait_timeout=None, poll_seconds=60):
    """Return the activity snapshot of an idle machine. If the machine is busy: raise, or with
    *wait*, check again every *poll_seconds* (until *wait_timeout* seconds, None: no limit)."""
    start = time.time()
    while True:
        activity = machine_activity()
        reasons = busy_reasons(activity, **thresholds)
        if not reasons:
            return activity
        message = "The machine is used by other jobs: " + "; ".join(reasons)
        if not wait:
            raise RuntimeError(message + ". Set wait_idle: true in the config to wait for it to be free.")
        if wait_timeout is not None and time.time() - start > wait_timeout:
            raise TimeoutError(message + f" (still after {wait_timeout} s)")
        logger.info(message + f". Checking again in {poll_seconds} s.")
        time.sleep(poll_seconds)


# --- Memory of a process tree -------------------------------------------------------------------

def _tree_pids(root_pid, exclude_pid):
    try:
        root = psutil.Process(root_pid)
        procs = [root] + root.children(recursive=True)
    except psutil.NoSuchProcess:
        return []
    return [p for p in procs if p.pid != exclude_pid]


def _ram_bytes(procs):
    total = 0
    for p in procs:
        try:
            info = p.memory_full_info()
            total += getattr(info, "pss", info.rss)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass
        except psutil.AccessDenied:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
    return total


def _sampler(root_pid, baseline_gpu_pids, interval, commands, results):
    """Process body: sample the tree of *root_pid* until "stop", peaks per phase."""
    nvml = _nvml()
    own = os.getpid()
    phase = None
    peaks = {}
    matching = None  # "pid": NVML process IDs match ours; "new_since_start": they do not
    foreign = set()
    results.send("ready")
    while True:
        while commands.poll():
            command = commands.recv()
            if command[0] == "stop":
                results.send({"peaks": peaks, "gpu_process_matching": matching,
                              "foreign_gpu_processes": sorted(foreign)})
                return
            phase = command[1]
        procs = _tree_pids(root_pid, own)
        pids = {p.pid for p in procs}
        ram = _ram_bytes(procs)
        gpu = None
        if nvml is not None:
            gpu_procs = gpu_processes(nvml)
            ours = {pid: mem for pid, mem in gpu_procs.items() if pid in pids}
            if ours:
                matching = "pid"
                foreign |= {pid for pid in gpu_procs if pid not in pids and pid not in baseline_gpu_pids}
            elif matching != "pid":
                ours = {pid: mem for pid, mem in gpu_procs.items() if pid not in baseline_gpu_pids}
                if ours:
                    matching = "new_since_start"
            gpu = _sum(ours.values())
        if phase is not None:
            peak = peaks.setdefault(phase, {"gpu": 0, "ram": 0, "total": 0})
            peak["ram"] = max(peak["ram"], ram)
            if gpu is None or peak["gpu"] is None:
                peak["gpu"] = peak["total"] = None
            else:
                peak["gpu"] = max(peak["gpu"], gpu)
                peak["total"] = max(peak["total"], ram + gpu)
        time.sleep(interval)


class MemoryMonitor:
    """Peak GPU memory and RAM of this process and its children, per phase.

        monitor = MemoryMonitor().start()
        monitor.phase("load")
        ...
        peaks, matching, foreign = monitor.stop()  # peaks: {"load": {"gpu_gb": ..., "ram_gb": ..., "total_gb": ...}, ...}
    """

    def __init__(self, interval=0.1):
        self.interval = interval
        nvml = _nvml()
        self.baseline_gpu_pids = set(gpu_processes(nvml)) if nvml else set()
        self.available = nvml is not None

    def start(self):
        ctx = multiprocessing.get_context("spawn")
        self._commands, child_commands = ctx.Pipe()
        child_results, self._results = ctx.Pipe()
        self._process = ctx.Process(
            target=_sampler, daemon=True,
            args=(os.getpid(), self.baseline_gpu_pids, self.interval, child_commands, child_results))
        self._process.start()
        if self._results.recv() != "ready":  # sampling from now on
            raise RuntimeError("The memory sampler did not start")
        return self

    def phase(self, name):
        self._commands.send(("phase", name))
        time.sleep(2 * self.interval)  # so that the sampler is in the phase before it starts

    def stop(self):
        time.sleep(2 * self.interval)
        self._commands.send(("stop",))
        result = self._results.recv()
        self._process.join(timeout=10)
        peaks = {
            phase: {"gpu_gb": None if v["gpu"] is None else round(v["gpu"] / GIB, 2),
                    "ram_gb": round(v["ram"] / GIB, 2),
                    # Both at the same time: what a unified-memory device must hold
                    "total_gb": None if v["total"] is None else round(v["total"] / GIB, 2)}
            for phase, v in result["peaks"].items()
        }
        return peaks, result["gpu_process_matching"], result["foreign_gpu_processes"]
