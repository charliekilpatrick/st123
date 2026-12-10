"""Host resource helpers for parallel stage workers."""

from __future__ import annotations


def available_ram_bytes() -> int:
    """
    Bytes of memory the host can give a new worker pool.

    Reads ``MemAvailable`` from ``/proc/meminfo``. Returns ``0`` when that
    file is missing so callers keep the requested worker count.
    """
    try:
        with open('/proc/meminfo', encoding='ascii') as handle:
            for line in handle:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


def cap_workers(
    requested: int,
    n_jobs: int,
    *,
    bytes_per_worker: int = 3 * 1024 ** 3,
    reserve_bytes: int = 8 * 1024 ** 3,
) -> int:
    """
    Clamp *requested* workers to ``[1, n_jobs]`` and to free RAM.

    Large HST visits load full MEFs and coadds in every worker. Leaving
    *reserve_bytes* for the parent process keeps a busy host from SIGKILL
    during harmonize instead of raising a Python error.
    """
    requested_n = max(1, int(requested))
    jobs = int(n_jobs)
    if jobs <= 0:
        return 1
    n = max(1, min(jobs, requested_n))
    avail = available_ram_bytes()
    if avail <= 0:
        return n
    room = int(avail) - int(reserve_bytes)
    per = max(1, int(bytes_per_worker))
    if room < per:
        return 1
    by_ram = max(1, room // per)
    return max(1, min(n, by_ram))
