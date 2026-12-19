"""Process pool with a hard per-task timeout (kills and replaces a hung worker).

Why: MuPDF can hang inside C code on a malformed PDF; Python-level time budgets are only checked between pages, and
`multiprocessing.Pool.imap` returns results in order, so one hung PDF stalled a whole builder for hours
(job 42970, shard train-000021, 2026-10-31). Here every worker has its own input queue, the parent tracks when each
task started, and a task running longer than `timeout` seconds gets its worker killed and replaced; the task's
result is `on_timeout(item)`. Results are yielded in input order (bounded reorder buffer).

Each worker sends its results through its OWN pipe, discarded together with the worker: killing a worker in the
middle of a send (a PdfResult is far larger than the pipe buffer) can therefore never leave a half-written message
or a held lock in a channel other workers use (code review 2026-10-31). A worker that dies on its own (e.g. a MuPDF
segfault) is detected at once by EOF on its pipe and handled like a timeout.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from multiprocessing.connection import wait
from typing import Any, Callable, Iterable, Iterator


def _loop(fn: Callable, inq, outq, initializer: Callable | None, initargs: tuple) -> None:
    if initializer is not None:
        initializer(*initargs)
    while True:
        job = inq.get()
        if job is None:
            return
        i, item = job
        out = (i, fn(item))
        # outq is this worker's pipe end; a builder started before 2026-10-31 passes a shared mp.Queue instead
        # (its replacement workers import this file), so both are accepted.
        outq.send(out) if hasattr(outq, "send") else outq.put(out)


class TimeoutPool:
    def __init__(self, processes: int, timeout: float, initializer: Callable | None = None, initargs: tuple = ()):
        self.n, self.timeout = processes, timeout
        self.init, self.initargs = initializer, initargs
        self.ctx = mp.get_context("spawn")
        self.workers: list[dict] = []
        self.n_timeouts = 0

    def _spawn(self, fn: Callable) -> dict:
        inq = self.ctx.Queue()
        rx, tx = self.ctx.Pipe(duplex=False)
        p = self.ctx.Process(target=_loop, args=(fn, inq, tx, self.init, self.initargs), daemon=True)
        p.start()
        tx.close()  # only the worker holds the send end, so its death gives EOF here
        return {"proc": p, "inq": inq, "rx": rx, "task": None, "t0": 0.0}

    def _replace(self, k: int, fn: Callable, items: list, results: dict, on_timeout: Callable) -> None:
        w = self.workers[k]
        w["proc"].kill()
        w["proc"].join()
        w["rx"].close()
        if w["task"] is not None:
            results[w["task"]] = on_timeout(items[w["task"]])
            self.n_timeouts += 1
        self.workers[k] = self._spawn(fn)

    def imap(self, fn: Callable, items: Iterable, on_timeout: Callable[[Any], Any]) -> Iterator:
        items = list(items)
        self.workers = [self._spawn(fn) for _ in range(self.n)]
        results: dict[int, Any] = {}
        nxt_submit = nxt_yield = 0
        window = 4 * self.n
        try:
            while nxt_yield < len(items):
                for w in self.workers:   # keep every idle worker busy, within the reorder window
                    if w["task"] is None and nxt_submit < len(items) and nxt_submit < nxt_yield + window:
                        w["inq"].put((nxt_submit, items[nxt_submit]))
                        w["task"], w["t0"] = nxt_submit, time.monotonic()
                        nxt_submit += 1
                busy = {w["rx"]: k for k, w in enumerate(self.workers) if w["task"] is not None}
                for rx in wait(list(busy), timeout=1.0):
                    k = busy[rx]
                    try:
                        i, res = rx.recv()
                    except (EOFError, OSError):  # worker died on its own: same as a timeout
                        self._replace(k, fn, items, results, on_timeout)
                        continue
                    results[i] = res
                    self.workers[k]["task"] = None
                now = time.monotonic()
                for k, w in enumerate(self.workers):
                    if w["task"] is not None and now - w["t0"] > self.timeout:
                        self._replace(k, fn, items, results, on_timeout)
                while nxt_yield in results:
                    yield results.pop(nxt_yield)
                    nxt_yield += 1
        finally:
            for w in self.workers:
                w["inq"].put(None)
            for w in self.workers:
                w["proc"].join(timeout=5)
                if w["proc"].is_alive():
                    w["proc"].kill()
                w["rx"].close()


def _sleep_echo(x: float) -> float:
    """Test helper (must be importable by spawned workers): sleep x seconds, return x; x < 0 kills the worker."""
    if x < 0:
        import os
        os._exit(1)  # simulates a crash inside C code (no Python exception, no result)
    time.sleep(x)
    return x


def _big(mb: int) -> bytes:
    """Test helper: a result far larger than the pipe buffer."""
    return bytes(mb << 20)
