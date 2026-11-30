"""Run independent operations concurrently (I/O-bound API calls, scraping, downloads).

Each task runs in a copy of the caller's context, so ContextVars such as the active usage tracker and the
feature label still apply inside worker threads. Workers must not call Streamlit (`st.*`) functions.
"""
from __future__ import annotations

import contextvars
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")


class TaskGroup:
    """Start tasks as soon as their inputs are ready and collect them later (a small dependency-driven pool).

    `submit` returns a Future. With max_workers <= 1 the task runs immediately in the calling thread, so the
    submission order becomes the sequential execution order. Use as a context manager.
    """

    def __init__(self, max_workers: int):
        self._pool = ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else None

    def submit(self, fn: Callable[..., T], *args) -> Future:
        if self._pool is not None:
            return self._pool.submit(contextvars.copy_context().run, fn, *args)
        future: Future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def __enter__(self) -> TaskGroup:
        return self

    def __exit__(self, *exc_info) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)


def run_parallel(tasks: list[Callable[[], T]], max_workers: int) -> list[T]:
    """Run zero-argument callables and return their results in input order.

    With max_workers <= 1 (parallelism off) or a single task, they run sequentially in the calling thread.
    The first exception raised by a task is re-raised; wrap tasks that must not fail the batch.
    """
    if max_workers <= 1 or len(tasks) <= 1:
        return [task() for task in tasks]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futures = [pool.submit(contextvars.copy_context().run, task) for task in tasks]
        return [future.result() for future in futures]
