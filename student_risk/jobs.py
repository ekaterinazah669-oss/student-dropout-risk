"""Один фоновый поток, очередь результатов и кооперативная отмена без вызовов Tk."""

from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any, Callable

from .data import OperationCancelled, check_cancelled


@dataclass(frozen=True)
class JobEvent:
    kind: str
    payload: Any = None


class JobRunner:
    def __init__(self):
        self._events: Queue = Queue()
        self._cancel = Event()
        self._running = False
        self._thread: Thread | None = None
        self.name = ""

    @property
    def busy(self) -> bool:
        return self._running

    def start(self, name: str, operation: Callable) -> None:
        if self._running:
            raise RuntimeError("Предыдущая операция ещё не завершена.")
        self._cancel = Event()
        self._running = True
        self.name = name
        self._thread = Thread(
            target=self._run, args=(operation,), name="student-risk-job", daemon=True
        )
        try:
            self._thread.start()
        except RuntimeError:
            self._running = False
            raise

    def _run(self, operation) -> None:
        try:
            result = operation(self._cancel, self._progress)
            check_cancelled(self._cancel)
            self._events.put(JobEvent("completed", result))
        except OperationCancelled as error:
            self._events.put(JobEvent("cancelled", str(error)))
        except Exception as error:
            self._events.put(JobEvent("failed", f"{type(error).__name__}: {error}"))

    def _progress(self, message: str) -> None:
        self._events.put(JobEvent("progress", str(message)))

    def cancel(self) -> None:
        if self._running:
            self._cancel.set()

    def poll(self) -> list[JobEvent]:
        result = []
        while True:
            try:
                event = self._events.get_nowait()
            except Empty:
                break
            result.append(event)
            if event.kind in {"completed", "cancelled", "failed"}:
                self._running = False
        return result
