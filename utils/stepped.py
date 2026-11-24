"""Run a function on a worker thread that is only ever active while its caller waits, so it behaves like a coroutine.

The engine uses this to pause a prefill forward pass every few layers: the pause hands control back to the event loop (which decodes the
running streams and serves HTTP/SSE), and `resume` continues the pass. Exactly one of the two threads runs at any time, so no locking of the
engine's structures is needed; the cost is two thread hand-offs per pause (tens of microseconds).
"""
import threading


class _Abort(BaseException):
    """Raised inside the worker at a pause when the caller abandons the call."""


class SteppedCall:
    def __init__(self, function):
        self.function = function
        self.error = None
        self.result = None
        self.done = False
        self._worker_may_run = threading.Event()
        self._caller_may_run = threading.Event()
        self._abort = False
        self._thread = threading.Thread(target=self._main, daemon=True, name="stepped-call")

    def _main(self):
        self._worker_may_run.wait()
        self._worker_may_run.clear()
        try:
            self.result = self.function(self.pause)
        except _Abort:
            pass
        except BaseException as error:  # handed to the caller
            self.error = error
        self.done = True
        self._caller_may_run.set()

    def pause(self, *_):
        """Called by the function: give control back to the caller until it resumes."""
        self._caller_may_run.set()
        self._worker_may_run.wait()
        self._worker_may_run.clear()
        if self._abort:
            raise _Abort()

    def _run_until_pause(self):
        self._caller_may_run.clear()
        self._worker_may_run.set()
        self._caller_may_run.wait()
        if self.done and self.error is not None:
            error, self.error = self.error, None
            raise error
        return self.done

    def start(self):
        """Runs the function until its first pause; True if it finished."""
        self._thread.start()
        return self._run_until_pause()

    def resume(self):
        """Continues the function until its next pause; True if it finished."""
        return self._run_until_pause()

    def close(self):
        """Abandons an unfinished call (the function's pause raises inside the worker, which ends)."""
        if not self.done:
            self._abort = True
            self._worker_may_run.set()
            self._thread.join(timeout=5)
