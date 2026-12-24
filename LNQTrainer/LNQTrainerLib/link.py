"""The connection to an LNQ Trainer server, kept off the GUI thread.

A Link owns one worker thread. Calls are queued and run in order, so answers can never
overtake each other. Results are collected on the GUI thread by a short timer that runs only
while a call is outstanding (signals emitted from Python threads proved unreliable here). The module
uses two links: one for her answers and one for background work (downloading and preparing a
suggested case, status polls), so a download never delays an answer.

The client, the probability code and the candidate growth are imported from the server package
that ships beside this module, which keeps both ends on exactly the same definitions.
"""
from __future__ import annotations

import logging
import os
import queue
import sys
import threading

import qt

_SERVER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server")
if _SERVER not in sys.path:
    sys.path.insert(0, _SERVER)

from lnq_trainer_server import candidates, codec  # noqa: E402,F401
from lnq_trainer_server.client import Client  # noqa: E402

# One line per request would otherwise fill Slicer's error log (the status poll alone is
# twenty a minute).
logging.getLogger("urllib3").setLevel(logging.WARNING)


class Link:
    def __init__(self, name="lnq-trainer-link"):
        self.client = None
        self._queue = queue.Queue()
        self._waiting = {}          # id -> (then, fail)
        self._results = {}          # id -> (ok, value)
        self._lock = threading.Lock()
        self._next = 0
        self._stop = False
        self._timer = qt.QTimer()
        self._timer.setInterval(15)
        self._timer.connect("timeout()", self._drain)
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def connect(self, url, token):
        self.client = Client(url, token)

    @property
    def busy(self):
        return bool(self._waiting)

    def call(self, method, *args, then=None, fail=None, **kwargs):
        """Queue client.<method>(*args, **kwargs). `then(result)` or `fail(exception)` runs on
        the GUI thread. `method` may also be a callable taking the client."""
        with self._lock:
            self._next += 1
            n = self._next
            self._waiting[n] = (then, fail)
        self._queue.put((n, method, args, kwargs))
        self._timer.start()
        return n

    def _run(self):
        while not self._stop:
            try:
                n, method, args, kwargs = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if callable(method):
                    value = method(self.client, *args, **kwargs)
                else:
                    value = getattr(self.client, method)(*args, **kwargs)
                result = (True, value)
            except Exception as e:           # delivered to `fail`, never raised in the thread
                result = (False, e)
            with self._lock:
                self._results[n] = result

    def _drain(self):
        """GUI thread: hand finished results to their callbacks, oldest first."""
        with self._lock:
            ready = sorted(self._results)
            items = [(self._results.pop(n), self._waiting.pop(n, (None, None))) for n in ready]
            if not self._waiting:
                self._timer.stop()
        for (ok, value), (then, fail) in items:
            if ok and then is not None:
                then(value)
            elif not ok and fail is not None:
                fail(value)

    def stop(self):
        self._stop = True
        self._timer.stop()
        with self._lock:
            self._waiting.clear()
