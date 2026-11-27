"""API keys and credit balances that do not expire.

Keys and credits used to live in a `modal.Dict`. Modal drops a Dict entry after 7 days with no
read or write. The last call was on 18 Nov 2026, and by 27 Nov every key and every balance was
gone: every caller got 401, including retina's own backend. A balance is money, so it is now a
JSON file on a Volume, written on every change.

One writer. The web function runs with `max_containers=1`, so this process holds the only copy
in memory and the file is its backup. A lock makes the threadpool routes and the async routes
take turns. A new container reads the last committed file.
"""

import json
import os
import pathlib
import threading
from collections.abc import Callable


class DurableDict:
    """The part of the `modal.Dict` interface the API uses: get, set, pop, contains."""

    def __init__(self, path: pathlib.Path, commit: Callable[[], None] = lambda: None):
        self.path = pathlib.Path(path)
        self._commit = commit
        self._lock = threading.Lock()
        self._data: dict = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key, default=None):
        with self._lock:
            return self._data.get(key, default)

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __setitem__(self, key, value) -> None:
        with self._lock:
            self._data[key] = value
            self._save()

    def pop(self, key, default=None):
        with self._lock:
            if key not in self._data:
                return default
            value = self._data.pop(key)
            self._save()
            return value

    def setdefault_many(self, items) -> int:
        """Add entries that are missing, in one write. Returns how many were added."""
        with self._lock:
            added = 0
            for k, v in items:
                if k not in self._data:
                    self._data[k] = v
                    added += 1
            if added:
                self._save()
            return added

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, sort_keys=True))
        os.replace(tmp, self.path)  # a crash mid-write leaves the old file whole
        self._commit()
