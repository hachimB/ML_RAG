"""get_vectorstore() must be thread-safe: a production server handles several requests at once.

Runs in a FRESH subprocess: the bug only happens on the very first creation,
and other tests in this pytest process may already have created the store.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

pytestmark = pytest.mark.integration   # needs Postgres (Docker) running

SCRIPT = textwrap.dedent("""
    import threading
    from vectorstore import get_vectorstore

    N = 10
    barrier = threading.Barrier(N)        # all threads call get_vectorstore() at the SAME moment
    stores, errors = [], []

    def worker():
        barrier.wait()
        try:
            stores.append(get_vectorstore())
        except Exception as e:
            errors.append(repr(e))

    threads = [threading.Thread(target=worker) for _ in range(N)]
    for t in threads: t.start()
    for t in threads: t.join()

    print("ERRORS", errors)
    print("DISTINCT_STORES", len({id(s) for s in stores}))
    assert not errors, errors
    assert len({id(s) for s in stores}) == 1, "several stores were created"
""")


def test_get_vectorstore_is_thread_safe():
    # regression: 2 eval threads created PGVector twice -> "Table 'langchain_pg_collection' is already defined"
    proc = subprocess.run([sys.executable, "-c", SCRIPT], cwd=SRC, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
