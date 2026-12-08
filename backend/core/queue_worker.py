import logging
import os
import signal
import threading
import time

from psycopg.types.json import Jsonb

from core.db import transaction
from core.errors import DomainError
from core.readiness import heartbeat
from domain.tasks import run

log = logging.getLogger(__name__)
stop = threading.Event()
# Forty groups are submitted together; draining the queue with a small pool of
# independent workers (each opens its own connection and claims with
# FOR UPDATE SKIP LOCKED) keeps every judgment queryable well inside the
# two-second budget on a single benchmark host.
WORKER_CONCURRENCY = max(1, int(os.environ.get("WORKER_CONCURRENCY", "8")))


def publish_heartbeat():
    while not stop.is_set():
        try:
            heartbeat()
        except Exception:
            log.exception("Cannot update heartbeat")
        stop.wait(3)


def perform_one() -> bool:
    with transaction() as conn:
        job = conn.execute(
            "SELECT id, kind, payload FROM jobs WHERE status='queued' "
            "ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED"
        ).fetchone()
        if job is None:
            return False

        try:
            with conn.transaction():
                result = Jsonb(run(conn, job["kind"], job["payload"]))
                conn.execute(
                    "UPDATE jobs SET status='succeeded', result=%s, completed_at=now() WHERE id=%s",
                    (result, job["id"]),
                )
        except DomainError as exc:
            conn.execute(
                "UPDATE jobs SET status='failed', error=%s, completed_at=now() WHERE id=%s",
                (exc.detail, job["id"]),
            )
        except Exception:
            log.exception("Job %s failed", job["id"])
            conn.execute(
                "UPDATE jobs SET status='failed', error='Internal calculation error', completed_at=now() WHERE id=%s",
                (job["id"],),
            )
        return True


def worker_loop(index: int):
    while not stop.is_set():
        try:
            if not perform_one():
                stop.wait(0.15)
        except Exception:
            log.exception("Worker %s could not transact", index)
            time.sleep(1)


def main():
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    logging.basicConfig(level=logging.INFO)
    with transaction() as conn:
        conn.execute("SELECT 1 FROM jobs LIMIT 1")
    threading.Thread(target=publish_heartbeat, daemon=True).start()
    workers = [
        threading.Thread(target=worker_loop, args=(index,), name=f"job-worker-{index}", daemon=True)
        for index in range(WORKER_CONCURRENCY)
    ]
    for thread in workers:
        thread.start()
    log.info("Queue worker started with %s concurrency", WORKER_CONCURRENCY)
    while not stop.is_set():
        stop.wait(0.5)


if __name__ == "__main__":
    main()
