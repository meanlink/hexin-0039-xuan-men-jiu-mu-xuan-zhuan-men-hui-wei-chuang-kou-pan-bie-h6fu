from fastapi import APIRouter, Depends

from core.access import allow
from core.db import transaction
from domain import assessments, bench, bench_reads, return_traces
from domain.contracts import Code, MarkEntry, TraceEntry

router = APIRouter(tags=["Return trace witnessing"])


@router.post("/exhibit-doors/{code}/bench-sessions", status_code=201)
def open_bench(code: Code, user=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return bench.create(conn, code, user["id"])


@router.get("/bench-sessions/{session_id}")
def ledger(session_id: int, _user=Depends(allow())):
    with transaction() as conn:
        return bench_reads.ledger(conn, session_id)


@router.post("/bench-sessions/{session_id}/traces", status_code=201)
def trace(session_id: int, body: TraceEntry, user=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return return_traces.add(conn, session_id, body, user["id"])


@router.post("/bench-sessions/{session_id}/assess", status_code=202)
def score(session_id: int, user=Depends(allow("operator", "admin"))):
    # Idempotent: a queued/succeeded revision replays its original job, and a
    # failed job is re-driven on the same bench order instead of opening a new
    # assessment (and never touches the independent witness).
    with transaction() as conn:
        return assessments.queue(conn, session_id, user["id"])


@router.post("/bench-sessions/{session_id}/retry-assessment", status_code=202)
def retry_assessment(session_id: int, user=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return assessments.queue(conn, session_id, user["id"])


@router.post("/jobs/{job_id}/retry", status_code=202)
def retry_job(job_id: int, user=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return assessments.retry_job(
            conn, job_id, user["id"], is_admin=user["role"] == "admin",
        )


@router.post("/bench-sessions/{session_id}/marks", status_code=201)
def mark(session_id: int, body: MarkEntry, user=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return bench.record_mark(conn, session_id, body, user["id"])


@router.post("/bench-sessions/{session_id}/witness")
def witness(session_id: int, user=Depends(allow("admin"))):
    with transaction() as conn:
        return bench.witness(conn, session_id, user["id"])
