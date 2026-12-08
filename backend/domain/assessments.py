from psycopg.types.json import Jsonb

from core.errors import DomainError
from core.jobs import enqueue
from domain import bench, door_catalog, gaussian_model, reference_library, return_classifier, return_traces


def _job_row(conn, job_id):
    return conn.execute(
        "SELECT id, kind, status, result, error, created_at, completed_at FROM jobs WHERE id=%s",
        (job_id,),
    ).fetchone()


def _queue_new_assessment(conn, session, actor):
    """Original path: recording revision with both directions entered."""
    if session["state"] != "recording" or session["submitted_by"] != actor:
        raise DomainError(409, "Only the recording owner can score this revision")
    samples = return_traces.from_revision(conn, session["id"], session["revision"])
    if len(samples) != 2:
        raise DomainError(409, "Both clockwise and counterclockwise traces are required")
    door = door_catalog.detail(conn, session["door_code"])
    refs = reference_library.snapshot(conn, door["travel_family"])
    job = enqueue(conn, "assess-door-return", {
        "session_id": session["id"],
        "revision": session["revision"],
        "references": refs,
    })
    conn.execute(
        "INSERT INTO revision_assessments(session_id,revision,job_id,reference_count,state) "
        "VALUES (%s,%s,%s,%s,'queued')",
        (session["id"], session["revision"], job["id"], len(refs)),
    )
    conn.execute("UPDATE bench_sessions SET state='queued' WHERE id=%s", (session["id"],))
    return _job_row(conn, job["id"])


def queue(conn, session_id, actor):
    """Enqueue (or idempotently recover) the assessment for the current revision.

    The bench order is the durable unit of work:

    * ``recording``      -> create one job + one revision_assessment row;
    * ``queued``/running -> return the same job (concurrent/repeated POSTs do
                            not open a second order);
    * job ``failed``     -> reset the *same* job and assessment so the original
                            bench order recovers its conclusion on retry, with
                            ``retry_count`` bumped for traceability;
    * terminal state     -> replay the linked job conclusion without creating
                            any new assessment or witness.
    """
    session = bench.detail(conn, session_id, lock=True)
    if session["submitted_by"] != actor:
        raise DomainError(409, "Only the bench order owner can request its assessment")

    assessment = conn.execute(
        "SELECT * FROM revision_assessments WHERE session_id=%s AND revision=%s FOR UPDATE",
        (session_id, session["revision"]),
    ).fetchone()

    if session["state"] == "recording":
        if assessment is not None and assessment["state"] == "queued":
            # Defensive: an assessment row already exists for this revision.
            return _job_row(conn, assessment["job_id"])
        job = _queue_new_assessment(conn, session, actor)
        job["reused"] = False
        job["retried"] = False
        return job

    if assessment is None:
        raise DomainError(409, "This bench revision has no assessment order; re-enter traces first")

    job = _job_row(conn, assessment["job_id"])
    if job is None:
        raise DomainError(409, "The assessment job linked to this bench order is missing")

    if job["status"] == "failed":
        # Recover the ORIGINAL order by re-driving its original job row.  The
        # job payload still carries the reference snapshot taken at enqueue, so
        # no new bench order / assessment row / witness is ever minted.
        conn.execute(
            "UPDATE jobs SET status='queued', error=NULL, result=NULL, completed_at=NULL "
            "WHERE id=%s",
            (job["id"],),
        )
        conn.execute(
            "UPDATE revision_assessments SET state='queued', retry_count=retry_count + 1 "
            "WHERE session_id=%s AND revision=%s",
            (session_id, session["revision"]),
        )
        conn.execute(
            "UPDATE bench_sessions SET state='queued' WHERE id=%s AND state='adjustment_required'",
            (session_id,),
        )
        job = _job_row(conn, job["id"])
        job["reused"] = True
        job["retried"] = True
        return job

    job["reused"] = True
    job["retried"] = False
    return job


def retry_job(conn, job_id, actor, *, is_admin: bool = False):
    """Recover a failed assessment job directly (``POST /jobs/{id}/retry``)."""
    job = _job_row(conn, job_id)
    if job is None:
        raise DomainError(404, "Job not found")
    payload = conn.execute("SELECT payload FROM jobs WHERE id=%s", (job_id,)).fetchone()
    session_id = payload["payload"].get("session_id") if payload else None
    if session_id is None:
        raise DomainError(409, "Job is not linked to a bench order")
    session = bench.detail(conn, session_id, lock=True)
    if not is_admin and session["submitted_by"] != actor:
        raise DomainError(409, "Only the bench order owner can retry its assessment")
    assessment = conn.execute(
        "SELECT * FROM revision_assessments WHERE job_id=%s", (job_id,),
    ).fetchone()
    if job["status"] == "failed":
        conn.execute(
            "UPDATE jobs SET status='queued', error=NULL, result=NULL, completed_at=NULL WHERE id=%s",
            (job_id,),
        )
        if assessment is not None:
            conn.execute(
                "UPDATE revision_assessments SET state='queued', retry_count=retry_count + 1 "
                "WHERE session_id=%s AND revision=%s",
                (assessment["session_id"], assessment["revision"]),
            )
        conn.execute("UPDATE bench_sessions SET state='queued' WHERE id=%s "
                     "AND state IN ('queued','adjustment_required')", (session_id,))
    fresh = _job_row(conn, job_id)
    fresh["reused"] = True
    fresh["retried"] = job["status"] == "failed"
    return fresh


JUDGMENT_INSERT = """
    INSERT INTO direction_judgments(
        session_id, revision, direction, predicted_class, confidence,
        resting_error_deg, reversal_deg, opening_speed, settled_at_ms, within_band,
        model_class, model_confidence, raw_reversal_deg, tremor_gate_deg,
        tail_settled, clear, basis
    ) VALUES (
        %(session_id)s, %(revision)s, %(direction)s, %(predicted_class)s, %(confidence)s,
        %(resting_error_deg)s, %(reversal_deg)s, %(opening_speed)s, %(settled_at_ms)s, %(within_band)s,
        %(model_class)s, %(model_confidence)s, %(raw_reversal_deg)s, %(tremor_gate_deg)s,
        %(tail_settled)s, %(clear)s, %(basis)s
    )
    ON CONFLICT (session_id, revision, direction) DO UPDATE SET
        predicted_class = EXCLUDED.predicted_class,
        confidence = EXCLUDED.confidence,
        resting_error_deg = EXCLUDED.resting_error_deg,
        reversal_deg = EXCLUDED.reversal_deg,
        opening_speed = EXCLUDED.opening_speed,
        settled_at_ms = EXCLUDED.settled_at_ms,
        within_band = EXCLUDED.within_band,
        model_class = EXCLUDED.model_class,
        model_confidence = EXCLUDED.model_confidence,
        raw_reversal_deg = EXCLUDED.raw_reversal_deg,
        tremor_gate_deg = EXCLUDED.tremor_gate_deg,
        tail_settled = EXCLUDED.tail_settled,
        clear = EXCLUDED.clear,
        basis = EXCLUDED.basis
"""


def calculate(conn, session_id, refs):
    """Score the current revision and persist two-direction judgments.

    Idempotent: judgments are upserted on the primary key so a recovered job
    re-run never duplicates direction rows.
    """
    session = bench.detail(conn, session_id, lock=True)
    if session["state"] != "queued":
        raise DomainError(409, "Bench session moved away from this queued assessment")
    door = door_catalog.detail(conn, session["door_code"])
    band = float(door["resting_band_deg"])
    revision = session["revision"]
    traces = return_traces.from_revision(conn, session_id, revision)
    if len(traces) != 2:
        raise DomainError(409, "Both clockwise and counterclockwise traces are required")

    predictions = gaussian_model.predict(refs, traces, band)
    for row in predictions:
        params = {
            "session_id": session_id,
            "revision": revision,
            **row,
            "basis": Jsonb(row["basis"]),
        }
        conn.execute(JUDGMENT_INSERT, params)

    # A direction clears the first diagnosis only when the tremor-aware verdict
    # is normal AND the robust tail is settled.  The raw last-two band result
    # stays in ``within_band``/basis for the independent witness and audit.
    passed = all(bool(row["clear"]) for row in predictions)
    state = "ready" if passed else "adjustment_required"

    verdict_session = {**session, "state": state}
    signing = return_classifier.signing_summary(verdict_session, door, predictions)

    conn.execute("UPDATE bench_sessions SET state=%s WHERE id=%s", (state, session_id))
    conn.execute(
        "UPDATE revision_assessments SET state=%s, signing_basis=%s "
        "WHERE session_id=%s AND revision=%s",
        (state, Jsonb(signing), session_id, revision),
    )
    return {
        "session_id": session_id,
        "revision": revision,
        "state": state,
        "reference_count": len(refs),
        "judgments": predictions,
        "signing": signing,
    }
