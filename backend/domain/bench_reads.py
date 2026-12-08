from domain import bench, door_catalog, return_classifier


def ledger(conn, session_id):
    session = bench.detail(conn, session_id)
    marks = conn.execute(
        "SELECT * FROM bench_marks WHERE session_id=%s ORDER BY revision", (session_id,),
    ).fetchall()
    assessments = conn.execute(
        "SELECT * FROM revision_assessments WHERE session_id=%s ORDER BY revision", (session_id,),
    ).fetchall()
    judgments = conn.execute(
        "SELECT * FROM direction_judgments WHERE session_id=%s ORDER BY revision,direction",
        (session_id,),
    ).fetchall()
    traces = conn.execute(
        "SELECT revision,direction,elapsed_ms,angle_deg FROM return_traces "
        "WHERE session_id=%s ORDER BY revision,direction",
        (session_id,),
    ).fetchall()
    jobs = conn.execute(
        "SELECT id, kind, status, error, created_at, completed_at "
        "FROM jobs WHERE id IN (SELECT job_id FROM revision_assessments WHERE session_id=%s) "
        "ORDER BY id",
        (session_id,),
    ).fetchall()

    door = door_catalog.detail(conn, session["door_code"])
    current_judgments = [row for row in judgments if row["revision"] == session["revision"]]
    current_assessment = next(
        (row for row in assessments if row["revision"] == session["revision"]), None,
    )
    current_job = None
    if current_assessment is not None:
        current_job = next((row for row in jobs if row["id"] == current_assessment["job_id"]), None)

    signing = return_classifier.signing_summary(
        session, door, current_judgments,
        job_status=current_job["status"] if current_job is not None else None,
    )

    # Surface a failed current job as a concrete recovery blocker with the
    # original order still linkable through assessment/job ids.  Re-POSTing
    # /bench-sessions/{id}/assess re-drives the same job row.
    if current_job is not None and current_job["status"] == "failed":
        signing["blockers"].append({
            "scope": "job",
            "direction": None,
            "code": "assessment_failed",
            "message": (
                f"本修订首诊计算失败（job {current_job['id']}：{current_job['error'] or '内部计算错误'}）；"
                f"重新调用 POST /bench-sessions/{session_id}/assess 即按原台架单与原 job 恢复结论，"
                "不会重复开单或重复见证"
            ),
        })
        signing["stop_reasons"] = [b["message"] for b in signing["blockers"]]
        signing["stop_basis"] = signing["stop_reasons"]
        signing["can_witness"] = False

    return {
        "session": session,
        "marks": marks,
        "assessments": assessments,
        "directions": judgments,
        "traces": traces,
        "jobs": jobs,
        "signing": signing,
        # Convenience aliases for callers looking for the stop-signing basis.
        "signing_basis": signing,
        "stop_reasons": signing["stop_reasons"],
    }
