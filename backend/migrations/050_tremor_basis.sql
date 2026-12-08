-- Tremor-aware diagnosis: persist the model-vs-guard reconciliation and the
-- machine-readable stop-signing basis exposed by GET /bench-sessions/{id}.
ALTER TABLE direction_judgments
    ADD COLUMN IF NOT EXISTS model_class text CHECK (model_class IN ('normal','drag','bounce')),
    ADD COLUMN IF NOT EXISTS model_confidence double precision CHECK (model_confidence BETWEEN 0 AND 1),
    ADD COLUMN IF NOT EXISTS raw_reversal_deg double precision CHECK (raw_reversal_deg >= 0),
    ADD COLUMN IF NOT EXISTS tremor_gate_deg double precision CHECK (tremor_gate_deg > 0),
    ADD COLUMN IF NOT EXISTS tail_settled boolean,
    ADD COLUMN IF NOT EXISTS clear boolean,
    ADD COLUMN IF NOT EXISTS basis jsonb NOT NULL DEFAULT '{}'::jsonb;

-- Recovery bookkeeping for the original bench order: retry_count proves a
-- failed assessment was re-driven on the same order/job, and signing_basis
-- snapshots the two-direction classification and stop-signing rationale.
ALTER TABLE revision_assessments
    ADD COLUMN IF NOT EXISTS retry_count integer NOT NULL DEFAULT 0 CHECK (retry_count BETWEEN 0 AND 9),
    ADD COLUMN IF NOT EXISTS signing_basis jsonb NOT NULL DEFAULT '{}'::jsonb;
