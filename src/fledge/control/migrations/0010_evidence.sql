-- What a run's agents recorded to show their work. Recording a name again adds
-- a row, and the newest row of a name is its current version.
CREATE TABLE evidence (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES runs (id),
    call_id uuid NOT NULL REFERENCES calls (id),
    name text NOT NULL,
    -- json and not jsonb: the page shows fields in the order the workflow's
    -- type declares them, and jsonb does not keep the order of keys.
    value json NOT NULL,
    schema json NOT NULL,
    commit text,
    recorded_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX evidence_run_id ON evidence (run_id, id);
CREATE INDEX evidence_call_id ON evidence (call_id);
