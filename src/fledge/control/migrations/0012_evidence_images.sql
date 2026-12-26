-- Copies of the images in a run's evidence. The files themselves are in the
-- run's workspace, which is deleted when the run ends.
CREATE TABLE evidence_images (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES runs (id),
    media_type text NOT NULL,
    data bytea NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX evidence_images_run_id ON evidence_images (run_id);
