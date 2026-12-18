-- Guidance becomes the inbox for every handle a run hears from, not only its
-- ticket: each row says which handle it came from, what kind of event it is,
-- where a reply goes, and which question it answers if any.
ALTER TABLE guidance
    ADD COLUMN handle text,
    ADD COLUMN kind text NOT NULL DEFAULT 'comment',
    ADD COLUMN ref text,
    ADD COLUMN answers text;

UPDATE guidance
SET handle = CASE
    WHEN guidance.source = 'web' THEN 'web'
    ELSE runs.source_kind || ':' || runs.external_id
END
FROM runs
WHERE runs.id = guidance.run_id;

UPDATE guidance SET external_id = id::text WHERE external_id IS NULL;

ALTER TABLE guidance
    ALTER COLUMN handle SET NOT NULL,
    ALTER COLUMN external_id SET NOT NULL,
    ALTER COLUMN kind DROP DEFAULT,
    DROP COLUMN source,
    DROP CONSTRAINT guidance_run_id_external_id_key,
    ADD UNIQUE (run_id, handle, external_id);

-- The handles a session of the run is connected to. Their guidance goes to
-- that session only; guidance on any other handle goes to whatever the run
-- does next.
CREATE TABLE connected_handles (
    run_id uuid NOT NULL REFERENCES runs (id),
    handle text NOT NULL,
    PRIMARY KEY (run_id, handle)
);
