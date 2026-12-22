-- The table holds what waits to be delivered to a run, so it is named for
-- that. kind, ref and answers were written and never read.
ALTER TABLE guidance RENAME TO inbox;

ALTER TABLE inbox
    DROP COLUMN kind,
    DROP COLUMN ref,
    DROP COLUMN answers;

ALTER TABLE inbox RENAME CONSTRAINT guidance_pkey TO inbox_pkey;
ALTER TABLE inbox RENAME CONSTRAINT guidance_run_id_fkey TO inbox_run_id_fkey;
ALTER TABLE inbox
    RENAME CONSTRAINT guidance_run_id_handle_external_id_key
    TO inbox_run_id_handle_external_id_key;
