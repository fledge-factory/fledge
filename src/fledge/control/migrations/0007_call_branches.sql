-- A call is identified by the branch of the run that made it and its position
-- within that branch. A run that does not use parallel has one branch, ''.
ALTER TABLE calls
    ADD COLUMN branch text NOT NULL DEFAULT '',
    DROP CONSTRAINT calls_run_id_position_key,
    ADD UNIQUE (run_id, branch, position);

ALTER TABLE calls ALTER COLUMN branch DROP DEFAULT;
