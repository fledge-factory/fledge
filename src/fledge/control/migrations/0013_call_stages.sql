-- The named stage of the workflow a call was made in; '' for none.
ALTER TABLE calls ADD COLUMN stage text NOT NULL DEFAULT '';

ALTER TABLE calls ALTER COLUMN stage DROP DEFAULT;
