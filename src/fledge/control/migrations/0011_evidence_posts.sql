-- A pull request's latest commit, and which evidence is posted to it: the run
-- page marks evidence about any other commit as outdated.
ALTER TABLE pull_requests ADD COLUMN head text;

CREATE TABLE evidence_posts (
    run_id uuid NOT NULL REFERENCES runs (id),
    name text NOT NULL,
    pull_request_url text NOT NULL,
    PRIMARY KEY (run_id, name, pull_request_url)
);
