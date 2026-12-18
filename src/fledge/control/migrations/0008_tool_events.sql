-- A tool call an agent made through the control plane is an event of its own
-- kind: its name, arguments and outcome.
ALTER TABLE events
    DROP CONSTRAINT events_kind_check,
    ADD CONSTRAINT events_kind_check
        CHECK (kind IN ('log', 'agent', 'state', 'tool'));
