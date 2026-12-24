from datetime import UTC, datetime, tzinfo
from pathlib import Path

import pytest

from fledge.builtin.triggers import cron
from fledge.control.poller import Poller
from fledge.control.serve import Reloader
from fledge.control.settings import Settings
from fledge.control.snapshots import start_triggers
from fledge.control.store import Store
from fledge.workflows import load_workflows, read_snapshot

WORKFLOW = """\
from fledge import Run, workflow
from fledge.builtin.triggers import Cron


@workflow(trigger=Cron(schedule="0 6 * * 1", repo="acme/widgets"))
def weekly(run: Run) -> None:
    pass
"""


class Clock(datetime):
    current = datetime(2026, 12, 21, 5, 59, 0, tzinfo=UTC)

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        return cls.current


@pytest.mark.anyio
@pytest.mark.parametrize("edit", [False, True])
async def test_due_slot_survives_reload(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: bool
) -> None:
    monkeypatch.setattr(cron, "datetime", Clock)
    Clock.current = datetime(2026, 12, 21, 5, 59, 0, tzinfo=UTC)
    (tmp_path / "weekly.py").write_text(WORKFLOW)
    snapshot = read_snapshot(tmp_path)
    bindings = start_triggers(snapshot.hash, load_workflows(snapshot.files))
    config = Settings(workflows_dir=tmp_path)
    async with Store(database_url) as store:
        await store.save_snapshot(snapshot.hash, snapshot.files)
        poller = Poller(store, bindings, config)
        reloader = Reloader(config, store, poller, {}, {}, snapshot.hash)

        Clock.current = datetime(2026, 12, 21, 5, 59, 50, tzinfo=UTC)
        await poller.poll_once()
        Clock.current = datetime(2026, 12, 21, 6, 0, 10, tzinfo=UTC)
        if edit:
            (tmp_path / "weekly.py").write_text(WORKFLOW + "# a comment\n")
        await reloader.reload_once()
        Clock.current = datetime(2026, 12, 21, 6, 0, 20, tzinfo=UTC)
        await poller.poll_once()

        assert [r.external_id for r in await store.list_runs()] == [
            "2026-12-21T06:00:00+00:00"
        ]
