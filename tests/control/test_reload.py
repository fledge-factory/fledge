from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from fledge.control.poller import Poller
from fledge.control.serve import RELOAD_ERROR_KEY, Reloader
from fledge.control.settings import Settings
from fledge.control.snapshots import SnapshotLoader, start_triggers
from fledge.control.store import Store
from fledge.workflows import load_workflows, read_snapshot

pytestmark = pytest.mark.anyio

SHARED = """\
from fledge.triggers import Source


class FakeTrigger:
    def check(self):
        if "{fail}" == "check":
            raise ConnectionError("trigger is down")

    def poll(self):
        return []

    def poll_guidance(self, item_external_id, since):
        return []


class StartsFake:
    source = Source("test.fake", "Fake")
    description = "{marker}"

    def start(self):
        return FakeTrigger()
"""
WORKFLOW = """\
from fledge import Run, workflow

from .shared import StartsFake


@workflow(trigger=StartsFake())
def {name}(run: Run) -> None:
    pass
"""


def write(directory: Path, *names: str, marker: str = "v1", fail: str = "") -> None:
    for old in directory.glob("*.py"):
        old.unlink()
    (directory / "shared.py").write_text(SHARED.format(marker=marker, fail=fail))
    for name in names:
        (directory / f"{name}.py").write_text(WORKFLOW.format(name=name))


class Setup:
    def __init__(self, directory: Path, store: Store) -> None:
        self.directory = directory
        self.config = Settings(
            image="fledge:test",
            api_url="http://fledge:8000",
            docker_network="n",
            workflows_dir=directory,
        )
        snapshot = read_snapshot(directory)
        self.first_hash = snapshot.hash
        self.loader = SnapshotLoader(store)
        self.store = store
        self.snapshot = snapshot
        self.triggers: dict[str, str] = {}
        self.load_errors: dict[str, str] = {}
        bindings = start_triggers(snapshot.hash, load_workflows(snapshot.files))
        self.poller = Poller(store, bindings, self.config)
        self.reloader = Reloader(
            self.config,
            store,
            self.poller,
            self.triggers,
            self.load_errors,
            snapshot.hash,
        )

    async def start(self) -> None:
        await self.store.save_snapshot(self.snapshot.hash, self.snapshot.files)

    def polled(self) -> set[str]:
        return set(self.poller._triggers)  # noqa: SLF001  # no public view of the polled set


@pytest.fixture
async def setup(database_url: str, tmp_path: Path) -> AsyncIterator[Setup]:
    write(tmp_path, "tickets")
    async with Store(database_url) as store:
        setup = Setup(tmp_path, store)
        await setup.start()
        yield setup


async def test_a_changed_file_is_picked_up(setup: Setup) -> None:
    write(setup.directory, "tickets", marker="v2")

    await setup.reloader.reload_once()

    assert setup.triggers == {"tickets": "v2"}
    binding = setup.poller._triggers["tickets"]  # noqa: SLF001  # see polled()
    assert binding.workflow.snapshot_hash != setup.first_hash


async def test_added_and_removed_workflows_follow_the_folder(setup: Setup) -> None:
    write(setup.directory, "tickets", "reviews")
    await setup.reloader.reload_once()
    assert setup.polled() == {"tickets", "reviews"}
    assert set(setup.triggers) == {"tickets", "reviews"}

    write(setup.directory, "reviews")
    await setup.reloader.reload_once()
    assert setup.polled() == {"reviews"}
    assert set(setup.triggers) == {"reviews"}


async def test_a_run_in_progress_keeps_its_old_code(setup: Setup) -> None:
    old = await setup.loader.workflow(setup.first_hash, "tickets")
    write(setup.directory, "tickets", marker="v2")

    await setup.reloader.reload_once()

    new_hash = setup.poller._triggers["tickets"].workflow.snapshot_hash  # noqa: SLF001  # see polled()
    assert await setup.loader.workflow(setup.first_hash, "tickets") is old
    assert await setup.loader.workflow(new_hash, "tickets") is not old


async def test_a_broken_file_keeps_the_old_workflows_and_shows_the_error(
    setup: Setup,
) -> None:
    (setup.directory / "tickets.py").write_text("def broken(:\n")

    await setup.reloader.reload_once()
    await setup.reloader.reload_once()

    assert setup.polled() == {"tickets"}
    assert setup.poller._triggers["tickets"].workflow.snapshot_hash == (  # noqa: SLF001  # see polled()
        setup.first_hash
    )
    assert "SyntaxError" in setup.load_errors[RELOAD_ERROR_KEY]


async def test_fixing_the_file_recovers(setup: Setup) -> None:
    (setup.directory / "tickets.py").write_text("def broken(:\n")
    await setup.reloader.reload_once()

    write(setup.directory, "tickets", "reviews", marker="v2")
    await setup.reloader.reload_once()

    assert setup.polled() == {"tickets", "reviews"}
    assert setup.load_errors == {}


async def test_a_failing_trigger_check_fails_only_that_workflow(
    setup: Setup,
) -> None:
    write(setup.directory, "tickets", fail="check")
    await setup.reloader.reload_once()

    assert setup.polled() == set()
    assert set(setup.load_errors) == {"tickets"}

    write(setup.directory, "tickets", marker="v3")
    await setup.reloader.reload_once()

    assert setup.polled() == {"tickets"}
    assert setup.load_errors == {}
