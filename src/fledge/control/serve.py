"""Starts the control plane: the web app and the two loops, in one process."""

import asyncio
import logging

import uvicorn

from fledge.builtin.triggers.cron import CronTrigger
from fledge.control.db import migrate
from fledge.control.orchestrator import Orchestrator
from fledge.control.poller import Poller
from fledge.control.runner.docker import DockerRunner
from fledge.control.settings import Settings
from fledge.control.snapshots import SnapshotLoader, TriggerBinding, start_triggers
from fledge.control.store import Store
from fledge.control.web.app import create_app
from fledge.triggers import TriggerCheckError
from fledge.workflows import load_workflows, read_snapshot

logger = logging.getLogger(__name__)


async def check_triggers(bindings: dict[str, TriggerBinding]) -> dict[str, str]:
    """Check every trigger, unbind the ones that fail and return why, by workflow."""
    load_errors: dict[str, str] = {}
    for name in list(bindings):
        try:
            await asyncio.to_thread(bindings[name].trigger.check)
        except Exception as err:
            # Triggers talk to outside services, so a check can fail in ways
            # that are not TriggerCheckError. One broken workflow must not
            # take the others down; it stays unbound and is shown as failed.
            logger.exception("workflow %r failed its trigger check", name)
            load_errors[name] = (
                str(err)
                if isinstance(err, TriggerCheckError)
                else f"{type(err).__name__}: {err}"
            )
            del bindings[name]
    return load_errors


RELOAD_ERROR_KEY = "workflows directory"


class Reloader:
    """Re-reads the workflows directory and switches to what it finds.

    `triggers` and `load_errors` are the mappings the web app was built with;
    they are updated in place so the pages follow a reload.
    """

    def __init__(  # noqa: PLR0913, PLR0917  # each argument is a distinct collaborator
        self,
        config: Settings,
        store: Store,
        poller: Poller,
        triggers: dict[str, str],
        load_errors: dict[str, str],
        snapshot_hash: str,
    ) -> None:
        self._config = config
        self._store = store
        self._poller = poller
        self._triggers = triggers
        self._load_errors = load_errors
        self._last_seen = snapshot_hash

    async def run_forever(self) -> None:
        while True:
            await asyncio.sleep(self._config.poll_interval_seconds)
            await self.reload_once()

    def _continue_cron(self, bindings: dict[str, TriggerBinding]) -> None:
        # A time that came due after the old trigger's last poll must still
        # start a run, but the old triggers are not polled: that could start
        # runs from workflows that were just removed or replaced.
        old = self._poller.triggers
        for name, binding in bindings.items():
            previous = old[name].trigger if name in old else None
            if isinstance(binding.trigger, CronTrigger) and isinstance(
                previous, CronTrigger
            ):
                binding.trigger.continue_from(previous)

    async def reload_once(self) -> None:
        try:
            snapshot = await asyncio.to_thread(
                read_snapshot, self._config.workflows_dir
            )
            if snapshot.hash == self._last_seen:
                return
            self._last_seen = snapshot.hash
            workflows = await asyncio.to_thread(load_workflows, snapshot.files)
            bindings = start_triggers(snapshot.hash, workflows)
            self._continue_cron(bindings)
            load_errors = await check_triggers(bindings)
            await self._store.save_snapshot(snapshot.hash, snapshot.files)
        except Exception as err:
            # The files are the user's own code and can fail in any way. The
            # last working workflows keep running; the error is shown until a
            # later version loads.
            logger.exception("could not reload workflows from the changed files")
            self._load_errors[RELOAD_ERROR_KEY] = f"{type(err).__name__}: {err}"
            return
        self._poller.set_triggers(bindings)
        self._triggers.clear()
        self._triggers.update(
            {name: workflows[name].trigger.description for name in bindings}
        )
        self._load_errors.clear()
        self._load_errors.update(load_errors)
        logger.info(
            "reloaded workflows %s (snapshot %s)",
            ", ".join(sorted(bindings)),
            snapshot.hash[:12],
        )


async def _serve(config: Settings, database_url: str, host: str, port: int) -> None:
    snapshot = read_snapshot(config.workflows_dir)
    workflows = load_workflows(snapshot.files)
    bindings = start_triggers(snapshot.hash, workflows)
    load_errors = await check_triggers(bindings)
    logger.info(
        "loaded workflows %s from %s (snapshot %s)",
        ", ".join(sorted(bindings)),
        config.workflows_dir,
        snapshot.hash[:12],
    )
    async with Store(database_url) as store:
        await store.save_snapshot(snapshot.hash, snapshot.files)
        descriptions = {name: workflows[name].trigger.description for name in bindings}
        app = create_app(store, descriptions, load_errors, config.public_url)
        loader = SnapshotLoader(store)
        orchestrator = Orchestrator(
            store,
            DockerRunner(
                config.docker_network,
                source_dir=config.step_source_dir,
                memory_limit=config.step_memory_limit,
            ),
            config,
            loader.workflow,
        )
        poller = Poller(store, bindings, config)
        reloader = Reloader(
            config, store, poller, descriptions, load_errors, snapshot.hash
        )
        server = uvicorn.Server(
            uvicorn.Config(app, host=host, port=port, log_config=None)
        )
        # A loop that dies takes the whole process down with it: a control
        # plane that serves the web view but no longer schedules is worse
        # than one that visibly crashed.
        async with asyncio.TaskGroup() as group:
            loops = [
                group.create_task(orchestrator.run_forever()),
                group.create_task(poller.run_forever()),
                group.create_task(reloader.run_forever()),
            ]
            await server.serve()
            for loop in loops:
                loop.cancel()


def serve(database_url: str, host: str, port: int) -> None:
    """Apply migrations, then run the control plane until it is stopped."""
    migrate(database_url)
    asyncio.run(_serve(Settings(), database_url, host, port))
