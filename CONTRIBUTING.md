# Contributing

## Development

Requires [uv](https://docs.astral.sh/uv/), Python 3.13, a local Postgres
(override with `FLEDGE_TEST_DATABASE_URL`) and, for the runner tests, a
Docker daemon.

```bash
uv sync
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
uv run pre-commit run --all-files && uv run pytest
```

Coding rules are in [AGENTS.md](AGENTS.md).

## Releases

Pushing a tag `vX.Y.Z` publishes the multi-arch image to
`ghcr.io/fledge-factory/fledge` as `X.Y.Z` and `X.Y`. Before tagging, set the
version in `pyproject.toml` and the default `FLEDGE_IMAGE` in `compose.yaml`,
and update the pinned version and `compose.yaml` URL in `README.md` and
`docs/index.md`.

## Building the Compose stack from source

To try a change in the full Compose stack, build the image from your checkout:

```bash
FLEDGE_IMAGE=fledge:dev docker compose -f compose.yaml -f compose.build.yaml up --build
```

## Running fledge from your checkout

The control plane runs on your machine. Steps still run in containers and use
your checkout's `src/`. Podman users can swap `docker` for `podman`.

1. Start Postgres and build the step image once:

   ```bash
   docker run -d --name fledge-postgres -p 127.0.0.1:5432:5432 -e POSTGRES_PASSWORD=fledge -e POSTGRES_DB=fledge postgres:17
   ```

   ```bash
   docker build -t fledge:dev .
   ```

2. Create `.env.dev` next to `.env`. On Podman, use
   `host.containers.internal` and network `podman` instead.

   ```
   DATABASE_URL=postgresql://postgres:fledge@localhost:5432/fledge
   FLEDGE_API_URL=http://host.docker.internal:8000
   FLEDGE_DOCKER_NETWORK=bridge
   FLEDGE_STEP_SOURCE_DIR=src
   ```

3. Run it, and open http://localhost:8000:

   ```bash
   uv run --env-file .env --env-file .env.dev fledge serve --host 127.0.0.1
   ```

After a code change, restart `fledge serve`. Rebuild the image only when
`pyproject.toml`, `uv.lock` or the `Dockerfile` change.
