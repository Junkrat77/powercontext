# Copyright (c) 2026 OceanBase.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise offline coordination with local SQL connections, without claiming native backend acceptance."""

import asyncio
import sqlite3
from contextlib import closing

import pytest
from pydantic import SecretStr
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from typer.testing import CliRunner

from powercontext.builtin.persistence.migrations.connections import BackendIdentity
from powercontext.builtin.persistence.migrations.models import MigrationError
from powercontext.builtin.persistence.oceanbase import OceanBaseConfig
from powercontext.cli.app import create_cli
from powercontext.server import experience_rebuild
from powercontext.server.cli import app


@pytest.fixture
def native_rebuild(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'rebuild.db'}")
    identity = BackendIdentity("oceanbase", "experience-rebuild-test", "powercontext")
    connections = []

    def identify(connection):
        connection.exec_driver_sql("SELECT 1")
        connections.append(connection)
        return identity

    monkeypatch.setattr(experience_rebuild.oceanbase_profile, "_create_engine", lambda *args: engine)
    monkeypatch.setattr(experience_rebuild, "_oceanbase_identity", identify)
    config = OceanBaseConfig(url=SecretStr("mysql+aoceanbase://tester@localhost:2881/powercontext?charset=utf8mb4"))
    opened = experience_rebuild.open_native_experience_rebuild(
        config, evidence_dir=tmp_path, lock_coordination="single-host", acknowledge_previous_run=None
    )
    return opened, engine, connections, identity


def test_native_rebuild_closes_connections_before_disposing_engine(native_rebuild, tmp_path) -> None:
    opened, engine, connections, _identity = native_rebuild
    disposals = []

    @event.listens_for(engine.sync_engine, "engine_disposed")
    def disposed(_engine):
        assert all(connection.closed for connection in connections)
        disposals.append(True)

    async def scenario():
        async with opened as database:
            assert len(connections) == 2
            assert not connections[0].in_transaction()
            assert connections[1].closed
            async with database.transaction() as connection:
                await connection.exec_driver_sql("SELECT 1")

    asyncio.run(scenario())
    assert disposals == [True]
    assert not list(tmp_path.rglob("active-run.json"))


def test_native_rebuild_rejects_different_session_targets(native_rebuild, monkeypatch) -> None:
    opened, _engine, _connections, identity = native_rebuild
    identities = iter((identity, BackendIdentity("oceanbase", "other-target", "powercontext")))
    monkeypatch.setattr(experience_rebuild, "_oceanbase_identity", lambda _connection: next(identities))

    async def scenario():
        async with opened:
            pytest.fail("Different database identities must not admit rebuild writes")

    with pytest.raises(MigrationError) as error:
        asyncio.run(scenario())
    assert error.value.code == "target_identity_unavailable"


@pytest.mark.parametrize("when", ["before_write", "before_commit"])
def test_native_rebuild_rejects_write_after_lock_loss(native_rebuild, tmp_path, when) -> None:
    opened, _engine, _connections, identity = native_rebuild
    target = tmp_path / "rebuild.db"
    with closing(sqlite3.connect(target)) as connection:
        connection.execute("CREATE TABLE writes (value INTEGER)")

    async def scenario():
        async with opened as database:
            lock_file = tmp_path / identity.database_id / "migration.lock"
            if when == "before_write":
                lock_file.unlink()
            async with database.transaction() as connection:
                await connection.exec_driver_sql("INSERT INTO writes VALUES (1)")
                if when == "before_commit":
                    lock_file.unlink()

    with pytest.raises(MigrationError) as error:
        asyncio.run(scenario())
    assert error.value.code == "migration_lock_lost"
    with closing(sqlite3.connect(target)) as connection:
        assert connection.execute("SELECT count(*) FROM writes").fetchone()[0] == 0


def test_rebuild_cli_requires_oceanbase_coordination(monkeypatch) -> None:
    import json

    monkeypatch.setenv("POWERCONTEXT_SERVER_ACCESS_MODE", "disabled")
    monkeypatch.setenv("POWERCONTEXT_SERVER_DATABASE_KIND", "oceanbase")
    monkeypatch.setenv(
        "POWERCONTEXT_SERVER_DATABASE_URL", "mysql+aoceanbase://tester@localhost:2881/powercontext?charset=utf8mb4"
    )
    result = CliRunner().invoke(
        create_cli([app]), ["server", "experience-rebuild-projection", "--maintenance-confirmed"]
    )
    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["state"] == "blocked"
    assert report["error"] == "coordination_required"
