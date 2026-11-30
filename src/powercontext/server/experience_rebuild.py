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

"""Open native storage for explicit Experience projection repair."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.engine import make_url

from powercontext.builtin.persistence.bootstrap import (
    DatabaseAccessError,
    MissingDatabaseError,
    require_existing_database,
)
from powercontext.builtin.persistence.database import AsyncDatabase
from powercontext.builtin.persistence.migrations.connections import (
    BackendIdentity,
    _oceanbase_identity,
    _require_explicit_database,
)
from powercontext.builtin.persistence.migrations.locking import local_migration_lock
from powercontext.builtin.persistence.migrations.models import MigrationError, digest
from powercontext.builtin.persistence.migrations.mysql import _Journal, require_completed_domain_maintenance
from powercontext.builtin.persistence.migrations.oceanbase import oceanbase_migration_lock
from powercontext.builtin.persistence.oceanbase import OceanBaseConfig
from powercontext.builtin.persistence.oceanbase import profile as oceanbase_profile
from powercontext.builtin.persistence.seekdb import SeekDBConfig
from powercontext.builtin.persistence.seekdb import profile as seekdb_profile


@asynccontextmanager
async def open_native_experience_rebuild(  # noqa: C901 -- Keep offline admission and resource ownership together.
    config: OceanBaseConfig | SeekDBConfig,
    *,
    evidence_dir: Path | None,
    lock_coordination: str | None,
    acknowledge_previous_run: str | None,
) -> AsyncIterator[AsyncDatabase]:
    async with AsyncExitStack() as resources:
        if isinstance(config, SeekDBConfig):
            target = await asyncio.to_thread(config.path.expanduser().resolve)
            try:
                await asyncio.to_thread(seekdb_profile._require_existing_storage, target)
            except seekdb_profile.SeekDBInspectionError as error:
                raise MigrationError(
                    "invalid_target", "Experience projection rebuild requires an initialized seekdb storage directory."
                ) from error
            resources.enter_context(local_migration_lock(target))
            try:
                binding = seekdb_profile._load_binding()
            except (seekdb_profile.SeekDBUnavailableError, ImportError) as error:
                raise MigrationError("backend_unavailable", "The embedded seekdb binding is unavailable.") from error
            try:
                instance = await seekdb_profile._open_instance(binding, target)
            except RuntimeError as error:
                raise MigrationError(
                    "backend_open_failed", "The embedded seekdb instance could not be opened."
                ) from error
            resources.callback(instance.close)
            engine = seekdb_profile._create_engine(
                config.model_copy(update={"echo": False}), instance.connection_options()
            )
            resources.push_async_callback(engine.dispose)
            await _require_explicit_database(config, instance.connection_options())
            try:
                await require_existing_database(engine, name=config.database)
            except MissingDatabaseError as error:
                raise MigrationError("database_missing", str(error)) from error
            except DatabaseAccessError as error:
                raise MigrationError("database_access_denied", str(error)) from error
            identity = BackendIdentity(
                "seekdb",
                digest({"backend": "seekdb", "path": str(target), "database": config.database}),
                config.database,
            )
            directory = evidence_dir or target.with_name(target.name + ".pc-migration-state")
        else:
            if evidence_dir is None or lock_coordination != "single-host":
                raise MigrationError(
                    "coordination_required",
                    "OceanBase rebuild requires --evidence-dir and --lock-coordination single-host; "
                    "use the same coordinator host and directory as db-migrate.",
                )
            oceanbase_profile._register_official_dialect()
            engine = oceanbase_profile._create_engine(
                config.model_copy(update={"echo": False}), make_url(config.url.get_secret_value())
            )
            resources.push_async_callback(engine.dispose)
            directory = evidence_dir
            connection = await resources.enter_async_context(engine.connect())
            identity = await connection.run_sync(_oceanbase_identity)
            await connection.rollback()
            async with engine.connect() as contender:
                other_identity = await contender.run_sync(_oceanbase_identity)
                await contender.rollback()
                if other_identity != identity:
                    raise MigrationError(
                        "target_identity_unavailable", "Maintenance sessions reached different database identities."
                    )
            lock = await resources.enter_async_context(
                oceanbase_migration_lock(
                    connection,
                    database_id=identity.database_id,
                    directory=directory,
                    acknowledged_run=acknowledge_previous_run,
                )
            )
            # Guard each batch, including its commit after a potentially long embedding call.
            for boundary in ("begin", "commit"):
                event.listen(engine.sync_engine, boundary, lock.verify_sync)
                resources.callback(event.remove, engine.sync_engine, boundary, lock.verify_sync)
        database = AsyncDatabase.attach(engine)
        resources.push_async_callback(database.close)
        # Validate maintenance state, but leave Experience data repairable.
        evidence = await asyncio.to_thread(_Journal(directory, identity).read)
        if evidence is not None and evidence.state != "complete":
            raise MigrationError(
                "recovery_required", "Complete the recorded database migration before rebuilding Experience."
            )
        await asyncio.to_thread(require_completed_domain_maintenance, directory, identity)
        yield database
