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

"""Persistent Experience embeddings and their native SQLite search helper."""

import struct
from collections.abc import Sequence
from typing import cast

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection
from typing_extensions import override

from powercontext.artifacts import ArtifactRef
from powercontext.builtin.artifacts.experience import EXPERIENCE_VECTOR_CHANNELS
from powercontext.builtin.artifacts.memory import EmbeddingProfile
from powercontext.builtin.persistence.experience_vectors import (
    VALID_EXPERIENCE_CHANNELS_SQL,
    ExperienceVectorIndex,
    experience_profile_fingerprint,
)
from powercontext.builtin.persistence.migrations.vector_profile import load_sqlite_vector_extension

EXPERIENCE_VECTOR_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS pc_experience_embeddings ("
    "vector_id INTEGER PRIMARY KEY, scope_id TEXT NOT NULL, artifact_id TEXT NOT NULL, channel TEXT NOT NULL, "
    "revision INTEGER NOT NULL, profile_fingerprint TEXT NOT NULL, embedding_input_hash TEXT NOT NULL, "
    "embedding BLOB NOT NULL, UNIQUE (scope_id, artifact_id, channel))",
    "CREATE TRIGGER IF NOT EXISTS pc_experience_embeddings_head_delete AFTER DELETE ON pc_artifact_heads "
    "WHEN old.family = 'experience' BEGIN DELETE FROM pc_experience_embeddings "
    "WHERE scope_id = old.scope_id AND artifact_id = old.artifact_id; END",
)


def pack_experience_vector(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def experience_vector_schema(profile: EmbeddingProfile) -> tuple[str, ...]:
    fingerprint = experience_profile_fingerprint(profile)
    create = (
        "CREATE VIRTUAL TABLE pc_experience_vec USING vec0("
        "scope_id TEXT PARTITION KEY, embedding float[" + str(profile.dimension) + "] "
        "/* " + fingerprint + " */)"
    )
    insert = (
        "INSERT INTO pc_experience_vec(rowid, scope_id, embedding) "  # noqa: S608
        "SELECT p.rowid, p.scope_id, p.embedding FROM pc_experience_embeddings p "
        "JOIN pc_artifact_heads h ON h.scope_id=p.scope_id AND h.family='experience' "
        "AND h.artifact_id=p.artifact_id AND h.revision=p.revision "
        "WHERE h.lifecycle_state='active' AND p.channel IN "
        + VALID_EXPERIENCE_CHANNELS_SQL
        + " AND p.profile_fingerprint='"
        + fingerprint
        + "' "
    )
    statements = [create]
    for event in ("INSERT", "UPDATE", "DELETE"):
        body = ""
        if event != "INSERT":
            body += "DELETE FROM pc_experience_vec WHERE rowid=old.rowid; "
        if event != "DELETE":
            body += insert + "AND p.rowid=new.rowid; "
        statements.append(
            f"CREATE TRIGGER pc_experience_vec_{event.lower()} AFTER {event} ON pc_experience_embeddings "
            f"BEGIN {body}END"
        )
    statements.append(
        "CREATE TRIGGER pc_experience_vec_head_update AFTER UPDATE OF revision, lifecycle_state ON pc_artifact_heads "  # noqa: S608
        "WHEN new.family='experience' BEGIN DELETE FROM pc_experience_vec WHERE rowid IN "
        "(SELECT rowid FROM pc_experience_embeddings WHERE scope_id=new.scope_id AND artifact_id=new.artifact_id); "
        + insert
        + "AND p.scope_id=new.scope_id AND p.artifact_id=new.artifact_id; END"
    )
    return tuple(statements)


class SQLiteExperienceVectorIndex(ExperienceVectorIndex):
    valid_embedding_sql = "length(p.embedding)=:length"

    @override
    async def initialize(self, connection: AsyncConnection) -> None:
        for statement in EXPERIENCE_VECTOR_SCHEMA:
            await connection.exec_driver_sql(statement)
        existing = await connection.scalar(text("SELECT sql FROM sqlite_master WHERE name='pc_experience_vec'"))
        statements = () if self.profile is None else experience_vector_schema(self.profile)
        if existing == (statements[0] if statements else None):
            return
        if existing:
            await connection.run_sync(load_sqlite_vector_extension)
            for suffix in ("insert", "update", "delete", "head_update"):
                await connection.exec_driver_sql(f"DROP TRIGGER IF EXISTS pc_experience_vec_{suffix}")
            await connection.exec_driver_sql("DROP TABLE pc_experience_vec")
        for statement in statements:
            await connection.exec_driver_sql(statement)
        if statements:
            await connection.execute(
                text(
                    "INSERT INTO pc_experience_vec(rowid,scope_id,embedding) "  # noqa: S608 -- Fixed channels.
                    "SELECT p.rowid,p.scope_id,p.embedding FROM pc_experience_embeddings p "
                    "JOIN pc_artifact_heads h ON h.scope_id=p.scope_id AND h.family='experience' "
                    "AND h.artifact_id=p.artifact_id AND h.revision=p.revision "
                    f"WHERE h.lifecycle_state='active' AND p.channel IN {VALID_EXPERIENCE_CHANNELS_SQL} "
                    "AND p.profile_fingerprint=:profile"
                ),
                {"profile": self.fingerprint},
            )

    @override
    async def replace(
        self,
        connection: AsyncConnection,
        scope: str,
        ref: ArtifactRef,
        channel: str,
        vector: tuple[float, ...],
        input_hash: str,
    ) -> None:
        await connection.execute(
            text(
                "INSERT INTO pc_experience_embeddings "
                "(scope_id,artifact_id,channel,revision,profile_fingerprint,embedding_input_hash,embedding) "
                "SELECT :scope,:artifact,:channel,:revision,:profile,:input_hash,:embedding WHERE EXISTS "
                "(SELECT 1 FROM pc_artifact_heads WHERE scope_id=:scope AND family='experience' "
                "AND artifact_id=:artifact AND revision=:revision) "
                "ON CONFLICT(scope_id,artifact_id,channel) DO UPDATE SET revision=excluded.revision, "
                "profile_fingerprint=excluded.profile_fingerprint, embedding_input_hash=excluded.embedding_input_hash, "
                "embedding=excluded.embedding"
            ),
            {
                "scope": scope,
                "artifact": ref.artifact_id,
                "channel": channel,
                "revision": ref.revision,
                "profile": self.fingerprint,
                "input_hash": input_hash,
                "embedding": pack_experience_vector(vector),
            },
        )

    @override
    async def rebuild_helper(self, connection: AsyncConnection, *, scope_id: str | None = None) -> None:
        """Discard obsolete projections and restore native rows during offline maintenance."""
        profile = cast(EmbeddingProfile, self.profile)
        for statement in EXPERIENCE_VECTOR_SCHEMA:
            await connection.exec_driver_sql(statement)
        parameters = {"scope": scope_id, "profile": self.fingerprint, "length": profile.dimension * 4}
        await connection.execute(
            text(
                "DELETE FROM pc_experience_embeddings AS p WHERE (:scope IS NULL OR p.scope_id=:scope) "  # noqa: S608
                f"AND (p.channel NOT IN {VALID_EXPERIENCE_CHANNELS_SQL} "
                "OR p.profile_fingerprint<>:profile OR length(p.embedding)<>:length OR NOT EXISTS "
                "(SELECT 1 FROM pc_artifact_heads h WHERE h.scope_id=p.scope_id AND h.family='experience' "
                "AND h.artifact_id=p.artifact_id AND h.revision=p.revision AND h.lifecycle_state='active'))"
            ),
            parameters,
        )
        await self.initialize(connection)
        await connection.execute(
            text("DELETE FROM pc_experience_vec WHERE :scope IS NULL OR scope_id=:scope"), parameters
        )
        await connection.execute(
            text(
                "INSERT INTO pc_experience_vec(rowid,scope_id,embedding) "  # noqa: S608 -- Fixed channels.
                "SELECT p.rowid,p.scope_id,p.embedding FROM pc_experience_embeddings p "
                "JOIN pc_artifact_heads h ON h.scope_id=p.scope_id AND h.family='experience' "
                "AND h.artifact_id=p.artifact_id AND h.revision=p.revision "
                f"WHERE h.lifecycle_state='active' AND p.channel IN {VALID_EXPERIENCE_CHANNELS_SQL} "
                "AND p.profile_fingerprint=:profile "
                "AND (:scope IS NULL OR p.scope_id=:scope)"
            ),
            parameters,
        )

    @override
    async def search(
        self, connection: AsyncConnection, scope: str, query: tuple[float, ...], limit: int
    ) -> list[tuple[ArtifactRef, float]]:
        await self.validate_current(connection, scope_id=scope)
        raw_limit = limit * len(EXPERIENCE_VECTOR_CHANNELS)
        rows = await connection.execute(
            text(
                "WITH nearest AS (SELECT rowid,distance FROM pc_experience_vec "
                "WHERE scope_id=:scope AND embedding MATCH :query AND k=:raw_limit) "
                "SELECT p.artifact_id,p.revision,MIN(n.distance) AS distance FROM nearest n "
                "JOIN pc_experience_embeddings p ON p.rowid=n.rowid "
                "GROUP BY p.artifact_id,p.revision ORDER BY distance,p.artifact_id LIMIT :limit"
            ),
            {
                "scope": scope,
                "query": pack_experience_vector(query),
                "raw_limit": raw_limit,
                "limit": limit,
            },
        )
        return [
            (ArtifactRef(family="experience", artifact_id=artifact, revision=revision), float(distance))
            for artifact, revision, distance in rows
        ]
