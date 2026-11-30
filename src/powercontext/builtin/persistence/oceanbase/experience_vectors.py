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

"""Persistent native Experience vectors for OceanBase and embedded seekDB."""

from typing import cast

from pyobvector import VectorIndex
from sqlalchemy import BigInteger, Column, MetaData, Table, UniqueConstraint, bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection
from typing_extensions import override

from powercontext.artifacts import ArtifactRef
from powercontext.artifacts.search import ArtifactSearchUnavailable
from powercontext.builtin.artifacts.experience import EXPERIENCE_VECTOR_CHANNELS
from powercontext.builtin.artifacts.memory import EmbeddingProfile
from powercontext.builtin.persistence.experience_vectors import (
    VALID_EXPERIENCE_CHANNELS_SQL,
    ExperienceVectorIndex,
)
from powercontext.builtin.persistence.oceanbase.vector import OceanBaseVector
from powercontext.builtin.persistence.oceanbase.vector_index import ensure_vector_index
from powercontext.builtin.persistence.schema import create_tables
from powercontext.builtin.persistence.tables import identity_string
from powercontext.limits import MAX_ARTIFACT_ID_LENGTH, MAX_SCOPE_ID_LENGTH


class OceanBaseExperienceVectorIndex(ExperienceVectorIndex):
    def __init__(self, profile: EmbeddingProfile) -> None:
        super().__init__(profile)
        self.table = Table(
            "pc_experience_embeddings",
            MetaData(),
            Column("vector_id", BigInteger, primary_key=True, autoincrement=True),
            Column("scope_id", identity_string(MAX_SCOPE_ID_LENGTH), nullable=False),
            Column("artifact_id", identity_string(MAX_ARTIFACT_ID_LENGTH), nullable=False),
            Column("channel", identity_string(32), nullable=False),
            Column("revision", BigInteger, nullable=False),
            Column("profile_fingerprint", identity_string(64), nullable=False),
            Column("embedding_input_hash", identity_string(64), nullable=False),
            Column("embedding", OceanBaseVector(profile.dimension), nullable=False),
            UniqueConstraint("scope_id", "artifact_id", "channel", name="uq_pc_experience_embeddings_identity"),
        )
        self.tables = (self.table,)
        self._index = VectorIndex(
            "ix_pc_experience_embeddings_embedding", self.table.c.embedding, params="distance=l2,type=hnsw"
        )
        # initialize() owns this derived index, including its lock-conflict recovery.
        self.table.indexes.remove(self._index)

    @override
    async def initialize(self, connection: AsyncConnection) -> None:
        await create_tables(connection, self.tables)
        profile = cast(EmbeddingProfile, self.profile)
        actual = await connection.scalar(
            text(
                "SELECT data_type FROM information_schema.columns WHERE table_schema=DATABASE() "
                "AND table_name='pc_experience_embeddings' AND column_name='embedding'"
            )
        )
        if str(actual).upper() != f"VECTOR({profile.dimension})":
            raise ArtifactSearchUnavailable(
                "experience", "Experience vector columns differ from the configured profile; migrate storage offline."
            )
        await ensure_vector_index(connection, self._index)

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
        statement = text(
            "INSERT INTO pc_experience_embeddings "
            "(scope_id,artifact_id,channel,revision,profile_fingerprint,embedding_input_hash,embedding) "
            "SELECT :scope,:artifact,:channel,:revision,:profile,:input_hash,:embedding FROM DUAL WHERE EXISTS "
            "(SELECT 1 FROM pc_artifact_heads WHERE scope_id=:scope AND family='experience' "
            "AND artifact_id=:artifact AND revision=:revision) "
            "ON DUPLICATE KEY UPDATE revision=VALUES(revision),profile_fingerprint=VALUES(profile_fingerprint), "
            "embedding_input_hash=VALUES(embedding_input_hash),embedding=VALUES(embedding)"
        ).bindparams(bindparam("embedding", type_=self.table.c.embedding.type))
        await connection.execute(
            statement,
            {
                "scope": scope,
                "artifact": ref.artifact_id,
                "channel": channel,
                "revision": ref.revision,
                "profile": self.fingerprint,
                "input_hash": input_hash,
                "embedding": vector,
            },
        )

    @override
    async def rebuild_helper(self, connection: AsyncConnection, *, scope_id: str | None = None) -> None:
        # Native VECTOR indexes are maintained by the database during DML.
        await connection.execute(
            text(
                "DELETE p FROM pc_experience_embeddings p LEFT JOIN pc_artifact_heads h "
                "ON h.scope_id=p.scope_id AND h.family='experience' AND h.artifact_id=p.artifact_id "
                "AND h.revision=p.revision AND h.lifecycle_state='active' "
                "WHERE (:scope IS NULL OR p.scope_id=:scope) "
                f"AND (h.artifact_id IS NULL OR p.channel NOT IN {VALID_EXPERIENCE_CHANNELS_SQL} "
                "OR p.profile_fingerprint<>:profile)"
            ),
            {"scope": scope_id, "profile": self.fingerprint},
        )

    @override
    async def search(
        self, connection: AsyncConnection, scope: str, query: tuple[float, ...], limit: int
    ) -> list[tuple[ArtifactRef, float]]:
        await self.validate_current(connection, scope_id=scope)
        raw_limit = limit * len(EXPERIENCE_VECTOR_CHANNELS)
        statement = text(
            "WITH candidates AS ("  # noqa: S608 -- Fixed channels.
            "SELECT p.artifact_id,p.revision,l2_distance(p.embedding,:query) AS distance "
            "FROM pc_experience_embeddings p WHERE p.scope_id=:scope "
            f"AND p.channel IN {VALID_EXPERIENCE_CHANNELS_SQL} AND p.profile_fingerprint=:profile "
            "AND EXISTS (SELECT 1 FROM pc_artifact_heads h WHERE h.scope_id=p.scope_id "
            "AND h.family='experience' AND h.artifact_id=p.artifact_id AND h.revision=p.revision "
            "AND h.lifecycle_state='active') "
            "ORDER BY l2_distance(p.embedding,:query) APPROXIMATE LIMIT :raw_limit PARAMETERS(ef_search=1000)) "
            "SELECT artifact_id,revision,MIN(distance) AS distance FROM candidates "
            "GROUP BY artifact_id,revision ORDER BY distance,artifact_id LIMIT :limit"
        ).bindparams(bindparam("query", type_=self.table.c.embedding.type))
        rows = await connection.execute(
            statement,
            {
                "scope": scope,
                "profile": self.fingerprint,
                "query": query,
                "raw_limit": raw_limit,
                "limit": limit,
            },
        )
        return [
            (ArtifactRef(family="experience", artifact_id=artifact, revision=revision), float(distance))
            for artifact, revision, distance in rows
        ]
