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

"""Shared exact-head identity and readiness for persistent Experience vectors."""

import hashlib
from abc import ABC, abstractmethod

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from powercontext.artifacts import ArtifactRef
from powercontext.artifacts.search import ArtifactSearchUnavailable
from powercontext.builtin.artifacts.experience import (
    EXPERIENCE_VECTOR_CHANNELS,
    EXPERIENCE_VECTOR_RECIPE,
    ExperienceContent,
)
from powercontext.builtin.artifacts.memory import EmbeddingProfile
from powercontext.builtin.persistence.codec import load_model, stored_bytes

REQUIRED_EXPERIENCE_CHANNELS_SQL = " UNION ALL ".join(
    f"SELECT '{channel}' AS channel" for channel in EXPERIENCE_VECTOR_CHANNELS
)
VALID_EXPERIENCE_CHANNELS_SQL = "(" + ", ".join(f"'{channel}'" for channel in EXPERIENCE_VECTOR_CHANNELS) + ")"


def experience_profile_fingerprint(profile: EmbeddingProfile) -> str:
    return hashlib.sha256(f"{EXPERIENCE_VECTOR_RECIPE}\n{profile.model_dump_json()}".encode()).hexdigest()


class ExperienceVectorIndex(ABC):
    valid_embedding_sql = "p.embedding IS NOT NULL"

    def __init__(self, profile: EmbeddingProfile | None) -> None:
        self.profile = profile
        self.fingerprint = None if profile is None else experience_profile_fingerprint(profile)

    @abstractmethod
    async def initialize(self, connection: AsyncConnection) -> None: ...

    @abstractmethod
    async def replace(
        self,
        connection: AsyncConnection,
        scope: str,
        ref: ArtifactRef,
        channel: str,
        vector: tuple[float, ...],
        input_hash: str,
    ) -> None: ...

    @abstractmethod
    async def rebuild_helper(self, connection: AsyncConnection, *, scope_id: str | None = None) -> None: ...

    @abstractmethod
    async def search(
        self, connection: AsyncConnection, scope: str, query: tuple[float, ...], limit: int
    ) -> list[tuple[ArtifactRef, float]]: ...

    async def remove(self, connection: AsyncConnection, scope: str, artifact_id: str) -> None:
        await connection.execute(
            text("DELETE FROM pc_experience_embeddings WHERE scope_id=:scope AND artifact_id=:artifact"),
            {"scope": scope, "artifact": artifact_id},
        )

    async def missing(
        self, connection: AsyncConnection, limit: int, *, scope_id: str | None = None
    ) -> tuple[tuple[str, ArtifactRef, ExperienceContent], ...]:
        rows = await connection.execute(
            text(
                "SELECT h.scope_id,h.artifact_id,h.revision,a.content FROM pc_artifact_heads h "  # noqa: S608 -- Fixed backend predicate.
                "JOIN pc_artifacts a ON a.scope_id=h.scope_id AND a.family=h.family "
                "AND a.artifact_id=h.artifact_id AND a.revision=h.revision "
                "WHERE h.family='experience' AND h.lifecycle_state='active' "
                "AND (:scope IS NULL OR h.scope_id=:scope) "
                f"AND EXISTS (SELECT 1 FROM ({REQUIRED_EXPERIENCE_CHANNELS_SQL}) c "
                "WHERE NOT EXISTS (SELECT 1 FROM pc_experience_embeddings p "
                "WHERE p.scope_id=h.scope_id AND p.artifact_id=h.artifact_id AND p.channel=c.channel "
                "AND p.revision=h.revision AND p.profile_fingerprint=:profile "
                f"AND {self.valid_embedding_sql})) "
                "ORDER BY h.scope_id,h.artifact_id LIMIT :limit"
            ),
            {
                "profile": self.fingerprint,
                "length": 0 if self.profile is None else self.profile.dimension * 4,
                "limit": limit,
                "scope": scope_id,
            },
        )
        return tuple(
            (
                scope,
                ArtifactRef(family="experience", artifact_id=artifact, revision=revision),
                load_model(
                    ExperienceContent, stored_bytes(content, column="content"), kind="artifact", name="experience"
                ),
            )
            for scope, artifact, revision, content in rows
        )

    async def validate_current(self, connection: AsyncConnection, *, scope_id: str | None = None) -> None:
        """Require vectors for active heads without loading content or invoking a model."""
        missing = await connection.scalar(
            text(
                "SELECT 1 FROM pc_artifact_heads h "  # noqa: S608 -- Fixed backend predicate.
                f"CROSS JOIN ({REQUIRED_EXPERIENCE_CHANNELS_SQL}) c "
                "LEFT JOIN pc_experience_embeddings p "
                "ON p.scope_id=h.scope_id AND p.artifact_id=h.artifact_id AND p.channel=c.channel "
                f"AND p.revision=h.revision AND p.profile_fingerprint=:profile AND {self.valid_embedding_sql} "
                "WHERE (:scope IS NULL OR h.scope_id=:scope) AND h.family='experience' "
                "AND h.lifecycle_state='active' AND p.artifact_id IS NULL LIMIT 1"
            ),
            {
                "scope": scope_id,
                "profile": self.fingerprint,
                "length": 0 if self.profile is None else self.profile.dimension * 4,
            },
        )
        if missing:
            raise ArtifactSearchUnavailable(
                "experience",
                "Experience vectors are incomplete or do not match the configured profile. Stop writers and run "
                "powercontext server experience-rebuild-projection --maintenance-confirmed "
                "with the deployment's --env-file.",
            )
