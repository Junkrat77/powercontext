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

"""Prepare Experience embeddings before publishing their transactional projections."""

import hashlib
from collections.abc import Callable
from contextlib import nullcontext
from itertools import groupby
from typing import cast

from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncConnection

from powercontext.builtin.artifacts.experience import Experience, ExperienceContent, experience_search_text
from powercontext.builtin.artifacts.memory.canonical import canonical_embedding
from powercontext.builtin.inference import EmbeddingModel, InvalidInferenceOutputError
from powercontext.builtin.inference.usage import UsageReporter, bind_usage_reporter
from powercontext.builtin.persistence.database import AsyncDatabase
from powercontext.builtin.persistence.experience_index import ExperienceIndex
from powercontext.builtin.persistence.experience_vectors import ExperienceVectorIndex
from powercontext.builtin.statistics import ModelUsagePurpose


class ExperienceProjection(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: ExperienceContent
    vector: tuple[float, ...] | None = None

    @property
    def input_text(self) -> str:
        return experience_search_text(self.content)

    @property
    def input_hash(self) -> str:
        return hashlib.sha256(self.input_text.encode()).hexdigest()


class ExperienceProjectionPublisher:
    def __init__(
        self,
        index: ExperienceIndex,
        vectors: ExperienceVectorIndex | None = None,
        model: EmbeddingModel | None = None,
        *,
        batch_size: int = 10,
        usage_reporter: Callable[[str], UsageReporter] | None = None,
    ) -> None:
        self.index = index
        self.vectors = vectors
        self.model = model
        self.batch_size = batch_size
        self._usage_reporter = usage_reporter

    async def prepare(self, content: ExperienceContent, *, usage_scope_id: str | None = None) -> ExperienceProjection:
        return (await self.prepare_many((content,), usage_scope_id=usage_scope_id))[0]

    async def prepare_many(
        self, contents: tuple[ExperienceContent, ...], *, usage_scope_id: str | None = None
    ) -> tuple[ExperienceProjection, ...]:
        inputs = tuple(experience_search_text(content) for content in contents)
        profile = None if self.vectors is None else self.vectors.profile
        if profile is None:
            return tuple(ExperienceProjection(content=content) for content in contents)
        model = self.model
        if model is None or model.profile != profile:
            raise InvalidInferenceOutputError("embed", "Experience embedding profile does not match index")
        with (
            bind_usage_reporter(
                self._usage_reporter(usage_scope_id), embedding_purpose=ModelUsagePurpose.EXPERIENCE_INDEXING
            )
            if self._usage_reporter is not None and usage_scope_id is not None
            else nullcontext()
        ):
            result = await model.embed(inputs)
        if len(result.vectors) != len(inputs):
            raise InvalidInferenceOutputError("embed", "provider returned the wrong vector count")
        try:
            vectors = tuple(
                canonical_embedding(vector, dimension=profile.dimension, normalization=profile.normalization)
                for vector in result.vectors
            )
        except (ValueError, TypeError):
            raise InvalidInferenceOutputError("embed", "provider returned an invalid Experience vector") from None
        return tuple(
            ExperienceProjection(content=content, vector=vector)
            for content, vector in zip(contents, vectors, strict=True)
        )

    async def publish(
        self, connection: AsyncConnection, scope: str, experience: Experience, projection: ExperienceProjection
    ) -> None:
        await self.index.replace(connection, scope, experience)
        if self.vectors is not None:
            if projection.vector is None:
                await self.vectors.remove(connection, scope, experience.artifact_id)
            else:
                await self.vectors.replace(
                    connection, scope, experience.as_ref(), projection.vector, projection.input_hash
                )

    async def remove(self, connection: AsyncConnection, scope: str, artifact_id: str) -> None:
        await self.index.remove(connection, scope, artifact_id)
        if self.vectors is not None:
            await self.vectors.remove(connection, scope, artifact_id)

    async def backfill(self, database: AsyncDatabase, *, scope_id: str | None = None) -> int:
        vectors = self.vectors
        if vectors is None or vectors.profile is None:
            return 0
        rebuilt = 0
        while True:
            async with database.transaction() as connection:
                batch = await vectors.missing(connection, self.batch_size, scope_id=scope_id)
            if not batch:
                return rebuilt
            for scope, entries in groupby(batch, key=lambda entry: entry[0]):
                records = tuple(entries)
                projections = await self.prepare_many(tuple(content for _, _, content in records), usage_scope_id=scope)
                async with database.transaction() as connection:
                    for (_, ref, _), projection in zip(records, projections, strict=True):
                        await vectors.replace(
                            connection, scope, ref, cast(tuple[float, ...], projection.vector), projection.input_hash
                        )
                rebuilt += len(records)
