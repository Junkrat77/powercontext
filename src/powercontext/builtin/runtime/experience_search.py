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

"""Text, vector and hybrid recall over approved Experience heads."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter
from typing import Literal, cast

from sqlalchemy.ext.asyncio import AsyncConnection

from powercontext.artifacts import ArtifactRef
from powercontext.artifacts.fusion import FusionCandidate, FusionChannel, RrfParameters, fuse_rrf
from powercontext.artifacts.search import (
    ArtifactSearchContractError,
    ArtifactSearchExecutionContext,
    ArtifactSearchMatch,
    ArtifactSearchUnavailable,
    ArtifactSearchUnsupported,
    ChannelScore,
)
from powercontext.builtin.artifacts.experience import (
    Experience,
    ExperienceSearchHit,
    ExperienceSearchOutcome,
    ExperienceSearchRequest,
)
from powercontext.builtin.artifacts.memory.canonical import canonical_embedding
from powercontext.builtin.artifacts.memory.models import EmbeddingProfile, MemoryQueryEmbedding
from powercontext.builtin.artifacts.search import (
    DEFAULT_ADMISSION_FLOOR,
    DEFAULT_RECALL_CHANNEL_WEIGHTS,
    AdmissionCounts,
    AdmissionFloor,
    RecallChannelWeights,
    unit_l2_cosine_similarity,
)
from powercontext.builtin.authz import AccessDeniedError
from powercontext.builtin.inference import (
    EmbeddingModel,
    EmbeddingResult,
    InferenceTimeoutError,
    InferenceUnavailableError,
    InvalidInferenceOutputError,
)
from powercontext.builtin.inference.protocols import embed_query
from powercontext.builtin.persistence.artifacts import ArtifactRepository
from powercontext.builtin.persistence.database import AsyncDatabase
from powercontext.builtin.persistence.errors import RepositoryNotFoundError
from powercontext.builtin.persistence.experience_index import ExperienceIndex, experience_search_hits
from powercontext.builtin.persistence.experience_vectors import ExperienceVectorIndex
from powercontext.builtin.sources import validate_scope_id

_Identity = tuple[str, int]


@dataclass
class _EmbeddingAttempt:
    timeout_seconds: float | None = None
    calls: int = 0
    waited: float = 0.0
    query: MemoryQueryEmbedding | None = None

    async def run(self, request: Callable[[], Awaitable[EmbeddingResult]]) -> EmbeddingResult:
        remaining = None if self.timeout_seconds is None else self.timeout_seconds - self.waited
        if remaining is not None and remaining <= 0:
            raise TimeoutError
        self.calls += 1
        started = perf_counter()
        try:
            async with asyncio.timeout(remaining):
                return await request()
        finally:
            self.waited += perf_counter() - started


class ExperienceArtifactSearcher:
    """Own Experience request controls and exact final-result reads."""

    family = Experience.family
    request_type = ExperienceSearchRequest

    def __init__(
        self,
        database: AsyncDatabase,
        artifacts: ArtifactRepository,
        index: ExperienceIndex,
        *,
        embedding_model: EmbeddingModel | None = None,
        vector_index: ExperienceVectorIndex | None = None,
        recall_channel_weights: RecallChannelWeights = DEFAULT_RECALL_CHANNEL_WEIGHTS,
    ) -> None:
        self._database = database
        self._artifacts = artifacts
        self._index = index
        self._embedding = embedding_model
        self._profile = None if embedding_model is None else embedding_model.profile.model_copy()
        self._vector_index = vector_index
        self.recall_channel_weights = recall_channel_weights

    def _default_fusion(self, mode: str) -> RrfParameters:
        if mode == "hybrid":
            return RrfParameters(
                weights={"text": self.recall_channel_weights.fts, "vector": self.recall_channel_weights.vector}
            )
        return RrfParameters()

    @property
    def hybrid_available(self) -> bool:
        return (
            self.family in self._index.families
            and self._vector_index is not None
            and self._vector_index.profile == self._profile
            and self._embedding is not None
            and self._profile == self._embedding.profile
            and self._embedding.profile.normalization == "unit"
        )

    async def search(
        self,
        scope_id: str,
        request: ExperienceSearchRequest,
        /,
        *,
        execution_context: ArtifactSearchExecutionContext | None = None,
    ) -> ExperienceSearchOutcome:
        if self.family not in self._index.families:
            raise ArtifactSearchUnsupported(self.family, field="mode")
        scope = validate_scope_id(scope_id)
        if request.mode in {"vector", "hybrid"}:
            if not self.hybrid_available:
                raise ArtifactSearchUnsupported(self.family, field="mode")
            async with self._read(scope, execution_context) as connection:
                if self._vector_index is not None:
                    await self._vector_index.validate_current(connection, scope_id=scope)
            try:
                outcome = await self._hybrid(
                    scope,
                    request.query,
                    request.limit,
                    request.admission.as_floor(),
                    _EmbeddingAttempt(),
                    min_score=request.min_score,
                    mode=request.mode,
                    fusion=None if request.fusion is None else request.fusion_parameters(),
                )
            except TimeoutError as error:
                if isinstance(error, InferenceTimeoutError):
                    raise
                raise InferenceUnavailableError("embed", "Experience embedding request timed out") from None
            if outcome is None:
                raise ArtifactSearchContractError(self.family, "explicit vector search requires embedding")
            return outcome
        if request.fusion is not None:
            try:
                async with self._read(scope, execution_context) as connection:
                    return await self._rank_hybrid(
                        connection,
                        scope,
                        request.query,
                        None,
                        request.limit,
                        request.admission.as_floor(),
                        request.min_score,
                        mode="text",
                        fusion=request.fusion_parameters(),
                    )
            except RepositoryNotFoundError as error:
                raise ArtifactSearchContractError(self.family, "selected exact Artifact revision is missing") from error
        return await self._text(
            scope,
            request.query,
            request.limit,
            request.admission.as_floor(),
            execution_context,
            min_score=request.min_score,
            hydrate=True,
        )

    async def recall_hybrid(
        self,
        scope_id: str,
        query: str,
        limit: int,
        *,
        admission: AdmissionFloor | None,
        query_embedding: MemoryQueryEmbedding | None,
        allow_embedding: bool,
        embedding_timeout_seconds: float,
        execution_context: ArtifactSearchExecutionContext | None,
    ) -> ExperienceSearchOutcome:
        """Try bounded hybrid recall and read text when vectors or embedding are unavailable."""
        async with self._read(scope_id, execution_context) as connection:
            if self._vector_index is not None:
                try:
                    await self._vector_index.validate_current(connection, scope_id=scope_id)
                except ArtifactSearchUnavailable:
                    outcome = await self._text_in_connection(connection, scope_id, query, limit, admission)
                    return replace(outcome, query_embedding=query_embedding)
        attempt = _EmbeddingAttempt(embedding_timeout_seconds, query=query_embedding)
        fallback = None
        try:
            outcome = await self._hybrid(
                scope_id,
                query,
                limit,
                admission or DEFAULT_ADMISSION_FLOOR,
                attempt,
                allow_embedding=allow_embedding,
            )
        except (TimeoutError, InferenceUnavailableError) as error:
            fallback = "inference_timeout" if isinstance(error, TimeoutError) else "inference_unavailable"
            outcome = None
        if outcome is None:
            # Scope authorization completed before the recoverable embedding attempt.
            outcome = await self._text(scope_id, query, limit, admission, None)
        return replace(
            outcome,
            query_embedding=attempt.query,
            embedding_calls=attempt.calls,
            embedding_wait_seconds=attempt.waited,
            embedding_fallback=fallback,
        )

    @asynccontextmanager
    async def _read(self, scope: str, context: ArtifactSearchExecutionContext | None) -> AsyncIterator[AsyncConnection]:
        access = None if context is None else context.access
        if context is not None and access is None and not context.trusted_local:
            raise AccessDeniedError
        audit = nullcontext() if access is None else access.defer_decision_audit()
        async with audit, self._database.transaction(consistent_snapshot=True) as connection:
            if context is not None and access is not None:
                await access.require_scope_read(context.principal, scope, connection=connection, context=context.audit)
            yield connection

    async def _text(
        self,
        scope: str,
        query: str,
        limit: int,
        admission: AdmissionFloor | None,
        execution_context: ArtifactSearchExecutionContext | None,
        *,
        min_score: float | None = None,
        hydrate: bool = False,
    ) -> ExperienceSearchOutcome:
        async with self._read(scope, execution_context) as connection:
            return await self._text_in_connection(
                connection, scope, query, limit, admission, min_score=min_score, hydrate=hydrate
            )

    async def _text_in_connection(
        self,
        connection: AsyncConnection,
        scope: str,
        query: str,
        limit: int,
        admission: AdmissionFloor | None,
        *,
        min_score: float | None = None,
        hydrate: bool = False,
    ) -> ExperienceSearchOutcome:
        rows = await self._index.search(connection, scope, "experience", query, limit, admission=admission)
        try:
            outcome = experience_search_hits(
                rows,
                query,
                limit,
                scope,
                admission=admission,
                min_score=min_score,
                require_scores=hydrate,
            )
            if not hydrate:
                return outcome
            by_ref = {
                (str(row["artifact_id"]), int(row["revision"])): row for row in rows if not row.get("is_rejected")
            }
            artifacts = await self._artifacts.decode_many(
                connection,
                scope,
                tuple(by_ref[(hit.artifact_ref.artifact_id, hit.artifact_ref.revision)] for hit in outcome.hits),
            )
        except RepositoryNotFoundError as error:
            raise ArtifactSearchContractError(self.family, "selected exact Artifact revision is missing") from error
        matches = tuple(
            ArtifactSearchMatch(hit.artifact_ref, cast(float, hit.retrieval_score), hit.channel_scores)
            for hit in outcome.hits
        )
        return replace(outcome, matches=matches, artifacts=cast(tuple[Experience, ...], artifacts))

    async def _hybrid(
        self,
        scope: str,
        query: str,
        limit: int,
        admission: AdmissionFloor,
        attempt: _EmbeddingAttempt,
        *,
        allow_embedding: bool = True,
        min_score: float | None = None,
        mode: str = "hybrid",
        fusion: RrfParameters | None = None,
    ) -> ExperienceSearchOutcome | None:
        model, profile = self._embedding, self._profile
        if not self.hybrid_available or model is None or profile is None:
            raise ArtifactSearchUnsupported(self.family, field="mode")
        reuse = attempt.query if attempt.query is not None and attempt.query.embedding_profile == profile else None
        if reuse is None:
            if not allow_embedding:
                return None
            result = await attempt.run(partial(embed_query, model, (query,)))
            reuse = MemoryQueryEmbedding(_checked_embeddings(result, 1, profile)[0], profile)
            attempt.query = reuse
        try:
            async with self._database.transaction(consistent_snapshot=True) as connection:
                return await self._rank_hybrid(
                    connection,
                    scope,
                    query,
                    reuse.query_vector,
                    limit,
                    admission,
                    min_score,
                    mode=mode,
                    fusion=self._default_fusion(mode) if fusion is None else fusion,
                )
        except RepositoryNotFoundError as error:
            raise ArtifactSearchContractError(self.family, "selected exact Artifact revision is missing") from error

    async def _rank_hybrid(
        self,
        connection: AsyncConnection,
        scope: str,
        query: str,
        query_vector: tuple[float, ...] | None,
        limit: int,
        admission: AdmissionFloor,
        min_score: float | None,
        *,
        mode: str,
        fusion: RrfParameters,
    ) -> ExperienceSearchOutcome:
        candidate_limit = max(32, limit * 4)
        rows = (
            await self._index.search(connection, scope, "experience", query, candidate_limit, admission=admission)
            if mode != "vector"
            else ()
        )
        lexical = experience_search_hits(rows, query, candidate_limit, scope, admission=admission, require_scores=True)
        distances = (
            await self._vector_index.search(connection, scope, query_vector, candidate_limit)
            if self._vector_index is not None and query_vector is not None
            else []
        )
        semantic = [
            (ref, distance)
            for ref, distance in distances
            if unit_l2_cosine_similarity(distance) >= admission.min_semantic_similarity
        ]
        channels: dict[_Identity, dict[str, ChannelScore]] = {
            _identity(hit.artifact_ref): dict(hit.channel_scores or {}) for hit in lexical.hits
        }
        text_ranking = tuple(
            FusionCandidate(_identity(hit.artifact_ref), rank) for rank, hit in enumerate(lexical.hits, 1)
        )
        vector_ranking = tuple(FusionCandidate(_identity(ref), rank) for rank, (ref, _) in enumerate(semantic, 1))
        for ref, distance in semantic:
            channels.setdefault(_identity(ref), {})["vector"] = ChannelScore(distance, "l2_distance", False)
        fused = fuse_rrf(
            tuple(
                FusionChannel(name, fusion.weights.get(name, 1.0), ranking)
                for name, ranking in (("text", text_ranking), ("vector", vector_ranking))
                if mode == "hybrid" or mode == name
            ),
            fusion,
            tie_break=lambda key: key,
        )
        selected = tuple(hit for hit in fused if min_score is None or hit.score >= min_score)[:limit]
        matches = tuple(
            ArtifactSearchMatch(
                ArtifactRef(family=self.family, artifact_id=hit.key[0], revision=hit.key[1]),
                hit.score,
                channels[hit.key],
            )
            for hit in selected
        )
        artifacts = cast(
            tuple[Experience, ...],
            await self._artifacts.get_many(connection, scope, tuple(match.artifact_ref for match in matches)),
        )
        hits = tuple(
            ExperienceSearchHit(
                artifact_ref=match.artifact_ref,
                content=artifact.content,
                retrieval_score=match.retrieval_score,
                channel_scores=channels[_identity(match.artifact_ref)],
            )
            for match, artifact in zip(matches, artifacts, strict=True)
        )
        observed = {
            (str(row["artifact_id"]), int(row["revision"])) for row in rows if row.get("artifact_id") is not None
        } | {_identity(ref) for ref, _ in distances}
        anonymous_rejections = sum(bool(row.get("is_rejected")) and row.get("artifact_id") is None for row in rows)
        rejected = len(observed - channels.keys()) + anonymous_rejections
        return ExperienceSearchOutcome(
            hits=hits,
            matches=matches,
            artifacts=artifacts,
            mode="fts" if mode == "text" else cast(Literal["vector", "hybrid"], mode),
            admission=AdmissionCounts(
                family=self.family,
                scope_id=scope,
                retrieved=len(channels) + rejected,
                admitted=len(channels),
                rejected=rejected,
            ),
        )


def _identity(ref: ArtifactRef) -> _Identity:
    return ref.artifact_id, ref.revision


def _checked_embeddings(
    result: EmbeddingResult, count: int, profile: EmbeddingProfile
) -> tuple[tuple[float, ...], ...]:
    if len(result.vectors) != count:
        raise InvalidInferenceOutputError("embed", "provider returned the wrong vector count")
    try:
        return tuple(
            canonical_embedding(vector, dimension=profile.dimension, normalization=profile.normalization)
            for vector in result.vectors
        )
    except (ValueError, TypeError):
        raise InvalidInferenceOutputError("embed", "provider returned an invalid Experience vector") from None


__all__ = ["ExperienceArtifactSearcher"]
