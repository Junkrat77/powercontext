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

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, ClassVar, cast

import pytest
from pydantic import BaseModel, ValidationError

from powercontext.artifacts import Artifact, ArtifactRef
from powercontext.artifacts.search import (
    ArtifactSearchContractError,
    ArtifactSearchExecutionContext,
    ArtifactSearchMatch,
    ArtifactSearchQuery,
    ArtifactSearchUnavailable,
    ArtifactSearchUnsupported,
)
from powercontext.builtin.artifacts.experience import ExperienceContent, ExperienceSearchRequest
from powercontext.builtin.artifacts.memory import EmbeddingProfile
from powercontext.builtin.artifacts.memory.models import MemoryQueryEmbedding
from powercontext.builtin.artifacts.search import InvalidSearchScore
from powercontext.builtin.artifacts.skill import Skill, SkillContent, SkillSearchHit
from powercontext.builtin.inference import EmbeddingResult, InferenceUnavailableError, InferenceUsage
from powercontext.builtin.persistence.artifact_governance import ArtifactGovernance, ArtifactLifecycleState
from powercontext.builtin.persistence.experience_index import NoExperienceIndex
from powercontext.builtin.persistence.sqlite import SQLiteConfig
from powercontext.builtin.persistence.sqlite.experience_index import SQLiteExperienceFTSIndex
from powercontext.builtin.runtime import (
    ApproveCandidateRequest,
    BuiltinConfig,
    BuiltinRuntime,
    CaptureSource,
    ContextAssembly,
    ContextAssemblySection,
    GetExperienceRequest,
    GetSkillRequest,
    InferenceConfig,
    PrepareContextRequest,
    PreparedContext,
    ProposeExperienceRequest,
    ProposeSkillRequest,
    RuntimeCapabilities,
    RuntimeConfig,
    open_builtin_contexts,
    open_builtin_runtime,
)
from powercontext.builtin.runtime.artifact_search import ArtifactSearchService
from powercontext.builtin.scope import ScopeDraft, ScopeNotFoundError


async def _scope(runtime: BuiltinRuntime) -> str:
    assert runtime.scopes is not None
    return (
        await runtime.scopes.create(ScopeDraft(title="Search", summary="Artifact tests", idempotency_key="search"))
    ).scope_id


def _content(family: str, marker: str) -> ExperienceContent | SkillContent:
    if family == "experience":
        return ExperienceContent(
            situation=marker, action="Inspect generated client", outcome="Correct contract", lesson="Validate"
        )
    return SkillContent(
        name="generated-client",
        description=marker,
        instructions="Inspect generated contract",
        validation=("Validate contract",),
    )


async def _approve(runtime: BuiltinRuntime, scope: str, family: str, marker: str, target: ArtifactRef | None = None):
    source = await runtime.sources.for_scope(scope).capture(
        CaptureSource(source_id=marker, content=marker, metadata={})
    )
    proposal = _content(family, marker)
    lineage = () if target is None else (target,)
    if isinstance(proposal, ExperienceContent):
        candidate = await runtime.experience.for_scope(scope).propose(
            ProposeExperienceRequest(proposal=proposal, sources=(source.source_ref,), artifacts=lineage, target=target)
        )
    else:
        candidate = await runtime.skill.for_scope(scope).propose(
            ProposeSkillRequest(proposal=proposal, sources=(source.source_ref,), artifacts=lineage, target=target)
        )
    approved = await runtime.review.for_scope(scope).approve(
        ApproveCandidateRequest(candidate_id=candidate.candidate_id, expected_version=candidate.version)
    )
    assert approved.result_artifact is not None
    return approved.result_artifact, source.source_ref


class _ExperienceEmbedding:
    profile = EmbeddingProfile(profile_id="experience-test", model="fixture", dimension=3)

    def __init__(self) -> None:
        self.documents: list[str] = []
        self.queries: list[str] = []
        self.unavailable = False

    async def embed(self, texts: tuple[str, ...], /) -> EmbeddingResult:
        self.documents.extend(texts)
        return EmbeddingResult(
            vectors=tuple(
                (2.0, 0.0, 0.0) if "compatible" in item or "undo deployment" in item else (0.0, 1.0, 0.0)
                for item in texts
            ),
            usage=InferenceUsage(requests=1, input_tokens=7 * len(texts)),
        )

    async def embed_query(self, texts: tuple[str, ...], /) -> EmbeddingResult:
        self.queries.extend(texts)
        if self.unavailable:
            raise InferenceUnavailableError("embed")
        return EmbeddingResult(
            vectors=((3.0, 0.0, 0.0),) * len(texts), usage=InferenceUsage(requests=1, input_tokens=3 * len(texts))
        )


@pytest.mark.parametrize("backend", ["sqlite", "seekdb"])
def test_experience_hybrid_ranks_both_channels(tmp_path, backend) -> None:
    from powercontext.builtin.persistence.seekdb import SeekDBConfig

    if backend == "seekdb":
        pytest.importorskip("pylibseekdb")
    config = BuiltinConfig(database=SQLiteConfig() if backend == "sqlite" else SeekDBConfig(path=tmp_path / "native"))

    async def scenario() -> None:
        embedding = _ExperienceEmbedding()
        async with open_builtin_runtime(config, embedding_model=embedding) as runtime:
            scope = await _scope(runtime)
            both, _ = await _approve(runtime, scope, "experience", "rollback compatible")
            lexical, _ = await _approve(runtime, scope, "experience", "rollback procedure")
            semantic, _ = await _approve(runtime, scope, "experience", "undo deployment")
            usage = (await runtime.statistics.for_scope(scope).overview()).usage
            indexing = next(item for item in usage.by_purpose if item.purpose == "experience_indexing")
            assert indexing.embedding.requests == 3
            assert indexing.embedding.input_tokens == 42
            application = runtime.artifacts.for_scope(scope)
            request = {"query": "rollback", "mode": "hybrid", "include_scores": True}

            result = await application.search("experience", request)
            assert result.matches[0].artifact_ref == both
            assert {match.artifact_ref.artifact_id for match in result.matches} == {
                both.artifact_id,
                semantic.artifact_id,
                lexical.artifact_id,
            }
            assert [match.artifact_ref for match in result.matches] == [item.as_ref() for item in result.artifacts]
            scores = {match.artifact_ref.artifact_id: set(match.channel_scores or {}) for match in result.matches}
            assert scores == {
                both.artifact_id: {"text", "vector"},
                semantic.artifact_id: {"vector"},
                lexical.artifact_id: {"text"},
            }
            assert len(embedding.documents) == 6

            vector = await application.search("experience", {**request, "mode": "vector"})
            assert {match.artifact_ref.artifact_id for match in vector.matches} == {
                both.artifact_id,
                semantic.artifact_id,
            }
            assert all(set(match.channel_scores or {}) == {"vector"} for match in vector.matches)
            weighted = await application.search(
                "experience", {**request, "fusion": {"method": "rrf", "params": {"weights": {"text": 0, "vector": 1}}}}
            )
            assert {match.artifact_ref.artifact_id for match in weighted.matches} == {
                both.artifact_id,
                semantic.artifact_id,
            }
            assert (await application.search("experience", {**request, "min_score": 0.75})).matches == result.matches[
                :1
            ]
            assert len(embedding.documents) == 6

    asyncio.run(scenario())


def test_experience_hybrid_authorizes_once_with_and_without_embedding_reuse() -> None:
    class Access:
        reads = 0
        audits = 0

        async def require_scope_read(self, *args, **kwargs):
            self.reads += 1

        @asynccontextmanager
        async def defer_decision_audit(self):
            self.audits += 1
            yield

    async def scenario() -> None:
        embedding = _ExperienceEmbedding()
        config = BuiltinConfig(database=SQLiteConfig())
        async with open_builtin_runtime(config, embedding_model=embedding) as runtime:
            scope = await _scope(runtime)
            await _approve(runtime, scope, "experience", "undo deployment")
            access = Access()
            context = ArtifactSearchExecutionContext(access=cast(Any, access))
            await runtime.artifacts.for_scope(scope).search(
                "experience", {"query": "rollback", "mode": "hybrid"}, execution_context=context
            )
            assert (access.reads, access.audits) == (1, 1)
            searcher = runtime._experience_hybrid_searcher
            assert searcher is not None
            outcome = await searcher.recall_hybrid(
                scope,
                "rollback",
                10,
                admission=None,
                query_embedding=MemoryQueryEmbedding((1.0, 0.0, 0.0), embedding.profile),
                allow_embedding=False,
                embedding_timeout_seconds=0,
                execution_context=context,
            )
            assert outcome.hits and outcome.embedding_calls == 0
            assert (access.reads, access.audits) == (2, 2)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("marker", "query"), [("rollback procedure", "rollback"), ("rollback compatible", "rollback deployment migration")]
)
def test_experience_hybrid_admission_counts_distinct_artifacts(marker, query) -> None:
    async def scenario() -> None:
        config = BuiltinConfig(database=SQLiteConfig())
        async with open_builtin_runtime(config, embedding_model=_ExperienceEmbedding()) as runtime:
            scope = await _scope(runtime)
            await _approve(runtime, scope, "experience", marker)
            searcher = runtime._experience_hybrid_searcher
            assert searcher is not None
            result = await searcher.search(scope, ExperienceSearchRequest(query=query, mode="hybrid"))
            assert result.admission is not None
            assert (result.admission.retrieved, result.admission.admitted, result.admission.rejected) == (1, 1, 0)

    asyncio.run(scenario())


def test_experience_archive_restore_is_vector_ready(tmp_path) -> None:
    class SingleTextEmbedding(_ExperienceEmbedding):
        async def embed(self, texts: tuple[str, ...], /) -> EmbeddingResult:
            assert len(texts) <= 1
            return await super().embed(texts)

    async def scenario() -> None:
        config = BuiltinConfig(database=SQLiteConfig(), inference=InferenceConfig(embedding_batch_size=1))
        archive = tmp_path / "experience.pcb"
        async with open_builtin_runtime(config, embedding_model=SingleTextEmbedding()) as source:
            scope = await _scope(source)
            original, _ = await _approve(source, scope, "experience", "undo deployment")
            second, _ = await _approve(source, scope, "experience", "rollback compatible")

            async def authorize(scopes: tuple[str, ...]) -> None:
                assert scopes == (scope,)

            assert source.archive is not None
            await source.archive.export([scope], archive, authorize=authorize)
        async with open_builtin_runtime(config, embedding_model=SingleTextEmbedding()) as target:
            assert target.archive is not None
            restored = await target.archive.restore(archive)
            assert restored.projections_ready
            result = await target.artifacts.for_scope(scope).search(
                "experience", {"query": "rollback", "mode": "vector"}
            )
            assert {(match.artifact_ref.artifact_id, match.artifact_ref.revision) for match in result.matches} == {
                (original.artifact_id, original.revision),
                (second.artifact_id, second.revision),
            }
            usage = (await target.statistics.for_scope(scope).overview()).usage
            indexing = next(item for item in usage.by_purpose if item.purpose == "experience_indexing")
            assert indexing.embedding.requests == 4
            assert indexing.embedding.input_tokens == 28

    asyncio.run(scenario())


def test_experience_missing_vectors_do_not_embed_on_startup(tmp_path) -> None:
    async def scenario() -> None:
        config = BuiltinConfig(database=SQLiteConfig(url=f"sqlite+aiosqlite:///{tmp_path / 'experience.db'}"))
        async with open_builtin_runtime(config) as runtime:
            scope = await _scope(runtime)
            original, _ = await _approve(runtime, scope, "experience", "rollback compatible")
        embedding = _ExperienceEmbedding()
        async with open_builtin_runtime(config, embedding_model=embedding) as runtime:
            assert not embedding.documents and not embedding.queries
            result = await runtime.artifacts.for_scope(scope).search("experience", {"query": "rollback"})
            assert [match.artifact_ref for match in result.matches] == [original]
            prepared = await runtime.context.for_scope(scope).prepare(
                PrepareContextRequest(
                    query="rollback",
                    assembly=ContextAssembly(sections=(ContextAssemblySection(family="experience", limit=2),)),
                    include_receipt=True,
                )
            )
            assert isinstance(prepared, PreparedContext)
            assert prepared.content is not None and "rollback compatible" in prepared.content
            assert prepared.receipt is not None
            assert any(
                group.family == "experience" and group.mode == "fts" for group in prepared.receipt.retrieval.searches
            )
            assert not embedding.documents and not embedding.queries
            for mode in ("vector", "hybrid"):
                with pytest.raises(ArtifactSearchUnavailable, match="experience-rebuild-projection"):
                    await runtime.artifacts.for_scope(scope).search("experience", {"query": "rollback", "mode": mode})
        assert not embedding.documents and not embedding.queries

    asyncio.run(scenario())


@pytest.mark.parametrize("scope_id", ["", " \t "])
def test_experience_projection_rebuild_cli_rejects_empty_scope(scope_id) -> None:
    from typer.testing import CliRunner

    from powercontext.cli.app import create_cli
    from powercontext.server.cli import app

    result = CliRunner().invoke(
        create_cli([app]),
        ["server", "experience-rebuild-projection", "--maintenance-confirmed", "--scope-id", scope_id],
    )
    assert result.exit_code == 2
    assert "--scope-id" in result.output
    assert "scope_id must not be empty" in result.output


@pytest.mark.parametrize("backend", ["sqlite", "seekdb"])
@pytest.mark.parametrize("projection_state", ["missing", "outdated_profile"])
def test_experience_projection_rebuild_cli(tmp_path, monkeypatch, projection_state, backend) -> None:
    import json

    from typer.testing import CliRunner

    from powercontext.builtin.persistence.migrations.deployment import deployment_runner
    from powercontext.builtin.persistence.seekdb import SeekDBConfig
    from powercontext.cli.app import create_cli
    from powercontext.server import cli as server_cli
    from powercontext.server.settings import ServerSettings

    if backend == "seekdb":
        pytest.importorskip("pylibseekdb")

    class SingleTextEmbedding(_ExperienceEmbedding):
        async def embed(self, texts: tuple[str, ...], /) -> EmbeddingResult:
            assert len(texts) <= 1
            return await super().embed(texts)

    embedding = SingleTextEmbedding()
    database = tmp_path / "experience.db"
    config = BuiltinConfig(
        database=(
            SQLiteConfig(url=f"sqlite+aiosqlite:///{database}") if backend == "sqlite" else SeekDBConfig(path=database)
        ),
        inference=InferenceConfig(embedding_batch_size=1),
    )
    runner = deployment_runner(
        ServerSettings(database=config.database),
        embedding_profile=embedding.profile,
    )
    plan = runner.plan(backup_policy="skip")
    runner.apply(
        plan_id=plan.plan_id, accepted=True, maintenance_confirmed=True, backup_policy="skip", accept_no_backup=True
    )

    async def seed():
        async with open_builtin_runtime(config, embedding_model=embedding) as runtime:
            scope = await _scope(runtime)
            for marker in ("rollback compatible", "undo deployment"):
                await _approve(runtime, scope, "experience", marker)
            async with runtime.primary_database.transaction() as connection:
                if projection_state == "missing":
                    await connection.exec_driver_sql("DELETE FROM pc_experience_embeddings")
                else:
                    await connection.exec_driver_sql("UPDATE pc_experience_embeddings SET profile_fingerprint='old'")
            return scope

    scope = asyncio.run(seed())
    embedding.documents.clear()
    env_file = tmp_path / "server.env"
    database_settings = (
        f"POWERCONTEXT_SERVER_DATABASE_KIND=sqlite\nPOWERCONTEXT_SERVER_DATABASE_URL=sqlite+aiosqlite:///{database}\n"
        if backend == "sqlite"
        else f"POWERCONTEXT_SERVER_DATABASE_KIND=seekdb\nPOWERCONTEXT_SERVER_DATABASE_PATH={database}\n"
    )
    env_file.write_text(
        database_settings + "POWERCONTEXT_SERVER_INFERENCE_EMBEDDING_BATCH_SIZE=1\n"
        "POWERCONTEXT_SERVER_ACCESS_MODE=disabled\n",
        encoding="utf-8",
    )

    async def embedding_models(*args, **kwargs):
        return embedding, embedding

    monkeypatch.setattr(server_cli, "_embedding_models", embedding_models)
    cli = create_cli([server_cli.app])
    arguments = ["server", "experience-rebuild-projection", "--env-file", str(env_file), "--scope-id", scope]
    assert CliRunner().invoke(cli, arguments).exit_code == 2
    assert not embedding.documents
    result = CliRunner().invoke(cli, [*arguments, "--maintenance-confirmed"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"rebuilt": 2, "ready": True, "scope_id": scope}
    assert len(embedding.documents) == 4
    assert runner.verify().state == "ready"

    async def reopened():
        embedding.documents.clear()
        embedding.queries.clear()
        async with open_builtin_runtime(config, embedding_model=embedding) as runtime:
            assert not embedding.documents and not embedding.queries
            for mode in ("vector", "hybrid"):
                result = await runtime.artifacts.for_scope(scope).search(
                    "experience", {"query": "rollback", "mode": mode}
                )
                assert len(result.matches) == 2
            prepared = await runtime.context.for_scope(scope).prepare(
                PrepareContextRequest(
                    query="rollback",
                    assembly=ContextAssembly(sections=(ContextAssemblySection(family="experience", limit=2),)),
                    include_receipt=True,
                )
            )
            assert isinstance(prepared, PreparedContext)
            assert prepared.content is not None and "undo deployment" in prepared.content
            assert prepared.receipt is not None
            assert any(
                group.family == "experience" and group.mode == "hybrid" for group in prepared.receipt.retrieval.searches
            )
            usage = (await runtime.statistics.for_scope(scope).overview()).usage
            indexing = next(item for item in usage.by_purpose if item.purpose == "experience_indexing")
            assert indexing.embedding.requests == 8  # Four write-channel texts and four offline backfill texts.
            assert not embedding.documents

    asyncio.run(reopened())
    result = CliRunner().invoke(
        cli,
        [
            "server",
            "experience-rebuild-projection",
            "--env-file",
            str(env_file),
            "--maintenance-confirmed",
            "--batch-size",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"rebuilt": 0, "ready": True, "scope_id": None}
    assert not embedding.documents


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (InferenceUnavailableError("embed", "private provider response"), "experience_rebuild_failed"),
        (
            ArtifactSearchUnavailable("experience", "Vector schema does not match profile"),
            "projection_verification_failed",
        ),
    ],
)
def test_experience_projection_rebuild_cli_reports_failure(monkeypatch, failure, code) -> None:
    import json

    from typer.testing import CliRunner

    from powercontext.cli.app import create_cli
    from powercontext.server import cli as server_cli

    async def unavailable(*args, **kwargs):
        raise failure

    monkeypatch.setenv("POWERCONTEXT_SERVER_ACCESS_MODE", "disabled")
    monkeypatch.setattr(server_cli, "_experience_rebuild_projection", unavailable)
    result = CliRunner().invoke(
        create_cli([server_cli.app]), ["server", "experience-rebuild-projection", "--maintenance-confirmed"]
    )
    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["state"] == "blocked"
    assert report["error"] == code
    assert "private provider response" not in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("backend", ["sqlite", "seekdb"])
def test_experience_projection_rebuild_cli_requires_existing_target(tmp_path, monkeypatch, backend) -> None:
    import json

    from typer.testing import CliRunner

    from powercontext.cli.app import create_cli
    from powercontext.server.cli import app

    database = tmp_path / "does_not_exist.db"
    monkeypatch.setenv("POWERCONTEXT_SERVER_ACCESS_MODE", "disabled")
    monkeypatch.setenv("POWERCONTEXT_SERVER_DATABASE_KIND", backend)
    if backend == "sqlite":
        monkeypatch.setenv("POWERCONTEXT_SERVER_DATABASE_URL", f"sqlite+aiosqlite:///{database}")
    else:
        monkeypatch.setenv("POWERCONTEXT_SERVER_DATABASE_PATH", str(database))
    result = CliRunner().invoke(
        create_cli([app]), ["server", "experience-rebuild-projection", "--maintenance-confirmed"]
    )
    assert result.exit_code == 1
    assert json.loads(result.output)["error"] == "invalid_target"
    assert "Read-only inspection" not in result.output
    assert not database.exists()
    assert not database.with_name(database.name + ".pc-migration.lock").exists()


@pytest.mark.parametrize("pending", ["migration", "archive_restore"])
def test_experience_projection_rebuild_cli_rejects_pending_recovery(tmp_path, monkeypatch, pending) -> None:
    import json
    import sqlite3
    from contextlib import closing

    from typer.testing import CliRunner

    from powercontext.builtin.persistence.migrations.deployment import server_bundle
    from powercontext.builtin.persistence.migrations.sqlite import SQLiteMigrationRunner
    from powercontext.builtin.runtime.processing_registry import canonical_processing_manifest
    from powercontext.cli.app import create_cli
    from powercontext.server import cli as server_cli

    embedding = _ExperienceEmbedding()
    database = tmp_path / "experience.db"
    runner = SQLiteMigrationRunner(
        database,
        bundle=server_bundle(embedding_profile=embedding.profile),
        configuration={
            "processing_manifest": canonical_processing_manifest(BuiltinConfig()),
            "embedding_enabled": True,
            "embedding_profile": embedding.profile.model_dump(mode="json"),
        },
    )
    plan = runner.plan()
    runner.apply(plan_id=plan.plan_id, accepted=True, maintenance_confirmed=True)
    if pending == "migration":
        path = database.with_name(database.name + ".pc-migration-state") / "maintenance.json"
        evidence = json.loads(path.read_text(encoding="utf-8"))
        evidence["state"] = "active"
        path.write_text(json.dumps(evidence), encoding="utf-8")
    else:
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                "INSERT INTO pc_portable_restore_receipts "
                "(bundle_id,format_version,total_digest,status,record_count,inserted,already_present,"
                "projections_ready,updated_at) "
                "VALUES ('partial',1,'sha256:digest','authoritative_restored',0,0,0,0,'2026-01-01T00:00:00Z')"
            )
    before = database.read_bytes()

    async def embedding_models(*args, **kwargs):
        return embedding, embedding

    monkeypatch.setattr(server_cli, "_embedding_models", embedding_models)
    monkeypatch.setenv("POWERCONTEXT_SERVER_ACCESS_MODE", "disabled")
    monkeypatch.setenv("POWERCONTEXT_SERVER_DATABASE_KIND", "sqlite")
    monkeypatch.setenv("POWERCONTEXT_SERVER_DATABASE_URL", f"sqlite+aiosqlite:///{database}")
    result = CliRunner().invoke(
        create_cli([server_cli.app]), ["server", "experience-rebuild-projection", "--maintenance-confirmed"]
    )
    assert result.exit_code == 1, result.output
    report = json.loads(result.output)
    assert report["state"] == "blocked"
    assert report["error"] == "recovery_required"
    assert not embedding.documents
    assert database.read_bytes() == before


def test_experience_hybrid_uses_deployment_recall_channel_weights() -> None:
    async def run(fts_weight: float, vector_weight: float) -> tuple[str, str, str]:
        config = BuiltinConfig(
            database=SQLiteConfig(),
            runtime=RuntimeConfig(recall_fts_weight=fts_weight, recall_vector_weight=vector_weight),
        )
        async with open_builtin_runtime(config, embedding_model=_ExperienceEmbedding()) as runtime:
            scope = await _scope(runtime)
            lexical, _ = await _approve(runtime, scope, "experience", "rollback procedure")
            semantic, _ = await _approve(runtime, scope, "experience", "undo deployment")
            application = runtime.artifacts.for_scope(scope)
            hybrid = await application.search("experience", {"query": "rollback", "mode": "hybrid"})
            override = await application.search(
                "experience",
                {
                    "query": "rollback",
                    "mode": "hybrid",
                    "fusion": {"method": "rrf", "params": {"weights": {"text": 3, "vector": 1}}},
                },
            )
            prepared = await runtime.context.for_scope(scope).prepare(
                PrepareContextRequest(
                    query="rollback",
                    assembly=ContextAssembly(sections=(ContextAssemblySection(family="experience", limit=1),)),
                )
            )
            assert isinstance(prepared, PreparedContext) and prepared.content is not None
            labels = {lexical.artifact_id: "lexical", semantic.artifact_id: "semantic"}
            top_prepare = "lexical" if "rollback procedure" in prepared.content else "semantic"
            return (
                labels[hybrid.matches[0].artifact_ref.artifact_id],
                top_prepare,
                labels[override.matches[0].artifact_ref.artifact_id],
            )

    assert asyncio.run(run(3.0, 1.0)) == ("lexical", "lexical", "lexical")
    assert asyncio.run(run(1.0, 3.0)) == ("semantic", "semantic", "lexical")


def test_experience_dual_vectors_match_trigger_and_resolution_independently() -> None:
    from powercontext.builtin.artifacts.experience import (
        ExperienceContent,
        FailureRecord,
        FailureSignature,
        FailureVerification,
        experience_embedding_texts,
    )
    from powercontext.builtin.records import ArtifactWrite

    class OrthogonalEmbedding:
        profile = EmbeddingProfile(profile_id="experience-dual", model="fixture", dimension=3)

        def __init__(self) -> None:
            self.documents: list[str] = []
            self.queries: list[str] = []

        async def embed(self, texts: tuple[str, ...], /) -> EmbeddingResult:
            self.documents.extend(texts)
            vectors = []
            for item in texts:
                if "socket reset" in item:
                    vectors.append((1.0, 0.0, 0.0))
                elif "exponential backoff" in item:
                    vectors.append((0.0, 0.0, 1.0))
                else:
                    vectors.append((0.0, 1.0, 0.0))
            return EmbeddingResult(vectors=tuple(vectors))

        async def embed_query(self, texts: tuple[str, ...], /) -> EmbeddingResult:
            self.queries.extend(texts)
            return EmbeddingResult(
                vectors=tuple((1.0, 0.0, 0.0) if "socket" in item else (0.0, 0.0, 1.0) for item in texts)
            )

    content_with_failure = ExperienceContent(
        situation="connection dropped",
        action="switch pool",
        outcome="recovered",
        lesson="check pool health",
        failure=FailureRecord(
            signature=FailureSignature(recall_cue="socket reset", symptom="ECONNRESET"),
            repair_surface="working_state",
            verification=FailureVerification(condition="pool healthy", check_subject="healthcheck"),
        ),
    )
    texts = experience_embedding_texts(content_with_failure)
    assert texts == {
        "trigger": "socket reset\nECONNRESET\nconnection dropped",
        "resolution": "check pool health\nswitch pool\nrecovered",
    }

    async def scenario() -> None:
        embedding = OrthogonalEmbedding()
        async with open_builtin_runtime(BuiltinConfig(database=SQLiteConfig()), embedding_model=embedding) as runtime:
            scope = await _scope(runtime)
            trigger_hit = await runtime.records.for_scope(scope).create_artifact(
                "experience", ArtifactWrite(content=content_with_failure.model_dump(mode="json"))
            )
            resolution_hit = await runtime.records.for_scope(scope).create_artifact(
                "experience",
                ArtifactWrite(
                    content={
                        "situation": "rate limited",
                        "action": "retry with jitter",
                        "outcome": "succeeded",
                        "lesson": "use exponential backoff",
                    }
                ),
            )
            application = runtime.artifacts.for_scope(scope)
            by_trigger = await application.search(
                "experience", {"query": "socket error", "mode": "vector", "include_scores": True}
            )
            assert [match.artifact_ref for match in by_trigger.matches] == [
                ArtifactRef(family="experience", artifact_id=trigger_hit.artifact_id, revision=trigger_hit.revision)
            ]
            assert by_trigger.matches[0].channel_scores is not None
            assert set(by_trigger.matches[0].channel_scores) == {"vector"}
            assert by_trigger.matches[0].channel_scores["vector"].raw == 0.0

            by_resolution = await application.search(
                "experience", {"query": "backoff strategy", "mode": "vector", "include_scores": True}
            )
            assert [match.artifact_ref for match in by_resolution.matches] == [
                ArtifactRef(
                    family="experience", artifact_id=resolution_hit.artifact_id, revision=resolution_hit.revision
                )
            ]
            assert by_resolution.matches[0].channel_scores is not None
            assert set(by_resolution.matches[0].channel_scores) == {"vector"}
            assert by_resolution.matches[0].channel_scores["vector"].raw == 0.0

            # Deleting only one channel must fail explicit vector/hybrid search and fall back to FTS in prepare.
            async with runtime.primary_database.transaction() as connection:
                await connection.exec_driver_sql(
                    "DELETE FROM pc_experience_embeddings WHERE scope_id=:scope AND channel='resolution'",
                    {"scope": scope},
                )
            embedding.queries.clear()
            with pytest.raises(ArtifactSearchUnavailable, match="experience-rebuild-projection"):
                await application.search("experience", {"query": "socket error", "mode": "vector"})
            assert not embedding.queries
            prepared = await runtime.context.for_scope(scope).prepare(
                PrepareContextRequest(
                    query="socket reset",
                    assembly=ContextAssembly(sections=(ContextAssemblySection(family="experience", limit=2),)),
                    include_receipt=True,
                )
            )
            assert isinstance(prepared, PreparedContext) and prepared.receipt is not None
            assert any(
                group.family == "experience" and group.mode == "fts" for group in prepared.receipt.retrieval.searches
            )
            assert not embedding.queries

    asyncio.run(scenario())


def test_experience_hybrid_prepare_falls_back_on_unavailability() -> None:
    async def scenario() -> None:
        request = {"query": "rollback", "mode": "hybrid"}
        embedding = _ExperienceEmbedding()
        config = BuiltinConfig(database=SQLiteConfig())
        async with open_builtin_runtime(config, embedding_model=embedding) as runtime:
            scope = await _scope(runtime)
            await _approve(runtime, scope, "experience", "undo deployment")
            await _approve(runtime, scope, "experience", "rollback procedure")
            prepare = PrepareContextRequest(
                query="rollback",
                assembly=ContextAssembly(sections=(ContextAssemblySection(family="experience", limit=2),)),
                include_receipt=True,
            )
            result = await runtime.context.for_scope(scope).prepare(prepare)
            assert isinstance(result, PreparedContext)
            assert result.content is not None and "undo deployment" in result.content
            assert result.receipt is not None
            assert any(
                group.family == "experience" and group.mode == "hybrid" for group in result.receipt.retrieval.searches
            )

            embedding.unavailable = True
            with pytest.raises(InferenceUnavailableError):
                await runtime.artifacts.for_scope(scope).search("experience", request)
            fallback = await runtime.context.for_scope(scope).prepare(prepare)
            assert isinstance(fallback, PreparedContext)
            assert fallback.content is not None and "rollback procedure" in fallback.content
            assert "undo deployment" not in fallback.content
            assert fallback.receipt is not None
            assert any(
                group.family == "experience"
                and group.mode == "fts"
                and group.fallback_reason == "inference_unavailable"
                for group in fallback.receipt.retrieval.searches
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("family", ["experience", "skill"])
def test_public_lexical_search_returns_current_exact_artifacts_and_true_scores(family: str) -> None:
    async def scenario() -> None:
        async with open_builtin_runtime(BuiltinConfig(database=SQLiteConfig())) as runtime:
            scope = await _scope(runtime)
            first, _ = await _approve(runtime, scope, family, "oldmarker")
            current, source = await _approve(runtime, scope, family, "currentmarker", first)
            application = runtime.artifacts.for_scope(scope)
            outcome = await application.search(family, {"query": "currentmarker", "limit": 200, "include_scores": True})
            assert outcome.artifacts is not None
            assert tuple(match.artifact_ref for match in outcome.matches) == (current,)
            assert tuple(artifact.as_ref() for artifact in outcome.artifacts) == (current,)
            artifact = outcome.artifacts[0]
            exact = (
                await runtime.experience.for_scope(scope).get(GetExperienceRequest(artifact=current))
                if family == "experience"
                else await runtime.skill.for_scope(scope).get(GetSkillRequest(artifact=current))
            )
            assert artifact == exact
            assert artifact.lineage.sources == (source,)
            assert artifact.lineage.artifacts == (first,)
            channel = outcome.matches[0].channel_scores
            assert channel is not None
            assert channel["text"].metric == "sqlite_bm25"
            assert channel["text"].raw < 0
            assert 0 < outcome.matches[0].retrieval_score < 1
            plain = await application.search(family, {"query": "currentmarker", "limit": 200})
            assert tuple(match.artifact_ref for match in plain.matches) == (current,)
            assert plain.artifacts == outcome.artifacts
            assert (await application.search(family, {"query": "oldmarker"})).matches == ()
            excluded = await application.search(family, {"query": "currentmarker", "min_score": 1})
            assert excluded.matches == ()
            assert excluded.artifacts == ()
            with pytest.raises(ValidationError):
                await application.search(family, {"query": "currentmarker", "filters": {"unknown": True}})
            with pytest.raises(ValidationError):
                await application.search(family, {"query": "currentmarker", "limit": 201})
            with pytest.raises(ScopeNotFoundError):
                await runtime.artifacts.for_scope("missing-scope").search(family, {"query": "currentmarker"})

    asyncio.run(scenario())


@pytest.mark.parametrize("family", ["experience", "skill"])
@pytest.mark.parametrize("custom_index", [False, True])
def test_public_lexical_search_reports_disabled_index_while_legacy_stays_empty(family: str, custom_index: bool) -> None:
    class DisabledIndex(SQLiteExperienceFTSIndex):
        families = frozenset()

    async def scenario() -> None:
        from powercontext.builtin.runtime.experience_search import ExperienceArtifactSearcher
        from powercontext.builtin.runtime.skill_search import SkillArtifactSearcher

        async with open_builtin_contexts(BuiltinConfig(database=SQLiteConfig())) as contexts:
            index = DisabledIndex() if custom_index else NoExperienceIndex()
            service = ArtifactSearchService(known_families={family})
            if family == "experience":
                service.register(ExperienceArtifactSearcher(contexts.database, contexts.repositories.artifacts, index))
            else:
                service.register(SkillArtifactSearcher(contexts.database, contexts.repositories.artifacts, index))
            with pytest.raises(ArtifactSearchUnsupported):
                await service.search("project", family, {"query": "client"})
            async with contexts.database.transaction() as connection:
                assert await index.search(connection, "project", "experience", "", 500) == ()
                assert await index.search(connection, "project", "skill", "", 500) == ()

    asyncio.run(scenario())


class _UnusedProvider:
    async def get(self, scope_id: str, /) -> Any:
        raise AssertionError(scope_id)


class _Scopes:
    async def get(self, _scope_id: str, /) -> Any:
        return object()


def test_runtime_facade_preserves_custom_family_outcome_and_optional_injection() -> None:
    class CustomContent(BaseModel):
        title: str

    class CustomArtifact(Artifact[CustomContent]):
        family: ClassVar[str] = "custom"

    artifact = CustomArtifact(artifact_id="custom", revision=1, content=CustomContent(title="value"))
    supplied_context = ArtifactSearchExecutionContext(principal=object())
    seen_contexts: list[ArtifactSearchExecutionContext | None] = []

    @dataclass
    class Outcome:
        matches: tuple[ArtifactSearchMatch, ...] = (ArtifactSearchMatch(artifact.as_ref(), 0.5),)
        artifacts: tuple[CustomArtifact, ...] = (artifact,)
        extra: str = "preserved"

    class Searcher:
        family = "custom"
        request_type = ArtifactSearchQuery

        async def search(
            self,
            scope_id: str,
            request: ArtifactSearchQuery,
            /,
            *,
            execution_context: ArtifactSearchExecutionContext | None = None,
        ) -> Outcome:
            assert scope_id == "project" and request.query == "value"
            seen_contexts.append(execution_context)
            return Outcome()

    async def scenario() -> None:
        service = ArtifactSearchService(known_families={"custom"})
        service.register(Searcher())
        async with BuiltinRuntime(
            provider=_UnusedProvider(),
            capabilities=RuntimeCapabilities(memory_extraction=False, memory_search_modes=()),
            scope_application=cast(Any, _Scopes()),
            artifact_search=service,
        ) as runtime:
            result = await runtime.artifacts.for_scope("project").search("custom", {"query": "value"})
            assert isinstance(result, Outcome)
            assert result.extra == "preserved"
            await runtime.artifacts.for_scope("project").search(
                "custom", {"query": "value"}, execution_context=supplied_context
            )
            assert seen_contexts[0] is None
            assert seen_contexts[1] is supplied_context
        async with BuiltinRuntime(
            provider=_UnusedProvider(),
            capabilities=RuntimeCapabilities(memory_extraction=False, memory_search_modes=()),
            scope_application=cast(Any, _Scopes()),
        ) as runtime:
            assert await runtime.skill.for_scope("project").search("", 500) == ()
            with pytest.raises(ArtifactSearchUnsupported):
                await runtime.artifacts.for_scope("project").search("custom", {"query": "value"})

    asyncio.run(scenario())


@pytest.mark.parametrize("include_scores", [False, True])
def test_public_experience_requires_raw_metadata_even_when_scores_are_hidden(include_scores: bool) -> None:
    from powercontext.builtin.runtime.experience_search import ExperienceArtifactSearcher

    class Index(SQLiteExperienceFTSIndex):
        async def search(self, *_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], ...]:
            return (
                {
                    "family": "experience",
                    "artifact_id": "missing-raw",
                    "revision": 1,
                    "content": _content("experience", "needle").model_dump_json().encode(),
                },
            )

    async def scenario() -> None:
        async with open_builtin_contexts(BuiltinConfig(database=SQLiteConfig())) as contexts:
            service = ArtifactSearchService(known_families={"experience"})
            service.register(ExperienceArtifactSearcher(contexts.database, contexts.repositories.artifacts, Index()))
            with pytest.raises(InvalidSearchScore):
                await service.search("project", "experience", {"query": "needle", "include_scores": include_scores})

    asyncio.run(scenario())


def test_skill_library_preserves_combined_window_whole_query_and_active_order() -> None:
    skills = tuple(
        Skill(
            artifact_id=key,
            revision=1,
            content=SkillContent(name=key, description=text, instructions="check", validation=("Validate",)),
        )
        for key, text in (
            ("a-active", "needle phrase"),
            ("b-deprecated", "needle phrase"),
            ("c-deprecated", "needle and phrase"),
            ("y-active", "needle phrase"),
            ("z-deprecated", "needle phrase"),
        )
    )
    governance = {
        skill.artifact_id: ArtifactGovernance(
            artifact=skill.as_ref(),
            governance_generation=0,
            lifecycle_state=ArtifactLifecycleState.ACTIVE
            if skill.artifact_id.endswith("active")
            else ArtifactLifecycleState.DEPRECATED,
        )
        for skill in skills
    }

    async def recall(_scope: str, query: str, limit: int):
        assert query == "needle phrase"
        return tuple(
            SkillSearchHit(artifact_ref=skill.as_ref(), content=skill.content) for skill in (skills[3], skills[0])
        )

    async def lister(_scope: str, include_deprecated: bool, limit: int):
        return tuple(
            (skill, governance[skill.artifact_id])
            for skill in skills
            if include_deprecated or governance[skill.artifact_id].lifecycle_state is ArtifactLifecycleState.ACTIVE
        )[:limit]

    async def reader(_scope: str, key: str):
        return governance[key]

    class Review:
        async def get_skill(self, ref: ArtifactRef):
            return next(skill for skill in skills if skill.as_ref() == ref)

    async def scenario() -> None:
        async with BuiltinRuntime(
            provider=_UnusedProvider(),
            capabilities=RuntimeCapabilities(memory_extraction=False, memory_search_modes=()),
            scope_application=cast(Any, _Scopes()),
            skill_recall=recall,
            skill_lister=lister,
            skill_governance_reader=reader,
            review_service=cast(Any, lambda _scope: Review()),
        ) as runtime:
            scoped = runtime.skill.for_scope("project")
            values = await scoped.search_library("  needle phrase  ", 3, include_deprecated=True)
            assert tuple(skill.artifact_id for skill, _ in values) == ("y-active", "a-active", "b-deprecated")
            assert tuple(
                skill.artifact_id for skill, _ in await scoped.search_library("", 2, include_deprecated=True)
            ) == ("a-active", "b-deprecated")
            assert tuple(
                skill.artifact_id
                for skill, _ in await scoped.search_library("needle phrase", 3, include_deprecated=False)
            ) == ("y-active", "a-active")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("family", "fusion"), [("experience", None), ("experience", {"method": "rrf"}), ("skill", None)]
)
def test_public_search_missing_selected_revision_is_an_internal_contract_failure(family: str, fusion) -> None:
    from powercontext.builtin.runtime.experience_search import ExperienceArtifactSearcher
    from powercontext.builtin.runtime.skill_search import SkillArtifactSearcher

    class Index(SQLiteExperienceFTSIndex):
        async def search(self, *_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], ...]:
            return (
                {
                    "family": family,
                    "artifact_id": "missing-selected-revision",
                    "revision": 1,
                    "content": None,
                    "raw_score": -1.0,
                    "score_metric": "sqlite_bm25",
                },
            )

    async def scenario() -> None:
        async with open_builtin_contexts(BuiltinConfig(database=SQLiteConfig())) as contexts:
            service = ArtifactSearchService(known_families={family})
            searcher = ExperienceArtifactSearcher if family == "experience" else SkillArtifactSearcher
            service.register(searcher(contexts.database, contexts.repositories.artifacts, Index()))
            with pytest.raises(ArtifactSearchContractError):
                await service.search("project", family, {"query": "needle", **({"fusion": fusion} if fusion else {})})

    asyncio.run(scenario())
