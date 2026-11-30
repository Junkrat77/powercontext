---
title: Search Artifacts
description: Search supported Artifact families within a Scope and interpret retrieval scores.
---

# Search Artifacts

Use the unified search route to find relevant current Artifact heads in one Scope. Each result contains the exact
`family`, `artifact_id`, and `revision`, complete family-specific `content`, and `lineage`. Search does not enumerate
every Artifact or search across Scopes. Use [Manage Artifacts](artifacts.md) for lists and exact historical reads;
use [Prepare context text](prepare-context-text.md) when an Agent needs bounded context instead of complete content.

## Send a search request

The caller needs `scope.read` access. Put the Scope and Family in the path, and the search controls in the body.
Identity, access, and audit context come from server authentication and cannot be supplied in the request body:

```http
POST /v1/scopes/project-a/artifacts/experience/search
Content-Type: application/json

{
  "query": "release rollback",
  "limit": 5,
  "include_scores": true
}
```

Use the Server URL and credentials from your trusted environment. Include `Authorization: Bearer <token>` when
Access is enabled. The response is `{"results": [...]}`; an empty `results` array is a successful search with no
admitted result. Results retain their actual content fields and exact revision lineage.

## Family support

The built-in deployment currently exposes these capabilities through this route:

| Family | Unified search | Modes and default | Searchable content |
| --- | --- | --- | --- |
| `experience` | Supported | `text` by default; `vector` and `hybrid` on SQLite, OceanBase, and seekDB with configured Embedding | Approved, active Experience heads |
| `skill` | Supported | `text`; omitted mode selects text | Approved, active managed Skill heads; external Skill catalogs are excluded |
| `topic-memory` | Supported | `text`, `vector`, `hybrid`; default is hybrid with configured Embedding, otherwise text | Current Topic Memory heads, including title/summary and detail channels |
| `atomic-memory` | Supported | `text`, `vector`, `hybrid`; default is text | Active independent Atomic Memory heads in the readable Scope |
| `memory` | Removed; this route returns `404` | Legacy collections are no longer a registered Artifact Family | See [Use Atomic Memory](atomic-memory.md#legacy-memory-api-compatibility) |
| `profile` | Unsupported | No relevance search through this route | See [Use Profiles](use-profiles.md) |
| `handoff` | Unsupported | No relevance search through this route | See [Memory and Handoff](memory-and-handoff.md) |
| `prompt` | Unsupported | No relevance search through this route | See [Manage Prompts](manage-prompts.md) |

Sources are evidence and Tags are metadata; neither is an Artifact Family for this route. The deployment must have
the selected Family's retrieval index enabled. Topic and Atomic vector and hybrid modes also require a compatible configured
Embedding model and index Profile. See [Configure vector search](configure-vector-search.md) for deployment settings.

## Common controls and limits

| Field | Type and default | Supported behavior |
| --- | --- | --- |
| `query` | Required non-empty string | Surrounding whitespace is trimmed. Experience, Topic, and Atomic allow at most 8192 characters; Skill allows 2000. |
| `limit` | Integer, default `10` | Experience and Skill: `1`–`200`; Topic: `1`–`20`; Atomic: `1`–`100`. This is a maximum, not a promise to fill the result. |
| `mode` | Optional string | Select one of the Family's supported modes, or omit it to use its default. |
| `filters` | Object, default `{}` | Atomic supports `kind`, `tags`, and `tag_match`; Experience, Skill, and Topic support only `{}`. |
| `admission` | Optional object | Controls whether a retrieved candidate may contribute; fields are described below. |
| `min_score` | Optional finite number in `[0, 1]` | Keeps only results whose normalized retrieval score is at least this value. Omitted means no score threshold. |
| `include_scores` | Boolean, default `false` | Adds retrieval and available channel scores to each result. |
| `fusion` | Optional object | Experience, Topic, and Atomic expose `rrf`; see [Fusion algorithms and parameters](search-fusion.md). |

Omit optional fields to use their defaults. Explicit `null`, unknown fields, numeric strings, and booleans in numeric
fields are rejected. `limit` must be an integer; `include_scores` must be a JSON boolean. Request `rerank` and the
`weighted_score` fusion method are unsupported. Skill rejects `fusion` entirely.

Thresholds are applied after admission and score calculation, before the final limit. The search does not add lower
scoring candidates to fill a result after `min_score` removes hits. Enabling scores changes only response metadata;
it does not change candidate admission, identities, ordering, or thresholds.

## Shared word analysis

Chinese text is segmented into words; Latin words and identifiers remain whole. Unquoted queries omit common English
and Chinese stopwords while retaining negations. Quote a stopword to search for it; quotations do not request phrase matching.

Record formats remain v1. Before upgrading, stop existing Server and Worker processes. The first startup after a
document analyzer upgrade updates searchable text without changing record content, history or vectors.
This startup can take longer as stored data grows.

## Experience and Skill text search

Both Families search one `text` channel. Their admission fields are:

| Field | Default | Range |
| --- | --- | --- |
| `admission.lexical_coverage` | `0.25` | Finite number in `[0, 1]` |
| `admission.lexical_min_matched_terms` | `2` | Integer at least `1` |

Let `n` be the number of distinct analyzed query terms. A query with at most two terms requires one matching term.
Longer queries require at least `max(lexical_min_matched_terms, ceil(lexical_coverage × n))` matching terms. This admission
check precedes scoring and truncation. Unapproved or inactive heads cannot enter the result.

Their normalized score is `relevance / (1 + relevance)`, where relevance is the negated SQLite BM25 raw score or the
OceanBase MATCH raw score. Both backends produce scores in `[0, 1]`, but their scales differ. Choose `min_score` from
observed results for your backend and workload; there is no shared recommended threshold across backends.

## Experience vector and hybrid search

Pass `"mode": "vector"` or `"mode": "hybrid"` to the Experience search endpoint with a unit-normalized
[Embedding model](configure-vector-search.md) configured on SQLite, OceanBase, or seekDB. The `text` channel uses
SQLite FTS5 or native FULLTEXT with the lexical admission rules above. The `vector` channel uses exact sqlite-vec
L2 distance on SQLite and native VECTOR/HNSW approximate L2 retrieval on OceanBase/seekDB. It admits candidates whose cosine
similarity is at least `admission.min_semantic_similarity` (default `0.3`, range `[-1, 1]`). This field is available
in vector and hybrid modes. Vector mode searches only the vector channel. In hybrid mode an Experience can qualify
through either channel.

When `fusion` is omitted in hybrid mode, the two channels use the deployment's recall channel weights
(`recall_fts_weight` and `recall_vector_weight`, equal by default). Set `fusion.method` to `"rrf"` and use
`fusion.params.rank_constant` (default `60`) and `fusion.params.weights` (`text`, `vector`) to replace the
deployment defaults for a single request.
Only enabled channels can have weights, and their total must be positive. `min_score` applies to the normalized
retrieval score. Explicit vector and hybrid requests surface embedding or storage failures.

Document embeddings are generated before approval, direct writes, publication, and merge/restore commits.
Each active Experience persists two orthogonal vectors in `pc_experience_embeddings`: `trigger` (failure `recall_cue`,
optional `symptom`, and `situation`) and `resolution` (`lesson`, `action`, and `outcome`), each storing its exact
revision, embedding input hash, recipe-bound profile fingerprint, and vector. Vector search folds both channels per
Experience by minimum L2 distance into the single public `vector` channel. Publication
updates the authoritative head, FTS projection, and vector projection in the same transaction. Lifecycle changes
remove inactive heads from the sqlite-vec helper; native retrieval filters by the exact active head before selecting candidates.
Query execution generates only the query vector and
reads the persisted indexes in one snapshot; normal restarts reuse document vectors.

Existing managed databases require the schema migration through the normal `db-migrate` workflow
(registered in the cumulative `000` revision during development).
Startup never calls the embedding model to build Experience vectors. Historical Experience revisions without
vectors do not block startup, text search, or default Prepare recall. Before using vector or hybrid search,
stop all writers and fill the missing vectors explicitly:

```bash
powercontext server experience-rebuild-projection --env-file /path/to/server.env --maintenance-confirmed
```

This command supports SQLite, OceanBase, and seekDB. It embeds missing or mismatched active revisions, removes obsolete
projection rows, and repairs the SQLite helper; native indexes are maintained by the database. It skips an Experience
when both `trigger` and `resolution` vectors are complete and match the current active revision, vector recipe, and
Embedding profile. If either vector is missing or mismatched, it regenerates and replaces both vectors.
Use `--scope-id` for one Scope; omit it for the whole database. `--batch-size` defaults to
`inference.embedding_batch_size`. The JSON result reports `rebuilt`
and `ready` for the selected Scope or database. Completed batches survive interruption; rerunning fills the remainder.
The target database must already exist. For managed databases, complete pending migration or archive restoration
before rebuilding. Expected backend, projection, and model failures return a `state: blocked` JSON result with
an error code and recovery guidance, without provider details.
Changing the embedding profile requires the deployment's normal profile migration before rebuilding.
OceanBase requires `--evidence-dir /path/to/evidence --lock-coordination single-host`, using the same fixed coordinator
host and evidence directory as `db-migrate`. After an interrupted remote maintenance operation, use
`--acknowledge-previous-run TOKEN` only after confirming that operation has ended. Embedded seekDB uses its local storage
lock and defaults to the sibling `.pc-migration-state` directory; pass `--evidence-dir` if migration used a custom directory.
OceanBase maintenance verifies that two connections reach the same database and checks coordination before each
transaction and commit. Loss of the coordinator lock prevents the next batch from committing.
An incomplete vector projection returns `ArtifactSearchUnavailable` with the rebuild command instead of partial
vector results.
Managed database verification rejects unknown channels, incompatible profile fingerprints, and vector schema. SQLite also checks vector
byte lengths and helper rows against the matching active Experience projections.
Portable archive restoration backfills Experience vectors before reporting that projections are ready.
Document embedding usage is attributed to `experience_indexing`; query embedding usage to `experience_recall`.

Prepared Context automatically uses Experience hybrid recall on all three backends when a unit-normalized Embedding model is
configured and the Scope's active Experience vectors are complete, and otherwise uses text recall.
Prepare uses its shared query embedding wait budget and falls back to text when that budget is exhausted or the
embedding model is temporarily unavailable. If a Scope still has historical active Experience revisions without
matching vectors, Prepare uses text recall without calling the embedding model until `experience-rebuild-projection`
fills them. With an embedding model configured, Experience writes and archive restoration generate document
vectors synchronously, adding model calls and write/restore latency.

## Topic Memory controls

Topic has four named channels:

| Public mode | Enabled channels |
| --- | --- |
| `text` | `topic_fts`, `detail_fts` |
| `vector` | `topic_vector`, `detail_vector` |
| `hybrid` | All four channels |

Text searches title/summary and detail separately. Vector searches use the deployment's Embedding Profile. Text and
hybrid queries allow at most 64 distinct analyzed terms; vector-only queries use the 8192-character limit.

Topic supports the two lexical admission fields above and `admission.min_semantic_similarity`, a finite number in
`[-1, 1]` with default `0.3`. Each lexical channel applies the matching-term rule independently. Each vector channel
requires `clip(1 - distance² / 2, -1, 1) >= min_semantic_similarity`, using the normalized vectors' L2 distance. A failure
in one channel removes that channel's contribution, while another admitted channel may still retain the topic.

Topic combines admitted rankings with RRF. Omitted `fusion` uses `rrf`, rank constant `60`, and weight `1` per enabled
channel. The normalized RRF score is described in [Fusion algorithms and parameters](search-fusion.md).

```http
POST /v1/scopes/project-a/artifacts/topic-memory/search
Content-Type: application/json

{
  "query": "release rollback",
  "mode": "hybrid",
  "limit": 5,
  "admission": {"lexical_coverage": 0.5},
  "fusion": {
    "method": "rrf",
    "params": {
      "rank_constant": 60,
      "weights": {"topic_fts": 2, "detail_vector": 0.5}
    }
  },
  "include_scores": true
}
```

Parameter combinations are validated even when the Scope contains no topics:

- `text` rejects an explicitly supplied semantic admission field and any vector weight key, including weight `0`.
- `vector` rejects explicitly supplied lexical admission fields and any FTS weight key, including weight `0`.
- A weight key must name an enabled channel. Unknown channels and an enabled set with total weight `0` are rejected.
- Explicit `vector` or `hybrid`, an explicit semantic threshold, or any vector weight key requires vector capability.
  An explicitly supplied value equal to its default still carries this requirement.

With omitted mode, Topic uses hybrid when Embedding is configured and text otherwise. If the default hybrid request
has no explicit vector requirement, a temporarily unavailable or timed-out Embedding call may fall back to text,
provided the FTS channels have positive total weight. Explicit vector/hybrid requests and explicit vector requirements
never fall back. If both FTS weights are `0`, an Embedding failure remains a service failure. Invalid vectors,
incompatible Profiles, and storage failures do not trigger text fallback.

## Atomic Memory controls

Atomic search requires `scope.read`. Sharing an individual Artifact permits exact reads and history access,
but does not grant Scope search. The retired `memory` Family is not a search fallback.

Atomic searches active current heads through `text`, `vector`, or `hybrid`. Omitted mode always selects text, including
deployments with Embedding. Vector and hybrid require a matching enabled index Profile and configured Embedding model;
these requests do not fall back to text. Capability and parameter checks run before an empty Scope can return no results.

Atomic uses channel names `text` and `vector`. It applies the lexical admission rule above to text and the same
L2-derived semantic rule as Topic to vectors. The admission defaults are lexical coverage `0.25`, minimum matched
terms `2`, and semantic similarity `0.3`. Explicit semantic admission is invalid in text mode; explicit lexical
admission is invalid in vector mode. Weight keys must belong to enabled channels, even when their weight is `0`.

Scope read is authorized before retrieval. Atomic filters and active-state eligibility apply before candidate
ranking and truncation:

| Field | Accepted values |
| --- | --- |
| `filters.kind` | Nonblank application-defined kind, at most 128 characters |
| `filters.tags` | One to 16 tag labels, each 1–64 characters, with no surrounding whitespace or control characters; duplicates after tag normalization are rejected |
| `filters.tag_match` | `all` or `any`; defaults to `all` when tags are supplied and requires `tags` when explicit |

Tags use the existing NFC and case-folded matching rules. Migrated entry tags belong to the Atomic Artifact target;
search them with `filters.tags`. See [Manage Artifact tags](manage-artifact-tags.md).

```http
POST /v1/scopes/project-a/artifacts/atomic-memory/search
Content-Type: application/json

{
  "query": "release rollback",
  "mode": "hybrid",
  "limit": 10,
  "filters": {"kind": "decision", "tags": ["release"], "tag_match": "all"},
  "fusion": {"method": "rrf", "params": {"rank_constant": 60, "weights": {"text": 2}}},
  "include_scores": true
}
```

Atomic uses normalized RRF even in a single-channel mode. `min_score` filters the fused retrieval score before
deployment-configured reranking and final selection. A configured reranker remains active and can change result order;
it does not rewrite retrieval or raw channel scores. The request cannot enable, disable, or configure reranking.
Results contain full immutable Artifact content and lineage. Read current lifecycle and state version through the
[Atomic Memory interfaces](atomic-memory.md#current-state-and-forgetting).

## Read the scores

With `include_scores: true`, each result includes a `scores` object. This example shows only that field:

```json
{
  "scores": {
    "retrieval": 0.5,
    "channels": {
      "topic_fts": {
        "raw": -0.000004,
        "metric": "sqlite_bm25",
        "higher_is_better": false
      }
    }
  }
}
```

`retrieval` is the normalized score in `[0, 1]` used for `min_score` and ranking before any configured Atomic reranking.
`channels` contains the actual raw
scores of channels that admitted this result:

| Metric | Meaning | Better direction |
| --- | --- | --- |
| `sqlite_bm25` | Signed SQLite FTS BM25 score | Lower; matching scores are negative |
| `oceanbase_match` | OceanBase MATCH relevance | Higher |
| `l2_distance` | Experience, Topic, or Atomic vector L2 distance | Lower |

Skill uses `text`. Experience and Atomic use `text` and/or `vector` according to the mode. Topic uses the four names above. Missing channels
are omitted, with no fabricated zero. An admitted zero-weight channel can still appear in metadata when another
channel selects the same Artifact. Topic detail raw scores belong to the representative detail chunk selected by that channel.

Raw values are backend and query dependent; they are not a universal similarity scale across queries or backends.
Channel raw values describe FTS relevance or vector distance. Scores belong to this search
response and do not alter persisted Artifact content or lineage. With `include_scores: false`, `scores` is omitted.

## Failures and existing interfaces

An unknown Family returns `404`. A known Family without unified search, an unavailable configured search capability,
or an unsupported parameter returns `422`. Invalid requests report the parameter path; changing the limit or using
an empty Scope does not bypass validation. Model timeout/unavailability returns a service error when fallback is
not permitted (`503`). Implementation and storage failures remain failures, rather than successful empty results.

Unified search preserves the dedicated Atomic and Topic search behavior, Skill Library search, and existing
SDK/internal Experience recall. Legacy Memory collections are removed from public Artifact storage by the offline
migration. The retained `POST /v1/memory/search` route translates requests into Atomic Memory calls and returns Atomic
records; it does not search old collections. The retained routes and rejected operations are described in
[Atomic Memory compatibility](atomic-memory.md#legacy-memory-api-compatibility). In particular,
`POST /v1/topic-memory/search` still chooses the deployment
default and returns summary hits with its legacy score scale of `0`–`100`; it does not expose these advanced controls.
The unified Topic route returns complete Artifact content and uses retrieval scores in `[0, 1]`. See
[Use Topic Memory](topic-memory.md) for the dedicated summary search and exact detail-read workflow.
