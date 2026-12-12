# Deploying & using the EEGDash LLM Tagger

Production stack on the **`indexing`** host: `tagger-postgres` (job queue) + `tagger-api`
(FastAPI) + `tagger-worker` (tags datasets → writes `tags`/`tagger_meta` to MongoDB via the
EEGDash API). Runs as a **separate compose project** on the existing
`eegdash-competition_backend` network. Full design, security, and test rationale:
[`DEPLOYMENT_PLAN.md`](./DEPLOYMENT_PLAN.md).

## Files
| File | Purpose |
|---|---|
| `Dockerfile.prod` | Release image — pinned Python digest, locked dependencies and immutable library revision |
| `docker-compose.prod.yml` | The 3 services; separate cache volumes; **run a single worker** |
| `.env.prod.example` | Secrets template → copy to `deploy/.env`, `chmod 600` |
| `vendor-config/` | `few_shot_examples.json` + `prompt.md` at `/app/deploy/vendor-config`, matching v2 and 15 examples |
| `caddy/tagger.eegdash.org.caddy` | Optional public site block (X-API-Key gate); only if exposing publicly |

Version 1.0.4 is a release candidate; deployment to the existing service is a separate operator action. The HTTP updater prechecks existence, but the server POST is an upsert: concurrent deletion can still lead to insertion. It now requires the server's explicit success envelope and rejects unexpected insertion reports.

## Deployment prerequisites

- Check out a release tag or commit before building; the image installs the
  library revision pinned in `requirements.lock`. The vendored prompt and 15
  examples match library 0.1.3, unchanged from 0.1.2.
- Set `TAGGER_API_KEY` in `deploy/.env`. Tagging, enqueueing and cache deletion
  require it as the `X-API-Key` header and return 503 while it is unset. Read
  routes (health, cached tags, cache and queue status) need no key, so keep the
  loopback bind and trusted internal network, or configure the optional reverse
  proxy, before exposing the service.
- Provide the model credential and catalogue administrator token via the
  environment file, never in the image. Review metadata before model submission;
  local dataset documentation need not be public.
- Run one API process and one worker with separate cache volumes. Each JSON cache
  has one writer; neither shared volumes nor multiple workers are supported.
- The `eegdash-competition_backend` external Docker network must already exist
  and reach the catalogue service. On another host, adapt the network and
  `EEGDASH_API_URL` to an operator-controlled catalogue; this Compose file does
  not provision that external application.
- Display new `request_provenance.annotation_origin` and
  `review_status_at_generation` in a consuming interface, retain source evidence,
  and record later curator decisions separately. These flags do not backfill the
  public catalogue or imply human review of historical records.

## First deploy (on the host)
```bash
git clone https://github.com/eegdash/eegdash-llm-api.git /home/sccn/eegdash-llm-api
cd /home/sccn/eegdash-llm-api
git checkout v1.0.4   # the release to deploy (tag or commit)
cp deploy/.env.prod.example deploy/.env && chmod 600 deploy/.env   # then fill in secrets
docker-compose -p eegdash-llm-tagger -f deploy/docker-compose.prod.yml --env-file deploy/.env up -d --build
```
Required in `deploy/.env`: `OPENROUTER_API_KEY` (use a dedicated, **daily-capped** key),
`POSTGRES_PASSWORD` (`openssl rand -base64 32`), `EEGDASH_ADMIN_TOKEN`, `LLM_MODEL`,
`TAGGER_API_KEY` (`openssl rand -hex 32`; left empty, the gated routes return 503).

## Everyday use
The API is **internal-only** (reachable on the docker network) unless Caddy is wired, so run
these on the host. `tagger-api` is reached by name from any container on the shared network.

```bash
# Health & queue status
docker exec caddy wget -qO- http://tagger-api:8000/health
docker exec tagger-api curl -sS http://localhost:8000/api/v1/queue/stats

# Gated routes need X-API-Key; `sh -c '...'` expands $TAGGER_API_KEY inside the container.
# Tag ONE dataset synchronously — real LLM call, does NOT write to MongoDB (safe smoke test)
docker exec tagger-api sh -c 'curl -sS -X POST http://localhost:8000/api/v1/tag \
  -H "X-API-Key: $TAGGER_API_KEY" -H "Content-Type: application/json" \
  -d "{\"dataset_id\":\"ds002718\",\"source_url\":\"https://github.com/OpenNeuroDatasets/ds002718.git\"}"'

# Async: enqueue → worker tags → WRITES tags+tagger_meta to MongoDB
docker exec tagger-api sh -c 'curl -sS -X POST http://localhost:8000/api/v1/tag/enqueue \
  -H "X-API-Key: $TAGGER_API_KEY" -H "Content-Type: application/json" \
  -d "{\"dataset_id\":\"dsXXXXXX\",\"source_url\":\"https://openneuro.org/datasets/dsXXXXXX\",\"metadata_snapshot\":{\"title\":\"...\",\"readme\":\"...\"}}"'

# Bulk-enqueue datasets from the EEGDash API (worker drains them)
docker exec tagger-api python scripts/enqueue_all_datasets.py --help   # --limit N, --dry-run, --skip-ground-truth

# Inspect a job + verify the Mongo write
docker exec tagger-api curl -sS http://localhost:8000/api/v1/queue/status/dsXXXXXX
docker exec tagger-api curl -sS http://eegdash-api:3000/api/eegdash/datasets/dsXXXXXX

# Logs
docker logs -f tagger-worker
```

## Lifecycle
```bash
docker-compose -p eegdash-llm-tagger -f deploy/docker-compose.prod.yml ps
docker-compose -p eegdash-llm-tagger -f deploy/docker-compose.prod.yml restart worker
docker-compose -p eegdash-llm-tagger -f deploy/docker-compose.prod.yml down        # stop (keeps queue + cache)
docker-compose -p eegdash-llm-tagger -f deploy/docker-compose.prod.yml down -v      # ⚠ also deletes queued jobs + LLM cache
```

## Gotchas (read once)
- **One worker only** — `cache.py` uses a single shared `.tmp` file; multiple writers corrupt the cache.
- **Failed catalogue writes are retried** — the job stays pending until a confirmed write, then fails after three unsuccessful attempts. Check the recorded error.
- **Cost** — `/api/v1/tag` and `/tag/enqueue` spend the OpenRouter key. The app requires `X-API-Key: $TAGGER_API_KEY` on them (503 if unset); still cap the key (daily limit) and keep enqueue internal-only. The Caddy edge gate checks the same header, so its token must be the same value as `TAGGER_API_KEY`.
- **`config_hash`** includes the effective prompt, loaded examples, model, endpoint, vocabulary and library version. Prompt edits invalidate cache; example edits require restart. Existing completed queue jobs remain deduplicated by metadata; a new configuration does not automatically re-enqueue them.

## Requesting fresh labels after a configuration change

Cache keys include the effective prompt, loaded examples, model and library
version. Restart API and worker after an update. Completed jobs, however, remain
unique by dataset and metadata hash; enqueueing unchanged metadata does not
schedule another model call. Do not alter scientific metadata just to bypass
that constraint.

For a reviewed candidate, call the synchronous `/api/v1/tag` endpoint with
`"force_refresh": true`. This obtains fresh labels but does not write the
catalogue. Inspect its returned source evidence and request provenance before a
separate authorized persistence step. For a controlled batch retag, use a new
operator-managed queue database with the corrected version and an empty cache,
archive the previous queue/results, and enqueue the reviewed metadata snapshots.
The worker writes catalogue tags, so use that route only when those writes are
intended; there is no automatic configuration-triggered retag or queue reset.

## Optional: public HTTPS (`tagger.eegdash.org`)
Only needed to call the API from outside the host. Add DNS `A tagger.eegdash.org → 169.228.38.92`,
then append `caddy/tagger.eegdash.org.caddy` (set its `X-API-Key` token to the same value as
`TAGGER_API_KEY`) to the host Caddyfile and
`caddy validate && caddy reload`. The internal batch workflow above needs none of this.
