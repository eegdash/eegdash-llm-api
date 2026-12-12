# EEGDash LLM API

REST API service for tagging EEG/MEG datasets using LLM-based classification. This service wraps the [eegdash-llm-tagger](https://github.com/eegdash/eegdash-llm-tagger) library with caching and orchestration.

> **Production deployment:** the full stack (Postgres queue + API + worker) is deployed on the `indexing` host. For deploy steps and day-to-day usage commands see **[`deploy/README.md`](deploy/README.md)**; for the architecture, security model, and test plan see **[`deploy/DEPLOYMENT_PLAN.md`](deploy/DEPLOYMENT_PLAN.md)**. The rest of this file documents local/dev usage.

## Version 1.0.4: security review merged

This release merges the 18 November 2026 security review from `main`. The
tagging, enqueue and cache-deletion routes require `X-API-Key` equal to
`TAGGER_API_KEY` and return 503 when it is unset. The synchronous route clones
only from allowlisted GitHub organisations (`TAGGER_ALLOWED_GIT_PREFIXES`),
without redirects or credential prompts, and validates dataset ids. Request
bodies are limited to 4 MiB, synchronous tagging runs one request at a time off
the event loop, and dependency floors patch known advisories. The service pins
library 0.1.3. Labelling behaviour is unchanged from 1.0.3.

## Version 1.0.3: ingestion snapshot adapter

`python -m src.ingestion dataset.json > enqueue-request.json` prepares a batch
request offline. It maps source `name`/`description` to canonical
`title`/`dataset_description`, preserves supplied task/event evidence, and excludes
structured catalogue tags, diagnosis declarations and study-domain labels.
Canonical fields take precedence; absent source URLs and empty evidence are rejected.
See [the producer contract](deploy/INGESTION.md). This does not install a scheduler,
fetch missing evidence, deliver jobs, or change the public ingestion workflow.

## Version 1.0.2 release changes

The service pins library 0.1.2 and includes its corrected deployment prompt. MCI
no longer maps to dementia, a procedure alone no longer establishes a diagnosis,
and the confidence rubric and primary-label order are explicit. New library
request provenance marks machine origin and unreviewed-at-generation status;
these fields survive cache, API responses and catalogue writes. Consuming
interfaces must display this information and provide their own human-review
workflow; this release does not change the existing public catalogue UI.
The 15 examples and allowed label lists are unchanged. These changes do not
retag production or establish improved model accuracy.

For a single deployment and retagging recipe, see [deployment instructions](deploy/README.md).

## Version 1.0.1 release changes

This version repairs the release paths identified in the manuscript audit. It is
not automatically deployed to the existing catalogue service.

- The library dependency is an immutable Git revision; `httpx` is a runtime
  dependency. Install normally with `python -m pip install .` from this checkout.
- Both Dockerfiles use the same pinned Python base and `requirements.lock`,
  exported from `uv.lock`. The production configuration contains vocabulary v2
  and 15 examples; the library also supplies installed default resources.
- Model/transport/parse failures raise `TaggingError`. They are not cached or
  written as `Unknown`. A synchronous failure without a valid stale result
  returns HTTP 502; stale fallback remains explicitly marked `stale` with `error`.
- Failed catalogue writes enter the queue's retry path and do not complete the
  job. A successful model result may stay cached while a write is retried, avoiding
  another paid call. Three unsuccessful attempts end in a failed job.
- Cache identity includes the effective prompt, loaded examples, generation settings (including model and token limit), endpoint,
  vocabulary and library version. Prompt edits invalidate the next lookup without
  restarting. Example edits require a restart because the library loads them once.
- The JSON cache still supports a single writer per file; keep API and worker
  caches separate. Queue deduplication remains based on dataset and metadata:
  retagging a completed unchanged snapshot after a configuration change requires
  an explicit operator decision to create a new job, rather than re-enqueueing it.

### Release checks

```bash
uv sync --extra dev --frozen
uv run --extra dev pytest --cov=src
# Optional real PostgreSQL + local HTTP fixture; use a disposable test database.
TEST_POSTGRES_URL=postgresql://tester:tester@127.0.0.1:55432/tester uv run --extra dev pytest tests/test_postgres_integration.py
```

The integration test creates a unique schema, uses loopback fixture endpoints,
and drops that schema afterward. It exercises a model HTTP failure, a failed
catalogue write, and a successful retry through the real worker and Postgres
queue, plus terminal failure after exhausting the retry budget. No real model or
production catalogue is contacted. CI additionally checks a fresh wheel install;
the following smoke command checks installed-package startup:

```bash
python -c 'from eegdash_tagger.tagging import OpenRouterTagger; from src.api.main import app; t=OpenRouterTagger(api_key="configuration-only"); print(app.version, len(t.few_shot_examples))'
```

## Prerequisites

- Docker and Docker Compose installed on the server
- OpenRouter API key ([get one here](https://openrouter.ai/))
- Git access to both repositories

## Quick Start

### 1. Clone the repositories

```bash
# Clone this API repository
git clone https://github.com/eegdash/eegdash-llm-api.git
cd eegdash-llm-api

# The core library will be installed automatically via pip during Docker build
```

### 2. Configure environment

```bash
# Create environment file
cp .env.example .env

# Edit with your API key
nano .env
```

Required variables:
```bash
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Optional variables:
```bash
LLM_MODEL=openai/gpt-5.2    # Default model
CACHE_DIR=/tmp/eegdash-llm-api/cache  # Cache location
```

### 3. Build and run

```bash
# Build and start the container
docker-compose up -d --build

# Check logs
docker-compose logs -f

# Verify it's running
curl http://localhost:8000/health
```

### 4. Test the API

```bash
# Tag a dataset
curl -X POST http://localhost:8000/api/v1/tag \
  -H "X-API-Key: $TAGGER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_id": "ds001234",
    "source_url": "https://github.com/OpenNeuroDatasets/ds001234"
  }'
```

## API Endpoints

### Tag a Dataset

```bash
POST /api/v1/tag
```

Request body:
```json
{
  "dataset_id": "ds001234",
  "source_url": "https://github.com/OpenNeuroDatasets/ds001234",
  "force_refresh": false
}
```

Response:
```json
{
  "dataset_id": "ds001234",
  "pathology": ["Healthy"],
  "modality": ["Visual"],
  "type": ["Perception"],
  "confidence": {
    "pathology": 0.95,
    "modality": 0.85,
    "type": 0.80
  },
  "reasoning": {
    "few_shot_analysis": "...",
    "metadata_analysis": "...",
    "decision_summary": "..."
  },
  "from_cache": false,
  "stale": false
}
```

### Get Cached Tags

```bash
GET /api/v1/tags/{dataset_id}
```

Returns cached tags without making an LLM call. Returns 404 if not cached.

### Cache Management

```bash
# Get cache statistics
GET /api/v1/cache/stats

# List all cache entries
GET /api/v1/cache/entries

# List entries for specific dataset
GET /api/v1/cache/entries?dataset_id=ds001234

# Clear entire cache
DELETE /api/v1/cache

# Delete specific entry
DELETE /api/v1/cache/{cache_key}
```

### Health Check

```bash
GET /health
```

Response:
```json
{
  "status": "healthy",
  "cache_entries": 42,
  "config_hash": "a1b2c3d4e5f6g7h8"
}
```

## Docker Commands

### Start/Stop

```bash
# Start in background
docker-compose up -d

# Stop
docker-compose down

# Restart
docker-compose restart
```

### View Logs

```bash
# Follow logs
docker-compose logs -f

# Last 100 lines
docker-compose logs --tail 100
```

### Rebuild

```bash
# Rebuild after code changes
docker-compose up -d --build

# Force rebuild without cache
docker-compose build --no-cache
docker-compose up -d
```

### Shell Access

```bash
# Enter running container
docker-compose exec tagger-api bash

# Check installed packages
docker-compose exec tagger-api pip list | grep eegdash
```

## Production Deployment

### Using a Persistent Volume

The default `docker-compose.yml` uses a named volume for cache persistence:

```yaml
volumes:
  - cache-data:/tmp/eegdash-llm-api/cache

volumes:
  cache-data:
```

### Using Host Directory (Alternative)

To mount a host directory instead:

```yaml
volumes:
  - /path/on/host/cache:/tmp/eegdash-llm-api/cache
```

### Running on a Specific Port

```bash
# Change port in docker-compose.yml or use -p flag
docker run -p 9000:8000 eegdash-llm-api
```

### Behind a Reverse Proxy (nginx)

```nginx
server {
    listen 80;
    server_name tagger.example.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## Updating the Core Library

Library upgrades are explicit. Set a reviewed immutable commit in `pyproject.toml`,
update the vendored prompt/examples to that revision, then regenerate and test:

```bash
uv lock
uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.lock
uv sync --extra dev --frozen
uv run --extra dev pytest
# Build only after tests pass; deployment is an operator action.
docker compose build
```

Rebuilding alone retains the pinned dependency. A changed effective configuration
invalidates regular cache lookups; already completed queue jobs are still deduplicated
by metadata, so configuration changes do not automatically re-enqueue a catalogue.

## Troubleshooting

### Container won't start

```bash
# Check logs for errors
docker-compose logs

# Common issues:
# - Missing OPENROUTER_API_KEY
# - Port 8000 already in use
# - Docker daemon not running
```

### API returns errors

```bash
# Check health endpoint
curl http://localhost:8000/health

# Check if API key is valid
curl http://localhost:8000/api/v1/tag \
  -H "X-API-Key: $TAGGER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"dataset_id": "test", "source_url": "https://github.com/OpenNeuroDatasets/ds000001"}'
```

### Cache issues

```bash
# View cache stats
curl http://localhost:8000/api/v1/cache/stats

# Clear cache if corrupted
curl -X DELETE http://localhost:8000/api/v1/cache -H "X-API-Key: $TAGGER_API_KEY"

# Force refresh a specific dataset
curl -X POST http://localhost:8000/api/v1/tag \
  -H "X-API-Key: $TAGGER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"dataset_id": "ds001234", "source_url": "...", "force_refresh": true}'
```

### View cache files directly

```bash
# Enter container
docker-compose exec tagger-api bash

# View cache
cat /tmp/eegdash-llm-api/cache/tagging_cache.json | python -m json.tool
```

## Testing the Async Queue Workflow (Local Development)

The async workflow uses Postgres for job queuing and updates MongoDB via HTTP API. This is useful for batch processing datasets without blocking.

### Prerequisites

1. **Postgres** running locally (for job queue)
2. **EEGDash API** access (for MongoDB updates via HTTP)
3. **OpenRouter API key**

### Step 1: Start Postgres

```bash
# Start Postgres in Docker
docker run -d \
  --name eegdash-postgres \
  -e POSTGRES_USER=eegdash \
  -e POSTGRES_PASSWORD=eegdash123 \
  -e POSTGRES_DB=eegdash_queue \
  -p 5432:5432 \
  postgres:15-alpine
```

### Step 2: Configure Environment

Create/update `.env` in `eegdash-llm-api/`:

```bash
# Required: OpenRouter API key
OPENROUTER_API_KEY="your-openrouter-api-key"

# Required: Postgres URL for job queue
POSTGRES_URL=postgresql://eegdash:eegdash123@localhost:5432/eegdash_queue

# Required: EEGDash API for MongoDB updates (HTTP mode - safer)
EEGDASH_API_URL=https://data.eegdash.org
EEGDASH_ADMIN_TOKEN=your-admin-token

# Optional: Override config paths
FEW_SHOT_PATH=/path/to/eegdash-llm-tagger/data/processed/few_shot_examples.json
PROMPT_PATH=/path/to/eegdash-llm-tagger/prompt.md

# Optional: LLM model
LLM_MODEL=openai/gpt-5.2
```

### Step 3: Start the API Server

```bash
cd eegdash-llm-api
uv run uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### Step 4: Verify Queue is Enabled

```bash
curl http://localhost:8000/health
```

Expected response should include `"queue_enabled": true`.

### Step 5: Enqueue a Tagging Job

```bash
curl -X POST http://localhost:8000/api/v1/tag/enqueue \
  -H "X-API-Key: $TAGGER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_id": "ds003645",
    "source_url": "https://github.com/OpenNeuroDatasets/ds003645"
  }'
```

Response:
```json
{
  "success": true,
  "job_id": 1,
  "dataset_id": "ds003645",
  "message": "Job queued for processing"
}
```

### Step 6: Check Queue Status

```bash
curl http://localhost:8000/api/v1/queue/stats
```

Response:
```json
{
  "pending": 1,
  "processing": 0,
  "completed": 0,
  "failed": 0,
  "ready_to_process": 1
}
```

### Step 7: Run the Worker (Process Jobs)

In a separate terminal:

```bash
cd eegdash-llm-api

# Run worker to process one job
uv run python -c "
import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

from src.services.worker import TaggingWorker

async def run_once():
    worker = TaggingWorker(
        postgres_url=os.environ['POSTGRES_URL'],
        eegdash_api_url=os.environ['EEGDASH_API_URL'],
        eegdash_admin_token=os.environ['EEGDASH_ADMIN_TOKEN'],
        openrouter_api_key=os.environ['OPENROUTER_API_KEY'],
        model=os.environ.get('LLM_MODEL', 'openai/gpt-5.2'),
        worker_id='test-worker',
    )

    await worker.initialize()

    job = await worker._queue.claim_job(worker.worker_id)
    if job:
        print(f'Processing job {job.id} for {job.dataset_id}')
        await worker._process_job(job)
        print('Job processed!')
    else:
        print('No jobs in queue')

    await worker.shutdown()

asyncio.run(run_once())
"
```

### Step 8: Verify MongoDB Update

```bash
# Check the dataset in MongoDB (read-only GET)
curl -s "https://data.eegdash.org/api/eegdash/datasets/ds003645" | python3 -m json.tool
```

You should see new `tags` and `tagger_meta` fields:

```json
{
  "data": {
    "dataset_id": "ds003645",
    "tags": {
      "pathology": ["Healthy"],
      "modality": ["Visual"],
      "type": ["Perception"],
      "confidence": { "pathology": 0.7, "modality": 0.9, "type": 0.9 },
      "reasoning": { ... }
    },
    "tagger_meta": {
      "config_hash": "17f35c0d70bcdd4e",
      "metadata_hash": "99822e9d4040ec4f",
      "model": "openai/gpt-5.2",
      "tagged_at": "2026-01-20T08:04:10.118641+00:00"
    }
  }
}
```

### Running Worker Continuously

To run the worker as a continuous process (processes jobs as they arrive):

```bash
cd eegdash-llm-api
uv run python -m src.services.worker
```

The worker will:
- Poll the queue every 5 seconds
- Process jobs as they arrive
- Update MongoDB via HTTP API (safe - checks dataset exists first)
- Handle graceful shutdown on Ctrl+C

### Queue Endpoints Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/tag/enqueue` | POST | Add job to queue |
| `/api/v1/queue/stats` | GET | Queue statistics |
| `/api/v1/queue/jobs` | GET | List queued jobs |
| `/api/v1/queue/jobs/{job_id}` | GET | Get specific job |

### Cleanup

```bash
# Stop Postgres
docker stop eegdash-postgres
docker rm eegdash-postgres
```

---

## Dataset Hooks

The hooks framework lets you write custom logic that reads a dataset from the EEGDash database, does any processing you want, and writes arbitrary fields back — without touching any boilerplate.

### How It Works

```
┌──────────────────────────────────────────────┐
│  Your Hook                                   │
│                                              │
│  class MyHook(DatasetHook):                  │
│      def process(dataset_id, dataset) -> dict│
│          # YOUR LOGIC HERE                   │
│          return {"field": "value"}           │
└───────────────────┬──────────────────────────┘
                    │ inherits from
┌───────────────────▼──────────────────────────┐
│  DatasetHook (src/hooks/base.py)             │
│                                              │
│  run() handles:                              │
│    CLI args, env vars, DB fetch,             │
│    call process(), write results,            │
│    error handling, cleanup                   │
└───────────────────┬──────────────────────────┘
                    │ HTTP requests
┌───────────────────▼──────────────────────────┐
│  EEGDash API → MongoDB                       │
│                                              │
│  GET  /api/{db}/datasets/{id}  (read)        │
│  POST /admin/{db}/datasets     (write $set)  │
└──────────────────────────────────────────────┘
```

1. `run()` parses CLI args and loads env vars (`EEGDASH_API_URL`, `EEGDASH_ADMIN_TOKEN`)
2. Fetches the **full dataset document** from MongoDB via the EEGDash REST API
3. Passes it to **your `process()` method** along with the dataset ID
4. Takes whatever dict you return and writes those fields to MongoDB using `$set` (only the fields you return are touched; everything else is preserved)
5. Reads the document back for verification (in `--verbose` mode)

### Writing a Hook

Create a single Python file with one class and one method:

```python
# my_hook.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # adjust depth as needed

from src.hooks.base import DatasetHook


class MyHook(DatasetHook):
    name = "my-hook"

    def process(self, dataset_id: str, dataset: dict) -> dict:
        """Return fields to write to MongoDB.

        Args:
            dataset_id: e.g. "ds004362"
            dataset: Full MongoDB document (title, readme, tags, etc.)

        Returns:
            Dict of fields to $set. Return {} to skip writing.
        """
        # Do whatever you want here:
        #   - Call an LLM API
        #   - Run a computation
        #   - Look up external data
        title = dataset.get("title", "")
        return {
            "my_custom_field": {
                "result": f"Processed: {title}",
            }
        }


if __name__ == "__main__":
    MyHook.run()
```

### Running a Hook

```bash
cd eegdash-llm-api

# Dry run — fetches dataset and runs process(), but does NOT write
uv run python my_hook.py ds004362 --dry-run --verbose

# Actual write
uv run python my_hook.py ds004362 --verbose

# Override database name
uv run python my_hook.py ds004362 --database eegdash_staging
```

### CLI Options

| Flag | Description |
|------|-------------|
| `dataset_id` (positional) | Dataset identifier, e.g. `ds004362` |
| `--dry-run` | Run `process()` but skip the DB write |
| `--verbose` | Enable debug logging (shows HTTP requests and read-back) |
| `--database DB` | Override database name (default: `eegdash` or `MONGODB_DATABASE` env var) |

### Required Environment Variables

| Variable | Description |
|----------|-------------|
| `EEGDASH_ADMIN_TOKEN` | Bearer token for write access to the EEGDash API (required) |
| `EEGDASH_API_URL` | API base URL (default: `https://data.eegdash.org`) |

### Example: LLM Classifier Hook

```python
from datetime import datetime, timezone
from src.hooks.base import DatasetHook
import openai


class LLMClassifierHook(DatasetHook):
    name = "llm-classifier"

    def process(self, dataset_id: str, dataset: dict) -> dict:
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[{
                "role": "user",
                "content": f"Classify this EEG dataset: {dataset.get('title', '')}"
            }],
        )
        classification = response.choices[0].message.content

        return {
            "tags": {
                "pathology": [classification],
            },
            "my_llm_meta": {
                "model": "gpt-4",
                "classified_at": datetime.now(timezone.utc).isoformat(),
            },
        }


if __name__ == "__main__":
    LLMClassifierHook.run()
```

### Built-in Example

A dummy hook is included for testing the framework and DB connectivity:

```bash
# Verify the hook framework works end-to-end
uv run python src/hooks/examples/dummy_hook.py ds004362 --dry-run --verbose

# Actually write a dummy_test field
uv run python src/hooks/examples/dummy_hook.py ds004362 --verbose
```

### Using Hooks From an External App

If you're building a separate application and want to use the hook framework, there are two approaches:

#### Option A: Install `eegdash-llm-api` as a dependency (recommended)

Add the package to your project's dependencies:

```bash
# pip
pip install git+https://github.com/eegdash/eegdash-llm-api.git

# uv
uv add git+https://github.com/eegdash/eegdash-llm-api.git

# or from a local checkout
pip install -e /path/to/eegdash-llm-api
```

Then import and use `DatasetHook` directly:

```python
# my_app/classify.py
from src.hooks.base import DatasetHook


class MyClassifier(DatasetHook):
    name = "my-classifier"

    def process(self, dataset_id: str, dataset: dict) -> dict:
        # Your app's logic
        return {"my_field": "my_value"}


if __name__ == "__main__":
    MyClassifier.run()
```

This gives you the full framework: CLI, `--dry-run`, `--verbose`, DB connection, error handling, verification — all inherited.

#### Option B: Use `MongoDBHttpUpdater` directly (more control)

If you want full control over the flow (e.g., process many datasets in a loop, integrate into an existing CLI, or run as part of a web server), skip the `DatasetHook` base class and use the updater directly:

```python
# my_app/batch_process.py
import os
from dotenv import load_dotenv
from src.services.mongodb_http_updater import MongoDBHttpUpdater

load_dotenv()

updater = MongoDBHttpUpdater(
    api_url=os.environ.get("EEGDASH_API_URL", "https://data.eegdash.org"),
    admin_token=os.environ["EEGDASH_ADMIN_TOKEN"],
    database="eegdash",
)
updater.connect()

try:
    # Read
    dataset = updater.get_dataset("ds004362")

    # Your logic
    result = my_custom_function(dataset)

    # Write any fields
    updater.update_fields("ds004362", {
        "my_analysis": result,
        "tags": {"pathology": ["Healthy"]},
    })
finally:
    updater.close()
```

The `MongoDBHttpUpdater` only depends on `httpx` and the standard library, so it's lightweight to use standalone. The key methods are:

| Method | Description |
|--------|-------------|
| `connect()` | Initialize HTTP client |
| `close()` | Close HTTP client |
| `get_dataset(dataset_id)` | Fetch full document from MongoDB (returns `dict` or `None`) |
| `dataset_exists(dataset_id)` | Check if dataset exists (returns `bool`) |
| `update_fields(dataset_id, fields)` | Write any fields to the document via `$set` |
| `update_tags(dataset_id, tags, ...)` | Write tags specifically (used by the LLM tagger) |
| `get_tags(dataset_id)` | Read just the `tags` and `tagger_meta` fields |

### Key Files

| File | Description |
|------|-------------|
| `src/hooks/base.py` | `DatasetHook` base class — all boilerplate lives here |
| `src/hooks/__init__.py` | Package init, exports `DatasetHook` |
| `src/hooks/examples/dummy_hook.py` | Working example hook |
| `src/services/mongodb_http_updater.py` | HTTP client for reading/writing MongoDB via EEGDash API |

---

## Environment Variables Reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENROUTER_API_KEY` | Yes | - | OpenRouter.ai API key |
| `TAGGER_API_KEY` | Yes (for tagging / cache deletion) | - | Required `X-API-Key` for `POST /api/v1/tag`, `/tag/enqueue*`, `DELETE /api/v1/cache*`; those routes return 503 when unset |
| `TAGGER_ALLOWED_GIT_PREFIXES` | No | OpenNeuroDatasets, nemarDatasets, nemarOrg on GitHub | Comma-separated URL prefixes `source_url` must start with |
| `LLM_MODEL` | No | `openai/gpt-5.2` | LLM model to use |
| `CACHE_DIR` | No | `/tmp/eegdash-llm-api/cache` | Cache directory path |
| `FEW_SHOT_PATH` | No | (library default) | Override few-shot examples path |
| `PROMPT_PATH` | No | (library default) | Override prompt file path |
| `POSTGRES_URL` | No* | - | Postgres URL for async queue (*required for async mode) |
| `EEGDASH_API_URL` | No* | - | EEGDash API URL (*required for worker HTTP mode) |
| `EEGDASH_ADMIN_TOKEN` | No* | - | Admin token for MongoDB writes (*required for worker HTTP mode) |
| `MONGODB_URL` | No* | - | Direct MongoDB URL (*alternative to HTTP mode) |

## Architecture

See [ARCHITECTURE.md](https://github.com/eegdash/eegdash-llm-tagger/blob/main/ARCHITECTURE.md) in the core library repository for detailed system architecture.

Request provenance is retained in cache entries, returned as `request_provenance`
by the HTTP API, and written under `tagger_meta.request_provenance` in the
catalogue. These library hashes describe the actual filtered request, prompt,
examples, vocabulary and endpoint; they are separate from the service's cache
and queue hashes. The API also returns the filtered `input_metadata` snapshot.
`provider_response_model` and `provider_response_id`, when present, are reported
by the provider, not independently verified. Historical entries without this
record remain without recovered request provenance.

## Licence

The original software and documentation in this repository are available under
the [BSD 3-Clause licence](LICENSE), copyright (c) 2026 EEGDash contributors.

Third-party dependencies retain their own licences. Dataset metadata and
documentation, including source material reproduced in the vendored few-shot
examples under `deploy/vendor-config/`, retain their original rights and licence
terms. The BSD licence does not relicense those materials; consult the source
dataset's licence and attribution requirements before reusing them.
