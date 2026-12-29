# HSR Embedder

Publish a complete HSR wiki release to the Quadrant gateway. Readers query the stable `hsr` alias. The publisher updates the inactive collection and switches the alias atomically after verification.

## Run on Kaggle

1. Download [main.ipynb](https://raw.githubusercontent.com/hsr-rag/hsr-embedder/main/main.ipynb) and import it into a private Kaggle notebook. Enable Internet and a GPU accelerator.
2. Attach these six labels in Add-ons → Secrets. Keep credentials out of cells, outputs and Git.

| Label | Source |
| --- | --- |
| DB_URL | Scraper PostgreSQL URI with scraper read and inventory write access |
| AWS_ENDPOINT | Scraper's S3-compatible Hugging Face endpoint |
| AWS_ACCESS_KEY_ID | Bucket reader access key ID |
| AWS_SECRET_ACCESS_KEY | Bucket reader secret |
| QUADRANT_URL | Quadrant gateway base URL over HTTPS |
| QUADRANT_KEY | Project key with write permission |

3. For a private Space, attach `QUADRANT_HF_TOKEN` and set `PRIVATE_SPACE = True`. See [.env.example](.env.example) for all tuning options.
4. Choose `ACTION = "plan"` for a read-only preview or keep `"sync"` to publish. Set `DEVICE = "cpu"` for CPU fallback. GPU mode checks CUDA explicitly. Run all cells.
5. Check the final JSON. On `paused`, run again after the indicated delay. On `published`, use `status` to see the serving collection. Use `verify` for a full inventory audit.

Each run fetches the pinned Git commit and builds an isolated temporary environment. It reuses Kaggle's installed PyTorch and CUDA binary packages with exact version constraints, installs the remaining dependencies separately and runs `pip check`. Kaggle's unrelated Gradio, Diffusers, TensorFlow and Torchvision packages stay outside the job environment. The foreground process exits when finished. Kaggle controls the session lifetime. The default ten-hour budget is checked at safe boundaries, so leave time for downloads, retries and in-flight work. A first build can span sessions.

The isolated interpreter starts with `-I -S` through a small runner that initializes its virtual environment while skipping the host's `sitecustomize` and `usercustomize` hooks. It selects package paths after initialization to support Debian's Python 3.13 layout, and prints the Python version and package directory during setup. This also applies to pip installation and dependency checks. It prevents host startup hooks from importing packages such as `wrapt` that the embedding job does not use. Kaggle Secrets are read in the notebook process as before.

The connection check reports every selected GPU's actual PyTorch tensor device, name and memory, plus the PyTorch and CUDA build versions, after executing a tensor operation on each device. Model startup and the first batch also report their actual device and dtype. GPU mode fails if CUDA is unavailable. CPU fallback requires selecting `DEVICE = "cpu"` explicitly.

GPU mode uses all CUDA-visible GPUs by default, including both devices in Kaggle's T4 x2 runtime. Keep `SETTINGS = {"EMBED_GPU_COUNT": 0}` for automatic selection, or use `1` to limit the run to the first visible GPU. Other positive values select the first N visible GPUs and fail if fewer are available. Local runs can use `CUDA_VISIBLE_DEVICES` to select specific physical GPUs. CPU mode ignores this setting.

Each selected GPU holds its own FP32 model and runs on a dedicated thread. The scheduler assigns length-aware batches to available workers, waits for their results and restores input order. A failed batch drains other in-flight batches before returning an error. The existing serialized writer and page checkpoints remain in control of publication. Changing the GPU count preserves the index profile and allows existing progress to resume.

`EMBED_BATCH_SIZE` and `EMBED_TOKEN_BUDGET` apply **per GPU**, using each batch's padded token count. For two T4s, start with the defaults of 32 texts and 8,192 padded tokens on each GPU; keep your tested larger budget if it fits. GPU memory stays separate, so two 16-GiB GPUs do not provide a single 32-GiB allocation. Bucket worker counts, request limits and upload batch sizes apply to the whole run. Throughput depends on input lengths, CPU tokenization, downloads and writes; a second GPU does not guarantee twice the speed.

To resume an interrupted notebook, import the updated notebook and keep `INDEX_ALIAS`, model settings and secrets the same. Keep `ACTION = "sync"`. Completed page groups are skipped and the interrupted group is reconciled with stored points. There is no need to clear collections or the embedding inventory for an environment fix. A hard stop can leave the writer lease occupied for up to three minutes.

## Local setup

Use Python 3.11+ and a compatible PyTorch 2.6+ build for the selected device. From this repository, in an activated virtual environment, run `python -m pip install -r requirements.txt`. Copy the example to an untracked `.env` and fill in the six settings. Alternatively, keep just Quadrant settings locally and pass the scraper environment before each command, for example `python -m hsr_embedder --source-env ../hsr_scraper/.env plan`. Process environment overrides local settings.

For a new installation run `python -m hsr_embedder db upgrade` once against the scraper database with schema creation privileges. This installs the separate `hsr_embedding` schema. Keep the Quadrant catalog connection separate.

```sh
python -m hsr_embedder check
python -m hsr_embedder plan
python -m hsr_embedder sync
python -m hsr_embedder status
python -m hsr_embedder verify
```

## Publication and recovery

- The official synchronous Qdrant client handles standard operations. Quadrant-specific checkpoints, conditional writes, copies and alias swaps require the gateway extensions from revision `94084b7`. Reserve both physical collection names for this publisher.
- A renewable PostgreSQL lease serializes writers. The inventory tracks the pinned publication, collection version, per-page state, UUIDs and text and payload hashes. An unchanged release skips encoding after checking the serving collection. Missing publications return `waiting_for_publication`.
- The first build creates `hsr_blue`. The next builds `hsr_green`, reusing existing points where possible. No alias exists until first publication. A drop of over 20% in pages or points stops sync. Inspect the source before using `sync --allow-large-drop`.
- Rerun sync after interruptions. It reconciles unfinished writes and pending alias switches. A resumed build completes its pinned release. Run again to pick up a newer one. Investigate unexpected versions or counts before proceeding. A fresh `INDEX_ALIAS` allows a separate rebuild if recovery is impossible.
- To roll back, inspect `status` and run e.g. `python -m hsr_embedder rollback hsr_blue` while blue is still verified and retained. The default reuse delay is 300 seconds. Once staging starts on that slot, the old release is no longer available for immediate rollback. Pause subsequent syncs while investigating a bad release.
- Atomic switching keeps reads available during updates. Single-host outages and restores can still interrupt service. Hourly snapshots may lag the inventory. Back up PostgreSQL too and verify versions after restore.

## Model and capacity

BGE-M3 produces normalized 1,024-dimensional dense vectors and learned sparse weights. FP32 inference and storage preserve numerical precision. Retrieval quality versus FP16 has not been benchmarked on this corpus. Use the same model revision at query time. The existing dense query service needs a sparse encoder for hybrid search.

At 505,162 points, two dense FP32 copies alone occupy about 3.85 GiB. Budget additional capacity for sparse data, payloads, indexes, snapshots and temporary files. Check host storage and memory before the first full sync.

Threaded bucket reads and a writer overlap inference. Reduce `HF_WORKERS` and `HF_REQUESTS_PER_SECOND` for throttling, `POINT_BATCH_SIZE` for large uploads, or `EMBED_TOKEN_BUDGET` and `EMBED_BATCH_SIZE` for GPU memory pressure. Transient failures use bounded retries with jitter.

## Tests

Install pytest and run `python -m pytest -q`. Integration tests require the sibling Quadrant test harness and its disposable local services. Set `QDB_SOURCE` to its absolute path and `QDB_REQUIRE_INTEGRATION=1` to require those tests.
