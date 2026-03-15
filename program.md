# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

Note that the script is configured to always stop after 5 minutes, so depending on the computing platform of this computer the numbers might look different. You can extract the key metric from the log file:

```
grep "^val_bpb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If val_bpb improved (lower), you "advance" the branch, keeping the git commit
9. If val_bpb is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!

## Research strategy

### Model configuration: how DEPTH drives architecture

`build_model_config(depth)` derives all model dimensions from a single integer:
- `n_layer = depth`
- `n_embd = depth × ASPECT_RATIO` (currently `ASPECT_RATIO=64`)
- `n_head = n_embd // HEAD_DIM` (currently `HEAD_DIM=128`)
- `n_kv_head = n_head` (can be set lower for GQA)

**Use only even DEPTH values** to avoid a divisibility crash: 4, 6, 8, 10, 12, 16, 20, 24. Odd depths (7, 11, 13, …) will fail immediately with an assertion error.

Approximate matrix parameter counts (excluding embeddings):

| DEPTH | n_embd | n_head | ~matrix params |
|-------|--------|--------|----------------|
| 4 | 256 | 2 | ~3M |
| 6 | 384 | 3 | ~11M |
| 8 | 512 | 4 | ~25M (baseline) |
| 10 | 640 | 5 | ~49M |
| 12 | 768 | 6 | ~85M |
| 16 | 1024 | 8 | ~201M |

The optimizer auto-scales LRs by `1/sqrt(n_embd/768)`, so base LRs don't need retuning when changing DEPTH.

### High-priority experiments (roughly in this order)
1. **Model scale** — try `DEPTH` = 10 or 12 first. More depth/width usually improves val_bpb. DEPTH=16 may OOM; reduce `DEVICE_BATCH_SIZE` to 4 if needed.
2. **Matrix learning rate** — `MATRIX_LR` is the single most impactful tunable. Sweep 0.02–0.08 around the default of 0.04.
3. **GQA** — set `n_kv_head = max(1, n_head // 2)` in `build_model_config` to cut KV params and free VRAM for a larger DEPTH.
4. **Warmdown schedule** — try `WARMDOWN_RATIO` 0.3–0.7 and `FINAL_LR_FRAC` 0.0–0.1.
5. **Adam betas / weight decay** — `ADAM_BETAS=(0.9, 0.95)` and `WEIGHT_DECAY=0.1` are more standard; current values are aggressive.
6. **MLP ratio** — the MLP is 4× by default. Trying a SwiGLU-style 8/3 split or 6× can help at larger depths.

### What not to touch
- `sequence_len` in `build_model_config`: must stay `MAX_SEQ_LEN`; changing it reintroduces a train/eval mismatch
- `WINDOW_PATTERN`: the sliding window is declared but not yet applied in the SDPA call, so varying it has no effect
- `DEVICE_BATCH_SIZE`: only reduce (to 4 or 2) for OOM recovery; always use powers of 2

### Common pitfalls
- **OOM**: reduce `DEVICE_BATCH_SIZE` to 4 or 2 before giving up on a larger model
- **NaN loss**: lower `MATRIX_LR` or `EMBEDDING_LR`; check for NaN at step 0 (likely a bad init)
- **No improvement after 3+ experiments in one direction**: pivot to a different axis entirely
