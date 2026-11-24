# STT model screen: Prime fp16 vs Prime int8_float16 vs Apex int8_float16 (2026-11-24)

Development evidence on one host. It screens three Whisper setups for Hinglish + English meetings; it does not change the default. Aggregates only: no audio, no per-clip text.

## Question

Which faster-whisper setup should meetscribe use for Hinglish + English meetings?

1. **prime-fp16**: current default. `~/.local/share/meetscribe/models/whisper-hinglish-prime`, `compute_type=float16`.
2. **prime-int8f16**: same artifact, `compute_type=int8_float16`.
3. **apex-int8f16**: `Oriserve/Whisper-Hindi2Hinglish-Apex`, converted to CTranslate2 float16 and loaded as `int8_float16`.

## Method

- Runtime: meetscribe's own `meetscribe.stt.Transcriber` at base `b163df0`, with `SttConfig(model=..., compute_type=...)` and every other field at its default: language `"en"` (the fine-tunes' Roman-Hinglish mode), beam 5, `condition_on_previous_text=False`, `vad_filter=False`, no `initial_prompt`, no keyterms/hotwords (meetscribe's default is none and there is no user config file on this host), and meetscribe's own post-filter (`stt.filter_text`, which includes the `nan` drop and the stock-hallucination blocklist). faster-whisper 1.2.1, ctranslate2 4.9.0 (meetscribe's venv).
- Host: RTX 5050 Laptop, 8151 MiB, driver 615.78.08. One process per (model, run); one warmup decode (`Transcriber.warmup`) before the 92 timed clips, decoded sequentially, one clip per call. Each model ran twice, in separate processes.
- Corpus: VOISU's private `local-english-hinglish-v1` (92 clips, 663.4 s of audio: 40 English, 40 Latin-script Hinglish, 12 negatives; single speaker; frozen split seed `local-asr-v1`, 20% held-out). References are the scripted prompts, not adjudicated speech. All 80 speech clips are scored (that is how VOISU's own table scores them); held-out/development sub-splits are shown separately because they are small (EN 7/33, Hinglish 13/27). Audio was read in place, never copied, and no transcript left the scratch directory.
- Metrics come from VOISU's `tools/local-asr/metrics.py` and `benchmark.py`, imported by path (not copied):
  - **Strict WER**: `benchmark.strict_tokens` (NFKC, casefold, punctuation dropped; no number or spelling normalisation), micro-averaged (ratio of sums).
  - **Normalised WER**: `metrics.normalize_tokens` (`voisu-normalized-wer-v2`: `%`/`&`, digit groups and decimals, fillers dropped, spoken numbers to digits). No spelling map was applied (none ships in the eval directory).
  - **Critical-content errors**: `benchmark._score_field` as the VOISU report counts them: a listed critical token is a miss when its words are not all present anywhere in the hypothesis, bucketed names/numbers/commands by clip tag. Also `metrics.critical_token_clips` (contiguous match after normalisation) as a per-entry miss rate.
  - **Negative insertions**: strict words left in the 12 negative clips after meetscribe's filter.
  - **Latency**: wall time of `Transcriber.transcribe(samples)` per clip, warm (after one warmup), pooled over both runs (184 samples). **Cold load**: `Transcriber(cfg)` construction (imports, CUDA preload, model load), process start to ready, page cache warm after the first run. **Peak GPU**: `nvidia-smi --query-compute-apps` for the benchmark's own PID, sampled every 0.5 s (includes CUDA context and CTranslate2's cached allocator; a 0.5 s sampler can miss a short peak). **Peak RSS**: `ru_maxrss`.
  - **Paired comparison** vs prime-fp16: per language, difference of micro-WER (candidate minus baseline) with the VOISU paired clip bootstrap (10 000 resamples, seed 20261115), plus the mean per-clip WER difference with a 95% percentile bootstrap (same seed and resamples). Run 1 is used; run 2 gave the same WERs and the same critical counts.

### Commands

```sh
# worktree: /home/raja/Projects/active/meetscribe/.claude/worktrees/agent-a3a40488badeff2c5
S=/tmp/claude-1000/-home-raja-Projects-active-meetscribe/66b02c04-bfdd-40ae-9e94-d147b6d09b93/scratchpad
M=$HOME/.local/share/meetscribe/models

# Apex: fetch the pinned upstream revision, convert with VOISU's recipe (throwaway venv, meetscribe's pyproject untouched)
uv venv --python 3.12 $S/conv/venv
uv pip install --python $S/conv/venv/bin/python ctranslate2==4.8.2 transformers==4.56.1 torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
hf download Oriserve/Whisper-Hindi2Hinglish-Apex --revision f3214eed20b4e4d4144e739982d911f87b9cb223 \
  --local-dir $S/apex-hf --include "model.safetensors" --include "*.json"
$S/conv/venv/bin/ct2-transformers-converter --model $S/apex-hf --output_dir $M/whisper-hinglish-apex \
  --copy_files tokenizer.json preprocessor_config.json --quantization float16 --low_cpu_mem_usage

# benchmark (run from the meetscribe worktree; two runs per model, each in its own process)
uv run python $S/bench/bench.py prime-fp16    $M/whisper-hinglish-prime float16      1 $S/results/prime-fp16.r1.json   # and r2
uv run python $S/bench/bench.py prime-int8f16 $M/whisper-hinglish-prime int8_float16 1 $S/results/prime-int8f16.r1.json # and r2
uv run python $S/bench/bench.py apex-int8f16  $M/whisper-hinglish-apex  int8_float16 1 $S/results/apex-int8f16.r1.json  # and r2

# scoring (aggregates only)
python3 $S/bench/score.py $S/results prime-fp16 1
python3 $S/bench/extra.py $S/results
```

Scripts (outside the repo, because the per-clip results next to them contain private transcripts): `/tmp/claude-1000/-home-raja-Projects-active-meetscribe/66b02c04-bfdd-40ae-9e94-d147b6d09b93/scratchpad/bench/bench.py`, `.../bench/score.py`, `.../bench/extra.py`. The scratch directory is session-scoped and may be cleared.

## Model artifacts

| Setup | File | SHA-256 | Bytes |
|---|---|---|---|
| Prime (both rows) | `model.bin` | `0bc9c3ed2f52deb3cbd6a9f2005eb454c570b67f955404e7ee237badb9bcd6ec` | 1,551,326,177 |
| | `config.json` | `2298e85d9c145d4b0b4c3a7a30e78f834736038e0bfb0a91d2f7517a7ae1e770` | 13,640 |
| | `preprocessor_config.json` | `7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711` | 340 |
| | `tokenizer.json` | `5c1bf30c9e716e1477bedef846b01be0013daecb89e9e3ef7ab89b23c178df1b` | 3,930,645 |
| | `vocabulary.json` | `697ee5a65726e46b4d294d1a243d98e1878f5d81caba17891b1c5ebab7a912a9` | 1,119,981 |
| Apex (converted here) | `model.bin` | `1a47e83dbb61709cb703159c4ca16dae4f2d33bffab1f21d7615c4d0b46786b2` | 1,617,884,929 |
| | `config.json` | `a0feddc18de0c285ed147e5483c8d1bc911bd45e23104ae0726d79594e7a6b1d` | 3,300 |
| | `preprocessor_config.json` | `654cf18d3e163b948ceaf9766da56ce0b52de265d58673cf61c9376f126bd499` | 357 |
| | `tokenizer.json` | `5c1bf30c9e716e1477bedef846b01be0013daecb89e9e3ef7ab89b23c178df1b` | 3,930,645 |
| | `vocabulary.json` | `c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1` | 1,068,114 |

- Apex upstream: `Oriserve/Whisper-Hindi2Hinglish-Apex` revision `f3214eed20b4e4d4144e739982d911f87b9cb223`; downloaded `model.safetensors` sha256 `5560830fe8fa09b8cdf1b5926d0cc39a2586eadaad685d809e156432c4ebca80`. Converter: ctranslate2 4.8.2, transformers 4.56.1, torch 2.9.1+cpu, float16.
- The converted `model.bin`, `config.json`, `preprocessor_config.json` and `tokenizer.json` match VOISU's pinned hashes for this model byte for byte (`voisu_asr/candidates.py`), so this is the same artifact VOISU benchmarked. (`vocabulary.json` is not in VOISU's list.)
- Architecture (from config): Apex is 32 encoder / 4 decoder layers (a large-v3-turbo shape). Prime's `model.bin` is 1.55 GB, about 1 byte per parameter for a full large-v3 (inference, not checked against the file header): it is probably stored int8, which would explain why Prime float16 and int8_float16 score almost the same. Apex is stored float16.

## Results

All numbers: 40 English + 40 Hinglish speech clips and 12 negatives, run 1 for accuracy, both runs pooled for latency, ranges are run 1 / run 2 for load and memory.

| | prime-fp16 | prime-int8f16 | apex-int8f16 |
|---|---|---|---|
| English strict WER | 16.7% | 17.0% | 14.0% |
| English normalised WER | 14.9% | 14.7% | 13.5% |
| Hinglish strict WER | 32.3% | 31.5% | 32.3% |
| Hinglish normalised WER | 32.6% | 31.9% | 34.1% |
| Critical-content errors, English (names/numbers/commands) | 14/18/8 = 40 | 15/18/8 = 41 | 13/12/9 = 34 |
| Critical-content errors, Hinglish (names/numbers/commands) | 17/11/11 = 39 | 16/10/11 = 37 | 18/9/13 = 40 |
| Critical-content errors, total | 79 | 78 | 74 |
| Critical entries missed (normalised, contiguous), EN / Hinglish | 37/74, 41/69 | 37/74, 40/69 | 33/74, 43/69 |
| Negative-clip insertions (words, clips with text), run 1 / run 2 | 50 (2) / 41 (2) | 61 (4) / 77 (4) | 0 (0) / 0 (0) |
| Warm latency p50 / p95, all 92 clips (ms) | 442 / 828 | 398 / 706 | 291 / 339 |
| Warm latency p50 / p95, speech clips only (ms) | 470 / 810 | 416 / 673 | 298 / 343 |
| Decode time for the 663 s corpus, run 1 / run 2 (s) | 61.7 / 64.5 | 55.1 / 54.3 | 27.0 / 27.9 |
| Cold load (s) | 4.7 / 4.5 | 1.1 / 0.9 | 2.8 / 3.2 |
| Peak GPU, own process (MiB) | 5120 / 5056 | 3264 / 3328 | 1280 / 1312 |
| Peak RSS (MiB) | 3868 / 3868 | 2005 / 2005 | 2060 / 2064 |
| Speech-clip output identical across the 2 runs | yes | yes | yes |
| Any clip differing across runs | 1 negative clip | 2 negative clips | none |

Held-out / development normalised WER (small n; EN 7/33, Hinglish 13/27 clips):

| | prime-fp16 | prime-int8f16 | apex-int8f16 |
|---|---|---|---|
| English held-out / dev | 10.9% / 15.8% | 10.9% / 15.7% | 10.9% / 14.1% |
| Hinglish held-out / dev | 31.9% / 32.9% | 31.9% / 32.0% | 34.8% / 33.8% |

Determinism: every speech clip's output is identical between run 1 and run 2 for all three setups. The only differences are in the negative (noise/silence) clips, where the Prime setups hallucinate differently from run to run (negative insertions vary 50 vs 41 for fp16 and 61 vs 77 for int8). All three Prime setups return an empty string for one English speech clip; Apex does not.

Sanity check: apex-int8f16 strict WER (14.0% English, 32.3% Hinglish) reproduces the VOISU 2026-10-12 table for `whisper-hindi2hinglish-apex-int8` (14.0% / 32.3%) through a different runtime wrapper, so the corpus handling and WER code are consistent with VOISU's. VOISU saw 12 negative-clip insertion words for Apex; here it is 0. The likely cause is meetscribe's post-filter, but that was not tested by running without the filter.

## Paired comparison vs prime-fp16

Difference = candidate minus prime-fp16, in absolute WER points (negative = candidate has fewer errors). First interval: micro-WER difference with VOISU's paired clip bootstrap. Second: mean per-clip difference with a clip bootstrap. 95% intervals, n = 40 clips per language.

| Candidate | Language | Normalised, micro (pts) | Normalised, mean per clip (pts) | Strict, micro (pts) | Clips worse / better / same (normalised) |
|---|---|---|---|---|---|
| prime-int8f16 | English | -0.14 [-1.27, +0.90] | -0.32 [-2.53, +1.42] | +0.29 [-1.17, +1.99] | 3 / 3 / 34 |
| prime-int8f16 | Hinglish | -0.62 [-1.69, +0.33] | -0.36 [-1.65, +0.89] | -0.79 [-1.83, +0.14] | 2 / 4 / 34 |
| apex-int8f16 | English | -1.40 [-5.58, +2.30] | -1.87 [-9.12, +4.27] | -2.71 [-7.37, +1.23] | 12 / 9 / 19 |
| apex-int8f16 | Hinglish | +1.56 [-1.17, +4.25] | +2.00 [-2.13, +6.39] | 0.00 [-2.56, +2.46] | 16 / 10 / 14 |

Per-entry critical content vs prime-fp16 (a listed critical token missed by the candidate but present in prime-fp16, and the reverse), 80 speech clips:

| Candidate | Added misses (strict, any-position) | Fixed (strict) | Added misses (normalised, contiguous) | Fixed (normalised) |
|---|---|---|---|---|
| prime-int8f16 | 2 | 3 | 1 | 2 |
| apex-int8f16 | 7 | 12 | 8 | 10 |

Negative-clip insertion words vs prime-fp16: apex-int8f16 is -50 (run 1) / -41 (run 2); prime-int8f16 is +11 / +36.

## Against the proposed gate (reported, not decided)

Gate: at most +2 absolute normalised WER points per language vs prime-fp16, no added critical-content errors, at least 15% lower peak Whisper VRAM.

| Check | prime-int8f16 | apex-int8f16 |
|---|---|---|
| English normalised WER vs prime-fp16 (point; CI upper bound) | -0.14 pts; +0.90: pass | -1.40 pts; +2.30: point passes, CI upper bound is above +2 |
| Hinglish normalised WER vs prime-fp16 (point; CI upper bound) | -0.62 pts; +0.33: pass | +1.56 pts; +4.25: point passes (under +2), CI upper bound is above +2 |
| No added critical-content errors | net -1 on the VOISU count (79 to 78) but 2 entries newly missed (strict) and 3 newly fixed: fails the literal reading, passes a net reading | net -5 on the VOISU count (79 to 74) but 7 entries newly missed (strict) and 12 newly fixed; added misses are mostly commands and Hinglish names (EN commands 8 to 9, Hinglish commands 11 to 13, Hinglish names 17 to 18): fails the literal reading, passes a net reading |
| Peak VRAM at least 15% lower than 5120 MiB | 3328 MiB max, 35% lower: pass | 1312 MiB max, 74% lower: pass |

Other measured differences the gate does not cover: apex-int8f16 is about 34% faster at p50 (all clips) and its p95 is 59% lower, produced no negative-clip insertions in either run, and had no run-to-run variation; prime-int8f16 left more insertions on the negative clips than prime-fp16 in both runs (61 and 77 words vs 50 and 41).

## Caveats

- One speaker (Raja), scripted references, 40 clips per language. A misspoken script line counts against the model. Intervals are wide (Apex vs Prime Hinglish normalised WER: -1.2 to +4.3 pts); a +1.6 point difference is not distinguishable from zero here, and neither is the English gain.
- Prime was not benchmarked by VOISU before. The Apex row reproduces VOISU's published Apex numbers; the Prime rows have no outside reference.
- The corpus's held-out set is small (EN 7, Hinglish 13). Development-split clips were not tuned on for this screen, so all 80 speech clips are scored together; do not read the held-out/development rows as a decision set.
- Corpus clips are short (speech 1.9 to 15.8 s, negatives 0.7 to 10.3 s; 663 s over 92 clips). Real meeting chunks, overlapping speech, multiple speakers and long windows were not tested.
- Latency and VRAM include other host activity. No other compute process appeared on the GPU in any run (checked before most runs and sampled every 0.5 s during all of them), but the CPU had other work (load average about 2 to 9 from other agents and a browser), and the runs were not repeated on an idle host. Prime's p95 and some of its VRAM are inflated by hallucination loops on noise clips (one negative clip took about 10 s to decode), not only by model size; the GPU peaks were not split into weights, allocator cache and decode workspace.
- Cold load is with a warm OS page cache; first load from disk after boot will be slower. Apex needs a one-time conversion, which is a deployment step (HF download of 3.1 GB plus CPU conversion), and meetscribe has no code to do it.
- Compute type was applied at load time. Apex was converted at float16 and loaded as int8_float16; Apex float16 and a Prime artifact stored at float16 were not measured. CTranslate2 here is 4.9.0 (meetscribe's venv), while VOISU converted with 4.8.2.
- Language was forced to `"en"` for all models, as in meetscribe's config; auto language detection and a `"hi"` + prompt mode were not tested.
- Critical-content counts use VOISU's "present anywhere" matching, which can over-credit.
- Negative insertions are measured after meetscribe's filter and are not stable run to run for Prime. Two runs per model is a small sample for that figure.
