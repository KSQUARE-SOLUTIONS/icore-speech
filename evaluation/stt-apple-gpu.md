# Speech-to-text on the Apple GPU (Nov 2026)

Goal: make `/v1/transcribe` fast enough for a live voice call on Karim's Mac (Apple M1 Pro, 16 GB)
without losing accuracy on Egyptian Arabic mixed with English words. The request/response contract
of `/v1/transcribe` did not change.

## Why it ran on the CPU

`faster-whisper` runs on CTranslate2, which supports CPU and NVIDIA CUDA only: there is no Metal
(Apple GPU) backend, so `ICORE_STT_DEVICE` could only be `cpu` on a Mac. The new `mlx` engine
runs Whisper on the GPU through Apple's MLX (`mlx-whisper`), chosen by `ICORE_STT_ENGINE`
(`auto` picks it on an Apple Silicon Mac with `uv sync --extra mlx`; Docker/Linux keep
faster-whisper).

## Accuracy and speed: 50 Egyptian clips

Same 50 read prompts as the October benchmark (`evaluation/manifest.csv`, Karim, 3.5 min,
~4.2 s per clip), same dialect prompt, `python -m evaluation.run_benchmark`.
WER/CER after `normalize_arabic`; 348 reference words.

| Engine | Model | Decoding | WER | CER | p50 | p95 | RTF | Process peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| faster-whisper CPU int8 (Oct 17, baseline) | large-v3 | beam 5 | **23.3%** | 8.8% | 9.0 s | 12.2 s | 2.19 | — |
| mlx | large-v3-turbo | greedy | 42.2% | 18.9% | 1.1 s | | 0.33 | 3.2 GB |
| mlx | large-v3 8-bit | greedy | 30.5% | 13.5% | 1.4 s | | 0.34 | 4.0 GB |
| mlx | large-v3 8-bit | beam 2 | 24.4% | 8.6% | 1.6 s | | 0.43 | 4.3 GB |
| **mlx (shipped)** | **large-v3 8-bit** | **beam 3** | **23.6%** | **8.6%** | **1.5 s** | **1.7 s** | **0.37** | **3.4 GB** |
| mlx | large-v3 8-bit | beam 5 | 25.3% | 11.4% | 2.2 s | | 0.54 | 5.6 GB |
| mlx | large-v3 fp16 | beam 3 | 23.9% | 8.7% | 2.6 s | | 0.65 | 6.5 GB |
| mlx | large-v3 fp16 | beam 5 | 25.3% | 10.1% | 3.9 s | | 3.92* | 8.1 GB |

\* swapped heavily during that run. "Process peak" is the benchmark process's peak footprint
before the memory fixes below (except the shipped row, measured after them).

Shipped vs CPU baseline, clip by clip: 42 of 50 transcripts identical after normalisation, 2 better,
4 worse, 2 different with the same error count; 82 vs 81 word errors (one word). Examples of the
worse ones: "ابعتلي" → "بعتلي", "لشرم" → "للشرم".

Findings:

- **Greedy decoding loses the dialect.** mlx-whisper only decodes greedily. On large-v3 that
  rewrote Egyptian into MSA ("إحنا عايزين نعمل" → "نحن نريد أن نقوم بعمل", "عايز أرجّع" →
  "أريد أن أعيد"). `app/stt/mlx_beam.py` ports openai-whisper's beam search to mlx-whisper; with it
  the same clips come back in dialect, as on the CPU.
- **Beam 3 beat beam 5** on this set (and is faster). Beam 2 is ~10% faster for +0.8 pt WER: set
  `ICORE_STT_MLX_BEAM_SIZE=2` if latency matters more.
- **8-bit beat fp16**: same accuracy, faster (less memory to read per token), less RAM.
- **large-v3-turbo stays out**: fast but WER 42%, as in October on the CPU (38%).

## Mixed Egyptian + English: the call sentence

The hub's sample replies (`Calling Ai Agent/voice-samples/`, TTS voices, 1.6–11.5 s) of
"تمام يا كريم، في واحد وعشرين سيشن مفتوحة دلوقتي، والبوكينج واقفة مستنياك على البي آر، تحب أخليها
تكمل؟". CPU = the running server on port 8000 (`/v1/transcribe`, wall time); MLX = the shipped
engine, warm, same files, measured right after.

| Clip | Audio | CPU large-v3 | MLX 8-bit beam 3 |
| --- | --- | --- | --- |
| 1-azure-shakir | 10.2 s | 11.2 s | 2.9 s |
| 2-azure-salma | 11.5 s | 11.1 s | 3.2 s |
| 3-eleven-premade-multilingual | 8.1 s | 9.4 s | 3.0 s |
| 4-eleven-premade-v3 | 8.0 s | 10.8 s | 2.4 s |
| 5-icore-karim-1 | 8.4 s | 11.1 s | 3.0 s |
| 5-icore-karim-2 ("ثواني، بشوف.") | 1.7 s | 5.5 s | 1.3 s |
| 6-icore-karimelsherbiny | 8.0 s | 9.6 s | 2.4 s |
| 7-icore-karimelsherbiny-calm | 9.4 s | 10.7 s | 2.5 s |

MLX times for clips 4, 6, 7 are after the memory fixes (2.37 s, 2.38 s, 2.47 s); the others are from
the run just before them, which had the same text.

Text: identical on 6 of 8 clips; the two differences are single words, one each way
(clip 2 ending "تكونها" vs "تقومها", both wrong; clip 6 "واقفة" vs "وقفة"). Both engines write
"سيشن/ساشن", "البوكينج/البوكينغ", "البي آر" / "الـ PR" the same way. Clip 3 on both:
"تمام يا كريم، فيه 21 سيشن مفتوحة دلوقتي، والبوكينغ واقفة مستنياك على الـ PR، تحب أخليها تكمل؟".

Not covered: Karim's own live speech with these English words (only TTS voices say this sentence;
his real recordings in the 50-clip set have loanwords such as اللوكيشن، الواتساب، الداتابيز،
السيرفر). Record a few call-style sentences with `/collect` to close that gap.

## Where the time goes (8 s clip, beam 3)

Encoder 0.92 s (fixed: Whisper always encodes a 30 s window) + ~61 decoder steps × ~32 ms
(1.96 s) + VAD, filters and beam bookkeeping < 0.2 s. So an 8 s sentence lands at ~2.4 s and a
4 s one at ~1.5 s. Getting an 8 s sentence under 2 s at this accuracy would need fewer decoder
steps per token (beam 2: ~2.2 s) or a smaller model, which lost accuracy here.

## Memory

| | Steady (after a request) | Peak during a request |
| --- | --- | --- |
| faster-whisper large-v3 int8, CPU | 2.57 GB | 3.47 GB |
| mlx large-v3 8-bit, as first written | 5.14 GB | 5.14 GB |
| **mlx large-v3 8-bit, shipped** | **2.18 GB** | **3.18 GB** |

The 8-bit weights are 1.72 GB. MLX kept ~3.1 GB of freed GPU buffers after one request; the engine
now caps that cache at 512 MB and returns it after every request (`mx.set_cache_limit`,
`mx.clear_cache`), with no measurable speed cost. One server still holds one STT model.

## Conditions

All runs on the same Mac with both icore-speech servers running (port 8000: 12 GB footprint,
port 8010: 6.3 GB, each with large-v3 + VoiceTut loaded) and swap at 25–29 GB of 26–32 GB. Times
moved by up to ~25% between runs of the same code (e.g. the shipped config: p50 1.87 s, then
1.53 s). The CPU 50-clip numbers are from October 17 and were not re-run today, to avoid loading a
second large-v3 under this swap; today's CPU times on the call sentence (above) are from the live
server on port 8000.
