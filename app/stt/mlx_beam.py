"""Beam search for mlx-whisper, which only decodes greedily (its DecodingTask raises
NotImplementedError for beam_size). Ported from openai-whisper's BeamSearchDecoder.

Why: on our Egyptian test set, greedy decoding drifted to MSA ("نحن نريد أن نقوم") and lost the
dialect where beam search (faster-whisper's beam_size=5) kept it. See evaluation/stt-apple-gpu.md.

`install()` swaps mlx_whisper.decoding.DecodingTask for a subclass that adds beam search when
DecodingOptions.beam_size is set and behaves exactly as before otherwise. Written against
mlx-whisper 0.4.3 (pinned in pyproject.toml); re-check this file when upgrading it.
"""

from dataclasses import replace

import mlx.core as mx
import numpy as np
from mlx_whisper import decoding
from mlx_whisper.decoding import DecodingResult, DecodingTask, Inference, TokenDecoder, compression_ratio


class BeamInference(Inference):
    """Reorders only the self-attention cache when beams are reordered. The cross-attention cache
    is computed once from one copy of the audio and broadcast to every beam; copying it per step
    (as openai-whisper does) moved ~1 GB per token on large-v3 and made beam search 3x slower."""

    def rearrange_kv_cache(self, source_indices):
        if source_indices == list(range(len(source_indices))):
            return
        index = mx.array(source_indices)
        self.kv_cache = [((k[index], v[index]), cross_kv) for (k, v), cross_kv in self.kv_cache]


class BeamSearchDecoder(TokenDecoder):
    def __init__(self, beam_size: int, eot: int, inference: Inference, patience: float | None = None):
        self.beam_size = beam_size
        self.eot = eot
        self.inference = inference
        self.patience = patience or 1.0
        self.max_candidates = round(beam_size * self.patience)
        self.finished_sequences: list[dict[tuple, float]] | None = None
        if self.max_candidates <= 0:
            raise ValueError(f"Invalid beam size ({beam_size}) or patience ({patience})")

    def reset(self) -> None:
        self.finished_sequences = None

    def update(self, tokens: mx.array, logits: mx.array, sum_logprobs: mx.array):
        if tokens.shape[0] % self.beam_size != 0:
            raise ValueError(f"{tokens.shape}[0] % {self.beam_size} != 0")
        n_audio = tokens.shape[0] // self.beam_size
        if self.finished_sequences is None:
            self.finished_sequences = [{} for _ in range(n_audio)]

        logprobs = np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
        prefixes = np.array(tokens).tolist()
        running = np.array(sum_logprobs).tolist()

        next_tokens, source_indices, next_logprobs, newly_finished = [], [], [], []
        for i in range(n_audio):
            scores, sources, finished = {}, {}, {}
            for j in range(self.beam_size):
                idx = i * self.beam_size + j
                top = np.argpartition(-logprobs[idx], self.beam_size)[: self.beam_size + 1]
                for token in top:
                    sequence = tuple(prefixes[idx] + [int(token)])
                    scores[sequence] = running[idx] + float(logprobs[idx, token])
                    sources[sequence] = idx

            saved = 0
            for sequence in sorted(scores, key=scores.get, reverse=True):
                if sequence[-1] == self.eot:
                    finished[sequence] = scores[sequence]
                else:
                    next_logprobs.append(scores[sequence])
                    next_tokens.append(sequence)
                    source_indices.append(sources[sequence])
                    saved += 1
                    if saved == self.beam_size:
                        break
            newly_finished.append(finished)

        self.inference.rearrange_kv_cache(source_indices)

        for previously, newly in zip(self.finished_sequences, newly_finished):
            for sequence in sorted(newly, key=newly.get, reverse=True):
                if len(previously) >= self.max_candidates:
                    break
                previously[sequence] = newly[sequence]

        completed = all(len(sequences) >= self.max_candidates for sequences in self.finished_sequences)
        # An array like GreedyDecoder's, since the main loop passes it to mx.async_eval.
        return mx.array(next_tokens), mx.array(completed), mx.array(next_logprobs, dtype=mx.float32)

    def finalize(self, preceding_tokens: mx.array, sum_logprobs: mx.array):
        """Returns per-audio lists of token sequences (each ending in EOT) and their log probs."""
        preceding = np.array(preceding_tokens).tolist()
        logprobs = np.array(sum_logprobs)
        for i, sequences in enumerate(self.finished_sequences):
            if len(sequences) < self.beam_size:  # when not enough sequences finished
                for j in np.argsort(logprobs[i])[::-1]:
                    sequences[tuple(preceding[i][j] + [self.eot])] = float(logprobs[i][j])
                    if len(sequences) >= self.beam_size:
                        break
        tokens = [[list(seq) for seq in sequences] for sequences in self.finished_sequences]
        return tokens, [list(sequences.values()) for sequences in self.finished_sequences]


class BeamDecodingTask(DecodingTask):
    def __init__(self, model, options):
        beam_size = options.beam_size
        super().__init__(model, replace(options, beam_size=None))
        self.beam_size = beam_size
        if beam_size:
            self.options = replace(self.options, beam_size=beam_size)
            self.n_group = beam_size
            self.inference = BeamInference(model)
            self.decoder = BeamSearchDecoder(beam_size, self.tokenizer.eot, self.inference, options.patience)

    def run(self, mel: mx.array) -> list[DecodingResult]:
        if not self.beam_size:
            return super().run(mel)

        self.inference.reset()
        self.decoder.reset()
        tokenizer = self.tokenizer
        n_audio = mel.shape[0]

        audio_features = self._get_audio_features(mel)  # encoder forward pass
        tokens = mx.broadcast_to(mx.array(self.initial_tokens), (n_audio, len(self.initial_tokens)))
        languages, _ = self._detect_language(audio_features, tokens)

        if n_audio != 1:  # transcribe() decodes one 30 s window at a time; BeamInference relies on it
            raise NotImplementedError("beam search here decodes one audio window at a time")

        # One token row per beam; the single audio row is broadcast in cross-attention.
        tokens = mx.repeat(tokens, self.n_group, axis=0)
        tokens, sum_logprobs, no_speech_probs = self._main_loop(audio_features, tokens)
        no_speech_probs = np.array(no_speech_probs[:: self.n_group]).tolist()

        candidates, candidate_logprobs = self.decoder.finalize(
            tokens.reshape(n_audio, self.n_group, -1), sum_logprobs.reshape(n_audio, self.n_group)
        )
        candidates = [[t[self.sample_begin : t.index(tokenizer.eot)] for t in group] for group in candidates]
        selected = self.sequence_ranker.rank(candidates, candidate_logprobs)
        tokens = [group[i] for i, group in zip(selected, candidates)]
        texts = [tokenizer.decode(t).strip() for t in tokens]
        logprobs = [group[i] for i, group in zip(selected, candidate_logprobs)]
        avg_logprobs = [lp / (len(t) + 1) for t, lp in zip(tokens, logprobs)]

        return [
            DecodingResult(
                audio_features=features,
                language=language,
                tokens=t,
                text=text,
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
                temperature=self.options.temperature,
                compression_ratio=compression_ratio(text),
            )
            for text, language, t, features, avg_logprob, no_speech_prob in zip(
                texts, languages, tokens, audio_features, avg_logprobs, no_speech_probs
            )
        ]


def install() -> None:
    decoding.DecodingTask = BeamDecodingTask
