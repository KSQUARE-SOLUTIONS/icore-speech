import pytest

mx = pytest.importorskip("mlx.core")  # Apple Silicon with `uv sync --extra mlx` only
pytest.importorskip("mlx_whisper")

from app.stt.mlx_beam import BeamSearchDecoder  # noqa: E402

EOT = 9


class RecordingInference:
    def __init__(self):
        self.source_indices = []

    def rearrange_kv_cache(self, source_indices):
        self.source_indices.append(source_indices)


def logits_for(rows):
    """rows: one {token: probability} per beam; other tokens get almost nothing."""
    import numpy as np

    out = np.full((len(rows), 10), -1e9, dtype=np.float32)
    for i, row in enumerate(rows):
        for token, p in row.items():
            out[i, token] = np.log(p)
    return mx.array(out)


def test_keeps_the_best_continuations_and_moves_the_cache_with_them():
    inference = RecordingInference()
    decoder = BeamSearchDecoder(beam_size=2, eot=EOT, inference=inference)
    tokens = mx.array([[1], [2]])
    # Beam 0 (prefix 1) is sure of token 3; beam 1 (prefix 2) slightly prefers 4 over 5.
    logits = logits_for([{3: 0.99, 4: 0.01}, {4: 0.6, 5: 0.4}])
    new_tokens, completed, sum_logprobs = decoder.update(tokens, logits, mx.zeros(2))

    assert new_tokens.tolist() == [[1, 3], [2, 4]]
    assert inference.source_indices == [[0, 1]]
    assert not completed.item()
    assert sum_logprobs[0].item() > sum_logprobs[1].item()


def test_a_beam_that_ends_is_set_aside_and_the_search_completes():
    inference = RecordingInference()
    decoder = BeamSearchDecoder(beam_size=2, eot=EOT, inference=inference)
    tokens = mx.array([[1, 3], [2, 4]])
    logits = logits_for([{EOT: 0.9, 6: 0.1}, {EOT: 0.8, 7: 0.2}])
    _, completed, _ = decoder.update(tokens, logits, mx.zeros(2))
    assert completed.item()  # two finished sequences = beam_size

    groups, logprobs = decoder.finalize(mx.array([[[1, 3], [2, 4]]]), mx.zeros((1, 2)))
    assert sorted(groups[0]) == [[1, 3, EOT], [2, 4, EOT]]
    assert len(logprobs[0]) == 2
