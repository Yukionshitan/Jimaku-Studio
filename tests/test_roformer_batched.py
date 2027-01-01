"""M7 unit tests: BS-RoFormer batched chunk forward pass, exact overlap-add parity with B=1, and CUDA OOM backoff."""

from __future__ import annotations

import math
import unittest

import isolated_app_data  # noqa: F401

from app.core.bk_asr.vocal_separator_worker import (
    ROFORMER_BATCH_SIZE,
    run_batched_roformer_chunks,
)


class _FakeTensor:
    """Minimal pure-Python 1D/2D/3D tensor stub to verify batched overlap-add parity without torch in desktop runtime."""

    def __init__(self, data):
        self.data = data
        self.device = "cpu"

    @property
    def shape(self):
        dims = []
        cur = self.data
        while isinstance(cur, list):
            dims.append(len(cur))
            cur = cur[0] if cur else []
        return tuple(dims)

    def to(self, device):
        self.device = device
        return self

    def __getitem__(self, key):
        if isinstance(key, int):
            return _FakeTensor(self.data[key])
        if isinstance(key, slice):
            return _FakeTensor(self.data[key])
        if isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None) and isinstance(key[1], slice):
            return _FakeTensor([row[key[1]] for row in self.data])
        if isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis and isinstance(key[1], slice):
            # Used on 3D counter (1, 2, N)
            out = [[ch[key[1]] for ch in stem] for stem in self.data]
            return _FakeTensor(out)
        raise NotImplementedError(key)

    def __setitem__(self, key, value):
        if isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis and isinstance(key[1], slice):
            start, stop, _ = key[1].indices(len(self.data[0][0]))
            for s_i, stem in enumerate(self.data):
                for c_i, ch in enumerate(stem):
                    for idx, pos in enumerate(range(start, stop)):
                        ch[pos] = value.data[s_i][c_i][idx]
            return
        raise NotImplementedError(key)

    def __iadd__(self, other):
        # Supports counter[..., s:e] += window[:L]
        for stem in self.data:
            for ch in stem:
                for i in range(len(ch)):
                    ch[i] += other.data[i]
        return self


class _FakeTorch:
    class cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def empty_cache():
            return None

    @staticmethod
    def stack(tensors, dim=0):
        assert dim == 0
        return _FakeTensor([t.data for t in tensors])


def _overlap_add(result: _FakeTensor, x: _FakeTensor, window: _FakeTensor, start: int, length: int):
    safe_len = min(length, x.shape[-1], window.shape[0])
    for c_i in range(2):
        for i in range(safe_len):
            result.data[0][c_i][start + i] += x.data[0][c_i][i] * window.data[i]
    return result


class RoformerBatchedUnitTests(unittest.TestCase):
    def test_worker_metrics_ignore_noise_and_only_report_known_measurements(self):
        from types import SimpleNamespace
        from app.core.bk_asr.vocal_separator import _worker_metrics, STATS_PREFIX
        prefix = b"log\r\n" + STATS_PREFIX.encode()
        result = SimpleNamespace(stderr=prefix + b'{"oom_backoffs":1,"effective_batch_size":2,"seconds":99}\r\nnext')
        self.assertEqual(_worker_metrics(result), {"oom_backoffs": 1, "effective_batch_size": 2})
        result.stderr = prefix + b"{"
        self.assertFalse(_worker_metrics(result))
        self.assertFalse(_worker_metrics(None))

    def test_batched_roformer_matches_single_chunk_numerically_and_backs_off_on_oom(self):
        n_samples = 40
        chunk_size = 12
        step = 6
        starts = [0, 6, 12, 18, 24, 28]
        mix_data = [
            [math.sin(0.3 * i) for i in range(n_samples)],
            [math.cos(0.2 * i) for i in range(n_samples)],
        ]
        win_data = [0.54 - 0.46 * math.cos(2.0 * math.pi * i / (chunk_size - 1)) for i in range(chunk_size)]

        def linear_model(batch: _FakeTensor) -> _FakeTensor:
            # Deterministic stem transform: scale ch0 by 0.8 and ch1 by 0.6.
            out = []
            for item in batch.data:
                out.append([[0.8 * v for v in item[0]], [0.6 * v for v in item[1]]])
            # Wrap stem axis (num_stems=1) per batch item -> (B, 1, 2, chunk_size)
            return _FakeTensor([[stem] for stem in out])

        def run_with(bs: int, *, fail_bs_gt: int | None = None):
            seen_bs: list[int] = []

            def guarded_model(batch: _FakeTensor) -> _FakeTensor:
                cur_bs = batch.shape[0]
                seen_bs.append(cur_bs)
                if fail_bs_gt is not None and cur_bs > fail_bs_gt:
                    raise RuntimeError("CUDA out of memory")
                return linear_model(batch)

            res = _FakeTensor([[[0.0] * n_samples, [0.0] * n_samples]])
            cnt = _FakeTensor([[[0.0] * n_samples, [0.0] * n_samples]])
            final_bs = run_batched_roformer_chunks(
                guarded_model,
                _FakeTensor(mix_data),
                starts,
                chunk_size,
                _FakeTensor(win_data),
                res,
                cnt,
                device="cpu",
                accumulation_device="cpu",
                overlap_add_fn=_overlap_add,
                batch_size=bs,
                torch_module=_FakeTorch,
            )
            norm = [
                [res.data[0][c][i] / max(1e-10, cnt.data[0][c][i]) for i in range(n_samples)]
                for c in range(2)
            ]
            return norm, final_bs, seen_bs

        ref, bs1, calls1 = run_with(1)
        batched_default, bs_def, calls_def = run_with(ROFORMER_BATCH_SIZE)
        batched, bs4, calls4 = run_with(4)
        oom_res, bs_oom, calls_oom = run_with(4, fail_bs_gt=2)

        self.assertEqual(bs1, 1)
        self.assertEqual(len(calls1), len(starts))
        self.assertEqual(bs_def, ROFORMER_BATCH_SIZE)
        self.assertEqual(len(calls_def), math.ceil(len(starts) / ROFORMER_BATCH_SIZE))
        self.assertEqual(bs4, 4)
        self.assertEqual(calls4, [4, 2])
        self.assertEqual(bs_oom, 2)
        self.assertEqual(calls_oom, [4, 2, 2, 2])

        for c in range(2):
            for i in range(n_samples):
                self.assertAlmostEqual(batched_default[c][i], ref[c][i], places=10)
                self.assertAlmostEqual(batched[c][i], ref[c][i], places=10)
                self.assertAlmostEqual(oom_res[c][i], ref[c][i], places=10)


if __name__ == "__main__":
    unittest.main()
