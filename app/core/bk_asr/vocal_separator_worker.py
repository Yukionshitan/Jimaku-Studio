"""Offline BS-RoFormer entry point executed by the independent GPU Python."""

import ctypes
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

MODEL_FILENAME = "model_bs_roformer_ep_368_sdr_12.9628.ckpt"
MODEL_CONFIG = "model_bs_roformer_ep_368_sdr_12.9628.yaml"
MDXC_OVERLAP = 2
ROFORMER_BATCH_SIZE = 2
CHUNK_DURATION_SECONDS = 600
STATS_PREFIX = "jimaku_roformer_stats="
_CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC = 0x04


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc or "").lower()
    return any(
        token in msg
        for token in (
            "out of memory",
            "cublas_status_alloc_failed",
            "cuda_error_memory_allocation",
        )
    )


def _resolve_roformer_batch_size(default: int = ROFORMER_BATCH_SIZE) -> int:
    raw = os.environ.get("JIMAKU_ROFORMER_BATCH_SIZE")
    if raw is None or not str(raw).strip():
        return max(1, int(default))
    try:
        return max(1, min(8, int(raw)))
    except ValueError:
        return max(1, int(default))


def run_batched_roformer_chunks(
    model_fn,
    mix,
    chunk_starts: list[int],
    chunk_size: int,
    window,
    result,
    counter,
    *,
    device,
    accumulation_device,
    overlap_add_fn,
    batch_size: int = ROFORMER_BATCH_SIZE,
    torch_module=None,
) -> int:
    """Execute RoFormer chunk inference in batches `(B, 2, chunk_size)` with automatic OOM backoff.

    Preserves exact Hamming overlap-add weights, chunk boundaries, and sample alignment.
    Returns the final effective batch size used (may be reduced on CUDA OOM down to 1).
    """
    if torch_module is None:
        import torch as torch_module

    effective_bs = max(1, int(batch_size))
    idx = 0
    total = len(chunk_starts)

    while idx < total:
        # Only group chunks that share exact length == chunk_size; short tail tracks run alone.
        batch_starts: list[int] = []
        batch_parts = []
        batch_lengths: list[int] = []
        while idx + len(batch_starts) < total and len(batch_starts) < effective_bs:
            s = chunk_starts[idx + len(batch_starts)]
            part = mix[:, s : s + chunk_size]
            length = int(part.shape[-1])
            if batch_parts and length != batch_lengths[0]:
                break
            batch_starts.append(s)
            batch_parts.append(part)
            batch_lengths.append(length)
            if length < chunk_size:
                break

        stacked = outputs = None
        try:
            stacked = torch_module.stack(batch_parts, dim=0).to(device)
            outputs = model_fn(stacked)
            if outputs.device != accumulation_device:
                outputs = outputs.to(accumulation_device)
        except RuntimeError as exc:
            if effective_bs <= 1 or not _is_cuda_oom(exc):
                raise
            effective_bs = max(1, effective_bs // 2)
            stacked = outputs = None
        # Release the failed forward's traceback and tensors before clearing the allocator.
        if outputs is None:
            if getattr(torch_module, "cuda", None) is not None and torch_module.cuda.is_available():
                torch_module.cuda.empty_cache()
            continue

        for b_i, (s, length) in enumerate(zip(batch_starts, batch_lengths)):
            x = outputs[b_i]
            result = overlap_add_fn(result, x, window, s, length)
            safe_len = min(length, int(x.shape[-1]), int(window.shape[0]))
            if safe_len > 0:
                counter[..., s : s + safe_len] += window[:safe_len]
        idx += len(batch_starts)
        del stacked, outputs, x

    return effective_bs


def install_batched_roformer_demix(separator, *, batch_size: int = ROFORMER_BATCH_SIZE) -> bool:
    """Patch `separator.model_instance.demix` for RoFormer models to batch `(B, 2, chunk_size)` forward passes."""
    arch = getattr(separator, "model_instance", None)
    if arch is None or not getattr(arch, "is_roformer", False):
        return False
    if int(batch_size) <= 1:
        return False

    orig_demix = arch.demix
    target_bs = max(1, int(batch_size))
    stats = arch.jimaku_stats = dict(requested_batch_size=target_bs, effective_batch_size=target_bs,
                                     oom_backoffs=0, blocks=0, windows=0)
    window_cache = {}
    upload_blocks = True

    def _batched_demix(mix, override_model_segment_size=None):
        nonlocal target_bs, upload_blocks
        import scipy.signal as signal
        import torch

        if getattr(arch, "pitch_shift", 0) != 0:
            return orig_demix(mix, override_model_segment_size=override_model_segment_size)

        orig_mix = mix
        if override_model_segment_size is None:
            override_model_segment_size = arch.override_model_segment_size

        # Read-only CPU view. The model sees only separately stacked input batches.
        if any(stride < 0 for stride in mix.strides):
            mix = mix.copy()
        mix_tensor = torch.as_tensor(mix, dtype=torch.float32)
        mdx_segment_size = (
            arch.segment_size
            if override_model_segment_size
            else arch.model_data_cfgdict.inference.dim_t
        )
        num_stems = (
            1
            if arch.model_data_cfgdict.training.target_instrument
            else len(arch.model_data_cfgdict.training.instruments)
        )
        stft_hop_len = getattr(arch.model_data_cfgdict.model, "stft_hop_length", None)
        if stft_hop_len is None:
            stft_hop_len = arch.model_data_cfgdict.audio.hop_length
        chunk_size = int(stft_hop_len) * (int(mdx_segment_size) - 1)
        step = chunk_size // arch.overlap
        if step <= 0:
            raise ValueError(f"MDXC overlap ({arch.overlap}) must not exceed chunk size ({chunk_size})")

        device = next(arch.model_run.parameters()).device
        req_shape = (num_stems,) + tuple(mix_tensor.shape)
        accumulation_device = device if device.type == "cuda" else torch.device("cpu")
        window_key = (chunk_size, accumulation_device)
        if window_key not in window_cache:
            window_cache.clear()
            window_cache[window_key] = torch.tensor(
                signal.windows.hamming(chunk_size), dtype=torch.float32, device=accumulation_device,
            )
        window = window_cache[window_key]
        chunk_starts = arch._roformer_chunk_starts(mix_tensor.shape[1], chunk_size, step)

        is_native_fp16 = bool(getattr(arch, "is_native_fp16", False))
        use_autocast = not is_native_fp16 and getattr(arch, "use_autocast", True) and device.type == "cuda"

        def _forward_batch(batch_tensor):
            if is_native_fp16:
                return arch.model_run(batch_tensor.half()).float()
            if use_autocast:
                return arch.model_run(batch_tensor).float()
            return arch.model_run(batch_tensor)

        if use_autocast:
            autocast_dtype = (
                torch.bfloat16
                if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            precision = torch.amp.autocast("cuda", dtype=autocast_dtype)
        else:
            precision = nullcontext()
        with torch.inference_mode(), precision:
            result = torch.zeros(req_shape, dtype=torch.float32, device=accumulation_device)
            # Overlap weights are identical across stems and channels. Reuse the saved
            # memory to upload a block once, avoiding duplicate transfers in overlapping windows.
            counter = torch.zeros(mix_tensor.shape[1], dtype=torch.float32, device=accumulation_device)
            if upload_blocks and device.type == "cuda" and len(arch.model_data_cfgdict.training.instruments) > 1:
                try:
                    mix_tensor = mix_tensor.to(device)
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    # The CPU input is still intact. No window has been added yet.
                    # Keep the same model, precision, cuts and overlap weights.
                    upload_blocks = False
                    stats["block_upload_fallback"] = True
                if not upload_blocks:
                    torch.cuda.empty_cache()
            effective_bs = run_batched_roformer_chunks(
                _forward_batch,
                mix_tensor,
                chunk_starts,
                chunk_size,
                window,
                result,
                counter,
                device=device,
                accumulation_device=accumulation_device,
                overlap_add_fn=arch.overlap_add,
                batch_size=target_bs,
                torch_module=torch,
            )
            while target_bs > effective_bs:
                target_bs = max(1, target_bs // 2)
                stats["oom_backoffs"] += 1
            stats["effective_batch_size"] = target_bs
            stats["blocks"] += 1
            stats["windows"] += len(chunk_starts)
            counter.clamp_(min=1e-10)
            result.div_(counter)
            inferenced_outputs = result
            del counter

        if num_stems > 1:
            sources = {
                key: value
                for key, value in zip(
                    arch.model_data_cfgdict.training.instruments,
                    inferenced_outputs.cpu().detach().numpy(),
                )
            }
            del inferenced_outputs
            return sources

        sources = {
            k: v.cpu().detach().numpy()
            for k, v in zip([arch.model_data_cfgdict.training.target_instrument], inferenced_outputs)
        }
        inferenced_output = sources[arch.model_data_cfgdict.training.target_instrument]
        del inferenced_outputs
        if arch.is_primary_stem_main_target:
            if inferenced_output.shape[1] != orig_mix.shape[1]:
                from audio_separator.separator.uvr_lib_v5 import spec_utils

                inferenced_output = spec_utils.match_array_shapes(inferenced_output, orig_mix)
            return {
                arch.primary_stem_name: inferenced_output,
                arch.secondary_stem_name: orig_mix - inferenced_output,
            }
        return inferenced_output

    arch.demix = _batched_demix
    return True


def enable_cuda_blocking_sync() -> int | None:
    """Use blocking CUDA host sync before context init to avoid single-core spin-wait."""
    torch_lib = Path(sys.executable).resolve().parent / "Lib" / "site-packages" / "torch" / "lib"
    if not torch_lib.is_dir():
        return None
    for dll in sorted(torch_lib.glob("cudart64_*.dll")):
        try:
            cudart = ctypes.CDLL(str(dll))
            return int(cudart.cudaSetDeviceFlags(_CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC))
        except (OSError, AttributeError):
            continue
    return None


def configure_worker_torch_threads(torch_module, *, default_threads: int = 2) -> None:
    """Limit PyTorch CPU pools in GPU workers to prevent OpenMP multi-core spin-wait."""
    raw = os.environ.get("OMP_NUM_THREADS")
    try:
        threads = max(1, int(raw)) if raw else default_threads
    except ValueError:
        threads = default_threads
    torch_module.set_num_threads(threads)
    try:
        torch_module.set_num_interop_threads(1)
    except RuntimeError:
        pass


def ensure_offline_index(model_dir: Path) -> None:
    index = model_dir / "download_checks.json"
    if index.is_file():
        return
    catalog = dict.fromkeys((
        "vr_download_list", "mdx_download_list", "mdx_download_vip_list",
        "demucs_download_list", "mdx23c_download_list", "mdx23c_download_vip_list",
    ), {})
    catalog["roformer_download_list"] = {"jimaku-studio BS-RoFormer": {MODEL_FILENAME: MODEL_CONFIG}}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=model_dir, delete=False) as staged:
        temp_path = Path(staged.name)
        try:
            json.dump(catalog, staged)
        except BaseException:
            staged.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        temp_path.replace(index)
    finally:
        temp_path.unlink(missing_ok=True)


def _build_offline_separator(model_dir: Path, output_dir: Path):
    enable_cuda_blocking_sync()
    import torch
    configure_worker_torch_threads(torch)
    from audio_separator.separator import Separator

    class OfflineSeparator(Separator):
        def download_file_if_not_exists(self, url, output_path, verify_checksum=False):
            if not Path(output_path).is_file():
                raise FileNotFoundError(output_path)

        def download_file_from_first_available(self, urls, output_path):
            self.download_file_if_not_exists(None, output_path)

    if not torch.cuda.is_available():
        raise RuntimeError("BS-RoFormer requires CUDA")
    for name in (MODEL_FILENAME, MODEL_CONFIG):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    ensure_offline_index(model_dir)
    separator = OfflineSeparator(
        model_file_dir=str(model_dir), output_dir=str(output_dir),
        output_format="WAV", output_single_stem="Vocals", use_autocast=True,
        use_soundfile=True,
        chunk_duration=CHUNK_DURATION_SECONDS,
        mdxc_params={
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": None,
            "overlap": MDXC_OVERLAP,
            "pitch_shift": 0,
        },
    )
    separator.load_model(model_filename=MODEL_FILENAME)
    install_batched_roformer_demix(separator, batch_size=_resolve_roformer_batch_size())
    return separator


def separate(model_dir: Path, original: Path, destination: Path) -> None:
    start = perf_counter()
    separator = _build_offline_separator(model_dir, destination.parent)
    loaded = perf_counter()
    separator.separate(str(original), custom_output_names={"Vocals": destination.stem})
    if not destination.is_file():
        raise RuntimeError(f"BS-RoFormer produced no vocal track: {destination.name}")
    stats = getattr(separator.model_instance, "jimaku_stats", None)
    if stats:
        stats.update(load_seconds=round(loaded - start, 3), separation_seconds=round(perf_counter() - loaded, 3))
        print("\n" + STATS_PREFIX + json.dumps(stats), file=sys.stderr, flush=True)


def separate_clips_manifest(model_dir: Path, manifest_path: Path) -> None:
    """Load BS-RoFormer once and separate multiple short suspect clips listed in JSON."""
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not entries:
        return
    first_out = Path(entries[0]["output"])
    separator = _build_offline_separator(model_dir, first_out.parent)
    for item in entries:
        src = Path(item["input"])
        dst = Path(item["output"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        separator.output_dir = str(dst.parent)
        if getattr(separator, "model_instance", None) is not None:
            separator.model_instance.output_dir = str(dst.parent)
        separator.separate(str(src), custom_output_names={"Vocals": dst.stem})
        if not dst.is_file():
            raise RuntimeError(f"BS-RoFormer produced no vocal clip: {dst.name}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[2] == "--clips-manifest":
        separate_clips_manifest(Path(sys.argv[1]), Path(sys.argv[3]))
    else:
        separate(*(Path(arg) for arg in sys.argv[1:]))
