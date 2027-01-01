from typing import Optional

from app.core.bk_asr.bcut import BcutASR
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.jianying import JianYingASR
from app.core.bk_asr.moss_asr import MossASR
from app.core.bk_asr.whisper_api import WhisperAPI
from app.core.bk_asr.whisper_cpp import WhisperCppASR
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.segmentation_router import (
    is_dp_segmented_track,
    normalize_segmentation_backend,
)
from app.core.entities import TranscribeConfig, TranscribeModelEnum


def transcribe(audio_path: str, config: TranscribeConfig, callback=None, source_name="", *, prepared_dialogue=False) -> ASRData:
    """
    使用指定的转录配置对音频文件进行转录

    Args:
        audio_path: 音频文件路径
        config: 转录配置
        callback: 进度回调函数,接收两个参数(progress: int, message: str)

    Returns:
        ASRData: 转录结果数据
    """
    if callback is None:
        callback = lambda x, y: None

    # 获取ASR模型类
    ASR_MODELS = {
        TranscribeModelEnum.JIANYING: JianYingASR,
        TranscribeModelEnum.BIJIAN: BcutASR,
        TranscribeModelEnum.WHISPER_CPP: WhisperCppASR,
        TranscribeModelEnum.WHISPER_API: WhisperAPI,
        TranscribeModelEnum.FASTER_WHISPER: FasterWhisperASR,
        TranscribeModelEnum.MOSS_ASR: MossASR,
    }

    asr_class = ASR_MODELS.get(config.transcribe_model)
    if not asr_class:
        raise ValueError(f"无效的转录模型: {config.transcribe_model}")

    # 构建ASR参数
    asr_args = {
        "use_cache": config.use_asr_cache,
        "need_word_time_stamp": config.need_word_time_stamp,
    }

    # 根据不同模型添加特定参数
    if config.transcribe_model == TranscribeModelEnum.WHISPER_CPP:
        asr_args.update(
            {
                "language": config.transcribe_language,
                "whisper_model": config.whisper_model,
            }
        )
    elif config.transcribe_model == TranscribeModelEnum.WHISPER_API:
        asr_args.update(
            {
                "language": config.transcribe_language,
                "whisper_model": config.whisper_api_model,
                "api_key": config.whisper_api_key,
                "base_url": config.whisper_api_base,
                "prompt": config.whisper_api_prompt,
            }
        )
    elif config.transcribe_model == TranscribeModelEnum.FASTER_WHISPER:
        asr_args.update(
            {
                "faster_whisper_program": config.faster_whisper_program,
                "language": config.transcribe_language,
                "whisper_model": config.faster_whisper_model,
                "model_dir": config.faster_whisper_model_dir,
                "device": config.faster_whisper_device,
                "vad_filter": config.faster_whisper_vad_filter,
                "vad_threshold": config.faster_whisper_vad_threshold,
                "vad_method": config.faster_whisper_vad_method,
                "ff_mdx_kim2": config.faster_whisper_ff_mdx_kim2 and not prepared_dialogue,
                "ff_speechnorm": config.faster_whisper_ff_speechnorm,
                "one_word": config.faster_whisper_one_word,
                "prompt": config.faster_whisper_prompt,
                "hallucination_filter": config.hallucination_filter,
                "source_name": source_name,
                "split_after_transcription": getattr(config, "split_after_transcription", False),
                "segmentation_backend": normalize_segmentation_backend(
                    getattr(config, "segmentation_backend", "legacy")
                ),
            }
        )
        decode_mode = getattr(config, "faster_whisper_decode_mode", "sequential")
        if decode_mode and decode_mode != "sequential":
            asr_args["decode_mode"] = decode_mode
            asr_args["batch_size"] = getattr(config, "faster_whisper_batch_size", 8)
        if getattr(config, "faster_whisper_recover_weak_speech", False):
            asr_args["recover_weak_speech"] = True
        if getattr(config, "faster_whisper_persistent_worker", False):
            asr_args["persistent_worker"] = True
        if prepared_dialogue:
            asr_args["prepared_dialogue"] = True
    elif config.transcribe_model == TranscribeModelEnum.MOSS_ASR:
        asr_args.update(
            {
                "language": config.transcribe_language or "ja",
                "model_dir": getattr(config, "moss_model_dir", ""),
                "compile_mode": getattr(config, "moss_compile_mode", "eager"),
                "aligner_dir": getattr(config, "moss_aligner_dir", ""),
                "prompt": getattr(config, "faster_whisper_prompt", "") or "",
                "persistent_worker": bool(getattr(config, "moss_persistent_worker", False)),
                "segmentation_backend": normalize_segmentation_backend(
                    getattr(config, "segmentation_backend", "legacy")
                ),
            }
        )

    # 创建ASR实例并运行
    asr = asr_class(audio_path, **asr_args)
    asr.segmentation_backend = normalize_segmentation_backend(
        getattr(config, "segmentation_backend", "legacy")
    )

    if config.transcribe_model == TranscribeModelEnum.MOSS_ASR and getattr(config, "moss_auto_fallback", False):
        from dataclasses import replace
        from app.core.utils.cancellation import check_cancelled, TaskCancelled
        from app.core.utils.logger import setup_logger

        try:
            asr_data = asr.run(callback=callback)
            if not asr_data.segments:
                raise RuntimeError("MOSS 未返回有效字幕")
        except TaskCancelled:
            raise
        except Exception as exc:
            check_cancelled()
            setup_logger("transcribe").warning("MOSS 自动识别失败，改用 Whisper large-v3：%s", exc)
            callback(0, "MOSS 不可用，已回退到 Whisper large-v3 批量识别")
            fallback = replace(config, transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
                               faster_whisper_model="large-v3", faster_whisper_decode_mode="batched",
                               faster_whisper_ff_mdx_kim2=False, faster_whisper_batch_size=8)
            return transcribe(audio_path, fallback, callback, source_name, prepared_dialogue=prepared_dialogue)
    else:
        asr_data = asr.run(callback=callback)

    # 优化字幕显示时间 #161（DP 实验后端已给出标定边界，不额外改写显示起止）
    if not config.need_word_time_stamp and not is_dp_segmented_track(
        getattr(asr_data, "evidence_track", None)
    ):
        asr_data.optimize_timing()

    return asr_data


if __name__ == "__main__":
    # 示例用法
    from app.core.entities import WhisperModelEnum

    # 创建配置
    config = TranscribeConfig(
        transcribe_model=TranscribeModelEnum.WHISPER_CPP,
        transcribe_language="zh",
        whisper_model=WhisperModelEnum.MEDIUM,
        use_asr_cache=True,
    )

    # 转录音频
    audio_file = "test.wav"

    def progress_callback(progress: int, message: str):
        print(f"Progress: {progress}%, Message: {message}")

    result = transcribe(audio_file, config, callback=progress_callback)
    print(result)
