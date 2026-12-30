"""Google and DeepLX machine translation backends."""
from typing import Callable, Dict, Iterable, Optional, Any, Sequence
import os
import requests
import re
import html
from app.core.entities import LANGUAGES
from app.core.subtitle_processor.errors import RowFailure
from app.core.subtitle_processor.term_rules import (
    compute_batch_rules_version,
    mask_texts_for_dnt,
    verify_and_unmask_text,
)

from .base import BaseTranslator, TranslatorType, logger


def _target_code(language, service, simplified, traditional, aliases=None):
    language = getattr(language, "value", language)
    codes = {**LANGUAGES, "简体中文": simplified, "繁体中文": traditional}
    code = codes.get(language, language)
    aliases = {"zh": simplified, "zh-CN": simplified, "zh-Hans": simplified,
               "zh-TW": traditional, "zh-Hant": traditional, **(aliases or {})}
    code = aliases.get(code, code)
    if code not in codes.values() and code not in aliases.values():
        raise ValueError(f"{service} 无法识别目标语言：{language}")
    return code


class GoogleTranslator(BaseTranslator):
    """谷歌翻译器"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 20,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        do_not_translate_rules: Optional[Sequence[Any]] = None,
    ):
        self.target_code = _target_code(target_language, "Google", "zh-CN", "zh-TW", {"jw": "jv"})
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
            skip_keys=skip_keys,
            skip_failed=skip_failed,
            use_cache=use_cache,
            do_not_translate_rules=do_not_translate_rules,
        )
        self.session = requests.Session()
        self.endpoint = "https://translate.google.com/m"
        self.headers = {
            "User-Agent": "Mozilla/4.0 (compatible;MSIE 6.0;Windows NT 5.1;SV1;.NET CLR 1.1.4322;.NET CLR 2.0.50727;.NET CLR 3.0.04506.30)"
        }

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        result = {}
        target_lang = self.target_code

        for idx, text in subtitle_chunk.items():
            try:
                line_mask = mask_texts_for_dnt({str(idx): text}, self.do_not_translate_rules)
                send_text = line_mask.masked_texts[str(idx)] if line_mask.has_protections else text
                lookup_text = send_text[:5000]  # google translate max length (read/write use identical key)
                cache_params: Dict[str, Any] = {"target_language": target_lang}
                if line_mask.has_protections:
                    cache_params["dnt_version"] = compute_batch_rules_version(
                        mask_result=line_mask, row_order=[str(idx)]
                    )
                cache_result = (
                    self.cache_manager.get_translation(
                        lookup_text, TranslatorType.GOOGLE.value, **cache_params
                    )
                    if self.use_cache
                    else None
                )

                if cache_result:
                    result[idx] = cache_result
                    logger.info(f"使用缓存的Google翻译结果：{idx}")
                    continue

                attempts = 2 if line_mask.has_protections else 1
                last_dnt_reason = ""
                translated_text = None
                for _attempt in range(attempts):
                    response = self.session.get(
                        self.endpoint,
                        params={"tl": target_lang, "sl": "auto", "q": lookup_text},
                        headers=self.headers,
                        timeout=self.timeout,
                    )
                    response.raise_for_status()
                    re_result = re.findall(
                        r'(?s)class="(?:t0|result-container)">(.*?)<', response.text
                    )
                    if not re_result:
                        translated_text = "ERROR"
                        logger.warning(f"无法从Google翻译响应中提取翻译结果: {idx}")
                        break
                    candidate = html.unescape(re_result[0])
                    if line_mask.has_protections:
                        unmasked = verify_and_unmask_text(
                            candidate, row_key=str(idx), mask_result=line_mask, allow_soft_match=True
                        )
                        if not unmasked.ok:
                            last_dnt_reason = unmasked.reason
                            logger.warning("Google 翻译行 %s 禁翻校验失败：%s", idx, unmasked.reason)
                            continue
                        candidate = unmasked.text
                    translated_text = candidate
                    break

                if translated_text is None:
                    result[idx] = RowFailure(
                        row_key=idx,
                        stage="translate",
                        original_text=text,
                        reason=f"Google 翻译禁翻占位符校验未通过：{last_dnt_reason}",
                    )
                elif translated_text == "ERROR":
                    result[idx] = "ERROR"
                else:
                    if self.use_cache:
                        self.cache_manager.set_translation(
                            lookup_text,
                            translated_text,
                            TranslatorType.GOOGLE.value,
                            **cache_params,
                        )
                    result[idx] = translated_text
            except Exception as e:
                result[idx] = RowFailure(row_key=idx, stage="translate", original_text=text,
                                         reason=f"Google 翻译到 {target_lang} 失败：{e}")
        return result


class DeepLXTranslator(BaseTranslator):
    """DeepLX翻译器"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 20,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        endpoint: Optional[str] = None,
        do_not_translate_rules: Optional[Sequence[Any]] = None,
    ):
        self.target_code = _target_code(target_language, "DeepLX", "zh", "zh-Hant", {"no": "nb", "jw": "jv"})
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
            skip_keys=skip_keys,
            skip_failed=skip_failed,
            use_cache=use_cache,
            do_not_translate_rules=do_not_translate_rules,
        )
        self.session = requests.Session()
        resolved_endpoint = (endpoint or os.getenv("DEEPLX_ENDPOINT") or "").strip()
        if not resolved_endpoint:
            raise ValueError("未配置 DeepLx 后端地址，请在设置中填写自建 DeepLx 接口地址")
        self.endpoint = resolved_endpoint

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        result = {}
        target_lang = self.target_code

        for idx, text in subtitle_chunk.items():
            try:
                line_mask = mask_texts_for_dnt({str(idx): text}, self.do_not_translate_rules)
                send_text = line_mask.masked_texts[str(idx)] if line_mask.has_protections else text
                cache_params: Dict[str, Any] = {
                    "target_language": target_lang,
                    "endpoint": self.endpoint,
                }
                if line_mask.has_protections:
                    cache_params["dnt_version"] = compute_batch_rules_version(
                        mask_result=line_mask, row_order=[str(idx)]
                    )
                cache_result = (
                    self.cache_manager.get_translation(
                        send_text, TranslatorType.DEEPLX.value, **cache_params
                    )
                    if self.use_cache
                    else None
                )

                if cache_result:
                    result[idx] = cache_result
                    logger.info(f"使用缓存的DeepLX翻译结果：{idx}")
                    continue

                attempts = 2 if line_mask.has_protections else 1
                last_dnt_reason = ""
                translated_text = None
                for _attempt in range(attempts):
                    response = self.session.post(
                        self.endpoint,
                        json={
                            "text": send_text,
                            "source_lang": "auto",
                            "target_lang": target_lang,
                        },
                        timeout=self.timeout,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    if payload.get("code", 200) != 200 or not isinstance(payload.get("data"), str):
                        raise ValueError(payload.get("message") or "DeepLX 返回无效译文")
                    candidate = payload["data"]
                    if line_mask.has_protections:
                        unmasked = verify_and_unmask_text(
                            candidate, row_key=str(idx), mask_result=line_mask, allow_soft_match=True
                        )
                        if not unmasked.ok:
                            last_dnt_reason = unmasked.reason
                            logger.warning("DeepLX 翻译行 %s 禁翻校验失败：%s", idx, unmasked.reason)
                            continue
                        candidate = unmasked.text
                    translated_text = candidate
                    break

                if translated_text is None:
                    result[idx] = RowFailure(
                        row_key=idx,
                        stage="translate",
                        original_text=text,
                        reason=f"DeepLX 翻译禁翻占位符校验未通过：{last_dnt_reason}",
                    )
                else:
                    if self.use_cache:
                        self.cache_manager.set_translation(
                            send_text, translated_text, TranslatorType.DEEPLX.value, **cache_params
                        )
                    result[idx] = translated_text
            except Exception as e:
                result[idx] = RowFailure(row_key=idx, stage="translate", original_text=text,
                                         reason=f"DeepLX 翻译到 {target_lang} 失败：{e}")
        return result
