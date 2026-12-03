"""Bing 翻译器（Microsoft Edge 免费翻译接口）"""

import html
from typing import Callable, List, Optional

import requests

from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.translate.base import BaseTranslator, logger
from videocaptioner.core.translate.types import TargetLanguage, get_language_code
from videocaptioner.core.utils.cache import generate_cache_key

# 旧的 edge.microsoft.com/translate/auth + api-edge.cognitive.microsofttranslator.com
# 流程已于 2026-07 被微软下线（auth 返回 404）。新接口无需鉴权，请求体为纯字符串数组。
TRANSLATE_ENDPOINT = "https://edge.microsoft.com/translate/translatetext"
MAX_TEXT_LENGTH = 5000


class BingTranslator(BaseTranslator):
    """必应翻译器"""

    def __init__(
        self,
        thread_num: int,
        batch_num: int,
        target_language: TargetLanguage,
        update_callback: Optional[Callable],
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            update_callback=update_callback,
        )
        self.timeout = 20
        self.session = requests.Session()
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
        }

    def _translate_chunk(
        self, subtitle_chunk: List[SubtitleProcessData]
    ) -> List[SubtitleProcessData]:
        """翻译字幕块"""
        if not subtitle_chunk:
            return subtitle_chunk

        target_lang = get_language_code(self.target_language, "bing")
        # 接口会对文本做 HTML 标签对齐，裸露的 < > 会被当成标签破坏，需转义后再还原
        texts = [
            html.escape(data.original_text[:MAX_TEXT_LENGTH], quote=False)
            for data in subtitle_chunk
        ]

        response = self.session.post(
            TRANSLATE_ENDPOINT,
            params={"from": "", "to": target_lang, "isEnterpriseClient": "false"},
            headers=self.headers,
            json=texts,
            timeout=self.timeout,
        )
        if not response.ok:
            raise RuntimeError(
                f"Bing translation failed: HTTP {response.status_code} {response.text[:200]}"
            )

        translations = response.json()
        if not isinstance(translations, list) or len(translations) != len(texts):
            raise RuntimeError(
                f"Bing translation returned unexpected response: expected {len(texts)} "
                f"results, got {len(translations) if isinstance(translations, list) else type(translations).__name__}"
            )

        for data, item in zip(subtitle_chunk, translations):
            try:
                text = item["translations"][0]["text"]
            except (KeyError, IndexError, TypeError) as e:
                raise RuntimeError(f"Bing translation missing result for line {data.index}") from e
            data.translated_text = html.unescape(text)

        logger.debug(f"Bing translated {len(subtitle_chunk)} lines")
        return subtitle_chunk

    def _get_cache_key(self, chunk: List[SubtitleProcessData]) -> str:
        """生成缓存键"""
        class_name = self.__class__.__name__
        chunk_key = generate_cache_key(chunk)
        lang = self.target_language.value
        return f"{class_name}:{chunk_key}:{lang}"
