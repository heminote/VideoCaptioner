"""Subtitle optimizer tests.

Requires environment variables:
    OPENAI_BASE_URL: OpenAI-compatible API endpoint
    OPENAI_API_KEY: API key for authentication
    OPENAI_MODEL: Model name (optional, defaults to gpt-4o-mini)
"""

import json
from types import SimpleNamespace
from typing import Callable

import pytest

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.optimize import optimize as optimize_module
from videocaptioner.core.optimize.optimize import SubtitleOptimizer
from videocaptioner.core.split import split_by_llm as split_by_llm_module
from videocaptioner.core.translate import TargetLanguage
from videocaptioner.core.translate import llm_translator as llm_translator_module
from videocaptioner.core.translate.llm_translator import LLMTranslator


def _fake_response(content: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.mark.parametrize("temperature, expected", [(None, 0.2), (0.6, 0.6), (0.0, 0.0)])
def test_optimizer_temperature(monkeypatch, temperature, expected):
    seen = []

    def fake_call_llm(messages, model, temperature=1, **kwargs):
        seen.append(temperature)
        return _fake_response(json.dumps({"1": "hello world"}))

    monkeypatch.setattr(optimize_module, "call_llm", fake_call_llm)
    optimizer = SubtitleOptimizer(
        thread_num=1, batch_num=5, model="m", custom_prompt="", temperature=temperature
    )
    optimizer.agent_loop({"1": "hello world"})
    optimizer.stop()

    assert seen == [expected]


@pytest.mark.parametrize("temperature, expected", [(None, 1.0), (0.6, 0.6)])
def test_llm_translator_temperature(monkeypatch, temperature, expected):
    seen = []

    def fake_call_llm(messages, model, temperature=1, **kwargs):
        seen.append(temperature)
        return _fake_response(json.dumps({"1": "你好"}, ensure_ascii=False))

    monkeypatch.setattr(llm_translator_module, "call_llm", fake_call_llm)
    translator = LLMTranslator(
        thread_num=1,
        batch_num=5,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="m",
        custom_prompt="",
        is_reflect=False,
        update_callback=None,
        temperature=temperature,
    )
    translator._agent_loop("system", {"1": "hello"})
    translator.stop()

    assert seen == [expected]


@pytest.mark.parametrize("temperature, expected", [(None, 0.1), (0.6, 0.6)])
def test_split_by_llm_temperature(monkeypatch, temperature, expected):
    seen = []

    def fake_call_llm(messages, model, temperature=1, **kwargs):
        seen.append(temperature)
        return _fake_response("hello world<br>good morning")

    monkeypatch.setattr(split_by_llm_module, "call_llm", fake_call_llm)
    result = split_by_llm_module.split_by_llm(
        "hello world good morning", model="m", temperature=temperature
    )

    assert result == ["hello world", "good morning"]
    assert seen == [expected]


@pytest.mark.integration
class TestSubtitleOptimizer:
    """Test suite for SubtitleOptimizer with agent loop."""

    @pytest.fixture
    def optimizer(self, mock_llm_client) -> SubtitleOptimizer:
        """Create SubtitleOptimizer instance (using mock LLM)."""
        model = "gpt-4o-mini"
        return SubtitleOptimizer(
            thread_num=2,
            batch_num=5,
            model=model,
            custom_prompt="",
        )

    @pytest.fixture
    def sample_asr_data(self) -> ASRData:
        """Create sample ASR data with typical errors: homophones, typos, filler words."""
        segments = [
            ASRDataSeg(
                text="大家好啊今天呢我们来讲一下这个机器学习的基础只是",
                start_time=0,
                end_time=3000,
            ),
            ASRDataSeg(
                text="那么它其实就是嗯人工治能的一个重要份支",
                start_time=3000,
                end_time=6000,
            ),
            ASRDataSeg(
                text="通过算发让计算机去从这个数据当中学习嘛",
                start_time=6000,
                end_time=9000,
            ),
        ]
        return ASRData(segments)

    def test_optimize_basic(
        self,
        optimizer: SubtitleOptimizer,
        sample_asr_data: ASRData,
        check_env_vars: Callable,
    ):
        """Test basic optimization functionality."""
        check_env_vars("OPENAI_BASE_URL", "OPENAI_API_KEY")

        result = optimizer.optimize_subtitle(sample_asr_data)

        print("\n" + "=" * 80)
        print(f"📝 字幕优化测试 - 共 {len(result.segments)} 段")
        print("=" * 80)
        print("原始 → 优化后:")
        for orig, opt in zip(sample_asr_data.segments, result.segments):
            print(f"  {orig.text}")
            print(f"  → {opt.text}")
        print("=" * 80)

        # 验证结果
        assert len(result.segments) == len(sample_asr_data.segments)
        assert all(seg.text for seg in result.segments)

        # 验证时间戳未被修改
        for orig, opt in zip(sample_asr_data.segments, result.segments):
            assert opt.start_time == orig.start_time
            assert opt.end_time == orig.end_time

    def test_agent_loop_validation(
        self,
        optimizer: SubtitleOptimizer,
        sample_asr_data: ASRData,
        check_env_vars: Callable,
    ):
        """Test agent loop validation and correction."""
        check_env_vars("OPENAI_BASE_URL", "OPENAI_API_KEY")

        result = optimizer.optimize_subtitle(sample_asr_data)

        print("\n" + "=" * 80)
        print("🔄 Agent Loop 验证测试")
        print("=" * 80)
        for orig, opt in zip(sample_asr_data.segments, result.segments):
            print(f"  原文: {orig.text}")
            print(f"  优化: {opt.text}")
        print("=" * 80)

        # 验证结果
        assert len(result.segments) == len(sample_asr_data.segments)
        assert all(seg.text for seg in result.segments)

    def test_optimize_empty_handling(self, optimizer: SubtitleOptimizer):
        """Test handling of empty segments."""
        segments = []
        asr_data = ASRData(segments)

        result = optimizer.optimize_subtitle(asr_data)

        assert len(result.segments) == 0
