# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------------
#
#   Copyright 2024-2026 Valory AG
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# ------------------------------------------------------------------------------
"""Tests for task_execution.utils.benchmarks."""

import logging

import pytest

from packages.valory.skills.task_execution.utils.benchmarks import (
    PRICE_NUM_TOKENS,
    TokenCounterCallback,
)


def _dummy_counter(prompt: str, model: str) -> int:
    """Dummy token counter: counts words in prompt."""
    return len(prompt.split())


MODEL = "gpt-6.1-sol"
INPUT_PRICE = TokenCounterCallback.TOKEN_PRICES[MODEL]["input"]
OUTPUT_PRICE = TokenCounterCallback.TOKEN_PRICES[MODEL]["output"]


class TestTokenCounterCallbackInit:
    """Tests for TokenCounterCallback.__init__."""

    def test_initial_cost_dict_zeros(self) -> None:
        """Test initial cost_dict values are all zero."""
        cb = TokenCounterCallback()
        for v in cb.cost_dict.values():
            assert v == 0

    def test_actual_model_is_none(self) -> None:
        """Test actual_model is None after init."""
        cb = TokenCounterCallback()
        assert cb.actual_model is None


class TestTokenToCost:
    """Tests for TokenCounterCallback.token_to_cost."""

    def test_calculation(self) -> None:
        """Test token_to_cost calculation."""
        result = TokenCounterCallback.token_to_cost(1000, MODEL, "input")
        assert result == pytest.approx(1000 / PRICE_NUM_TOKENS * INPUT_PRICE)

    def test_zero_tokens(self) -> None:
        """Test token_to_cost with zero tokens returns 0.0."""
        assert TokenCounterCallback.token_to_cost(0, MODEL, "output") == 0.0


class TestCalculateCost:
    """Tests for TokenCounterCallback.calculate_cost."""

    def test_with_token_key(self) -> None:
        """Test calculate_cost with input_tokens key."""
        cb = TokenCounterCallback()
        cb.calculate_cost("input", MODEL, _dummy_counter, input_tokens=500)
        assert cb.cost_dict["input_tokens"] == 500
        expected_cost = TokenCounterCallback.token_to_cost(500, MODEL, "input")
        assert cb.cost_dict["input_cost"] == pytest.approx(expected_cost)

    def test_with_prompt_key(self) -> None:
        """Test calculate_cost with input_prompt key."""
        cb = TokenCounterCallback()
        prompt = "hello world foo"  # 3 tokens from _dummy_counter
        cb.calculate_cost("input", MODEL, _dummy_counter, input_prompt=prompt)
        assert cb.cost_dict["input_tokens"] == 3

    def test_missing_both_keys_logs_warning_and_returns_early(self, caplog) -> None:  # type: ignore
        """Test calculate_cost logs warning and returns early when both keys missing."""
        cb = TokenCounterCallback()
        with caplog.at_level(logging.WARNING):
            cb.calculate_cost("input", MODEL, _dummy_counter)
        assert "input" in caplog.text
        # cost_dict should remain unchanged — no tokens counted
        assert cb.cost_dict["input_tokens"] == 0
        assert cb.cost_dict["input_cost"] == 0


class TestTokenCounterCallbackCall:
    """Tests for TokenCounterCallback.__call__."""

    def test_call_records_model(self) -> None:
        """Test __call__ records the model."""
        cb = TokenCounterCallback()
        cb(MODEL, _dummy_counter, input_tokens=100, output_tokens=50)
        assert cb.actual_model == MODEL

    def test_call_updates_totals(self) -> None:
        """Test __call__ updates total tokens and cost."""
        cb = TokenCounterCallback()
        cb(MODEL, _dummy_counter, input_tokens=1000, output_tokens=500)
        assert cb.cost_dict["total_tokens"] == 1500
        expected_total = TokenCounterCallback.token_to_cost(
            1000, MODEL, "input"
        ) + TokenCounterCallback.token_to_cost(500, MODEL, "output")
        assert cb.cost_dict["total_cost"] == pytest.approx(expected_total)

    def test_self_hosted_model_is_supported_and_priced(self) -> None:
        """The self-hosted model must deliver and accrue cost, not raise.

        A missing key would leave the self-hosted tokens uncounted, so the
        request would fall back to the floor or the cap.
        """
        cb = TokenCounterCallback()
        cb("olas-predict-r1-14b", _dummy_counter, input_tokens=1000, output_tokens=500)
        assert cb.actual_model == "olas-predict-r1-14b"
        assert cb.cost_dict["total_tokens"] == 1500
        assert cb.cost_dict["total_cost"] == pytest.approx(0.0002 * 1.5)

    def test_grok_voter_model_accrues_its_listed_price(self) -> None:
        """The grok voter must be callable and accrue its OpenRouter rate."""
        cb = TokenCounterCallback()
        cb(
            "x-ai/grok-4.3:online",
            _dummy_counter,
            input_tokens=1000,
            output_tokens=500,
        )
        assert cb.actual_model == "x-ai/grok-4.3:online"
        assert cb.cost_dict["total_tokens"] == 1500
        assert cb.cost_dict["total_cost"] == pytest.approx(0.00125 + 0.0025 * 0.5)

    def test_every_jury_model_is_priced(self) -> None:
        """resolve_market_jury's voter and judge models must all be priced."""
        jury_models = (
            "openai/gpt-6.1-sol:online",
            "x-ai/grok-4.3:online",
            "google/gemini-2.5-flash:online",
            "anthropic/claude-haiku-4.5:online",
            "anthropic/claude-sonnet-5.5:online",
            # native provider ids, for the slots the jury calls directly
            "gpt-6.1-sol",
            "gemini-2.5-flash",
            "claude-sonnet-5-5",
        )
        missing = [m for m in jury_models if m not in TokenCounterCallback.TOKEN_PRICES]
        assert not missing, f"unpriced jury models: {missing}"

    @pytest.mark.parametrize(
        "model, input_price, output_price",
        [
            ("gpt-6.1-sol", 0.002, 0.010),
            ("gpt-6-luna", 0.0001, 0.0005),
            ("claude-sonnet-5-5", 0.002, 0.010),
            ("openai/gpt-6.1-sol:online", 0.002, 0.010),
            ("anthropic/claude-sonnet-5.5:online", 0.002, 0.010),
            ("gemini-2.5-flash", 0.0003, 0.0025),
        ],
    )
    def test_current_models_are_priced(
        self, model: str, input_price: float, output_price: float
    ) -> None:
        """Pin the USD-per-1k price of each model the prediction tools move to."""
        assert TokenCounterCallback.TOKEN_PRICES[model] == {
            "input": input_price,
            "output": output_price,
        }
        callback = TokenCounterCallback()
        callback(
            model=model,
            token_counter=lambda text, _model: len(text),
            input_tokens=PRICE_NUM_TOKENS,
            output_tokens=PRICE_NUM_TOKENS,
        )
        assert callback.actual_model == model
        assert callback.cost_dict["total_cost"] == pytest.approx(
            input_price + output_price
        )

    def test_deepseek_flash_is_charged_its_reported_cost(self) -> None:
        """deepseek/deepseek-v4.1-flash is not in the table: the reported cost is the cost.

        OpenRouter may serve it from any of several Fireworks endpoints at
        different prices, so only the cost it reports for the call is exact.
        """
        cb = TokenCounterCallback()
        cb(
            "deepseek/deepseek-v4.1-flash",
            _dummy_counter,
            input_tokens=2000,
            output_tokens=400,
            call_cost=0.00078,
        )
        assert cb.cost_dict["total_cost"] == pytest.approx(0.00078)
        assert cb.cost_dict["input_cost"] == 0
        assert cb.cost_dict["output_cost"] == 0
        assert cb.cost_dict["unpriced_calls"] == 0

    @pytest.mark.parametrize(
        "model",
        [
            "deepseek/deepseek-v4.1-flash:online",
            "deepseek/deepseek-v4.1",
            "deepseek-v4.1-flash",
            "",
        ],
    )
    def test_model_id_not_matching_a_key_exactly_is_unpriced(self, model: str) -> None:
        """Lookup is by exact model id, so near-miss ids are not priced."""
        cb = TokenCounterCallback()
        cb(model, _dummy_counter, input_tokens=10, output_tokens=10)
        assert cb.cost_dict["unpriced_calls"] == 1
        assert cb.cost_dict["total_tokens"] == 20
        assert cb.cost_dict["total_cost"] == 0

    def test_gemini_flash_lite_tokens_are_counted_at_its_listed_price(self) -> None:
        """A gemini-3.5-flash-lite call is priced from the table, not left unpriced."""
        cb = TokenCounterCallback()
        cb(
            "gemini-3.5-flash-lite",
            _dummy_counter,
            input_tokens=2000,
            output_tokens=400,
        )
        assert cb.cost_dict["unpriced_calls"] == 0
        assert cb.cost_dict["total_tokens"] == 2400
        assert cb.cost_dict["input_cost"] == pytest.approx(0.0003 * 2)
        assert cb.cost_dict["output_cost"] == pytest.approx(0.0025 * 0.4)
        assert cb.cost_dict["total_cost"] == pytest.approx(0.0006 + 0.001)

    def test_unpriced_model_counts_no_cost_and_warns(self, caplog) -> None:  # type: ignore
        """An unpriced model never raises; without a reported cost it adds tokens and no cost."""
        cb = TokenCounterCallback()
        with caplog.at_level(logging.WARNING):
            cb("unknown-model-xyz", _dummy_counter, input_tokens=10, output_tokens=7)
        assert cb.actual_model == "unknown-model-xyz"
        assert cb.cost_dict["total_cost"] == 0
        assert cb.cost_dict["input_tokens"] == 10
        assert cb.cost_dict["output_tokens"] == 7
        assert cb.cost_dict["total_tokens"] == 17
        assert cb.cost_dict["unpriced_calls"] == 1
        assert "not in the price table" in caplog.text

    def test_unpriced_model_costs_only_its_reported_cost(self) -> None:
        """An unpriced model with a provider-reported cost adds that cost and its tokens."""
        cb = TokenCounterCallback()
        cb(
            "unknown-model-xyz",
            _dummy_counter,
            input_tokens=10,
            output_tokens=7,
            call_cost=0.02,
        )
        assert cb.cost_dict["extra_cost"] == pytest.approx(0.02)
        assert cb.cost_dict["total_cost"] == pytest.approx(0.02)
        assert cb.cost_dict["input_cost"] == 0
        assert cb.cost_dict["output_cost"] == 0
        assert cb.cost_dict["input_tokens"] == 10
        assert cb.cost_dict["output_tokens"] == 7
        assert cb.cost_dict["total_tokens"] == 17
        assert cb.cost_dict["unpriced_calls"] == 0

    def test_unpriced_model_tokens_add_up_over_calls(self) -> None:
        """Each unpriced call adds its tokens to the same tally."""
        cb = TokenCounterCallback()
        for _ in range(2):
            cb(
                "unknown-model-xyz",
                _dummy_counter,
                input_tokens=10,
                output_tokens=7,
                call_cost=0.02,
            )
        assert cb.cost_dict["total_tokens"] == 34
        assert cb.cost_dict["total_cost"] == pytest.approx(0.04)

    def test_unpriced_model_with_one_count_keeps_the_other_at_zero(self) -> None:
        """A count the tool did not pass stays 0."""
        cb = TokenCounterCallback()
        cb("unknown-model-xyz", _dummy_counter, input_tokens=10, call_cost=0.02)
        assert cb.cost_dict["input_tokens"] == 10
        assert cb.cost_dict["output_tokens"] == 0
        assert cb.cost_dict["total_tokens"] == 10

    def test_unpriced_model_prompt_is_not_counted(self) -> None:
        """A prompt passed for counting is not run through the token counter."""

        def counter(prompt: str, model: str) -> int:
            raise AssertionError("the counter must not be called")

        cb = TokenCounterCallback()
        cb("unknown-model-xyz", counter, input_prompt="hello", call_cost=0.02)
        assert cb.cost_dict["total_tokens"] == 0
        assert cb.cost_dict["total_cost"] == pytest.approx(0.02)

    @pytest.mark.parametrize(
        "tokens",
        [
            {"input_tokens": "many", "output_tokens": 7},
            {"input_tokens": 10, "output_tokens": 1.5},
            {"input_tokens": True, "output_tokens": 7},
            {"input_tokens": 10, "output_tokens": -1},
            {"input_tokens": None, "output_tokens": 7},
        ],
    )
    def test_unpriced_model_with_unusable_tokens_keeps_its_cost(self, caplog, tokens) -> None:  # type: ignore
        """Token counts that are not whole numbers are left out; the cost is still counted."""
        cb = TokenCounterCallback()
        with caplog.at_level(logging.WARNING):
            cb("unknown-model-xyz", _dummy_counter, call_cost=0.02, **tokens)
        assert cb.cost_dict["total_cost"] == pytest.approx(0.02)
        assert cb.cost_dict["input_tokens"] == 0
        assert cb.cost_dict["output_tokens"] == 0
        assert cb.cost_dict["total_tokens"] == 0
        assert "Ignoring unusable token counts" in caplog.text
        assert "Error in TokenCounterCallback" not in caplog.text

    def test_priced_call_after_an_unpriced_one_keeps_the_tally_marked_incomplete(
        self,
    ) -> None:
        """A priced call adds its own cost but does not clear ``unpriced_calls``."""
        cb = TokenCounterCallback()
        cb("unknown-model-xyz", _dummy_counter, input_tokens=10, output_tokens=10)
        cb(MODEL, _dummy_counter, input_tokens=1000, output_tokens=1000)
        priced = TokenCounterCallback.TOKEN_PRICES[MODEL]
        assert cb.cost_dict["total_tokens"] == 2020
        assert cb.cost_dict["total_cost"] == pytest.approx(
            priced["input"] + priced["output"]
        )
        assert cb.cost_dict["unpriced_calls"] == 1

    def test_unpriced_model_with_a_bad_cost_is_logged_not_raised(self, caplog) -> None:  # type: ignore
        """A non-numeric reported cost on an unpriced model is caught like any other callback error."""
        cb = TokenCounterCallback()
        with caplog.at_level(logging.ERROR):
            cb("unknown-model-xyz", _dummy_counter, input_tokens=10, call_cost="free")
        assert cb.cost_dict["total_cost"] == 0
        assert cb.cost_dict["total_tokens"] == 0
        assert cb.cost_dict["unpriced_calls"] == 0
        assert "Error in TokenCounterCallback" in caplog.text

    def test_exception_in_calculate_cost_is_caught(self, caplog) -> None:  # type: ignore
        """If calculate_cost raises internally, the error is logged, not re-raised."""
        cb = TokenCounterCallback()

        # Force an error by providing a token_counter that raises
        def bad_counter(prompt: str, model: str) -> int:
            raise RuntimeError("counter broke")

        with caplog.at_level(logging.ERROR):
            cb(MODEL, bad_counter, input_prompt="test prompt")
        assert "Error in TokenCounterCallback" in caplog.text
