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
"""Tests for task_submission_abci.behaviours — non-generator and key-branch coverage."""

import contextlib
import json
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Type, cast
from unittest.mock import MagicMock, PropertyMock, call, patch

import pytest
from aea_ledger_ethereum import EthereumApi

from packages.valory.contracts.complementary_service_metadata.contract import (
    ComplementaryServiceMetadata,
)
from packages.valory.contracts.hash_checkpoint.contract import HashCheckpointContract
from packages.valory.contracts.olas_mech.contract import (
    SIMULATION_RPC_DEADLINE_SECONDS,
    SIMULATION_TIMED_OUT_KEY,
)
from packages.valory.skills.abstract_round_abci.base import (
    AbciAppDB,
    AbstractRound,
    MAX_READ_IN_BYTES,
    get_name,
)
from packages.valory.skills.task_execution.behaviours import (
    NONCE_MODE_EXPLICIT,
    NONCE_MODE_KEY,
    PREDICT_API_EVENTS,
    RESERVED_CAPS_BY_SENDER,
    SETTLING_NONCES_BY_SENDER,
)
from packages.valory.skills.task_submission_abci import behaviours as beh_mod
from packages.valory.skills.task_submission_abci.behaviours import (
    DONE_TASKS,
    DeliverBehaviour,
    ENQUEUED_AT_LOCAL,
    FundsSplittingBehaviour,
    IS_OFFCHAIN,
    LAST_TX,
    MAX_SETTLEMENT_ATTEMPTS,
    MAX_SYNCED_TASKS_BYTES,
    MECH_ADDRESS,
    MarketplaceData,
    MarketplaceKeys,
    NONCE,
    OffchainDataKey,
    OffchainDataValue,
    OffchainKeys,
    PAYMENT_MODEL,
    PostTxSettlementBehaviour,
    SENDER,
    SETTLED_COUNTED_TX_KEY,
    SETTLEMENT_ATTEMPTS_KEY,
    SETTLEMENT_ATTEMPT_PERIOD_KEY,
    SETTLEMENT_OUTCOME_CONTRACT_ERROR,
    SETTLEMENT_OUTCOME_DROPPED,
    SETTLEMENT_OUTCOME_SETTLED,
    SETTLEMENT_OUTCOME_SIM_DEFERRED,
    SETTLEMENT_OUTCOME_SIM_FAILED,
    SIMULATION_ROUND_BUDGET_FRACTION,
    SOURCE_OFFCHAIN,
    SOURCE_ONCHAIN,
    TaskExecutionBaseBehaviour,
    TaskPoolingBehaviour,
    TaskSubmissionRoundBehaviour,
    TransactionPreparationBehaviour,
    ZERO_ADDRESS,
    ZERO_IPFS_HASH,
)
from packages.valory.skills.task_submission_abci.payloads import TaskPoolingPayload
from packages.valory.skills.task_submission_abci.rounds import (
    SynchronizedData,
    TaskPoolingRound,
    decode_tx_payload,
)
from packages.valory.skills.task_submission_abci.tests.conftest import (
    CONSENSUS_TIMESTAMP,
    DEFAULT_MANUAL_GAS_LIMIT,
    DEFAULT_SETTLEMENT_BASE_GAS,
    DEFAULT_SETTLEMENT_GAS_PER_REQUEST,
    DEFAULT_SETTLEMENT_GAS_PER_REQUESTER_GROUP,
    RECORDED_FIRST_TIME_GROUPS_GAS_USED,
    RECORDED_METADATA_HASH_GAS,
    RECORDED_OUT_OF_GAS_GROUPS_AT_1M,
    RECORDED_OUT_OF_GAS_ITEMS_AT_1M,
    RECORDED_PROCESS_PAYMENT_GAS,
    RECORDED_PROFIT_TRANSFER_GAS,
    _error_contract_msg,
    _error_ledger_msg,
    _gen_returning,
    _make_benchmark_ctx,
    _make_ctx,
    _make_fs_ctx,
    _make_full_ctx,
    _make_lock,
    _mock_to_multihash,
    _noop_gen,
    _noop_gen_with_args,
    _raw_tx_contract_msg,
    _run_gen,
    _state_contract_msg,
    _state_ledger_msg,
    recorded_grouped_settlement_gas,
    recorded_settlement_gas,
)

# A settlement deadline every explicit-nonce test task can meet.
_FAR_DEADLINE = 2**32

# ---------------------------------------------------------------------------
# Helpers: concrete subclasses + minimal skill context
# ---------------------------------------------------------------------------

_CAST_ROUND = type("DummyRound", (), {})


class _SyncedDataMixin:
    """Mixin that overrides synchronized_data to read from _synchronized_data."""

    _synchronized_data: Any = None

    @property
    def synchronized_data(self) -> Any:  # type: ignore
        """Return the test-provided synchronized data."""
        return self._synchronized_data


def _synced_data_for(agents: int) -> SynchronizedData:
    """Build a real ``SynchronizedData`` for a service of ``agents`` agents."""
    names = [f"agent-{i}" for i in range(agents)]
    data = {"all_participants": [names], "participants": [names]}
    return SynchronizedData(AbciAppDB({**data, "consensus_threshold": [None]}))


class _DummyBase(_SyncedDataMixin, TaskExecutionBaseBehaviour):
    """Minimal concrete subclass for testing TaskExecutionBaseBehaviour."""

    matching_round: Type[AbstractRound] = _CAST_ROUND  # type: ignore

    def async_act(self) -> Generator[None, None, None]:
        yield from ()


class _DummyPooling(_SyncedDataMixin, TaskPoolingBehaviour):
    """Minimal concrete subclass for testing TaskPoolingBehaviour."""

    matching_round: Type[AbstractRound] = _CAST_ROUND  # type: ignore

    def async_act(self) -> Generator[None, None, None]:
        yield from ()


class _DummyDeliver(_SyncedDataMixin, DeliverBehaviour):
    """Minimal concrete subclass for testing DeliverBehaviour."""

    matching_round: Type[AbstractRound] = _CAST_ROUND  # type: ignore

    def async_act(self) -> Generator[None, None, None]:
        yield from ()


class _DummyFunds(_SyncedDataMixin, FundsSplittingBehaviour):
    """Minimal concrete subclass for testing FundsSplittingBehaviour."""

    matching_round: Type[AbstractRound] = _CAST_ROUND  # type: ignore

    def async_act(self) -> Generator[None, None, None]:
        yield from ()


class _DummyTransPrep(_SyncedDataMixin, TransactionPreparationBehaviour):
    """Minimal concrete subclass for testing TransactionPreparationBehaviour."""

    def async_act(self) -> Generator[None, None, None]:
        yield from ()


# ---------------------------------------------------------------------------
# TaskExecutionBaseBehaviour — properties & non-generator methods
# ---------------------------------------------------------------------------


class TestDoneTasksProperty:
    """Tests for TestDoneTasksProperty."""

    def test_returns_copy_of_tasks(self) -> None:
        """Test returns copy of tasks."""
        tasks = [{"request_id": "r1"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyBase(name="b", skill_context=ctx)
        result = b.done_tasks
        assert result == tasks
        # deepcopy — mutation doesn't affect shared_state
        result.append({"request_id": "r2"})
        assert len(ctx.shared_state[DONE_TASKS]) == 1


class TestPaymentModelProperty:
    """Tests for TestPaymentModelProperty."""

    def test_returns_none_by_default_and_value_when_set(self) -> None:
        """Test returns None when not set, and the value when set."""
        ctx = _make_ctx()
        b = _DummyBase(name="b", skill_context=ctx)
        assert b.payment_model is None
        ctx.shared_state[PAYMENT_MODEL] = "native"
        assert b.payment_model == "native"


class TestDoneTasksLock:
    """Test Done Tasks Lock."""

    def test_returns_lock_from_shared_state(self) -> None:
        """Test returns lock from shared state."""
        lock = _make_lock()
        ctx = _make_ctx(lock=lock)
        b = _DummyBase(name="b", skill_context=ctx)
        assert b.done_tasks_lock() is lock


class TestMechAddresses:
    """Test Mech Addresses."""

    def test_returns_from_params(self) -> None:
        """Test returns from params."""
        ctx = _make_ctx(agent_mech_addresses=["0xA", "0xB"])
        b = _DummyBase(name="b", skill_context=ctx)
        assert b.mech_addresses == ["0xA", "0xB"]


class TestRemoveTasks:
    """Test Remove Tasks."""

    def test_remove_submitted_task(self) -> None:
        """Test remove submitted task."""
        tasks = [{"request_id": "r1"}, {"request_id": "r2"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks([{"request_id": "r1"}])
        # r1 was submitted → removed; r2 stays
        remaining = ctx.shared_state[DONE_TASKS]
        assert len(remaining) == 1
        assert remaining[0]["request_id"] == "r2"

    def test_no_change_when_empty_submitted(self) -> None:
        """Test no change when empty submitted."""
        tasks = [{"request_id": "r1"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks([])
        assert len(ctx.shared_state[DONE_TASKS]) == 1

    def test_all_submitted_leaves_empty(self) -> None:
        """Test all submitted leaves empty."""
        tasks = [{"request_id": "r1"}, {"request_id": "r2"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks(tasks)
        assert ctx.shared_state[DONE_TASKS] == []

    def test_remove_submitted_task_mixed_types(self) -> None:
        """``remove_tasks`` matches across the ``str`` / ``int`` split.

        Mixed ``request_id`` types (``str`` vs ``int``) can survive
        an in-place restart. Both sides are ``str``-normalised on the
        equality check so a delivered task doesn't silently escape
        removal and get re-emitted.
        """
        # ``str`` in shared_state; ``int`` in submitted.
        done_tasks_str: List[Dict[str, Any]] = [{"request_id": "5"}]
        ctx = _make_ctx(done_tasks=done_tasks_str)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks([{"request_id": 5}])
        assert ctx.shared_state[DONE_TASKS] == []

        # Same, other direction.
        done_tasks_int: List[Dict[str, Any]] = [{"request_id": 5}]
        ctx = _make_ctx(done_tasks=done_tasks_int)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks([{"request_id": "5"}])
        assert ctx.shared_state[DONE_TASKS] == []


class TestRemoveTasksById:
    """Tests for :meth:`TaskExecutionBaseBehaviour.remove_tasks_by_id`."""

    def test_removes_matching_task(self) -> None:
        """Passing an id list prunes matching tasks and leaves the rest."""
        tasks = [{"request_id": "r1"}, {"request_id": "r2"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks_by_id(["r1"])
        remaining = ctx.shared_state[DONE_TASKS]
        assert len(remaining) == 1
        assert remaining[0]["request_id"] == "r2"

    def test_empty_id_list_is_noop(self) -> None:
        """An empty id list leaves shared_state untouched."""
        tasks = [{"request_id": "r1"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks_by_id([])
        assert ctx.shared_state[DONE_TASKS] == tasks

    def test_all_ids_leaves_empty(self) -> None:
        """Passing every id present clears shared_state."""
        tasks = [{"request_id": "r1"}, {"request_id": "r2"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks_by_id(["r1", "r2"])
        assert ctx.shared_state[DONE_TASKS] == []

    def test_int_shared_state_matches_str_id(self) -> None:
        """A legacy ``int`` in shared_state is matched by a ``str`` id.

        The id list side is typed ``List[str]``; callers must go
        through :func:`extract_request_ids` which normalises to
        ``str`` at the write site. The shared_state side, in
        contrast, may still carry legacy ``int`` request_ids from a
        pre-fix boot, so this direction of the equality is normalised
        via ``str(done_task.get("request_id"))`` on lookup.
        """
        ctx = _make_ctx(done_tasks=[{"request_id": 5}])
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks_by_id(["5"])
        assert ctx.shared_state[DONE_TASKS] == []

    def test_id_not_in_shared_state_is_noop(self) -> None:
        """An id absent from shared_state doesn't affect other entries.

        Guards the case where the executor lost state (restart or
        prune-race) between the on-chain settle and the next prune.
        The id is still valid for the marketplace side; we just skip
        the pop safely.
        """
        tasks = [{"request_id": "r1"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks_by_id(["r-missing"])
        assert ctx.shared_state[DONE_TASKS] == tasks

    def test_pre_settlement_remove_tasks_preserves_predict_api_cache(self) -> None:
        """``remove_tasks_by_id`` does not prune ``PREDICT_API_EVENTS``.

        The event cache prune belongs to ``handle_submitted_tasks``
        (post-settlement). The pre-settlement caller
        ``TransactionPreparationBehaviour.get_payload_content`` also
        calls ``remove_tasks_by_id`` on the simulation-skip path;
        popping the cache there strands the event because the task
        row is still present in the consensus ``done_tasks``.
        """
        now = time.time()
        ctx = _make_ctx(done_tasks=[{"request_id": "r1"}, {"request_id": "r2"}])
        ctx.shared_state[PREDICT_API_EVENTS] = {
            "r1": {"event": {"src": "off"}, "written_at": now},
            "r2": {"event": {"src": "off"}, "written_at": now},
        }
        b = _DummyBase(name="b", skill_context=ctx)
        b.remove_tasks_by_id(["r1"])
        surviving = ctx.shared_state[PREDICT_API_EVENTS]
        assert "r1" in surviving
        assert "r2" in surviving


class TestSetGauge:
    """Test Set Gauge."""

    def test_set_gauge_with_labels(self) -> None:
        """Test set gauge with labels."""
        ctx = _make_ctx()
        b = _DummyBase(name="b", skill_context=ctx)
        metric = MagicMock()
        b.set_gauge(metric, 42, chain="gnosis")
        metric.labels.assert_called_with(chain="gnosis")
        metric.labels().set.assert_called_with(42)
        metric.labels().set_to_current_time.assert_called()

    def test_set_gauge_without_labels(self) -> None:
        """Test set gauge without labels."""
        ctx = _make_ctx()
        b = _DummyBase(name="b", skill_context=ctx)
        metric = MagicMock()
        b.set_gauge(metric, 100)
        metric.set.assert_called_with(100)
        metric.set_to_current_time.assert_called()


class TestObserveHistogram:
    """Test Observe Histogram."""

    def test_observe_with_labels(self) -> None:
        """Test observe with labels."""
        ctx = _make_ctx()
        b = _DummyBase(name="b", skill_context=ctx)
        metric = MagicMock()
        b.observe_histogram(metric, 3.14, tool="my_tool")
        metric.labels.assert_called_with(tool="my_tool")
        metric.labels().observe.assert_called_with(3.14)

    def test_observe_without_labels(self) -> None:
        """Test observe without labels."""
        ctx = _make_ctx()
        b = _DummyBase(name="b", skill_context=ctx)
        metric = MagicMock()
        b.observe_histogram(metric, 1.5)
        metric.observe.assert_called_with(1.5)


# ---------------------------------------------------------------------------
# TaskPoolingBehaviour — non-generator methods
# ---------------------------------------------------------------------------


class TestSetTx:
    """Test Set Tx."""

    def test_stores_tx_hash_and_timestamp(self) -> None:
        """Test stores tx hash and timestamp."""
        ctx = _make_ctx()
        b = _DummyPooling(name="b", skill_context=ctx)
        before = time.time()
        b.set_tx("0xhash")
        after = time.time()
        tx, ts = ctx.shared_state[LAST_TX]
        assert tx == "0xhash"
        assert before <= ts <= after


class TestCheckLastTxStatus:
    """Test Check Last Tx Status."""

    def test_returns_true_with_hash_when_final_tx_hash_exists(self) -> None:
        """Test returns true with hash when final tx hash exists."""
        ctx = _make_ctx()
        b = _DummyPooling(name="b", skill_context=ctx)
        # Patch synchronized_data on the behaviour
        mock_sd = MagicMock()
        mock_sd.final_tx_hash = "0xfinal"
        b._synchronized_data = mock_sd
        result = b.check_last_tx_status()
        assert result == (True, "0xfinal")
        # Also verify set_tx was called
        assert ctx.shared_state[LAST_TX][0] == "0xfinal"

    def test_returns_false_empty_when_exception_raised(self) -> None:
        """Test returns false empty when exception raised."""
        ctx = _make_ctx()
        b = _DummyPooling(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        type(mock_sd).final_tx_hash = property(
            lambda self: (_ for _ in ()).throw(ValueError("not set"))
        )
        b._synchronized_data = mock_sd
        result = b.check_last_tx_status()
        assert result == (False, "")

    def test_returns_false_when_final_tx_hash_is_none(self) -> None:
        """Test returns false when final tx hash is none."""
        ctx = _make_ctx()
        b = _DummyPooling(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.final_tx_hash = None
        b._synchronized_data = mock_sd
        result = b.check_last_tx_status()
        assert result == (False, "")


class TestGetDoneTasks:
    """Test Get Done Tasks."""

    def test_returns_tasks_immediately_when_available(self) -> None:
        """Test returns tasks immediately when available."""
        tasks = [{"request_id": "r1"}]
        ctx = _make_ctx(done_tasks=tasks)
        b = _DummyPooling(name="b", skill_context=ctx)
        result = _run_gen(b.get_done_tasks(timeout=5.0))
        assert result == tasks

    def test_returns_empty_list_after_timeout(self) -> None:
        """Test returns empty list after timeout."""
        ctx = _make_ctx(done_tasks=[])
        b = _DummyPooling(name="b", skill_context=ctx)

        sleep_called = []

        def fake_sleep(seconds: float) -> Generator[None, None, None]:  # type: ignore[misc]
            sleep_called.append(seconds)
            if False:
                yield

        with patch.object(b, "sleep", side_effect=fake_sleep):
            result = _run_gen(b.get_done_tasks(timeout=0.01))
        assert result == []


# ---------------------------------------------------------------------------
# DeliverBehaviour — pure method _update_current_delivery_report
# ---------------------------------------------------------------------------


class TestUpdateCurrentDeliveryReport:
    """Test Update Current Delivery Report."""

    def _make_b(self) -> _DummyDeliver:
        ctx = _make_ctx()
        return _DummyDeliver(name="b", skill_context=ctx)

    def test_new_agent_and_tool(self) -> None:
        """Test new agent and tool."""
        b = self._make_b()
        task = {"task_executor_address": "agent-0", "tool": "tool-a"}
        result = b._update_current_delivery_report({}, [task])
        assert result == {"agent-0": {"tool-a": 1}}

    def test_increments_existing_tool(self) -> None:
        """Test increments existing tool."""
        b = self._make_b()
        current = {"agent-0": {"tool-a": 5}}
        task = {"task_executor_address": "agent-0", "tool": "tool-a"}
        result = b._update_current_delivery_report(current, [task])
        assert result["agent-0"]["tool-a"] == 6

    def test_new_tool_for_existing_agent(self) -> None:
        """Test new tool for existing agent."""
        b = self._make_b()
        current = {"agent-0": {"tool-a": 2}}
        task = {"task_executor_address": "agent-0", "tool": "tool-b"}
        result = b._update_current_delivery_report(current, [task])
        assert result["agent-0"]["tool-a"] == 2
        assert result["agent-0"]["tool-b"] == 1

    def test_multiple_tasks_multiple_agents(self) -> None:
        """Test multiple tasks multiple agents."""
        b = self._make_b()
        tasks = [
            {"task_executor_address": "agent-0", "tool": "tool-a"},
            {"task_executor_address": "agent-1", "tool": "tool-b"},
            {"task_executor_address": "agent-0", "tool": "tool-a"},
        ]
        result = b._update_current_delivery_report({}, tasks)
        assert result["agent-0"]["tool-a"] == 2
        assert result["agent-1"]["tool-b"] == 1

    def test_empty_tasks_returns_unchanged(self) -> None:
        """Test empty tasks returns unchanged."""
        b = self._make_b()
        current = {"agent-0": {"tool-a": 3}}
        result = b._update_current_delivery_report(current, [])
        assert result == {"agent-0": {"tool-a": 3}}


# ---------------------------------------------------------------------------
# DeliverBehaviour — get_delivery_report (generator with mocked _get_current_delivery_report)
# ---------------------------------------------------------------------------


class TestGetDeliveryReport:
    """Test Get Delivery Report."""

    def _make_b(self, done_tasks: Any = None) -> _DummyDeliver:
        ctx = _make_ctx()
        b = _DummyDeliver(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.done_tasks = done_tasks or []
        b._synchronized_data = mock_sd
        return b

    def test_returns_none_when_current_report_is_none(self) -> None:
        """Test returns none when current report is none."""
        b = self._make_b()
        with patch.object(
            b, "_get_current_delivery_report", side_effect=_gen_returning(None)
        ):
            result = _run_gen(b.get_delivery_report())
        assert result is None

    def test_returns_updated_report(self) -> None:
        """Test returns updated report."""
        task = {"task_executor_address": "agent-0", "tool": "tool-x"}
        b = self._make_b(done_tasks=[task])
        mock_sd = MagicMock()
        mock_sd.done_tasks = [task]
        b._synchronized_data = mock_sd
        with patch.object(
            b, "_get_current_delivery_report", side_effect=_gen_returning({})
        ):
            result = _run_gen(b.get_delivery_report())
        assert result == {"agent-0": {"tool-x": 1}}


# ---------------------------------------------------------------------------
# Enum constants test
# ---------------------------------------------------------------------------


class TestEnumConstants:
    """Verify the module-level Enum classes are accessible."""

    def test_enum_values(self) -> None:
        """All contract enum constants have expected values."""
        assert OffchainKeys.DELIVER_WITH_SIGNATURES.value == "deliverWithSignatures"
        assert OffchainDataKey.REQUEST_DATA_KEY.value == "requestData"
        assert OffchainDataValue.IPFS_HASH.value == "ipfs_hash"
        assert MarketplaceKeys.REQUEST_IDS.value == "requestIds"
        assert MarketplaceData.REQUEST_ID.value == "requestId"


# ---------------------------------------------------------------------------
# TaskPoolingBehaviour._fetch_tx_block_number — generator branches
# ---------------------------------------------------------------------------


class TestFetchTxBlockNumber:
    """Test Fetch Tx Block Number."""

    def _make_b(self) -> _DummyPooling:
        ctx = _make_ctx()
        return _DummyPooling(name="b", skill_context=ctx)

    def test_returns_none_when_no_response(self) -> None:
        """Test returns none when no response."""
        b = self._make_b()
        with patch.object(
            b, "get_transaction_receipt", side_effect=_gen_returning(None)
        ):
            result = _run_gen(b._fetch_tx_block_number("0xhash"))
        assert result is None

    def test_returns_none_when_block_number_missing(self) -> None:
        """Test returns none when block number missing."""
        b = self._make_b()
        response = {"status": "1"}  # No blockNumber key
        with patch.object(
            b, "get_transaction_receipt", side_effect=_gen_returning(response)
        ):
            result = _run_gen(b._fetch_tx_block_number("0xhash"))
        assert result is None

    def test_returns_none_when_block_number_invalid(self) -> None:
        """Test returns none when block number invalid."""
        b = self._make_b()
        response = {"blockNumber": "not-an-int"}
        with patch.object(
            b, "get_transaction_receipt", side_effect=_gen_returning(response)
        ):
            result = _run_gen(b._fetch_tx_block_number("0xhash"))
        assert result is None

    def test_returns_int_when_valid_block_number(self) -> None:
        """Test returns int when valid block number."""
        b = self._make_b()
        response = {"blockNumber": 12345}
        with patch.object(
            b, "get_transaction_receipt", side_effect=_gen_returning(response)
        ):
            result = _run_gen(b._fetch_tx_block_number("0xhash"))
        assert result == 12345

    def test_returns_int_when_block_number_is_string_int(self) -> None:
        """Test returns int when block number is string int."""
        b = self._make_b()
        response = {"blockNumber": "9999"}
        with patch.object(
            b, "get_transaction_receipt", side_effect=_gen_returning(response)
        ):
            result = _run_gen(b._fetch_tx_block_number("0xhash"))
        assert result == 9999


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_num_requests_delivered and _get_num_reqs_by_agent
# ---------------------------------------------------------------------------


class TestGetNumReqsByAgent:
    """Test Get Num Reqs By Agent."""

    def _make_b(self) -> _DummyFunds:
        ctx = _make_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_none_when_delivery_report_is_none(self) -> None:
        """Test returns none when delivery report is none."""
        b = self._make_b()
        with patch.object(b, "get_delivery_report", side_effect=_gen_returning(None)):
            result = _run_gen(b._get_num_reqs_by_agent())
        assert result is None

    def test_aggregates_tool_counts_per_agent(self) -> None:
        """Test aggregates tool counts per agent."""
        b = self._make_b()
        report = {
            "agent-0": {"tool-a": 3, "tool-b": 2},
            "agent-1": {"tool-a": 1},
        }
        with patch.object(b, "get_delivery_report", side_effect=_gen_returning(report)):
            result = _run_gen(b._get_num_reqs_by_agent())
        assert result == {"agent-0": 5, "agent-1": 1}

    def test_empty_delivery_report(self) -> None:
        """Test empty delivery report."""
        b = self._make_b()
        with patch.object(b, "get_delivery_report", side_effect=_gen_returning({})):
            result = _run_gen(b._get_num_reqs_by_agent())
        assert result == {}


class TestGetNumRequestsDelivered:
    """Test Get Num Requests Delivered."""

    def _make_b(self) -> _DummyFunds:
        ctx = _make_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_none_when_reqs_by_agent_is_none(self) -> None:
        """Test returns none when reqs by agent is none."""
        b = self._make_b()
        with patch.object(
            b, "_get_num_reqs_by_agent", side_effect=_gen_returning(None)
        ):
            result = _run_gen(b._get_num_requests_delivered())
        assert result is None

    def test_returns_sum_of_all_agents(self) -> None:
        """Test returns sum of all agents."""
        b = self._make_b()
        reqs_by_agent = {"agent-0": 5, "agent-1": 3}
        with patch.object(
            b, "_get_num_reqs_by_agent", side_effect=_gen_returning(reqs_by_agent)
        ):
            result = _run_gen(b._get_num_requests_delivered())
        assert result == 8

    def test_returns_zero_for_empty_agents(self) -> None:
        """Test returns zero for empty agents."""
        b = self._make_b()
        with patch.object(b, "_get_num_reqs_by_agent", side_effect=_gen_returning({})):
            result = _run_gen(b._get_num_requests_delivered())
        assert result == 0


# ---------------------------------------------------------------------------
# TaskPoolingBehaviour.get_payload_content
# ---------------------------------------------------------------------------


class TestGetPayloadContent:
    """Test Get Payload Content."""

    def test_returns_json_of_done_tasks(self) -> None:
        """Test returns json of done tasks."""
        ctx = _make_ctx()
        b = _DummyPooling(name="b", skill_context=ctx)
        b._synchronized_data = _synced_data_for(agents=1)
        tasks = [{"request_id": "r1", "tool": "t1"}]
        with patch.object(b, "get_done_tasks", side_effect=_gen_returning(tasks)):
            result = _run_gen(b.get_payload_content())
        import json as _json

        assert _json.loads(result) == tasks


class TestPooledBatchIsBounded:
    """The pooled tasks stay within this agent's share of the synced-data limit."""

    # Quotes are escaped at both JSON levels, so they cost the most bytes.
    ESCAPED_FILLER = '"' * 500
    LIMIT = MAX_SYNCED_TASKS_BYTES  # the limit of a single agent

    def _pool(
        self, tasks: List[Dict[str, Any]], agents: int = 1
    ) -> Tuple[Any, List[Dict[str, Any]]]:
        """Pool ``tasks`` from the real queue; return the context and the batch."""
        ctx = _make_full_ctx(done_tasks=tasks)
        ctx.logger = MagicMock()
        ctx.shared_state[SETTLING_NONCES_BY_SENDER] = {STAMP_SENDER: {STAMP_NONCE, 8}}
        _delivered_preimage_state(ctx.shared_state)
        b = _DummyPooling(name="b", skill_context=ctx)
        b._synchronized_data = _synced_data_for(agents)
        with patch.object(b, "update_offchain_unsettled_gauges"):
            with patch.object(b, "count_settlement"):
                content = _run_gen(b.get_payload_content())
                self.counted = b.count_settlement.call_args_list  # type: ignore
        return ctx, json.loads(content)

    def _task(self, request_id: Any, **fields: Any) -> Dict[str, Any]:
        base = {"request_id": request_id, IS_OFFCHAIN: True}
        return {**base, "tool": self.ESCAPED_FILLER, **fields}

    def _of_size(self, size: int, **fields: Any) -> Dict[str, Any]:
        """Build a task that takes exactly ``size`` bytes in the payload."""
        base = {"request_id": 0, IS_OFFCHAIN: True, **fields, "tool": ""}
        padding = size - beh_mod._pooled_size(base)
        return {**base, "tool": "x" * padding}

    def test_backlog_over_the_limit_is_cut_and_the_rest_stays_queued(self) -> None:
        """A large backlog pools a full batch and keeps the remainder."""
        tasks = [self._task(i, **{NONCE: i}) for i in range(1000)]
        ctx, batch = self._pool(tasks)
        assert batch == tasks[: len(batch)]
        assert 0 < len(batch) < len(tasks)
        size = beh_mod._pooled_size
        assert sum(map(size, tasks[: len(batch) + 1])) > self.LIMIT
        assert ctx.shared_state[DONE_TASKS] == tasks

    @pytest.mark.parametrize("agents", [1, 4])
    def test_full_batches_of_every_agent_fit_the_registration_payload(
        self, agents: int
    ) -> None:
        """Full batches leave a quarter of the payload cap for the rest of the db.

        Runs the pooling round for as many periods as pass between two
        Tendermint resets (``reset_tendermint_after`` in ``mech_abci``).

        :param agents: the number of agents in the service.
        """
        synced = _synced_data_for(agents)
        collection = {}
        for i, name in enumerate(sorted(synced.all_participants)):
            first = 1000 * (i + 1)
            ids = range(first, first + 1000)
            _, batch = self._pool([self._task(n, **{NONCE: n}) for n in ids], agents)
            collection[name] = TaskPoolingPayload(name, content=json.dumps(batch))
        for _ in range(100):
            latest = synced.db.get_latest()
            kept = synced.db.cross_period_persisted_keys
            synced.db.create(**{key: latest.get(key, "") for key in kept})
            round_ = TaskPoolingRound(synchronized_data=synced, context=MagicMock())
            round_.collection = dict(collection)
            assert round_.end_block() is not None
        # Every payload type has the same encoding and size cap, so this one
        # stands in for the registration payload.
        payload = TaskPoolingPayload("agent-0", content=synced.db.serialize())
        encoded = len(payload.encode())
        assert MAX_SYNCED_TASKS_BYTES * 9 // 10 < encoded < MAX_READ_IN_BYTES * 3 // 4

    @pytest.mark.parametrize("extra, pooled", [(0, 2), (1, 1)])
    def test_limit_is_inclusive(self, extra: int, pooled: int) -> None:
        """Two tasks that add up to the limit fit; one byte more does not."""
        half = self.LIMIT // 2
        tasks = [
            self._of_size(half, **{NONCE: 1}),
            self._of_size(half + extra, **{NONCE: 2}),
        ]
        assert self._pool(tasks)[1] == tasks[:pooled]

    def test_pooling_order(self) -> None:
        """On-chain, then explicit-nonce by deadline, then sequential by nonce."""
        fifth = self.LIMIT // 5
        explicit = {NONCE_MODE_KEY: NONCE_MODE_EXPLICIT}
        late = self._of_size(fifth, **explicit, **{NONCE: 1, "deadline": 900})
        soon = self._of_size(fifth, **explicit, **{NONCE: 9**40, "deadline": 800})
        unreadable = self._of_size(fifth, **explicit, **{NONCE: 5})
        nonce_3 = self._of_size(fifth, **{NONCE: 3})
        nonce_4 = self._of_size(fifth, **{NONCE: 4})
        onchain = self._of_size(fifth, **{IS_OFFCHAIN: False})
        _, batch = self._pool([nonce_4, late, nonce_3, unreadable, soon, onchain])
        assert batch == [onchain, unreadable, soon, late, nonce_3]

    def test_nothing_is_pooled_past_the_first_task_that_does_not_fit(self) -> None:
        """A later nonce that would fit still waits behind an earlier one."""
        most = self.LIMIT - 1000
        first = self._of_size(most, **{NONCE: 1})
        too_big = self._of_size(most, **{NONCE: 2})
        would_fit = self._of_size(500, **{NONCE: 3})
        assert self._pool([first, too_big, would_fit])[1] == [first]

    def test_offchain_task_over_the_limit_on_its_own_is_dropped(self) -> None:
        """It leaves the queue, frees its nonce and is not queued again."""
        ids = {"request_id": STAMP_REQUEST_ID, SENDER: STAMP_SENDER}
        ids[MECH_ADDRESS] = "0xOTHER"
        oversize = self._of_size(self.LIMIT + 1, **{**ids, NONCE: STAMP_NONCE})
        small = self._task("r2", **{NONCE: 8})
        ctx, batch = self._pool([oversize, small])
        assert batch == ctx.shared_state[DONE_TASKS] == [small]
        assert ctx.shared_state[SETTLING_NONCES_BY_SENDER] == {STAMP_SENDER: {8}}
        record = ctx.shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]
        assert isinstance(record[preimage.FIELD_ABANDONED_AT], int)
        (count,) = self.counted
        assert count.args == (
            SETTLEMENT_OUTCOME_DROPPED,
            SOURCE_OFFCHAIN,
            "0xOTHER",
        )

    def test_onchain_task_over_the_limit_on_its_own_is_dropped(self) -> None:
        """It has no durable record, so its drop parks no stamp."""
        oversize = self._of_size(self.LIMIT + 1, **{IS_OFFCHAIN: False})
        ctx, batch = self._pool([oversize])
        assert batch == ctx.shared_state[DONE_TASKS] == []
        assert ctx.shared_state[preimage.PREIMAGE_PENDING_STAMPS] == {}
        (count,) = self.counted
        assert count.args[:2] == (SETTLEMENT_OUTCOME_DROPPED, SOURCE_ONCHAIN)

    def test_task_at_the_limit_on_its_own_is_pooled(self) -> None:
        """A single task may take the whole limit."""
        task = self._of_size(self.LIMIT, **{NONCE: 1})
        assert self._pool([task])[1] == [task]


# ---------------------------------------------------------------------------
# TaskPoolingBehaviour.handle_submitted_tasks
# ---------------------------------------------------------------------------


class TestHandleSubmittedTasks:
    """Test Handle Submitted Tasks."""

    def _make_b(self) -> "_DummyPooling":
        ctx = _make_full_ctx()
        ctx.shared_state["mech_delivery_last_block_number"] = MagicMock()
        b = _DummyPooling(name="b", skill_context=ctx)
        return b

    def _patch_sd(self, b: Any, submitted_ids: List[str]) -> Any:
        """Wire the mocked synchronized_data with a fixed id list.

        :param b: the behaviour under test to attach the mock onto.
        :param submitted_ids: value the property returns.
        :return: a no-op context manager so the caller's ``with`` block stays uniform.
        """
        mock_sd = MagicMock()
        mock_sd.submitted_request_ids = submitted_ids
        b._synchronized_data = mock_sd
        return contextlib.nullcontext()

    def test_status_false_removes_nothing(self) -> None:
        """A failed prior-tx status leaves ``shared_state[DONE_TASKS]`` untouched."""
        b = self._make_b()
        seeded = [{"request_id": "r1", "tool": "t1"}]
        b.context.shared_state[DONE_TASKS] = list(seeded)
        with patch.object(b, "check_last_tx_status", return_value=(False, "")):
            result = _run_gen(b.handle_submitted_tasks())
        assert result is None
        assert b.context.shared_state[DONE_TASKS] == seeded

    def test_status_true_empty_tasks(self) -> None:
        """Test status true empty tasks."""
        b = self._make_b()
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=[]),
        ):
            result = _run_gen(b.handle_submitted_tasks())
        assert result is None

    def test_status_true_with_tasks_no_block_number(self) -> None:
        """The task is pruned from shared_state and its histogram fires."""
        task = {"request_id": "r1", "tool": "t1", "start_time": time.perf_counter()}
        b = self._make_b()
        b.context.shared_state[DONE_TASKS] = [task]
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["r1"]),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram") as mock_hist,
        ):
            result = _run_gen(b.handle_submitted_tasks())
        assert result is None
        # End-to-end contract: the submitted id is gone from shared_state.
        assert b.context.shared_state[DONE_TASKS] == []
        # Histogram MUST fire for the task in shared_state; a regression
        # that flips the ``if task is None`` guard would silently skip
        # the emit without this assertion.
        mock_hist.assert_called_once()
        _, kwargs = mock_hist.call_args
        assert kwargs["tool"] == "t1"

    def test_status_true_with_tasks_and_block_number(self) -> None:
        """Same as above but with a block number → gauge fires too."""
        task = {"request_id": "r1", "tool": "t1", "start_time": time.perf_counter()}
        b = self._make_b()
        b.context.shared_state[DONE_TASKS] = [task]
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["r1"]),
            patch.object(
                b, "_fetch_tx_block_number", side_effect=_gen_returning(12345)
            ),
            patch.object(b, "observe_histogram") as mock_hist,
            patch.object(b, "set_gauge") as mock_gauge,
        ):
            result = _run_gen(b.handle_submitted_tasks())
        assert result is None
        assert b.context.shared_state[DONE_TASKS] == []
        mock_hist.assert_called_once()
        _, kwargs = mock_hist.call_args
        assert kwargs["tool"] == "t1"
        mock_gauge.assert_called_once()

    def test_reads_submitted_request_ids_when_present(self) -> None:
        """Primary path: the id list drives the shared_state prune."""
        task = {"request_id": "r1", "tool": "t1", "start_time": time.perf_counter()}
        other = {"request_id": "r2", "tool": "t2", "start_time": time.perf_counter()}
        b = self._make_b()
        b.context.shared_state[DONE_TASKS] = [task, other]
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["r1"]),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram"),
        ):
            _run_gen(b.handle_submitted_tasks())
        # r1 pruned, r2 kept.
        assert b.context.shared_state[DONE_TASKS] == [other]

    def test_empty_submitted_ids_is_noop(self) -> None:
        """An empty id list → early return, shared_state untouched."""
        b = self._make_b()
        seeded = [{"request_id": "r1", "tool": "t1"}]
        b.context.shared_state[DONE_TASKS] = list(seeded)
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=[]),
        ):
            _run_gen(b.handle_submitted_tasks())
        assert b.context.shared_state[DONE_TASKS] == seeded

    def test_submitted_ids_pruned_from_predict_api_event_cache(self) -> None:
        """Post-settlement path drops submitted ids from ``PREDICT_API_EVENTS``.

        Anchors the prune to ``handle_submitted_tasks`` (the only
        caller that has proof ``PostTxSettlementBehaviour`` already
        POSTed). Guards against a regression that removes the pop
        loop and silently leaks one 30-60 KB event per delivered
        task until the 24h TTL fires.
        """
        now = time.time()
        task = {"request_id": "r1", "tool": "t1", "start_time": time.perf_counter()}
        b = self._make_b()
        b.context.shared_state[DONE_TASKS] = [task]
        b.context.shared_state[PREDICT_API_EVENTS] = {
            "r1": {"event": {"src": "off"}, "written_at": now},
            "r2": {"event": {"src": "off"}, "written_at": now},
        }
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["r1"]),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram"),
        ):
            _run_gen(b.handle_submitted_tasks())
        surviving = b.context.shared_state[PREDICT_API_EVENTS]
        assert "r1" not in surviving
        assert "r2" in surviving

    def test_histogram_skipped_when_task_absent_from_shared_state(self) -> None:
        """Skip the histogram when the task is absent from shared state.

        The prune loop still runs (the delivery landed on-chain);
        only the timing metric is dropped for that entry. Guards the
        ``if task is None`` continue branch so a regression that
        flips the guard would surface here instead of silently
        emitting garbage timings.
        """
        b = self._make_b()
        b.context.shared_state[DONE_TASKS] = []  # id present in ids, absent here
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["r1"]),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram") as mock_hist,
        ):
            _run_gen(b.handle_submitted_tasks())
        mock_hist.assert_not_called()
        # Prune still ran (no-op here since shared_state was empty).
        assert b.context.shared_state[DONE_TASKS] == []

    @pytest.mark.parametrize(
        "task",
        [
            pytest.param(
                {"request_id": "r1", "start_time": 0.0},
                id="tool-missing",
            ),
            pytest.param(
                {"request_id": "r1", "tool": "t1"},
                id="start_time-missing",
            ),
        ],
    )
    def test_histogram_skipped_when_task_missing_tool_or_start_time(
        self, task: Dict[str, Any]
    ) -> None:
        """Skip the histogram when ``tool`` or ``start_time`` is absent.

        Task-execution failures produce entries without ``tool``, and
        early-abort paths can produce entries without ``start_time``.
        Emitting a histogram sample against either as ``None`` would
        push a nonsense label / negative duration into the metric.
        Both halves of the guard are exercised so a mutation that
        weakens either half surfaces here.

        :param task: parametrised done-task shape (missing ``tool``
            in one case, missing ``start_time`` in the other).
        """
        b = self._make_b()
        b.context.shared_state[DONE_TASKS] = [task]
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["r1"]),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram") as mock_hist,
        ):
            _run_gen(b.handle_submitted_tasks())
        mock_hist.assert_not_called()
        # Prune still ran end-to-end despite the metric skip.
        assert b.context.shared_state[DONE_TASKS] == []

    def test_prune_acquires_done_tasks_lock(self) -> None:
        """The live prune path MUST hold ``done_tasks_lock``.

        Without this, dropping the ``with`` around the prune would
        pass every other test in the suite silently — the background
        executor's concurrent append could then torn-read the metrics
        loop's snapshot. Directly assert the lock is entered.
        """
        b = self._make_b()
        b.context.shared_state[DONE_TASKS] = [
            {"request_id": "r1", "tool": "t1", "start_time": time.perf_counter()},
        ]
        mock_lock = MagicMock()
        mock_lock.__enter__ = MagicMock(return_value=None)
        mock_lock.__exit__ = MagicMock(return_value=None)
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["r1"]),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram"),
            patch.object(b, "done_tasks_lock", return_value=mock_lock),
        ):
            _run_gen(b.handle_submitted_tasks())
        mock_lock.__enter__.assert_called_once()
        mock_lock.__exit__.assert_called_once()

    def test_str_normalisation_matches_legacy_int_on_live_path(self) -> None:
        """Live prune path str-normalises the shared_state side of the match.

        The reviewer flagged that ``0518c00e`` moved the prune inline
        and the only test guarding the ``str()`` normalisation lived
        on ``remove_tasks_by_id`` (which the live path used to
        bypass). After the consolidation the live path calls
        ``remove_tasks_by_id`` again, but pin it end-to-end here so a
        future re-inlining that drops the normalisation surfaces.
        """
        b = self._make_b()
        # Shared state carries the legacy ``int`` shape; the incoming
        # id list is ``List[str]`` per the type contract.
        b.context.shared_state[DONE_TASKS] = [
            {"request_id": 5, "tool": "t1", "start_time": time.perf_counter()},
        ]
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["5"]),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram"),
        ):
            _run_gen(b.handle_submitted_tasks())
        assert b.context.shared_state[DONE_TASKS] == []

    def test_prune_runs_before_block_number_fetch(self) -> None:
        """The prune completes before the ``_fetch_tx_block_number`` yield.

        A cancellation at the yield must not leave the delivered
        batch un-pruned. Sending ``GeneratorExit`` at the first yield
        would mid-execute the metrics block and prune only if either
        happens after the yield. Pin the invariant by asserting that
        with the yield replaced by a raise, ``shared_state`` is
        already pruned.
        """
        b = self._make_b()
        b.context.shared_state[DONE_TASKS] = [
            {"request_id": "r1", "tool": "t1", "start_time": time.perf_counter()},
        ]

        def _raising_yield(_tx_hash: str) -> Generator[None, None, None]:
            if False:
                yield  # pragma: no cover - satisfy typing
            raise RuntimeError("simulated yield failure")

        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            self._patch_sd(b, submitted_ids=["r1"]),
            patch.object(b, "_fetch_tx_block_number", side_effect=_raising_yield),
            patch.object(b, "observe_histogram"),
        ):
            with pytest.raises(RuntimeError, match="simulated yield failure"):
                _run_gen(b.handle_submitted_tasks())
        # If the prune had been moved below the yield, this would
        # still be ``[{'request_id': 'r1', ...}]``.
        assert b.context.shared_state[DONE_TASKS] == []


# ---------------------------------------------------------------------------
# End-to-end hand-off contract (round-side write ↔ behaviour-side read)
# ---------------------------------------------------------------------------


class TestSubmittedRequestIdsRoundTrip:
    """Pins the write→read hand-off using real ``SynchronizedData``.

    The other behaviour-side tests replace ``synchronized_data`` with
    a ``MagicMock``; that leaves the real property (including its
    ``list[str]`` validation) unexercised on the behaviour path, so a
    rename or deletion of the property would pass silently. This
    class exercises the actual round writer, feeds the resulting
    synced data to the behaviour, and asserts the prune reaches
    ``shared_state[DONE_TASKS]``.
    """

    def _make_sync_data_with_ids(self, ids: List[str]) -> Any:
        """Build a real ``SynchronizedData`` carrying ``submitted_request_ids``."""

        data: dict = {
            "participants": [["agent-0", "agent-1", "agent-2"]],
            "consensus_threshold": [3],
            "all_participants": [["agent-0", "agent-1", "agent-2"]],
            get_name(SynchronizedData.final_tx_hash): ["0xhash"],
            get_name(SynchronizedData.submitted_request_ids): [ids],
        }
        return SynchronizedData(AbciAppDB(data))

    def test_end_to_end_prune_using_real_synchronized_data(self) -> None:
        """A real ``SynchronizedData`` drives the prune to shared_state.

        Round writer → behaviour reader → shared_state prune. If the
        property name or ``list[str]`` validation changes, this test
        catches the drift.
        """
        ctx = _make_full_ctx()
        ctx.shared_state["mech_delivery_last_block_number"] = MagicMock()
        b = _DummyPooling(name="b", skill_context=ctx)
        b._synchronized_data = self._make_sync_data_with_ids(["req-a", "req-b"])
        b.context.shared_state[DONE_TASKS] = [
            {"request_id": "req-a", "tool": "t1", "start_time": time.perf_counter()},
            {"request_id": "req-b", "tool": "t2", "start_time": time.perf_counter()},
            {"request_id": "req-keep", "tool": "t3"},
        ]
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram"),
        ):
            _run_gen(b.handle_submitted_tasks())
        remaining_ids = [
            task["request_id"] for task in b.context.shared_state[DONE_TASKS]
        ]
        assert remaining_ids == ["req-keep"]

    def test_skipped_task_survives_settlement_end_to_end(self) -> None:
        """Round writer → behaviour reader: a sim-skipped task is NOT pruned.

        ``PostTxSettlementRound`` hands off only ``tx_included_request_ids``.
        A task that was pooled but left out of the multisend must still be
        in ``shared_state[DONE_TASKS]`` afterwards so it is re-pooled.
        """
        from packages.valory.skills.task_submission_abci.payloads import (
            PostTxSettlementPayload,
        )
        from packages.valory.skills.task_submission_abci.rounds import (
            PostTxSettlementRound,
            SynchronizedData,
        )

        participants = ["agent-0", "agent-1", "agent-2"]
        done = [{"request_id": "req-a"}, {"request_id": "req-skipped"}]
        db = AbciAppDB(
            {
                "participants": [participants],
                "consensus_threshold": [3],
                "all_participants": [participants],
                get_name(SynchronizedData.final_tx_hash): ["0xhash"],
                get_name(SynchronizedData.done_tasks): [done],
                get_name(SynchronizedData.tx_included_request_ids): [["req-a"]],
            }
        )
        round_ = PostTxSettlementRound(
            synchronized_data=SynchronizedData(db), context=MagicMock()
        )
        round_.collection = {
            p: PostTxSettlementPayload(sender=p, content="done") for p in participants
        }
        result = round_.end_block()
        assert result is not None
        new_sd, _ = result

        ctx = _make_full_ctx()
        ctx.shared_state["mech_delivery_last_block_number"] = MagicMock()
        b = _DummyPooling(name="b", skill_context=ctx)
        b._synchronized_data = new_sd
        b.context.shared_state[DONE_TASKS] = [
            {"request_id": "req-a", "tool": "t1", "start_time": time.perf_counter()},
            {
                "request_id": "req-skipped",
                "tool": "t2",
                "start_time": time.perf_counter(),
            },
        ]
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram"),
        ):
            _run_gen(b.handle_submitted_tasks())
        remaining_ids = [
            task["request_id"] for task in b.context.shared_state[DONE_TASKS]
        ]
        assert remaining_ids == ["req-skipped"]


class TestHandleSubmittedTasksMetrics:
    """``handle_submitted_tasks`` labels settlement metrics by path."""

    def _make_b(self, tasks: List[Dict[str, Any]]) -> "_DummyPooling":
        ctx = _make_full_ctx()
        ctx.shared_state["mech_delivery_last_block_number"] = MagicMock()
        b = _DummyPooling(name="b", skill_context=ctx)
        b.context.shared_state[DONE_TASKS] = tasks
        mock_sd = MagicMock()
        mock_sd.submitted_request_ids = [str(t["request_id"]) for t in tasks]
        b._synchronized_data = mock_sd
        return b

    @pytest.mark.parametrize(
        "is_offchain, expected_source",
        [(True, SOURCE_OFFCHAIN), (False, SOURCE_ONCHAIN), (None, SOURCE_ONCHAIN)],
        ids=["offchain", "onchain", "flag-missing"],
    )
    def test_delivery_time_carries_source(
        self, is_offchain: Optional[bool], expected_source: str
    ) -> None:
        """The delivery-time histogram splits by ``source``.

        :param is_offchain: the task's ``is_offchain`` flag (``None`` = absent).
        :param expected_source: the label value that must be emitted.
        """
        task: Dict[str, Any] = {
            "request_id": "r1",
            "tool": "t1",
            "start_time": time.perf_counter(),
            MECH_ADDRESS: "0xMECH",
        }
        if is_offchain is not None:
            task[IS_OFFCHAIN] = is_offchain
        b = self._make_b([task])
        with (
            patch.object(b, "check_last_tx_status", return_value=(True, "0xhash")),
            patch.object(b, "_fetch_tx_block_number", side_effect=_gen_returning(None)),
            patch.object(b, "observe_histogram") as mock_hist,
        ):
            _run_gen(b.handle_submitted_tasks())
        _, kwargs = mock_hist.call_args
        assert kwargs["source"] == expected_source


class TestCountSettledFromSyncedData:
    """``settled`` is counted from synced data so it survives an executor restart."""

    _ME = "0xSELF"

    def _make_self(
        self,
        done_tasks: List[Dict[str, Any]],
        included: List[str],
        tx_hash: str = "0xTX",
    ) -> Any:
        self_ = SimpleNamespace(
            synchronized_data=SimpleNamespace(
                done_tasks=done_tasks,
                tx_included_request_ids=included,
                final_tx_hash=tx_hash,
            ),
            context=SimpleNamespace(agent_address=self._ME, shared_state={}),
            count_settlement=MagicMock(),
            metrics_mech_label=lambda: "0xLABEL",
        )
        return self_

    @staticmethod
    def _task(rid: str, executor: str, **extra: Any) -> Dict[str, Any]:
        return {"request_id": rid, "task_executor_address": executor, **extra}

    def test_counts_own_included_tasks_with_source_and_mech(self) -> None:
        """Only this agent's tasks that were in the tx are counted, once each."""
        done = [
            self._task("r-off", self._ME, is_offchain=True, mech_address="0xM1"),
            self._task("r-on", self._ME),
            self._task("r-other", "0xOTHER", is_offchain=True),
            self._task("r-skipped", self._ME, is_offchain=True),
        ]
        self_ = self._make_self(done, included=["r-off", "r-on", "r-other"])
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        assert self_.count_settlement.call_args_list == [
            call(SETTLEMENT_OUTCOME_SETTLED, SOURCE_OFFCHAIN, "0xM1"),
            call(SETTLEMENT_OUTCOME_SETTLED, SOURCE_ONCHAIN, "0xLABEL"),
        ]

    def test_nothing_included_counts_nothing(self) -> None:
        """Delivery-rate settlement and all-skipped periods count no settled tasks."""
        self_ = self._make_self([self._task("r1", self._ME)], included=[])
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        self_.count_settlement.assert_not_called()

    def test_int_request_id_matches_str_included_id(self) -> None:
        """On-chain ids are ``int`` on the task and ``str`` in the envelope."""
        self_ = self._make_self([self._task(cast(str, 42), self._ME)], included=["42"])
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        self_.count_settlement.assert_called_once()

    def test_missing_executor_address_is_not_counted(self) -> None:
        """A task without an executor stamp is nobody's to count."""
        self_ = self._make_self([{"request_id": "r1"}], included=["r1"])
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        self_.count_settlement.assert_not_called()

    def test_round_re_entry_counts_the_same_tx_once(self) -> None:
        """The post-settlement round self-loops; the same tx hash is counted once."""
        self_ = self._make_self([self._task("r1", self._ME)], included=["r1"])
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        self_.count_settlement.assert_called_once()
        assert self_.context.shared_state[SETTLED_COUNTED_TX_KEY] == "0xTX"

    def test_a_new_tx_hash_is_counted_again(self) -> None:
        """The guard is per confirmed tx, not a one-shot latch."""
        self_ = self._make_self([self._task("r1", self._ME)], included=["r1"])
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        self_.synchronized_data.final_tx_hash = "0xTX2"
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        assert self_.count_settlement.call_count == 2


class TestCountSettlement:
    """``count_settlement`` forwards bounded labels to the module counter."""

    def test_increments_with_chain_and_mech_labels(self) -> None:
        """Labels come from params + the caller; ``amount`` is the increment."""
        b = _DummyPooling(name="b", skill_context=_make_full_ctx())
        with patch.object(beh_mod.mech_settlement_total, "labels") as mock_labels:
            b.count_settlement(SETTLEMENT_OUTCOME_SETTLED, SOURCE_OFFCHAIN, "0xM", 3)
        mock_labels.assert_called_once_with(
            outcome=SETTLEMENT_OUTCOME_SETTLED,
            source=SOURCE_OFFCHAIN,
            chain="100",
            mech_address="0xm",
        )
        mock_labels.return_value.inc.assert_called_once_with(3)

    @pytest.mark.parametrize("amount", [0, -1])
    def test_non_positive_amount_is_noop(self, amount: int) -> None:
        """A zero / negative count never touches the counter.

        :param amount: the increment to request.
        """
        b = _DummyPooling(name="b", skill_context=_make_full_ctx())
        with patch.object(beh_mod.mech_settlement_total, "labels") as mock_labels:
            b.count_settlement(
                SETTLEMENT_OUTCOME_SIM_FAILED, SOURCE_ONCHAIN, "0xM", amount
            )
        mock_labels.assert_not_called()


class TestLocalSettlementCounting:
    """Settlement outcomes are attributed only to the agent that executed the task."""

    def _make_b(self, local_ids: List[str]) -> "_DummyTransPrep":
        ctx = _make_full_ctx(done_tasks=[{"request_id": rid} for rid in local_ids])
        return _DummyTransPrep(name="b", skill_context=ctx)

    def test_local_request_ids_filters_to_locally_held_tasks(self) -> None:
        """Only ids present in this agent's DONE_TASKS come back, as ``str``."""
        b = self._make_b(["r1", "r3"])
        assert b.local_request_ids(["r1", "r2", "r3", "r4"]) == {"r1", "r3"}
        assert b.local_request_ids([]) == set()

    def test_count_local_settlement_uses_local_subset_size(self) -> None:
        """The increment is the number of locally held ids, not the batch size."""
        b = self._make_b(["r1"])
        with patch.object(b, "count_settlement") as mock_count:
            b.count_local_settlement(
                SETTLEMENT_OUTCOME_CONTRACT_ERROR, SOURCE_OFFCHAIN, "0xM", ["r1", "r2"]
            )
        mock_count.assert_called_once_with(
            SETTLEMENT_OUTCOME_CONTRACT_ERROR, SOURCE_OFFCHAIN, "0xM", 1
        )

    def test_metrics_mech_label_prefers_marketplace_mech(self) -> None:
        """The label matches the task_execution side: marketplace mech first."""
        ctx = _make_full_ctx(
            mech_to_config={
                "0xlegacy": SimpleNamespace(is_marketplace_mech=False),
                "0xmarket": SimpleNamespace(is_marketplace_mech=True),
            }
        )
        b = _DummyTransPrep(name="b", skill_context=ctx)
        assert b.metrics_mech_label() == "0xmarket"


class TestNoteSettlementSkipped:
    """Per-period retry charge and one-at-a-time drop for tasks whose deliver simulation failed."""

    PERIOD = 5

    @staticmethod
    def _task(
        request_id: str, attempts: Optional[int] = None, nonce: int = 7
    ) -> Dict[str, Any]:
        task: Dict[str, Any] = {
            "request_id": request_id,
            IS_OFFCHAIN: True,
            SENDER: "0xSENDER",
            NONCE: nonce,
            "tool": "t1",
        }
        if attempts is not None:
            task[SETTLEMENT_ATTEMPTS_KEY] = attempts
        return task

    def _make_b(self, local_tasks: List[Dict[str, Any]]) -> "_DummyTransPrep":
        ctx = _make_full_ctx(done_tasks=local_tasks)
        ctx.shared_state[SETTLING_NONCES_BY_SENDER] = {"0xSENDER": {7, 8}}
        return _DummyTransPrep(name="b", skill_context=ctx)

    def _skip(self, b: Any, ids: List[str], period: int = PERIOD) -> MagicMock:
        with patch.object(b, "count_settlement") as mock_count:
            b.note_settlement_skipped(ids, SOURCE_OFFCHAIN, "0xMECH", period)
        return mock_count

    @staticmethod
    def _amounts(mock_count: MagicMock) -> Dict[str, int]:
        return {c.args[0]: c.args[3] for c in mock_count.call_args_list}

    def test_first_skip_stamps_attempt_and_keeps_task(self) -> None:
        """One failure: attempt count becomes 1, task stays, counted as sim_failed."""
        b = self._make_b([self._task("r1")])
        mock_count = self._skip(b, ["r1"])
        local = b.context.shared_state[DONE_TASKS]
        assert [t["request_id"] for t in local] == ["r1"]
        assert local[0][SETTLEMENT_ATTEMPTS_KEY] == 1
        assert local[0][SETTLEMENT_ATTEMPT_PERIOD_KEY] == self.PERIOD
        assert b.context.shared_state[SETTLING_NONCES_BY_SENDER] == {"0xSENDER": {7, 8}}
        assert self._amounts(mock_count) == {
            SETTLEMENT_OUTCOME_SIM_FAILED: 1,
            SETTLEMENT_OUTCOME_DROPPED: 0,
        }

    def test_re_entry_in_the_same_period_charges_nothing(self) -> None:
        """A tx-prep round re-run at the same height must not burn a second attempt.

        The round self-loops on its 60s timeout and the framework rebuilds the
        behaviour, so the whole builder runs again against the same local task.
        """
        b = self._make_b([self._task("r1")])
        self._skip(b, ["r1"])
        second = self._skip(b, ["r1"])
        local = b.context.shared_state[DONE_TASKS]
        assert local[0][SETTLEMENT_ATTEMPTS_KEY] == 1
        assert self._amounts(second) == {
            SETTLEMENT_OUTCOME_SIM_FAILED: 0,
            SETTLEMENT_OUTCOME_DROPPED: 0,
        }

    def test_next_period_charges_a_second_attempt(self) -> None:
        """A new period is a new attempt."""
        b = self._make_b([self._task("r1")])
        self._skip(b, ["r1"], period=1)
        self._skip(b, ["r1"], period=2)
        assert b.context.shared_state[DONE_TASKS][0][SETTLEMENT_ATTEMPTS_KEY] == 2

    def test_cap_burns_only_across_periods_never_within_one(self) -> None:
        """MAX re-entries in one period leave the task queued at attempt 1."""
        b = self._make_b([self._task("r1")])
        for _ in range(MAX_SETTLEMENT_ATTEMPTS + 1):
            self._skip(b, ["r1"])
        local = b.context.shared_state[DONE_TASKS]
        assert [t["request_id"] for t in local] == ["r1"]
        assert local[0][SETTLEMENT_ATTEMPTS_KEY] == 1

    def test_reaching_the_cap_drops_task_and_releases_settling_nonce(self) -> None:
        """The Nth period removes the task locally and frees its nonce slot."""
        b = self._make_b(
            [
                self._task("r1", attempts=MAX_SETTLEMENT_ATTEMPTS - 1),
                self._task("r-other", nonce=8),
            ]
        )
        mock_count = self._skip(b, ["r1"])
        local = b.context.shared_state[DONE_TASKS]
        assert [t["request_id"] for t in local] == ["r-other"]
        # Only the dropped task's nonce (7) is released; 8 belongs to another task.
        assert b.context.shared_state[SETTLING_NONCES_BY_SENDER] == {"0xSENDER": {8}}
        assert self._amounts(mock_count) == {
            SETTLEMENT_OUTCOME_DROPPED: 1,
            SETTLEMENT_OUTCOME_SIM_FAILED: 0,
        }

    def test_only_the_lowest_nonce_at_cap_is_dropped_per_period(self) -> None:
        """A whole group at the cap loses one task per period, lowest nonce first."""
        b = self._make_b(
            [
                self._task("r-late", attempts=MAX_SETTLEMENT_ATTEMPTS - 1, nonce=9),
                self._task("r-early", attempts=MAX_SETTLEMENT_ATTEMPTS - 1, nonce=7),
                self._task("r-young", attempts=0, nonce=8),
            ]
        )
        mock_count = self._skip(b, ["r-late", "r-early", "r-young"])
        local = b.context.shared_state[DONE_TASKS]
        assert [t["request_id"] for t in local] == ["r-late", "r-young"]
        # The survivor at the cap keeps its count and is retried, not reset.
        assert local[0][SETTLEMENT_ATTEMPTS_KEY] == MAX_SETTLEMENT_ATTEMPTS
        assert self._amounts(mock_count) == {
            SETTLEMENT_OUTCOME_DROPPED: 1,
            SETTLEMENT_OUTCOME_SIM_FAILED: 2,
        }

    def test_onchain_task_without_nonce_is_dropped_by_position(self) -> None:
        """On-chain groups have no wire nonce; the first candidate goes."""
        first = {"request_id": 1, SETTLEMENT_ATTEMPTS_KEY: MAX_SETTLEMENT_ATTEMPTS - 1}
        second = {"request_id": 2, SETTLEMENT_ATTEMPTS_KEY: MAX_SETTLEMENT_ATTEMPTS - 1}
        b = self._make_b([first, second])
        with patch.object(b, "count_settlement") as mock_count:
            b.note_settlement_skipped(["1", "2"], SOURCE_ONCHAIN, "0xMECH", self.PERIOD)
        assert [t["request_id"] for t in b.context.shared_state[DONE_TASKS]] == [2]
        assert self._amounts(mock_count) == {
            SETTLEMENT_OUTCOME_DROPPED: 1,
            SETTLEMENT_OUTCOME_SIM_FAILED: 1,
        }
        assert mock_count.call_args_list[0].args[1] == SOURCE_ONCHAIN

    def test_below_cap_does_not_drop(self) -> None:
        """Attempts at cap-2 become cap-1 after this skip: still retried next period."""
        b = self._make_b([self._task("r1", attempts=MAX_SETTLEMENT_ATTEMPTS - 2)])
        self._skip(b, ["r1"])
        local = b.context.shared_state[DONE_TASKS]
        assert len(local) == 1
        assert local[0][SETTLEMENT_ATTEMPTS_KEY] == MAX_SETTLEMENT_ATTEMPTS - 1

    def test_non_owner_agent_changes_nothing_and_counts_nothing(self) -> None:
        """An agent without the task locally leaves shared state alone and counts 0."""
        b = self._make_b([self._task("r-unrelated")])
        mock_count = self._skip(b, ["r1", "r2"])
        local = b.context.shared_state[DONE_TASKS]
        assert [t["request_id"] for t in local] == ["r-unrelated"]
        assert SETTLEMENT_ATTEMPTS_KEY not in local[0]
        assert self._amounts(mock_count) == {
            SETTLEMENT_OUTCOME_DROPPED: 0,
            SETTLEMENT_OUTCOME_SIM_FAILED: 0,
        }

    def test_empty_id_list_is_noop(self) -> None:
        """Nothing skipped → nothing stamped, nothing counted."""
        b = self._make_b([self._task("r1")])
        mock_count = self._skip(b, [])
        assert SETTLEMENT_ATTEMPTS_KEY not in b.context.shared_state[DONE_TASKS][0]
        mock_count.assert_not_called()


class TestOffchainUnsettledGauges:
    """The delivered-but-unsettled backlog gauges published at pooling time."""

    def _make_b(self) -> "_DummyPooling":
        return _DummyPooling(name="b", skill_context=_make_full_ctx())

    def test_counts_only_offchain_and_reports_oldest_age(self) -> None:
        """On-chain tasks are ignored; age is measured from the oldest stamp."""
        b = self._make_b()
        now = time.time()
        done = [
            {"request_id": "on", IS_OFFCHAIN: False, ENQUEUED_AT_LOCAL: now - 999},
            {"request_id": "a", IS_OFFCHAIN: True, ENQUEUED_AT_LOCAL: now - 120},
            {"request_id": "b", IS_OFFCHAIN: True, ENQUEUED_AT_LOCAL: now - 30},
        ]
        with patch.object(b, "set_gauge") as mock_gauge:
            b.update_offchain_unsettled_gauges(done)
        calls = {c.args[0]: (c.args[1], c.kwargs) for c in mock_gauge.call_args_list}
        count_value, count_labels = calls[beh_mod.mech_offchain_unsettled_delivered]
        age_value, _ = calls[beh_mod.mech_offchain_unsettled_oldest_age_seconds]
        assert count_value == 2
        assert count_labels == {"chain": "100", "mech_address": "0xmech"}
        assert 119 <= age_value <= 121

    def test_empty_backlog_publishes_zeros(self) -> None:
        """No off-chain tasks → both gauges 0 (not stale, not skipped)."""
        b = self._make_b()
        with patch.object(b, "set_gauge") as mock_gauge:
            b.update_offchain_unsettled_gauges([{"request_id": "on"}])
        values = {c.args[0]: c.args[1] for c in mock_gauge.call_args_list}
        assert values[beh_mod.mech_offchain_unsettled_delivered] == 0
        assert values[beh_mod.mech_offchain_unsettled_oldest_age_seconds] == 0

    def test_missing_stamp_does_not_break_age(self) -> None:
        """A task without a receive stamp still counts but is ignored for age."""
        b = self._make_b()
        done = [
            {"request_id": "a", IS_OFFCHAIN: True},
            {"request_id": "b", IS_OFFCHAIN: True, ENQUEUED_AT_LOCAL: "bad"},
        ]
        with patch.object(b, "set_gauge") as mock_gauge:
            b.update_offchain_unsettled_gauges(done)
        values = {c.args[0]: c.args[1] for c in mock_gauge.call_args_list}
        assert values[beh_mod.mech_offchain_unsettled_delivered] == 2
        assert values[beh_mod.mech_offchain_unsettled_oldest_age_seconds] == 0

    def test_get_payload_content_publishes_gauges(self) -> None:
        """The pooling payload path is what refreshes the gauges each period."""
        b = self._make_b()
        b._synchronized_data = _synced_data_for(agents=1)
        done = [{"request_id": "a", IS_OFFCHAIN: True}]
        with (
            patch.object(b, "get_done_tasks", side_effect=_gen_returning(done)),
            patch.object(b, "update_offchain_unsettled_gauges") as mock_update,
        ):
            payload = _run_gen(b.get_payload_content())
        assert json.loads(payload) == done
        mock_update.assert_called_once_with(done)


# ---------------------------------------------------------------------------
# DeliverBehaviour._get_current_delivery_report
# ---------------------------------------------------------------------------


class TestGetCurrentDeliveryReport:
    """Test Get Current Delivery Report."""

    def _make_b(self) -> "_DummyDeliver":
        ctx = _make_full_ctx()
        b = _DummyDeliver(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        return b

    def _patch_sd(self, b: Any) -> Any:
        return contextlib.nullcontext()

    def test_returns_none_on_contract_error(self) -> None:
        """Test returns none on contract error."""
        b = self._make_b()
        with (
            self._patch_sd(b),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
        ):
            result = _run_gen(b._get_current_delivery_report())
        assert result is None

    def test_returns_empty_dict_for_zero_ipfs_hash(self) -> None:
        """Test returns empty dict for zero ipfs hash."""
        b = self._make_b()
        msg = _state_contract_msg({"data": ZERO_IPFS_HASH})
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
        ):
            result = _run_gen(b._get_current_delivery_report())
        assert result == {}

    def test_returns_none_when_ipfs_fetch_fails(self) -> None:
        """Test returns none when ipfs fetch fails."""
        b = self._make_b()
        # Use a real CIDv1 hash string that CID.from_string can parse
        valid_cid = "bafybeigdyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbzdi"
        msg = _state_contract_msg({"data": valid_cid})
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
            patch.object(b, "get_from_ipfs", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b._get_current_delivery_report())
        assert result is None

    def test_returns_usage_data_on_success(self) -> None:
        """Test returns usage data on success."""
        b = self._make_b()
        valid_cid = "bafybeigdyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbzdi"
        msg = _state_contract_msg({"data": valid_cid})
        usage_data = {"agent-0": {"tool-a": 3}}
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
            patch.object(b, "get_from_ipfs", side_effect=_gen_returning(usage_data)),
        ):
            result = _run_gen(b._get_current_delivery_report())
        assert result == usage_data


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_balance
# ---------------------------------------------------------------------------


class TestGetBalance:
    """Test Get Balance."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_none_on_ledger_error(self) -> None:
        """Test returns none on ledger error."""
        b = self._make_b()
        with patch.object(
            b,
            "get_ledger_api_response",
            side_effect=_gen_returning(_error_ledger_msg()),
        ):
            result = _run_gen(b._get_balance("0xAGENT"))
        assert result is None

    def test_returns_balance_on_success(self) -> None:
        """Test returns balance on success."""
        b = self._make_b()
        msg = _state_ledger_msg({"get_balance_result": 500})
        with patch.object(
            b, "get_ledger_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_balance("0xAGENT"))
        assert result == 500


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_mech_payment_type
# ---------------------------------------------------------------------------


class TestGetMechPaymentType:
    """Test Get Mech Payment Type."""

    def test_shortcut_when_payment_model_set(self) -> None:
        """Test shortcut when payment model set."""
        # When payment_model is set and address matches agent_mech_contract_address
        payment_type = b"\x00" * 32
        ctx = _make_full_ctx(payment_model=payment_type)
        ctx.params.agent_mech_contract_address = "0xPRIMARY"
        ctx.params.agent_mech_contract_addresses = ["0xPRIMARY"]
        b = _DummyFunds(name="b", skill_context=ctx)
        # _get_mech_payment_type is a generator function; when shortcut path taken, no yields
        result = _run_gen(b._get_mech_payment_type("0xPRIMARY"))
        assert result == payment_type

    def test_fetches_via_contract_api_on_non_primary(self) -> None:
        """Test fetches via contract api on non primary."""
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        mech_type_bytes = b"\xab" * 32
        msg = _state_contract_msg({"mech_type": mech_type_bytes})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_mech_payment_type("0xOTHER"))
        assert result == mech_type_bytes


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_balance_tracker_address
# ---------------------------------------------------------------------------


class TestGetBalanceTrackerAddress:
    """Test Get Balance Tracker Address."""

    def test_returns_address_on_success(self) -> None:
        """Test returns address on success."""
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        msg = _state_contract_msg({"data": "0xTRACKER"})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_balance_tracker_address(b"\x00" * 32))
        assert result == "0xTRACKER"


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._adjust_mech_balance
# ---------------------------------------------------------------------------


class TestAdjustMechBalance:
    """Test Adjust Mech Balance."""

    def test_adjusts_balance_by_token_credit_ratio(self) -> None:
        """Test adjusts balance by token credit ratio."""
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        ratio = 2 * (10**18)  # ratio * mech_balance // 1e18 = 2 * mech_balance
        msg = _state_contract_msg({"token_credit_ratio": ratio})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._adjust_mech_balance("0xTRACKER", 100))
        assert result == 200


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_mech_info
# ---------------------------------------------------------------------------


class TestGetMechInfo:
    """Test Get Mech Info."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_none_when_mech_type_none(self) -> None:
        """Test returns none when mech type none."""
        b = self._make_b()
        with patch.object(
            b, "_get_mech_payment_type", side_effect=_gen_returning(None)
        ):
            result = _run_gen(b._get_mech_info("0xMECH"))
        assert result is None

    def test_returns_none_when_tracker_address_none(self) -> None:
        """Test returns none when tracker address none."""
        b = self._make_b()
        with (
            patch.object(
                b, "_get_mech_payment_type", side_effect=_gen_returning(b"\x00" * 32)
            ),
            patch.object(
                b, "_get_balance_tracker_address", side_effect=_gen_returning(None)
            ),
        ):
            result = _run_gen(b._get_mech_info("0xMECH"))
        assert result is None

    def test_returns_tuple_on_success(self) -> None:
        """Test returns tuple on success."""
        b = self._make_b()
        mech_type = b"\xaa" * 32
        msg = _state_contract_msg({"mech_balance": 999})
        with (
            patch.object(
                b, "_get_mech_payment_type", side_effect=_gen_returning(mech_type)
            ),
            patch.object(
                b, "_get_balance_tracker_address", side_effect=_gen_returning("0xTRACK")
            ),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
        ):
            result = _run_gen(b._get_mech_info("0xMECH"))
        assert result == (mech_type, "0xTRACK", 999)


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_process_payment_tx
# ---------------------------------------------------------------------------


class TestGetProcessPaymentTx:
    """Test Get Process Payment Tx."""

    def test_returns_dict_on_success(self) -> None:
        """Test returns dict on success."""
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        tx_data = b"\xde\xad"
        msg = _state_contract_msg({"data": tx_data, "simulation_ok": True})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_process_payment_tx("0xMECH", "0xTRACK"))
        assert result["simulation_ok"] is True
        assert result["data"] == tx_data


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_fee and _get_max_fee_factor
# ---------------------------------------------------------------------------


class TestGetFeeAndMaxFeeFactor:
    """Test Get Fee And Max Fee Factor."""

    def test_get_fee_returns_int(self) -> None:
        """Test get fee returns int."""
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        msg = _state_contract_msg({"data": 250})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_fee())
        assert result == 250

    def test_get_max_fee_factor_returns_int(self) -> None:
        """Test get max fee factor returns int."""
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        msg = _state_contract_msg({"max_fee_factor": 10000})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_max_fee_factor("0xTRACK"))
        assert result == 10000


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._calculate_mech_profits
# ---------------------------------------------------------------------------


class TestCalculateMechProfits:
    """Test Calculate Mech Profits."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_none_when_fee_is_none(self) -> None:
        """Test returns none when fee is none."""
        b = self._make_b()
        with patch.object(b, "_get_fee", side_effect=_gen_returning(None)):
            result = _run_gen(b._calculate_mech_profits("0xTRACK", 1000))
        assert result is None

    def test_returns_none_when_max_fee_factor_is_none(self) -> None:
        """Test returns none when max fee factor is none."""
        b = self._make_b()
        with (
            patch.object(b, "_get_fee", side_effect=_gen_returning(100)),
            patch.object(b, "_get_max_fee_factor", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b._calculate_mech_profits("0xTRACK", 1000))
        assert result is None

    def test_calculates_profits_on_success(self) -> None:
        """Test calculates profits on success."""
        b = self._make_b()
        # fee=100, MAX_FEE_FACTOR=10000, mech_balance=1000
        # marketplace_fee = (1000 * 100 + (10000-1)) // 10000 = (100000 + 9999) // 10000 = 109999 // 10000 = 10
        # profits = 1000 - 10 = 990
        with (
            patch.object(b, "_get_fee", side_effect=_gen_returning(100)),
            patch.object(b, "_get_max_fee_factor", side_effect=_gen_returning(10000)),
        ):
            result = _run_gen(b._calculate_mech_profits("0xTRACK", 1000))
        assert result == 990


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._split_funds branches
# ---------------------------------------------------------------------------


class TestSplitFunds:
    """Test Split Funds."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        b.context.params.service_owner_share = 1000  # 10%
        return b

    def test_returns_none_when_service_owner_none(self) -> None:
        """Test returns none when service owner none."""
        b = self._make_b()
        with patch.object(b, "_get_service_owner", side_effect=_gen_returning(None)):
            result = _run_gen(b._split_funds(1000))
        assert result is None

    def test_returns_none_when_agent_funding_amounts_none(self) -> None:
        """Test returns none when agent funding amounts none."""
        b = self._make_b()
        with (
            patch.object(
                b, "_get_service_owner", side_effect=_gen_returning("0xOWNER")
            ),
            patch.object(
                b, "_get_agent_funding_amounts", side_effect=_gen_returning(None)
            ),
        ):
            result = _run_gen(b._split_funds(1000))
        assert result is None

    def test_returns_none_when_funds_by_operator_none(self) -> None:
        """Test returns none when funds by operator none."""
        b = self._make_b()
        with (
            patch.object(
                b, "_get_service_owner", side_effect=_gen_returning("0xOWNER")
            ),
            patch.object(
                b,
                "_get_agent_funding_amounts",
                side_effect=_gen_returning({"agent-0": 50}),
            ),
            patch.object(b, "_get_funds_by_operator", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b._split_funds(1000))
        assert result is None

    def test_proportional_split_when_agent_amounts_exceed_profits(self) -> None:
        """Test proportional split when agent amounts exceed profits."""
        b = self._make_b()
        # agent_funding_amounts = {"a0": 80, "a1": 60} → total=140 > profits=100
        # a0 share = (80 * 100) // 140 = 57, a1 share = (60 * 100) // 140 = 42
        with (
            patch.object(
                b, "_get_service_owner", side_effect=_gen_returning("0xOWNER")
            ),
            patch.object(
                b,
                "_get_agent_funding_amounts",
                side_effect=_gen_returning({"a0": 80, "a1": 60}),
            ),
        ):
            result = _run_gen(b._split_funds(100))
        assert result is not None
        # a0 share = (80 * 100) // 140 = 57, a1 share = (60 * 100) // 140 = 42
        assert result["a0"] == 57
        assert result["a1"] == 42

    def test_full_success_split(self) -> None:
        """Test full success split."""
        b = self._make_b()
        # Funding: agent-0 gets 50, total 50 <= profits 200
        # After agents: profits 150, service_owner_share 10pct = 15
        # Operator gets 135
        with (
            patch.object(
                b, "_get_service_owner", side_effect=_gen_returning("0xOWNER")
            ),
            patch.object(
                b,
                "_get_agent_funding_amounts",
                side_effect=_gen_returning({"agent-0": 50}),
            ),
            patch.object(
                b, "_get_funds_by_operator", side_effect=_gen_returning({"op-0": 135})
            ),
        ):
            result = _run_gen(b._split_funds(200))
        assert result is not None
        assert result["agent-0"] == 50
        assert result["0xOWNER"] == 15  # 10% of 150
        assert result["op-0"] == 135


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_transfer_tx
# ---------------------------------------------------------------------------


class TestGetTransferTx:
    """Test Get Transfer Tx."""

    def test_returns_dict_on_success(self) -> None:
        """Test returns dict on success."""
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        tx_data = b"\xbe\xef"
        msg = _state_contract_msg({"data": tx_data})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_transfer_tx("0xMECH", "0xRECEIVER", 100))
        assert result["to"] == "0xMECH"
        assert result["data"] == tx_data


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_token_address / _get_token_transfer_tx_data / _get_token_transfer_tx
# ---------------------------------------------------------------------------


class TestTokenTransfer:
    """Test Token Transfer."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_get_token_address_success(self) -> None:
        """Test get token address success."""
        b = self._make_b()
        msg = _state_contract_msg({"token_address": "0xTOKEN"})  # nosec B105
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_token_address("0xTRACK"))
        assert result == "0xTOKEN"

    def test_get_token_transfer_tx_data_success(self) -> None:
        """Test get token transfer tx data success."""
        b = self._make_b()
        tx_data = b"\xca\xfe"
        msg = _state_contract_msg({"data": tx_data})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(
                b._get_token_transfer_tx_data("0xTOKEN", "0xRECEIVER", 100)
            )
        assert result == tx_data

    def test_get_token_transfer_tx_returns_none_when_data_none(self) -> None:
        """Test get token transfer tx returns none when data none."""
        b = self._make_b()
        with patch.object(
            b, "_get_token_transfer_tx_data", side_effect=_gen_returning(None)
        ):
            result = _run_gen(
                b._get_token_transfer_tx("0xMECH", "0xTOKEN", "0xRECEIVER", 100)
            )
        assert result is None

    def test_get_token_transfer_tx_success(self) -> None:
        """Test get token transfer tx success."""
        b = self._make_b()
        tx_data = b"\xba\xbe"
        msg = _state_contract_msg({"data": tx_data})
        with (
            patch.object(
                b,
                "_get_token_transfer_tx_data",
                side_effect=_gen_returning(b"\xca\xfe"),
            ),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
        ):
            result = _run_gen(
                b._get_token_transfer_tx("0xMECH", "0xTOKEN", "0xRECEIVER", 100)
            )
        assert result["to"] == "0xMECH"


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_service_owner
# ---------------------------------------------------------------------------


class TestGetServiceOwner:
    """Test Get Service Owner."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_none_on_contract_error(self) -> None:
        """Test returns none on contract error."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_service_owner(1))
        assert result is None

    def test_returns_owner_on_success(self) -> None:
        """Test returns owner on success."""
        b = self._make_b()
        msg = _state_contract_msg({"service_owner": "0xOWNER"})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_service_owner(1))
        assert result == "0xOWNER"


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_funds_by_operator
# ---------------------------------------------------------------------------


class TestGetFundsByOperator:
    """Test Get Funds By Operator."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_empty_dict_when_operator_share_is_zero(self) -> None:
        """Test returns empty dict when operator share is zero."""
        b = self._make_b()
        result = _run_gen(b._get_funds_by_operator(0))
        assert result == {}

    def test_returns_none_when_reqs_by_agent_none(self) -> None:
        """Test returns none when reqs by agent none."""
        b = self._make_b()
        with patch.object(
            b, "_get_num_reqs_by_agent", side_effect=_gen_returning(None)
        ):
            result = _run_gen(b._get_funds_by_operator(100))
        assert result is None

    def test_returns_zero_per_agent_when_total_reqs_zero(self) -> None:
        """Test returns zero per agent when total reqs zero."""
        b = self._make_b()
        reqs_by_agent = {"a0": 0, "a1": 0}
        with patch.object(
            b, "_get_num_reqs_by_agent", side_effect=_gen_returning(reqs_by_agent)
        ):
            result = _run_gen(b._get_funds_by_operator(100))
        assert result == {"a0": 0, "a1": 0}

    def test_returns_none_when_accumulate_fails(self) -> None:
        """Test returns none when accumulate fails."""
        b = self._make_b()
        with (
            patch.object(
                b, "_get_num_reqs_by_agent", side_effect=_gen_returning({"a0": 5})
            ),
            patch.object(
                b, "_accumulate_reqs_by_operator", side_effect=_gen_returning(None)
            ),
        ):
            result = _run_gen(b._get_funds_by_operator(100))
        assert result is None

    def test_splits_by_operator_proportionally(self) -> None:
        """Test splits by operator proportionally."""
        b = self._make_b()
        # a0 → op0 (3 reqs), a1 → op0 (2 reqs), a2 → op1 (5 reqs)
        # after accumulate: op0→5, op1→5 (total 10)
        # share for each = (100 * 5) // 10 = 50
        with (
            patch.object(
                b,
                "_get_num_reqs_by_agent",
                side_effect=_gen_returning({"a0": 3, "a1": 2, "a2": 5}),
            ),
            patch.object(
                b,
                "_accumulate_reqs_by_operator",
                side_effect=_gen_returning({"op0": 5, "op1": 5}),
            ),
        ):
            result = _run_gen(b._get_funds_by_operator(100))
        assert result == {"op0": 50, "op1": 50}

    def test_filters_zero_address_operator(self) -> None:
        """Test filters zero address operator."""
        b = self._make_b()
        # zero address gets filtered, its reqs removed from total
        # op1→5 reqs (total valid = 5), share = (100 * 5) // 5 = 100
        with (
            patch.object(
                b,
                "_get_num_reqs_by_agent",
                side_effect=_gen_returning({"a0": 3, "a1": 5}),
            ),
            patch.object(
                b,
                "_accumulate_reqs_by_operator",
                side_effect=_gen_returning({ZERO_ADDRESS: 3, "op1": 5}),
            ),
        ):
            result = _run_gen(b._get_funds_by_operator(100))
        assert ZERO_ADDRESS not in result
        assert result["op1"] == 100


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._accumulate_reqs_by_operator
# ---------------------------------------------------------------------------


class TestAccumulateReqsByOperator:
    """Test Accumulate Reqs By Operator."""

    def test_accumulates_reqs_by_operator(self) -> None:
        """Test accumulates reqs by operator."""
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        # agent_to_operator mapping: a0→op0, a1→op0, a2→op1
        msg = _state_contract_msg({"a0": "op0", "a1": "op0", "a2": "op1"})
        reqs_by_agent = {"a0": 3, "a1": 2, "a2": 5}
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._accumulate_reqs_by_operator(reqs_by_agent))
        assert result == {"op0": 5, "op1": 5}


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour._get_agent_balances / _get_agent_funding_amounts
# ---------------------------------------------------------------------------


class TestGetAgentBalances:
    """Test Get Agent Balances."""

    def _make_b(self, participants: Any = None) -> "_DummyFunds":
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.all_participants = participants or ["a0", "a1"]
        mock_sd.mech_agent_balance = MagicMock()
        b._synchronized_data = mock_sd
        return b

    def _patch_sd(self, b: Any) -> Any:
        return contextlib.nullcontext()

    def test_returns_none_when_any_balance_is_none(self) -> None:
        """Test returns none when any balance is none."""
        b = self._make_b(["a0"])
        with (
            self._patch_sd(b),
            patch.object(b, "_get_balance", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b._get_agent_balances())
        assert result is None

    def test_returns_balances_dict_on_success(self) -> None:
        """Test returns balances dict on success."""
        b = self._make_b(["a0", "a1"])
        balances = {"a0": 200, "a1": 50}

        def _balance_gen(addr: Any) -> Generator[None, None, Any]:
            """Generator that returns balance for given address."""
            if False:
                yield
            return balances[addr]

        with (
            self._patch_sd(b),
            patch.object(
                b, "_get_balance", side_effect=lambda addr: _balance_gen(addr)
            ),
            patch.object(b, "set_gauge"),
        ):
            result = _run_gen(b._get_agent_balances())
        assert result["a0"] == 200
        assert result["a1"] == 50


class TestGetAgentFundingAmounts:
    """Test Get Agent Funding Amounts."""

    def _make_b(self, participants: Any = None) -> "_DummyFunds":
        ctx = _make_full_ctx()
        ctx.params.minimum_agent_balance = 100
        ctx.params.agent_funding_amount = 200
        b = _DummyFunds(name="b", skill_context=ctx)
        return b

    def test_returns_none_when_agent_balances_none(self) -> None:
        """Test returns none when agent balances none."""
        b = self._make_b()
        with patch.object(b, "_get_agent_balances", side_effect=_gen_returning(None)):
            result = _run_gen(b._get_agent_funding_amounts())
        assert result is None

    def test_returns_funding_amounts_for_underfunded_agents(self) -> None:
        """Test returns funding amounts for underfunded agents."""
        b = self._make_b()
        # a0 has 200 (above 100 min), a1 has 50 (below 100 min)
        with patch.object(
            b, "_get_agent_balances", side_effect=_gen_returning({"a0": 200, "a1": 50})
        ):
            result = _run_gen(b._get_agent_funding_amounts())
        assert "a0" not in result
        assert result["a1"] == 200  # agent_funding_amount

    def test_returns_empty_when_all_agents_funded(self) -> None:
        """Test returns empty when all agents funded."""
        b = self._make_b()
        with patch.object(
            b, "_get_agent_balances", side_effect=_gen_returning({"a0": 200, "a1": 150})
        ):
            result = _run_gen(b._get_agent_funding_amounts())
        assert result == {}


# ---------------------------------------------------------------------------
# TrackingBehaviour methods
# ---------------------------------------------------------------------------


class TestSaveUsageToIpfs:
    """Test Save Usage To Ipfs."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        return _DummyTransPrep(name="b", skill_context=ctx)

    def test_returns_none_when_ipfs_fails(self) -> None:
        """Test returns none when ipfs fails."""
        b = self._make_b()
        with patch.object(b, "send_to_ipfs", side_effect=_gen_returning(None)):
            result = _run_gen(b._save_usage_to_ipfs({"data": 1}))
        assert result is None

    def test_returns_hash_on_success(self) -> None:
        """Test returns hash on success."""
        b = self._make_b()
        with patch.object(b, "send_to_ipfs", side_effect=_gen_returning("bafyhash")):
            result = _run_gen(b._save_usage_to_ipfs({"data": 1}))
        assert result == "bafyhash"


class TestGetCheckpointTx:
    """Test Get Checkpoint Tx."""

    def test_returns_dict_on_success(self) -> None:
        """Test returns dict on success."""
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        tx_data = b"\xaa\xbb"
        msg = _state_contract_msg({"data": tx_data})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_checkpoint_tx("0xHASH", "ab" * 16))
        assert result["to"] == "0xHASH"
        assert result["data"] == tx_data


class TestGetUpdateUsageTx:
    """Test Get Update Usage Tx."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.done_tasks = []
        b._synchronized_data = mock_sd
        return b

    def _patch_sd(self, b: Any) -> Any:
        return contextlib.nullcontext()

    def test_returns_none_when_delivery_report_none(self) -> None:
        """Test returns none when delivery report none."""
        b = self._make_b()
        with (
            self._patch_sd(b),
            patch.object(b, "get_delivery_report", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b.get_update_usage_tx())
        assert result is None

    def test_returns_none_when_ipfs_save_fails(self) -> None:
        """Test returns none when ipfs save fails."""
        b = self._make_b()
        with (
            self._patch_sd(b),
            patch.object(
                b,
                "get_delivery_report",
                side_effect=_gen_returning({"agent-0": {"t": 1}}),
            ),
            patch.object(b, "_save_usage_to_ipfs", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b.get_update_usage_tx())
        assert result is None

    def test_returns_tx_on_success(self) -> None:
        """Test returns tx on success."""
        b = self._make_b()
        tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        with (
            _mock_to_multihash() as mtm,
            self._patch_sd(b),
            patch.object(
                b,
                "get_delivery_report",
                side_effect=_gen_returning({"agent-0": {"t": 1}}),
            ),
            patch.object(
                b, "_save_usage_to_ipfs", side_effect=_gen_returning("bafyhash")
            ),
            patch.object(b, "_get_checkpoint_tx", side_effect=_gen_returning(tx)),
            patch(
                "packages.valory.skills.task_submission_abci.behaviours.to_v1",
                return_value="bafyhashv1",
            ),
        ):
            mtm.return_value = "ab" * 16
            result = _run_gen(b.get_update_usage_tx())
        assert result == tx


# ---------------------------------------------------------------------------
# HashUpdateBehaviour._get_latest_hash / _should_update_hash / get_mech_update_hash_tx
# ---------------------------------------------------------------------------


class TestHashUpdateBehaviour:
    """Test Hash Update Behaviour."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        return b

    def test_get_latest_hash_success(self) -> None:
        """Test get lahash success."""
        b = self._make_b()
        hash_data = b"\xcc" * 32
        msg = _state_contract_msg({"data": hash_data})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_latest_hash())
        assert result == hash_data

    def test_should_update_hash_returns_false_when_latest_is_none(self) -> None:
        """Test should update hash returns false when lais none."""
        b = self._make_b()
        b.context.params.task_mutable_params.latest_metadata_hash = None
        with patch.object(b, "_get_latest_hash", side_effect=_gen_returning(None)):
            result = _run_gen(b._should_update_hash())
        assert result is False

    def test_should_update_hash_returns_false_when_configured_hash_empty(self) -> None:
        """Test should update hash returns false when configured hash empty."""
        b = self._make_b()
        b.context.params.task_mutable_params.latest_metadata_hash = None
        with (
            _mock_to_multihash() as mtm,
            patch.object(
                b, "_get_latest_hash", side_effect=_gen_returning(b"\x00" * 32)
            ),
        ):
            mtm.return_value = ""
            result = _run_gen(b._should_update_hash())
        assert result is False

    def test_should_update_hash_returns_false_when_hashes_same(self) -> None:
        """Test should update hash returns false when hashes same."""
        b = self._make_b()
        # latest_metadata_hash and configured_hash must both be strings for equality
        b.context.params.task_mutable_params.latest_metadata_hash = "same_hash"
        with _mock_to_multihash() as mtm:
            mtm.return_value = "same_hash"
            result = _run_gen(b._should_update_hash())
        assert result is False

    def test_should_update_hash_returns_true_when_hashes_differ(self) -> None:
        """Test should update hash returns true when hashes differ."""
        b = self._make_b()
        b.context.params.task_mutable_params.latest_metadata_hash = b"old_hash"
        with _mock_to_multihash() as mtm:
            mtm.return_value = "new_hash"
            result = _run_gen(b._should_update_hash())
        assert result is True

    def test_get_mech_update_hash_tx_returns_none_when_no_update_needed(self) -> None:
        """Test get mech update hash tx returns none when no update needed."""
        b = self._make_b()
        with patch.object(b, "_should_update_hash", side_effect=_gen_returning(False)):
            result = _run_gen(b.get_mech_update_hash_tx())
        assert result is None

    def test_get_mech_update_hash_tx_returns_tx_on_success(self) -> None:
        """Test get mech update hash tx returns tx on success."""
        b = self._make_b()
        b.context.params.task_mutable_params.latest_metadata_hash = b"old"
        tx_data = b"\xde\xca"
        msg = _state_contract_msg({"data": tx_data})
        with (
            _mock_to_multihash() as mtm,
            patch.object(b, "_should_update_hash", side_effect=_gen_returning(True)),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
        ):
            mtm.return_value = "ab" * 16
            result = _run_gen(b.get_mech_update_hash_tx())
        assert result["to"] == "0xMETA"
        assert result["data"] == tx_data


# ---------------------------------------------------------------------------
# TransactionPreparationBehaviour._get_deliver_tx
# ---------------------------------------------------------------------------


class TestGetDeliverTx:
    """Test Get Deliver Tx."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        return b

    def test_routes_to_marketplace_when_is_marketplace_mech(self) -> None:
        """Test routes to marketplace when is marketplace mech."""
        b = self._make_b()
        task = {
            "request_id": "r1",
            "is_marketplace_mech": True,
            "mech_address": "0xMECH",
        }
        tx = {"to": "0xMECH", "value": 0, "data": b"\x00", "simulation_ok": True}
        with patch.object(
            b, "_get_deliver_marketplace_tx", side_effect=_gen_returning(tx)
        ):
            result = _run_gen(b._get_deliver_tx(task))
        assert result == tx

    def test_routes_to_agent_mech_when_not_marketplace(self) -> None:
        """Test routes to agent mech when not marketplace."""
        b = self._make_b()
        task = {"request_id": "r1", "is_marketplace_mech": False}
        tx = {"to": "0xMECH", "value": 0, "data": b"\x00", "simulation_ok": True}
        with patch.object(
            b, "_get_agent_mech_deliver_tx", side_effect=_gen_returning(tx)
        ):
            result = _run_gen(b._get_deliver_tx(task))
        assert result == tx


# ---------------------------------------------------------------------------
# TransactionPreparationBehaviour._get_agent_mech_deliver_tx / _get_deliver_marketplace_tx
# ---------------------------------------------------------------------------


class TestDeliverTxMethods:
    """Test Deliver Tx Methods."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        return b

    def _patch_sd(self, b: Any) -> Any:
        return contextlib.nullcontext()

    def test_agent_mech_deliver_tx_success(self) -> None:
        """Test agent mech deliver tx success."""
        b = self._make_b()
        task_data = {
            "mech_address": "0xMECH",
            "request_id": "r1",
            "task_result": b"\xaa",
            "request_id_nonce": 1,
        }
        msg = _state_contract_msg({"data": b"\xdd", "simulation_ok": True})
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
        ):
            result = _run_gen(b._get_agent_mech_deliver_tx(task_data))
        assert result["to"] == "0xMECH"
        assert result["simulation_ok"] is True

    def test_deliver_marketplace_tx_success(self) -> None:
        """Test deliver marketplace tx success."""
        b = self._make_b()
        task_data = {
            "mech_address": "0xMECH",
            "request_id": "r1",
            "task_result": b"\xaa",
        }
        msg = _state_contract_msg({"data": b"\xdd", "simulation_ok": True})
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
        ):
            result = _run_gen(b._get_deliver_marketplace_tx(task_data))
        assert result["to"] == "0xMECH"
        assert result["simulation_ok"] is True


# ---------------------------------------------------------------------------
# TransactionPreparationBehaviour._get_safe_tx_hash / _to_multisend
# ---------------------------------------------------------------------------


class TestSafeTxHashAndMultisend:
    """Test Safe Tx Hash And Multisend."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        return b

    def _patch_sd(self, b: Any) -> Any:
        return contextlib.nullcontext()

    def test_get_safe_tx_hash_returns_none_on_error(self) -> None:
        """Test get safe tx hash returns none on error."""
        b = self._make_b()
        with (
            self._patch_sd(b),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
        ):
            result = _run_gen(b._get_safe_tx_hash(b"\x00" * 32))
        assert result is None

    def test_get_safe_tx_hash_returns_hash_on_success(self) -> None:
        """Test get safe tx hash returns hash on success."""
        b = self._make_b()
        msg = _state_contract_msg({"tx_hash": "0xabcdef"})
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
        ):
            result = _run_gen(b._get_safe_tx_hash(b"\x00" * 32))
        assert result == "abcdef"  # strips "0x"

    def test_to_multisend_returns_none_on_non_raw_tx_response(self) -> None:
        """Test to multisend returns none on non raw tx response."""
        b = self._make_b()
        with (
            self._patch_sd(b),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
        ):
            result = _run_gen(
                b._to_multisend([{"to": "0xA", "value": 0, "data": b"\x00"}])
            )
        assert result is None

    def test_to_multisend_returns_none_when_safe_tx_hash_fails(self) -> None:
        """Test to multisend returns none when safe tx hash fails."""
        b = self._make_b()
        raw_msg = _raw_tx_contract_msg({"data": "0x" + "ab" * 8})
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(raw_msg)
            ),
            patch.object(b, "_get_safe_tx_hash", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(
                b._to_multisend([{"to": "0xA", "value": 0, "data": b"\x00"}])
            )
        assert result is None


# ---------------------------------------------------------------------------
# TransactionPreparationBehaviour._get_offchain_tasks_deliver_data
# ---------------------------------------------------------------------------


class TestGetOffchainTasksDeliverData:
    """Test Get Offchain Tasks Deliver Data."""

    def _make_b(self, cap_and_actual_enabled: bool = False) -> "_DummyTransPrep":
        ctx = _make_full_ctx(cap_and_actual_enabled=cap_and_actual_enabled)
        b = _DummyTransPrep(name="b", skill_context=ctx)
        return b

    def _patch_sd(self, b: Any, done_tasks: Any) -> Any:
        mock_sd = MagicMock()
        mock_sd.done_tasks = done_tasks
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        return contextlib.nullcontext()

    @staticmethod
    def _offchain_task(
        request_id: str,
        sender: str = "0xSENDER",
        nonce: int = 1,
        nonce_mode: Optional[str] = None,
        deadline: Optional[int] = None,
    ) -> Dict:
        task = {
            "request_id": request_id,
            "is_offchain": True,
            "nonce": nonce,
            "sender": sender,
            "ipfs_hash": "0x" + "ab" * 16,
            "signature": "0x" + "cd" * 32,
            "task_result": "de" * 16,
            "delivery_rate": 100,
        }
        if nonce_mode is not None:
            task[NONCE_MODE_KEY] = nonce_mode
        if nonce_mode == NONCE_MODE_EXPLICIT:
            task[beh_mod.DEADLINE_KEY] = _FAR_DEADLINE if deadline is None else deadline
        return task

    def test_returns_empty_list_when_no_offchain_tasks(self) -> None:
        """Test returns empty list when no offchain tasks."""
        b = self._make_b()
        non_offchain = [{"request_id": "r1", "is_offchain": False}]
        with self._patch_sd(b, non_offchain):
            result = _run_gen(b._get_offchain_tasks_deliver_data())
        assert result == ([], [])

    def test_skips_tasks_with_failed_simulation(self) -> None:
        """A sim-failed sender group is left out of both the txs and the included ids."""
        b = self._make_b()
        task = self._offchain_task("r1")
        msg = _state_contract_msg({"data": b"\xdd", "simulation_ok": False})
        with (
            self._patch_sd(b, [task]),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            result = _run_gen(b._get_offchain_tasks_deliver_data())
        assert result == ([], [])
        # The skip bookkeeping (retry stamp / drop cap / metric) fires for
        # exactly the ids in the failed group.
        mock_skip.assert_called_once_with(
            ["r1"], SOURCE_OFFCHAIN, "0xMECH", b.synchronized_data.period_count
        )

    def test_sim_failure_only_excludes_the_failing_sender_group(self) -> None:
        """Two senders, one fails simulation: the other's ids are still included."""
        b = self._make_b()
        ok_task = self._offchain_task("r-ok", sender="0xOK")
        bad_task = self._offchain_task("r-bad", sender="0xBAD")
        by_requester = {
            "0xOK": _state_contract_msg({"data": b"\x01", "simulation_ok": True}),
            "0xBAD": _state_contract_msg({"data": b"\x02", "simulation_ok": False}),
        }

        def _respond(*_args: Any, **kwargs: Any) -> Any:
            return _gen_returning(by_requester[kwargs["requester"]])()

        with (
            self._patch_sd(b, [ok_task, bad_task]),
            patch.object(b, "get_contract_api_response", side_effect=_respond),
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            tx_list, included = _run_gen(b._get_offchain_tasks_deliver_data())
        assert [tx["data"] for tx in tx_list] == [b"\x01"]
        assert included == ["r-ok"]
        mock_skip.assert_called_once_with(
            ["r-bad"], SOURCE_OFFCHAIN, "0xMECH", b.synchronized_data.period_count
        )

    def test_appends_tx_when_simulation_ok(self) -> None:
        """Test appends tx when simulation ok."""
        b = self._make_b()
        task = self._offchain_task("r1")
        msg = _state_contract_msg({"data": b"\xdd", "simulation_ok": True})
        with (
            self._patch_sd(b, [task]),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ),
        ):
            tx_list, included = _run_gen(b._get_offchain_tasks_deliver_data())
        assert len(tx_list) == 1
        assert tx_list[0]["to"] == "0xMECH"
        assert included == ["r1"]

    def _deliver_calls(
        self, b: Any, tasks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Run the deliver-data builder; return the kwargs of each contract call in order."""
        msg = _state_contract_msg({"data": b"\xdd", "simulation_ok": True})
        calls: List[Dict[str, Any]] = []

        def _capture(*_args: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return _gen_returning(msg)()

        with (
            self._patch_sd(b, tasks),
            patch.object(b, "get_contract_api_response", side_effect=_capture),
        ):
            _run_gen(b._get_offchain_tasks_deliver_data())
        return calls

    def test_flag_off_routes_to_legacy_four_arg_wrapper(self) -> None:
        """Flag off routes to the legacy 4-arg wrapper, charging the signed rate."""
        task = self._offchain_task("r1")
        task["delivery_rate"], task["actual_delivery_rate"] = 100, 60
        (call,) = self._deliver_calls(
            self._make_b(cap_and_actual_enabled=False), [task]
        )
        assert call["contract_callable"] == "get_offchain_deliver_data"
        assert call[OffchainKeys.DELIVERY_RATES_CAMEL.value] == [100]
        assert OffchainKeys.MAX_RATES_CAMEL.value not in call

    def test_flag_on_routes_to_cap_wrapper_with_max_and_delivery_rates(self) -> None:
        """Flag on routes to the 5-arg wrapper with both maxRates and deliveryRates.

        maxRates is the signed rate on the request; deliveryRates is the price
        task_execution stored on the done task. Guards against silently
        reverting to the 4-arg path, or dropping either array.
        """
        task = self._offchain_task("r1")
        task["delivery_rate"], task["actual_delivery_rate"] = 100, 60
        (call,) = self._deliver_calls(self._make_b(cap_and_actual_enabled=True), [task])
        assert call["contract_callable"] == "get_offchain_deliver_data_with_cap"
        assert call[OffchainKeys.MAX_RATES_CAMEL.value] == [100]
        assert call[OffchainKeys.DELIVERY_RATES_CAMEL.value] == [60]

    def test_flag_on_deliveries_name_the_mech_marketplace(self) -> None:
        """The 5-arg and 7-arg calls both carry the marketplace that ``exec`` targets.

        The mech runs the marketplace overload through ``exec``, so the call
        must point at the configured marketplace, for both groups of a sender.
        """
        b = self._make_b(cap_and_actual_enabled=True)
        seq = self._offchain_task("s1", nonce=1)
        exp = self._offchain_task("e1", nonce=4242, nonce_mode=NONCE_MODE_EXPLICIT)
        with patch.object(
            b, "_get_offchain_requester_balance", side_effect=_gen_returning(10**9)
        ):
            calls = self._deliver_calls(b, [exp, seq])
        assert {
            c["contract_callable"]: c.get(beh_mod.MARKETPLACE_ADDRESS_KEY)
            for c in calls
        } == {
            "get_offchain_deliver_data_with_cap": b.params.mech_marketplace_address,
            "get_offchain_deliver_data_with_nonces": b.params.mech_marketplace_address,
        }
        assert all(c["contract_address"] == "0xMECH" for c in calls)

    def test_flag_off_legacy_delivery_names_no_marketplace(self) -> None:
        """The legacy 4-arg call goes through the mech's own wrapper, unchanged."""
        (call,) = self._deliver_calls(
            self._make_b(cap_and_actual_enabled=False), [self._offchain_task("r1")]
        )
        assert call["contract_callable"] == "get_offchain_deliver_data"
        assert beh_mod.MARKETPLACE_ADDRESS_KEY not in call

    def test_split_explicit_requests_keep_the_marketplace(self) -> None:
        """Per-request retries of a failed explicit group still target the marketplace."""
        b = self._make_b(cap_and_actual_enabled=True)
        tasks = [
            self._offchain_task(f"e{i}", nonce=4240 + i, nonce_mode=NONCE_MODE_EXPLICIT)
            for i in (1, 2)
        ]

        def _simulate(*_args: Any, **kwargs: Any) -> Any:
            ok = len(kwargs.get("nonces", [])) == 1
            return _gen_returning(
                _state_contract_msg({"data": b"\xdd", "simulation_ok": ok})
            )()

        with (
            self._patch_sd(b, tasks),
            patch.object(
                b, "get_contract_api_response", side_effect=_simulate
            ) as mock_call,
        ):
            _run_gen(b._get_offchain_tasks_deliver_data())
        marketplaces = [
            c.kwargs.get(beh_mod.MARKETPLACE_ADDRESS_KEY)
            for c in mock_call.call_args_list
        ]
        assert len(marketplaces) > 1
        assert set(marketplaces) == {b.params.mech_marketplace_address}

    def test_flag_on_clamps_stored_price_to_a_zero_cap(self) -> None:
        """A signed cap of 0 is charged 0 even when the stored price is higher.

        A rate above the cap would make the contract reject the whole batch
        for the period, including any other requests grouped under the same
        sender.
        """
        task = self._offchain_task("r1")
        task["delivery_rate"], task["actual_delivery_rate"] = 0, 60
        (call,) = self._deliver_calls(self._make_b(cap_and_actual_enabled=True), [task])
        assert call[OffchainKeys.MAX_RATES_CAMEL.value] == [0]
        assert call[OffchainKeys.DELIVERY_RATES_CAMEL.value] == [0]

    @pytest.mark.parametrize(
        "task, max_rate, expected, warns",
        [
            ({"request_id": "r1", "actual_delivery_rate": 150}, 100, 100, False),
            ({"request_id": "r1", "actual_delivery_rate": 60}, 100, 60, False),
            ({"request_id": "r1", "actual_delivery_rate": 0}, 100, 0, False),
            ({"request_id": "r1"}, 70, 70, True),
            ({"request_id": "r1", "actual_delivery_rate": None}, 70, 70, True),
            ({"request_id": "r1", "actual_delivery_rate": "60"}, 100, 100, True),
            ({"request_id": "r1", "actual_delivery_rate": 60.0}, 100, 100, True),
            ({"request_id": "r1", "actual_delivery_rate": True}, 100, 100, True),
            ({"request_id": "r1", "actual_delivery_rate": -1}, 100, 100, True),
        ],
    )
    def test_actual_delivery_rate_charges_a_non_negative_int_up_to_the_cap(
        self, task: Dict[str, Any], max_rate: int, expected: int, warns: bool
    ) -> None:
        """Non-negative ints charge up to the cap; anything else charges the cap and warns."""
        b = self._make_b()
        b.context.logger = MagicMock()
        assert b._actual_delivery_rate(task, max_rate=max_rate) == expected
        assert b.context.logger.warning.called is warns

    @pytest.mark.parametrize(
        "flag, nonce_mode, contract_callable, expected_rates",
        [
            (False, None, "get_offchain_deliver_data", [100, 100]),
            (True, None, "get_offchain_deliver_data_with_cap", [100, 1]),
            (
                True,
                NONCE_MODE_EXPLICIT,
                "get_offchain_deliver_data_with_nonces",
                [100, 1],
            ),
        ],
        ids=["legacy_four_arg", "cap_five_arg", "explicit_six_arg"],
    )
    def test_a_batch_of_failed_runs_settles_every_request_at_a_non_zero_charge(
        self,
        flag: bool,
        nonce_mode: Optional[str],
        contract_callable: str,
        expected_rates: List[int],
    ) -> None:
        """Failed runs settle like answered ones, each at its stored charge."""
        # A client-fault run carries the signed cap, a mech-fault run the
        # minimum charge of one unit; with the flag off both pay the signed
        # value. The batch never sums to zero.
        explicit = nonce_mode == NONCE_MODE_EXPLICIT
        client = self._offchain_task(
            "f1", nonce=4242 if explicit else 1, nonce_mode=nonce_mode
        )
        client["actual_delivery_rate"] = 100
        mech = self._offchain_task(
            "f2", nonce=4243 if explicit else 2, nonce_mode=nonce_mode
        )
        mech["actual_delivery_rate"] = 1

        (call,) = self._deliver_calls(
            self._make_b(cap_and_actual_enabled=flag), [mech, client]
        )

        assert call["contract_callable"] == contract_callable
        assert call[OffchainKeys.DELIVERY_RATES_CAMEL.value] == expected_rates
        assert min(call[OffchainKeys.DELIVERY_RATES_CAMEL.value]) > 0

    def test_explicit_nonce_tasks_go_to_the_six_arg_wrapper_in_their_own_call(
        self,
    ) -> None:
        """Explicit and sequential tasks of one sender settle in separate calls.

        The explicit group carries ``nonces`` aligned with its rates and routes
        to the 6-arg wrapper; the sequential group is untouched.
        """
        b = self._make_b(cap_and_actual_enabled=True)
        seq = self._offchain_task("s1", nonce=1)
        seq["actual_delivery_rate"] = 60
        e_hi = self._offchain_task("e2", nonce=4243, nonce_mode=NONCE_MODE_EXPLICIT)
        e_hi["delivery_rate"], e_hi["actual_delivery_rate"] = 200, 150
        e_lo = self._offchain_task("e1", nonce=4242, nonce_mode=NONCE_MODE_EXPLICIT)
        e_lo["delivery_rate"], e_lo["actual_delivery_rate"] = 100, 70

        with patch.object(
            b, "_get_offchain_requester_balance", side_effect=_gen_returning(10**9)
        ):
            calls = {
                c["contract_callable"]: c
                for c in self._deliver_calls(b, [e_hi, seq, e_lo])
            }

        assert set(calls) == {
            "get_offchain_deliver_data_with_cap",
            "get_offchain_deliver_data_with_nonces",
        }
        assert "nonces" not in calls["get_offchain_deliver_data_with_cap"]
        assert "deadlines" not in calls["get_offchain_deliver_data_with_cap"]
        explicit = calls["get_offchain_deliver_data_with_nonces"]
        assert explicit["nonces"] == [4242, 4243]
        assert explicit["deadlines"] == [_FAR_DEADLINE, _FAR_DEADLINE]
        assert explicit[OffchainKeys.MAX_RATES_CAMEL.value] == [100, 200]
        assert explicit[OffchainKeys.DELIVERY_RATES_CAMEL.value] == [70, 150]

    @pytest.mark.parametrize(
        "balance, expect_explicit",
        [(1000, True), (130, True), (129, False), (None, False)],
    )
    def test_second_group_of_a_requester_joins_only_when_both_charges_fit(
        self, balance: Optional[int], expect_explicit: bool
    ) -> None:
        """A requester's explicit group joins the batch only if seq + explicit <= balance.

        Each deliver is simulated alone, so the builder adds the two charges
        itself; a held group is not counted as a failed attempt.

        :param balance: the requester balance the tracker reports (None = read failed).
        :param expect_explicit: whether the explicit group's call is expected.
        """
        b = self._make_b(cap_and_actual_enabled=True)
        seq = self._offchain_task("s1", nonce=1)
        seq["actual_delivery_rate"] = 60
        exp = self._offchain_task("e1", nonce=4242, nonce_mode=NONCE_MODE_EXPLICIT)
        exp["actual_delivery_rate"] = 70
        with (
            patch.object(
                b,
                "_get_offchain_requester_balance",
                side_effect=_gen_returning(balance),
            ),
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            calls = self._deliver_calls(b, [exp, seq])
        callables = [c["contract_callable"] for c in calls]
        assert callables[0] == "get_offchain_deliver_data_with_cap"
        assert ("get_offchain_deliver_data_with_nonces" in callables) is expect_explicit
        mock_skip.assert_not_called()

    def test_explicit_group_keeps_the_requests_that_settle_alone(self) -> None:
        """A failed explicit group is split per request; only the lone failures are skipped.

        The group of three fails, each request is simulated alone, the one
        that fails alone is noted as skipped, and the other two are rebuilt
        into one call.
        """
        b = self._make_b(cap_and_actual_enabled=True)
        tasks = [
            self._offchain_task(f"e{i}", nonce=4240 + i, nonce_mode=NONCE_MODE_EXPLICIT)
            for i in (1, 2, 3)
        ]
        for task in tasks:
            task["actual_delivery_rate"] = 70

        def _simulate(*_args: Any, **kwargs: Any) -> Any:
            nonces = kwargs.get("nonces", [])
            ok = not (len(nonces) == 3 or nonces == [4242])
            return _gen_returning(
                _state_contract_msg({"data": b"\xdd", "simulation_ok": ok})
            )()

        with (
            self._patch_sd(b, tasks),
            patch.object(
                b, "get_contract_api_response", side_effect=_simulate
            ) as mock_call,
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            tx_list, included = _run_gen(b._get_offchain_tasks_deliver_data())

        assert included == ["e1", "e3"]
        assert len(tx_list) == 1
        mock_skip.assert_called_once_with(
            ["e2"], SOURCE_OFFCHAIN, "0xMECH", b.synchronized_data.period_count
        )
        assert mock_call.call_args_list[-1].kwargs["nonces"] == [4241, 4243]
        assert mock_call.call_count == 5

    def test_inconclusive_split_defers_the_explicit_group_uncharged(self) -> None:
        """An inconclusive lone simulation stops the split and defers the whole group."""
        b = self._make_b(cap_and_actual_enabled=True)
        tasks = [
            self._offchain_task(f"e{i}", nonce=4240 + i, nonce_mode=NONCE_MODE_EXPLICIT)
            for i in (1, 2, 3)
        ]
        for task in tasks:
            task["actual_delivery_rate"] = 70

        def _simulate(*_args: Any, **kwargs: Any) -> Any:
            nonces = kwargs.get("nonces", [])
            body = {"data": b"\xdd", "simulation_ok": False}
            if nonces == [4242]:
                body[SIMULATION_TIMED_OUT_KEY] = True
            return _gen_returning(_state_contract_msg(body))()

        with (
            self._patch_sd(b, tasks),
            patch.object(
                b, "get_contract_api_response", side_effect=_simulate
            ) as mock_call,
            patch.object(b, "note_settlement_skipped") as mock_skip,
            patch.object(b, "defer_settlement") as mock_defer,
        ):
            tx_list, included = _run_gen(b._get_offchain_tasks_deliver_data())

        assert (tx_list, included) == ([], [])
        mock_skip.assert_not_called()
        (defer_call,) = mock_defer.call_args_list
        assert defer_call.args[:3] == (["e1", "e2", "e3"], SOURCE_OFFCHAIN, "0xMECH")
        assert [c.kwargs["nonces"] for c in mock_call.call_args_list] == [
            [4241, 4242, 4243],
            [4241],
            [4242],
        ]

    def test_expired_explicit_tasks_are_dropped_before_the_batch_is_built(
        self,
    ) -> None:
        """A task closer than the margin to its deadline, judged at consensus time, is dropped.

        The boundary is exact: a deadline one second short of the margin is
        dropped, one at the margin is kept. The executing agent removes the
        dropped task, stamps it abandoned and counts it ``dropped``; an
        unreadable deadline is dropped too, never simulated.
        """
        b = self._make_b(cap_and_actual_enabled=True)
        margin = b.params.explicit_deadline_settlement_margin_seconds
        at_margin = self._offchain_task(
            "e1",
            nonce=4241,
            nonce_mode=NONCE_MODE_EXPLICIT,
            deadline=CONSENSUS_TIMESTAMP + margin,
        )
        short = self._offchain_task(
            "e2",
            nonce=4242,
            nonce_mode=NONCE_MODE_EXPLICIT,
            deadline=CONSENSUS_TIMESTAMP + margin - 1,
        )
        unreadable = self._offchain_task(
            "e3", nonce=4243, nonce_mode=NONCE_MODE_EXPLICIT
        )
        unreadable[beh_mod.DEADLINE_KEY] = "soon"
        for task in (at_margin, short, unreadable):
            task["actual_delivery_rate"] = 70
        b.context.shared_state[DONE_TASKS] = [
            dict(at_margin),
            dict(short),
            dict(unreadable),
        ]
        with (
            patch.object(b, "note_settlement_skipped") as mock_skip,
            patch.object(b, "count_settlement") as mock_count,
            patch.object(beh_mod.preimage_buffer, "record_stamp") as mock_stamp,
        ):
            calls = self._deliver_calls(b, [at_margin, short, unreadable])
        (call_kwargs,) = calls
        assert call_kwargs["nonces"] == [4241]
        assert call_kwargs["deadlines"] == [CONSENSUS_TIMESTAMP + margin]
        mock_skip.assert_not_called()
        mock_count.assert_any_call(
            SETTLEMENT_OUTCOME_DROPPED, SOURCE_OFFCHAIN, "0xMECH", 2
        )
        assert {c.args[1] for c in mock_stamp.call_args_list} == {"e2", "e3"}
        assert all(
            c.kwargs["abandoned_at"] == CONSENSUS_TIMESTAMP
            for c in mock_stamp.call_args_list
        )
        assert [t["request_id"] for t in b.context.shared_state[DONE_TASKS]] == ["e1"]

    def test_an_agent_that_did_not_execute_an_expired_task_only_leaves_it_out(
        self,
    ) -> None:
        """Without a local copy nothing is stamped or counted; the batch still excludes it."""
        b = self._make_b(cap_and_actual_enabled=True)
        margin = b.params.explicit_deadline_settlement_margin_seconds
        short = self._offchain_task(
            "e2",
            nonce=4242,
            nonce_mode=NONCE_MODE_EXPLICIT,
            deadline=CONSENSUS_TIMESTAMP + margin - 1,
        )
        short["actual_delivery_rate"] = 70
        b.context.shared_state[DONE_TASKS] = []
        with (
            patch.object(b, "count_settlement") as mock_count,
            patch.object(beh_mod.preimage_buffer, "record_stamp") as mock_stamp,
        ):
            calls = self._deliver_calls(b, [short])
        assert calls == []
        mock_stamp.assert_not_called()
        mock_count.assert_any_call(
            SETTLEMENT_OUTCOME_DROPPED, SOURCE_OFFCHAIN, "0xMECH", 0
        )

    def test_explicit_nonce_tasks_are_skipped_when_the_flag_is_off(self) -> None:
        """Flag off: explicit tasks are not folded into the sequential call."""
        b = self._make_b(cap_and_actual_enabled=False)
        task = self._offchain_task("e1", nonce=4242, nonce_mode=NONCE_MODE_EXPLICIT)
        msg = _state_contract_msg({"data": b"\xdd", "simulation_ok": True})
        with (
            self._patch_sd(b, [task]),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ) as mock_call,
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            result = _run_gen(b._get_offchain_tasks_deliver_data())
        assert result == ([], [])
        mock_call.assert_not_called()
        mock_skip.assert_called_once_with(
            ["e1"], SOURCE_OFFCHAIN, "0xMECH", b.synchronized_data.period_count
        )

    def test_batch_keeps_rates_aligned_per_sender(self) -> None:
        """Two senders, out-of-order nonces, priced / clamped / unpriced tasks.

        Within each sender group ``deliveryRates[i]`` and ``maxRates[i]`` must
        line up with ``deliverWithSignatures[i]`` after nonce ordering, and
        the unpriced task is charged its cap with a warning.
        """
        b = self._make_b(cap_and_actual_enabled=True)
        b.context.logger = MagicMock()
        a2 = self._offchain_task("a2", sender="0xA", nonce=2)
        a2["ipfs_hash"], a2["delivery_rate"], a2["actual_delivery_rate"] = (
            "0x" + "02" * 16,
            200,
            150,
        )
        a1 = self._offchain_task("a1", sender="0xA", nonce=1)
        a1["ipfs_hash"], a1["delivery_rate"], a1["actual_delivery_rate"] = (
            "0x" + "01" * 16,
            100,
            300,
        )
        b1 = self._offchain_task("b1", sender="0xB", nonce=5)
        b1["delivery_rate"] = 70

        calls = {c["requester"]: c for c in self._deliver_calls(b, [a2, b1, a1])}

        group_a = calls["0xA"]
        assert group_a[OffchainKeys.MAX_RATES_CAMEL.value] == [100, 200]
        assert group_a[OffchainKeys.DELIVERY_RATES_CAMEL.value] == [100, 150]
        assert [
            d["requestData"]
            for d in group_a[OffchainKeys.DELIVER_WITH_SIGNATURES.value]
        ] == [bytes.fromhex("01" * 16), bytes.fromhex("02" * 16)]
        group_b = calls["0xB"]
        assert group_b[OffchainKeys.MAX_RATES_CAMEL.value] == [70]
        assert group_b[OffchainKeys.DELIVERY_RATES_CAMEL.value] == [70]
        b.context.logger.warning.assert_called_once()

    def test_contract_error_charges_only_the_failing_group_and_drops_at_the_cap(
        self,
    ) -> None:
        """A failed deliver-data call is an attempt for its own group, contract_error for the rest.

        The failing group is at the cap, so its task leaves the local queue
        and its settling nonce is released; the other group is only counted
        ``contract_error`` and stays queued for the next period.
        """
        bad = self._offchain_task("r-bad", sender="0xBAD", nonce=1)
        bad[SETTLEMENT_ATTEMPTS_KEY] = MAX_SETTLEMENT_ATTEMPTS - 1
        ok = self._offchain_task("r-ok", sender="0xOK", nonce=2)
        ctx = _make_full_ctx(done_tasks=[dict(bad), dict(ok)])
        ctx.shared_state[SETTLING_NONCES_BY_SENDER] = {"0xBAD": {1}, "0xOK": {2}}
        b = _DummyTransPrep(name="b", skill_context=ctx)
        with (
            self._patch_sd(b, [bad, ok]),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
            patch.object(b, "count_settlement") as mock_count,
        ):
            b.synchronized_data.period_count = 9
            result = _run_gen(b._get_offchain_tasks_deliver_data())
        assert result == (None, [])
        local = b.context.shared_state[DONE_TASKS]
        assert [t["request_id"] for t in local] == ["r-ok"]
        assert SETTLEMENT_ATTEMPTS_KEY not in local[0]
        assert b.context.shared_state[SETTLING_NONCES_BY_SENDER] == {"0xOK": {2}}
        by_outcome = {c.args[0]: c.args[3] for c in mock_count.call_args_list}
        assert by_outcome[SETTLEMENT_OUTCOME_DROPPED] == 1
        assert by_outcome[SETTLEMENT_OUTCOME_SIM_FAILED] == 0
        assert by_outcome[SETTLEMENT_OUTCOME_CONTRACT_ERROR] == 1

    def test_contract_error_below_the_cap_keeps_the_group_queued(self) -> None:
        """Before the cap a failed deliver-data call only stamps an attempt on the group."""
        task = self._offchain_task("r1", sender="0xBAD", nonce=1)
        ctx = _make_full_ctx(done_tasks=[dict(task)])
        b = _DummyTransPrep(name="b", skill_context=ctx)
        with (
            self._patch_sd(b, [task]),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
            patch.object(b, "count_settlement"),
        ):
            b.synchronized_data.period_count = 3
            result = _run_gen(b._get_offchain_tasks_deliver_data())
        assert result == (None, [])
        local = b.context.shared_state[DONE_TASKS]
        assert [t["request_id"] for t in local] == ["r1"]
        assert local[0][SETTLEMENT_ATTEMPTS_KEY] == 1
        assert local[0][SETTLEMENT_ATTEMPT_PERIOD_KEY] == 3


# ---------------------------------------------------------------------------
# TransactionPreparationBehaviour._get_is_nvm_mech / _get_encoded_deliver_data
# ---------------------------------------------------------------------------


class TestNvmMechHelpers:
    """Test Nvm Mech Helpers."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        return _DummyTransPrep(name="b", skill_context=ctx)

    def test_get_is_nvm_mech_returns_bool(self) -> None:
        """Test get is nvm mech returns bool."""
        b = self._make_b()
        msg = _state_contract_msg({"data": True})
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_is_nvm_mech("0xMECH"))
        assert result is True

    def test_get_encoded_deliver_data_with_requests(self) -> None:
        """Test get encoded deliver data with requests."""
        b = self._make_b()
        encoded_data = b"\xee\xff"
        msg = _state_contract_msg({"data": encoded_data})
        request_ids = [b"\x00" * 32]
        datas = [b"\x01" * 32]
        delivery_rates = [100]
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            final_ids, final_datas = _run_gen(
                b._get_encoded_deliver_data(request_ids, datas, delivery_rates)
            )
        assert len(final_ids) == 1
        assert final_datas[0] == encoded_data

    def test_get_encoded_deliver_data_empty(self) -> None:
        """Test get encoded deliver data empty."""
        b = self._make_b()
        final_ids, final_datas = _run_gen(b._get_encoded_deliver_data([], [], []))
        assert final_ids == []
        assert final_datas == []


# ---------------------------------------------------------------------------
# TransactionPreparationBehaviour._get_marketplace_tasks_deliver_data
# ---------------------------------------------------------------------------


class TestGetMarketplaceTasksDeliverData:
    """Test Get Marketplace Tasks Deliver Data."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        return b

    def test_returns_empty_list_for_no_marketplace_tasks(self) -> None:
        """Test returns empty list for no marketplace tasks."""
        b = self._make_b()
        result = _run_gen(b._get_marketplace_tasks_deliver_data([]))
        assert result == ([], [])

    def test_appends_tx_for_non_nvm_mech_with_simulation_ok(self) -> None:
        """Test appends tx for non nvm mech with simulation ok."""
        b = self._make_b()
        task = {
            "mech_address": "0xMECH",
            "request_id": 12345,
            "requestId": 12345,
            "task_result": "de" * 16,
        }
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        msg_deliver = _state_contract_msg({"data": b"\xdd", "simulation_ok": True})
        with (
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(False)),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg_deliver)
            ),
        ):
            tx_list, included = _run_gen(b._get_marketplace_tasks_deliver_data([task]))
        assert len(tx_list) == 1
        # Reported as the ``str`` form the prune site keys on, not bytes32.
        assert included == ["12345"]

    def test_skips_tasks_with_failed_simulation(self) -> None:
        """A sim-failed mech group is left out of txs and ids and charged one attempt."""
        b = self._make_b()
        task = {
            "mech_address": "0xMECH",
            "request_id": 12345,
            "requestId": 12345,
            "task_result": "de" * 16,
        }
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        mock_sd.period_count = 4
        b._synchronized_data = mock_sd
        msg_deliver = _state_contract_msg({"data": b"\xdd", "simulation_ok": False})
        with (
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(False)),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg_deliver)
            ),
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            result = _run_gen(b._get_marketplace_tasks_deliver_data([task]))
        assert result == ([], [])
        mock_skip.assert_called_once_with(["12345"], SOURCE_ONCHAIN, "0xMECH", 4)

    def test_contract_error_charges_the_failing_mech_group_and_drops_at_the_cap(
        self,
    ) -> None:
        """A failed marketplace deliver-data call is an attempt for that mech's group."""
        b = self._make_b()
        task = {
            "mech_address": "0xBAD",
            "request_id": 1,
            "requestId": 1,
            "task_result": "aa",
            SETTLEMENT_ATTEMPTS_KEY: MAX_SETTLEMENT_ATTEMPTS - 1,
        }
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        mock_sd.period_count = 4
        b._synchronized_data = mock_sd
        b.context.shared_state[DONE_TASKS] = [dict(task)]
        with (
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(False)),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
            patch.object(b, "count_settlement") as mock_count,
        ):
            result = _run_gen(b._get_marketplace_tasks_deliver_data([task]))
        assert result == (None, [])
        assert b.context.shared_state[DONE_TASKS] == []
        by_outcome = {
            (c.args[0], c.args[2]): c.args[3] for c in mock_count.call_args_list
        }
        assert by_outcome[(SETTLEMENT_OUTCOME_DROPPED, "0xBAD")] == 1
        assert by_outcome[(SETTLEMENT_OUTCOME_CONTRACT_ERROR, "0xBAD")] == 0

    def test_contract_error_counts_only_the_groups_it_abandons(self) -> None:
        """Groups already charged (sim-failed, or the one whose call failed) are not contract_error.

        Only the groups the abandoned batch never reached are counted
        ``contract_error``; the failing group is charged an attempt like a
        simulation failure.
        """
        b = self._make_b()
        tasks = [
            {
                "mech_address": mech,
                "request_id": index,
                "requestId": index,
                "task_result": "aa",
            }
            for index, mech in enumerate(("0xBAD", "0xERR", "0xREST"), start=1)
        ]
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        b.context.shared_state[DONE_TASKS] = [dict(task) for task in tasks]
        responses = {
            "0xBAD": _state_contract_msg({"data": b"\x01", "simulation_ok": False}),
            "0xERR": _error_contract_msg(),
        }

        def _respond(*_args: Any, **kwargs: Any) -> Any:
            return _gen_returning(responses[kwargs["contract_address"]])()

        with (
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(False)),
            patch.object(b, "get_contract_api_response", side_effect=_respond),
            patch.object(b, "count_settlement") as mock_count,
        ):
            result = _run_gen(b._get_marketplace_tasks_deliver_data(tasks))
        assert result == (None, [])
        by_outcome = {
            (c.args[0], c.args[2]): c.args[3] for c in mock_count.call_args_list
        }
        assert by_outcome[(SETTLEMENT_OUTCOME_SIM_FAILED, "0xBAD")] == 1
        assert by_outcome[(SETTLEMENT_OUTCOME_SIM_FAILED, "0xERR")] == 1
        assert by_outcome[(SETTLEMENT_OUTCOME_CONTRACT_ERROR, "0xBAD")] == 0
        assert by_outcome[(SETTLEMENT_OUTCOME_CONTRACT_ERROR, "0xERR")] == 0
        assert by_outcome[(SETTLEMENT_OUTCOME_CONTRACT_ERROR, "0xREST")] == 1


# ---------------------------------------------------------------------------
# TransactionPreparationBehaviour: every settlement tx fits the gas limit
# ---------------------------------------------------------------------------

# Requests one settlement tx carries under the shipped gas config.
_DEFAULT_CAPACITY = (
    DEFAULT_MANUAL_GAS_LIMIT - DEFAULT_SETTLEMENT_BASE_GAS
) // DEFAULT_SETTLEMENT_GAS_PER_REQUEST
_OK_SIMULATION = {"data": b"\xdd", "simulation_ok": True}
_ONCHAIN_BACKLOG_GAS_LIMIT = 1_500_000
# Off-chain requests that fit after the 3 on-chain ones at that limit.
_OFFCHAIN_NEXT_TO_ONCHAIN = 4
_USAGE_TX = {"to": "0xHASH", "value": 0, "data": b"\x00"}
_HASH_TX = {"to": "0xMETA", "value": 0, "data": b"\x01"}
# A one-mech profit split: the process-payment tx, then three transfers.
_SPLIT_TXS = [{"to": "0xBT", "value": 0, "data": b"\x02"}] + [
    {"to": "0xMECH", "value": 0, "data": b"\x03"} for _ in range(3)
]
_MARKETPLACE_IDS = (11, 12)
_LEGACY_ID = "r-legacy"


def _explicit_tasks(n: int, sender: str = "0xSENDER") -> List[Dict[str, Any]]:
    """``n`` explicit-nonce off-chain done tasks of one sender, nonces 1..n."""
    tasks = []
    for i in range(1, n + 1):
        task = TestGetOffchainTasksDeliverData._offchain_task(
            f"{sender}-{i}", sender=sender, nonce=i, nonce_mode=NONCE_MODE_EXPLICIT
        )
        task["actual_delivery_rate"] = 70
        # Off-chain tasks are delivered through the designated marketplace mech.
        task["is_marketplace_mech"] = True
        tasks.append(task)
    return tasks


class TestSettlementFitsGasLimit:
    """A settlement tx always fits the gas limit; the remainder settles next period."""

    @staticmethod
    def _make_b(**params: Any) -> "_DummyTransPrep":
        ctx = _make_full_ctx(**{"cap_and_actual_enabled": True, **params})
        b = _DummyTransPrep(name="b", skill_context=ctx)
        b._synchronized_data = MagicMock(safe_contract_address="0xSAFE")
        return b

    @staticmethod
    def _build_offchain_batch(
        b: Any, done_tasks: List[Dict[str, Any]]
    ) -> Tuple[List[str], List[Dict[str, Any]], MagicMock]:
        """One period: the included ids, the deliver calls sent, the skip mock."""
        b._synchronized_data.done_tasks = done_tasks
        calls: List[Dict[str, Any]] = []

        def _capture(*_args: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return _gen_returning(_state_contract_msg(_OK_SIMULATION))()

        with (
            patch.object(b, "get_contract_api_response", side_effect=_capture),
            patch.object(
                b, "_get_offchain_requester_balance", side_effect=_gen_returning(10**9)
            ),
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            _tx_list, included = _run_gen(b._get_offchain_tasks_deliver_data())
        return included, calls, mock_skip

    def _settle_over_periods(
        self, b: Any, tasks: List[Dict[str, Any]]
    ) -> List[List[str]]:
        """Run periods until every task settles; each period drops what it included."""
        pending, batches = list(tasks), []
        while pending:
            included, calls, mock_skip = self._build_offchain_batch(b, pending)
            mock_skip.assert_not_called()
            assert included, "a period with pending work must make progress"
            delivered = sum(
                len(c[OffchainKeys.DELIVER_WITH_SIGNATURES.value]) for c in calls
            )
            assert delivered == len(included)
            batches.append(included)
            pending = [t for t in pending if t["request_id"] not in included]
        return batches

    @pytest.mark.parametrize("n_requests", [1, 4, 5, 6, 20, 50])
    def test_explicit_backlog_settles_in_batches_that_each_fit(
        self, n_requests: int
    ) -> None:
        """Each batch fits; together the batches cover every request once, in nonce order."""
        tasks = _explicit_tasks(n_requests)
        batches = self._settle_over_periods(self._make_b(), tasks)
        assert all(
            recorded_settlement_gas(len(batch)) <= DEFAULT_MANUAL_GAS_LIMIT
            for batch in batches
        )
        assert len(batches) == -(-n_requests // _DEFAULT_CAPACITY)
        assert [rid for batch in batches for rid in batch] == [
            t["request_id"] for t in tasks
        ]

    def test_held_requests_are_not_charged_a_settlement_attempt(self) -> None:
        """Requests left out for gas keep their done task and are not noted as skipped."""
        b = self._make_b()
        tasks = _explicit_tasks(6)
        included, calls, mock_skip = self._build_offchain_batch(b, tasks)
        assert included == [t["request_id"] for t in tasks[:_DEFAULT_CAPACITY]]
        (call_kwargs,) = calls
        assert call_kwargs["nonces"] == [1, 2, 3, 4]
        mock_skip.assert_not_called()

    def test_batch_choice_is_independent_of_input_order(self) -> None:
        """Agents that see the done tasks in a different order build the same batches."""
        tasks = _explicit_tasks(5, sender="0xA") + _explicit_tasks(5, sender="0xB")
        forward = self._settle_over_periods(self._make_b(), tasks)
        backward = self._settle_over_periods(self._make_b(), list(reversed(tasks)))
        assert forward == backward
        assert forward[0] == [f"0xA-{i}" for i in range(1, 5)]
        assert forward[1] == ["0xA-5", "0xB-1", "0xB-2"]

    def _settle_groups_over_periods(
        self, b: Any, tasks: List[Dict[str, Any]]
    ) -> List[List[int]]:
        """Run periods until every task settles; return each period's group sizes."""
        pending, batches = list(tasks), []
        while pending:
            included, calls, mock_skip = self._build_offchain_batch(b, pending)
            mock_skip.assert_not_called()
            assert included, "a period with pending work must make progress"
            batches.append(
                [len(c[OffchainKeys.DELIVER_WITH_SIGNATURES.value]) for c in calls]
            )
            pending = [t for t in pending if t["request_id"] not in included]
        return batches

    @pytest.mark.parametrize(
        "manual_gas_limit, n_groups",
        [
            (DEFAULT_MANUAL_GAS_LIMIT, 1),
            (DEFAULT_MANUAL_GAS_LIMIT, 2),
            (DEFAULT_MANUAL_GAS_LIMIT, RECORDED_OUT_OF_GAS_GROUPS_AT_1M - 1),
            (DEFAULT_MANUAL_GAS_LIMIT, RECORDED_OUT_OF_GAS_GROUPS_AT_1M),
            (DEFAULT_MANUAL_GAS_LIMIT, 10),
            (8_000_000, 50),
        ],
    )
    def test_one_request_groups_settle_in_batches_that_each_fit(
        self, manual_gas_limit: int, n_groups: int
    ) -> None:
        """Every batch of first-time requester groups fits the recorded gas.

        :param manual_gas_limit: the settlement tx gas limit.
        :param n_groups: one-request groups, each from its own requester.
        """
        tasks = [
            task
            for i in range(n_groups)
            for task in _explicit_tasks(1, sender=f"0x{i:040x}")
        ]
        b = self._make_b(manual_gas_limit=manual_gas_limit)
        batches = self._settle_groups_over_periods(b, tasks)
        assert all(
            recorded_grouped_settlement_gas(sizes) <= manual_gas_limit
            for sizes in batches
        )
        assert sum(len(sizes) for sizes in batches) == n_groups

    def test_default_budget_holds_back_the_batch_that_ran_out_of_gas(self) -> None:
        """The recorded multi-group batch is split, and its budget is above its gasUsed."""
        tasks = [
            task
            for i in range(RECORDED_OUT_OF_GAS_GROUPS_AT_1M)
            for task in _explicit_tasks(1, sender=f"0x{i:040x}")
        ]
        included, calls, _ = self._build_offchain_batch(self._make_b(), tasks)
        assert 0 < len(calls) < RECORDED_OUT_OF_GAS_GROUPS_AT_1M
        assert len(included) == len(calls)
        groups = RECORDED_OUT_OF_GAS_GROUPS_AT_1M
        budget = (
            DEFAULT_SETTLEMENT_BASE_GAS
            + (groups - 1) * DEFAULT_SETTLEMENT_GAS_PER_REQUESTER_GROUP
            + groups * DEFAULT_SETTLEMENT_GAS_PER_REQUEST
        )
        assert budget >= RECORDED_FIRST_TIME_GROUPS_GAS_USED[groups]

    @pytest.mark.parametrize(
        "group_gas, expected_groups",
        [
            (0, RECORDED_OUT_OF_GAS_GROUPS_AT_1M),
            (DEFAULT_SETTLEMENT_GAS_PER_REQUESTER_GROUP, 3),
            (125_000, 3),
            (125_001, 2),
            (400_000, 2),
            (400_001, 1),
        ],
    )
    def test_group_budget_sets_how_many_requesters_share_a_tx(
        self, group_gas: int, expected_groups: int
    ) -> None:
        """Groups past the first each pay the group budget; the first pays none.

        :param group_gas: ``settlement_gas_per_requester_group``.
        :param expected_groups: groups the first batch carries.
        """
        tasks = [
            task
            for i in range(RECORDED_OUT_OF_GAS_GROUPS_AT_1M)
            for task in _explicit_tasks(1, sender=f"0x{i:040x}")
        ]
        b = self._make_b(settlement_gas_per_requester_group=group_gas)
        _included, calls, _ = self._build_offchain_batch(b, tasks)
        assert len(calls) == expected_groups

    def test_requesters_fill_the_tx_by_earliest_deadline(self) -> None:
        """A requester whose deadline comes first is settled first, whatever its address."""
        later = _explicit_tasks(4, sender="0xA")
        sooner = _explicit_tasks(4, sender="0xB")
        for task in sooner:
            task[beh_mod.DEADLINE_KEY] = _FAR_DEADLINE - 1
        sequential_only = [
            TestGetOffchainTasksDeliverData._offchain_task("0x0-1", sender="0x0")
        ]
        batches = self._settle_over_periods(
            self._make_b(), sequential_only + later + sooner
        )
        assert batches == [
            [t["request_id"] for t in sooner],
            [t["request_id"] for t in later],
            ["0x0-1"],
        ]

    @pytest.mark.parametrize("cap_and_actual_enabled", [True, False])
    def test_sequential_group_over_capacity_keeps_its_lowest_nonces(
        self, cap_and_actual_enabled: bool
    ) -> None:
        """A sequential group is cut to a nonce prefix and still uses its usual call."""
        b = self._make_b(cap_and_actual_enabled=cap_and_actual_enabled)
        tasks = [
            TestGetOffchainTasksDeliverData._offchain_task(f"s{i}", nonce=i)
            for i in (6, 2, 5, 1, 4, 3)
        ]
        included, calls, _ = self._build_offchain_batch(b, tasks)
        assert included == ["s1", "s2", "s3", "s4"]
        (call_kwargs,) = calls
        assert call_kwargs["contract_callable"] == (
            "get_offchain_deliver_data_with_cap"
            if cap_and_actual_enabled
            else "get_offchain_deliver_data"
        )
        assert "nonces" not in call_kwargs

    def test_explicit_group_over_capacity_keeps_its_earliest_deadlines(self) -> None:
        """An explicit group is cut to the requests closest to expiry, in nonce order."""
        b = self._make_b()
        tasks = _explicit_tasks(6)
        for task, deadline in zip(tasks, (9, 3, 8, 1, 7, 3)):
            task[beh_mod.DEADLINE_KEY] = _FAR_DEADLINE - 10 + deadline
        included, calls, mock_skip = self._build_offchain_batch(b, tasks)
        assert included == ["0xSENDER-2", "0xSENDER-4", "0xSENDER-5", "0xSENDER-6"]
        (call_kwargs,) = calls
        assert call_kwargs["nonces"] == [2, 4, 5, 6]
        assert call_kwargs["deadlines"] == [
            _FAR_DEADLINE - 10 + d for d in (3, 1, 7, 3)
        ]
        mock_skip.assert_not_called()

    def test_explicit_group_with_equal_deadlines_keeps_its_lowest_nonces(
        self,
    ) -> None:
        """Equal deadlines fall back to nonce order."""
        b = self._make_b()
        tasks = list(reversed(_explicit_tasks(6)))
        included, _calls, _ = self._build_offchain_batch(b, tasks)
        assert included == [f"0xSENDER-{i}" for i in range(1, 5)]

    def test_sequential_group_within_capacity_is_delivered_whole(self) -> None:
        """A group that fits goes out unchanged in a single call."""
        b = self._make_b(cap_and_actual_enabled=False)
        tasks = [
            TestGetOffchainTasksDeliverData._offchain_task(f"s{i}", nonce=i)
            for i in range(1, _DEFAULT_CAPACITY + 1)
        ]
        included, calls, _ = self._build_offchain_batch(b, tasks)
        assert included == [t["request_id"] for t in tasks]
        (call_kwargs,) = calls
        assert len(call_kwargs[OffchainKeys.DELIVER_WITH_SIGNATURES.value]) == len(
            tasks
        )

    @pytest.mark.parametrize(
        "manual_gas_limit, expected",
        [
            (DEFAULT_MANUAL_GAS_LIMIT, 4),
            (450_000, 1),
            (449_999, 0),
            (300_000, 0),
            (8_000_000, 51),
        ],
    )
    def test_capacity_follows_the_gas_config(
        self, manual_gas_limit: int, expected: int
    ) -> None:
        """Capacity is the spare gas over the base, in whole per-request budgets."""
        b = self._make_b(manual_gas_limit=manual_gas_limit)
        assert b._settlement_request_capacity() == expected

    def test_default_capacity_is_below_the_batch_that_ran_out_of_gas(self) -> None:
        """The shipped config never builds the batch size that reverted on the fork."""
        capacity = self._make_b()._settlement_request_capacity()
        assert 0 < capacity < RECORDED_OUT_OF_GAS_ITEMS_AT_1M
        assert recorded_settlement_gas(capacity) <= DEFAULT_MANUAL_GAS_LIMIT

    def test_a_tight_gas_limit_settles_one_request_per_period(self) -> None:
        """At a limit that fits one request, a group is never sent whole."""
        b = self._make_b(manual_gas_limit=450_000)
        batches = self._settle_over_periods(b, _explicit_tasks(3))
        assert batches == [["0xSENDER-1"], ["0xSENDER-2"], ["0xSENDER-3"]]

    def test_marketplace_mechs_share_the_remaining_capacity(self) -> None:
        """Marketplace requests past the capacity are held without a contract call."""
        b = self._make_b()
        tasks = [
            {
                "mech_address": mech,
                "request_id": rid,
                "requestId": rid,
                "task_result": "de" * 16,
            }
            for mech, rid in (("0xM1", 1), ("0xM1", 2), ("0xM2", 3), ("0xM2", 4))
        ]
        calls: List[Dict[str, Any]] = []

        def _capture(*_args: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return _gen_returning(_state_contract_msg(_OK_SIMULATION))()

        with (
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(False)),
            patch.object(b, "get_contract_api_response", side_effect=_capture),
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            _tx_list, included = _run_gen(
                b._get_marketplace_tasks_deliver_data(tasks, 3)
            )
        assert included == ["1", "2", "3"]
        assert [len(c[MarketplaceKeys.REQUEST_IDS.value]) for c in calls] == [2, 1]
        mock_skip.assert_not_called()

    @staticmethod
    def _onchain_tasks(
        period: int, legacy_response: bool = False
    ) -> List[Dict[str, Any]]:
        """Two marketplace requests and one legacy request arriving in ``period``."""
        marketplace = [
            {
                "is_marketplace_mech": True,
                "mech_address": "0xM1",
                "request_id": rid + 100 * period,
                "requestId": rid + 100 * period,
                "task_result": "de" * 16,
            }
            for rid in _MARKETPLACE_IDS
        ]
        legacy: Dict[str, Any] = {
            "is_marketplace_mech": False,
            "request_id": f"{_LEGACY_ID}-{period}",
        }
        if legacy_response:
            legacy["transaction"] = {"to": "0xTOOL", "value": 0, "data": b"\x04"}
        return marketplace + [legacy]

    @staticmethod
    def _build_payload(
        b: Any,
        done_tasks: List[Dict[str, Any]],
        update_hash_tx: Optional[Dict[str, Any]] = None,
        split_profit_txs: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """One full payload build: the included ids and the txs sent to the multisend."""
        b._synchronized_data.done_tasks = done_tasks
        multisend = MagicMock(side_effect=_gen_returning("encoded"))
        with (
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(update_hash_tx)
            ),
            patch.object(
                b,
                "get_split_profit_txs",
                side_effect=_gen_returning(split_profit_txs or []),
            ),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_state_contract_msg(_OK_SIMULATION)),
            ),
            patch.object(
                b,
                "_get_offchain_requester_balance",
                side_effect=_gen_returning(10**9),
            ),
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(False)),
            patch.object(
                b,
                "_get_deliver_tx",
                side_effect=lambda task, _deadline: _gen_returning(
                    {"to": "0xLEGACY", "value": 0, "data": b"", "simulation_ok": True}
                )(),
            ),
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(_USAGE_TX)
            ),
            patch.object(b, "_to_multisend", multisend),
        ):
            result = _run_gen(b.get_payload_content())
        envelope = decode_tx_payload(result)
        assert envelope is not None
        return envelope["included_request_ids"], multisend.call_args.args[0]

    def test_onchain_deliveries_settle_every_period_under_an_offchain_backlog(
        self,
    ) -> None:
        """Prepaid on-chain requests go first; off-chain groups take what is left.

        The off-chain group follows other delivery calls, so it pays its group
        budget: 4 off-chain requests fit next to the 3 on-chain ones at 1.5M.
        """
        b = self._make_b(manual_gas_limit=_ONCHAIN_BACKLOG_GAS_LIMIT)
        backlog = _explicit_tasks(20)
        for period in range(3):
            onchain = self._onchain_tasks(period)
            included, _txs = self._build_payload(b, backlog + onchain)
            onchain_ids = [str(t["request_id"]) for t in onchain]
            assert included[: len(onchain_ids)] == onchain_ids
            assert included[len(onchain_ids) :] == [
                t["request_id"] for t in backlog[:_OFFCHAIN_NEXT_TO_ONCHAIN]
            ]
            backlog = [t for t in backlog if t["request_id"] not in included]
        assert len(backlog) == 20 - 3 * _OFFCHAIN_NEXT_TO_ONCHAIN

    def test_offchain_group_after_onchain_deliveries_pays_its_group_budget(
        self,
    ) -> None:
        """At the shipped limit, 3 on-chain requests leave no room for an off-chain group."""
        onchain = self._onchain_tasks(0)
        included, _txs = self._build_payload(
            self._make_b(), _explicit_tasks(4) + onchain
        )
        assert included == [str(t["request_id"]) for t in onchain]

    def test_legacy_response_tx_takes_its_budget_from_the_capacity(self) -> None:
        """A legacy delivery carrying a response tx leaves less room for off-chain."""
        b = self._make_b()
        onchain = self._onchain_tasks(0, legacy_response=True)
        included, txs = self._build_payload(b, _explicit_tasks(4) + onchain)
        assert included == ["11", "12", f"{_LEGACY_ID}-0"]
        assert onchain[-1]["transaction"] in txs

    @pytest.mark.parametrize(
        "update_hash_tx, split_profit_txs, offchain_included",
        [
            pytest.param(None, None, _DEFAULT_CAPACITY, id="deliveries_only"),
            pytest.param(_HASH_TX, None, 4, id="metadata_hash"),
            pytest.param(None, _SPLIT_TXS, 2, id="profit_split"),
            pytest.param(_HASH_TX, _SPLIT_TXS, 2, id="hash_and_split"),
        ],
    )
    def test_settlement_tx_fits_the_recorded_gas(
        self,
        update_hash_tx: Optional[Dict[str, Any]],
        split_profit_txs: Optional[List[Dict[str, Any]]],
        offchain_included: int,
    ) -> None:
        """Deliveries plus every other tx in the multisend stay under the limit.

        Checked against gas recorded on the fork, not against the budgets.

        :param update_hash_tx: the metadata hash tx, or None when not sent.
        :param split_profit_txs: the profit split txs, or None when not sent.
        :param offchain_included: how many off-chain requests the tx carries.
        """
        b = self._make_b()
        included, txs = self._build_payload(
            b, _explicit_tasks(20), update_hash_tx, split_profit_txs
        )
        assert len(included) == offchain_included
        extra = (RECORDED_METADATA_HASH_GAS if update_hash_tx else 0) + (
            RECORDED_PROCESS_PAYMENT_GAS
            + (len(split_profit_txs) - 1) * RECORDED_PROFIT_TRANSFER_GAS
            if split_profit_txs
            else 0
        )
        assert (
            recorded_settlement_gas(len(included)) + extra <= DEFAULT_MANUAL_GAS_LIMIT
        )
        for tx in [update_hash_tx, *(split_profit_txs or [])]:
            if tx is not None:
                assert tx in txs


# Inconclusive deliver simulations and the per-round simulation budget
# ---------------------------------------------------------------------------

_SIM_PERIOD = 4


def _sim_body(data: bytes, ok: bool, timed_out: bool = False) -> Dict[str, Any]:
    """Return a deliver-data contract body carrying a simulation verdict."""
    return {"data": data, "simulation_ok": ok, SIMULATION_TIMED_OUT_KEY: timed_out}


_UNBOUNDED_GAS_LIMIT = 100_000_000


def _make_sim_b(
    local_tasks: List[Dict[str, Any]],
    round_timeout_seconds: float = 30.0,
    **params: Any,
) -> "_DummyTransPrep":
    """Return a tx-prep behaviour whose local and synced done tasks are ``local_tasks``."""
    ctx = _make_full_ctx(
        done_tasks=[dict(task) for task in local_tasks],
        round_timeout_seconds=round_timeout_seconds,
        **params,
    )
    b = _DummyTransPrep(name="b", skill_context=ctx)
    mock_sd = MagicMock()
    mock_sd.done_tasks = local_tasks
    mock_sd.safe_contract_address = "0xSAFE"
    mock_sd.period_count = _SIM_PERIOD
    b._synchronized_data = mock_sd
    return b


def _counts(mock_count: MagicMock) -> Dict[Tuple[str, str], int]:
    """Map ``(outcome, mech_address)`` to the amount ``count_settlement`` was called with."""
    return {(c.args[0], c.args[2]): c.args[3] for c in mock_count.call_args_list}


def _charged(b: Any) -> List[str]:
    """Return the ids of local done tasks that carry a settlement attempt."""
    return [
        str(task["request_id"])
        for task in b.context.shared_state[DONE_TASKS]
        if SETTLEMENT_ATTEMPTS_KEY in task
    ]


class TestSimulationBudget:
    """The deadline handed to each simulation shrinks with the round's budget."""

    def test_deadline_is_the_per_call_bound_before_a_budget_starts(self) -> None:
        """Without a started budget each simulation gets the full per-call bound."""
        b = _make_sim_b([], round_timeout_seconds=150.0)
        assert b.next_simulation_deadline() == SIMULATION_RPC_DEADLINE_SECONDS

    def test_deadline_before_a_budget_starts_fits_the_whole_budget(self) -> None:
        """A budget shorter than the per-call bound caps the deadline before it starts."""
        b = _make_sim_b([], round_timeout_seconds=30.0)
        assert b.next_simulation_deadline() == 30.0 * SIMULATION_ROUND_BUDGET_FRACTION

    def test_starting_a_running_budget_keeps_its_end(self) -> None:
        """A later inconclusive simulation does not extend the running budget."""
        b = _make_sim_b([], round_timeout_seconds=150.0)
        with patch.object(beh_mod.time, "monotonic", return_value=0.0):
            b.start_simulation_budget()
        with patch.object(beh_mod.time, "monotonic", return_value=74.0):
            b.start_simulation_budget()
            assert b.next_simulation_deadline() == 1.0

    def test_deadline_is_capped_by_the_per_call_bound(self) -> None:
        """A large budget still bounds each call at the per-call deadline."""
        b = _make_sim_b([], round_timeout_seconds=150.0)
        b.start_simulation_budget()
        assert b.next_simulation_deadline() == SIMULATION_RPC_DEADLINE_SECONDS

    def test_deadline_is_capped_by_the_remaining_budget(self) -> None:
        """A small round leaves less than the per-call bound for the next call."""
        b = _make_sim_b([], round_timeout_seconds=4.0)
        with patch.object(beh_mod.time, "monotonic", return_value=100.0):
            b.start_simulation_budget()
        with patch.object(beh_mod.time, "monotonic", return_value=100.5):
            deadline = b.next_simulation_deadline()
        assert deadline == 4.0 * SIMULATION_ROUND_BUDGET_FRACTION - 0.5

    @pytest.mark.parametrize("round_timeout_seconds", [0.0, -1.0])
    def test_deadline_is_none_once_the_budget_is_spent(
        self, round_timeout_seconds: float
    ) -> None:
        """No time left in the budget means the next simulation is not started."""
        b = _make_sim_b([], round_timeout_seconds=round_timeout_seconds)
        b.start_simulation_budget()
        assert b.next_simulation_deadline() is None


class TestInconclusiveSimulationDefers:
    """An inconclusive simulation keeps the task for the next period, uncharged."""

    @staticmethod
    def _offchain_task(request_id: str, sender: str) -> Dict[str, Any]:
        return {
            "request_id": request_id,
            IS_OFFCHAIN: True,
            NONCE: 1,
            SENDER: sender,
            "ipfs_hash": "0x" + "ab" * 16,
            "signature": "0x" + "cd" * 32,
            "task_result": "de" * 16,
            "delivery_rate": 100,
        }

    @staticmethod
    def _marketplace_task(request_id: int, mech: str) -> Dict[str, Any]:
        return {
            MECH_ADDRESS: mech,
            "request_id": request_id,
            "requestId": request_id,
            "task_result": "de" * 16,
        }

    def test_offchain_timeout_defers_only_that_group(self) -> None:
        """A timed-out requester group is deferred; the other group is delivered."""
        tasks = [
            self._offchain_task("r-ok", "0xOK"),
            self._offchain_task("r-slow", "0xSLOW"),
        ]
        b = _make_sim_b(tasks)
        by_requester = {
            "0xOK": _state_contract_msg(_sim_body(b"\x01", ok=True)),
            "0xSLOW": _state_contract_msg(_sim_body(b"\x02", False, timed_out=True)),
        }

        def _respond(*_args: Any, **kwargs: Any) -> Any:
            return _gen_returning(by_requester[kwargs["requester"]])()

        with (
            patch.object(b, "get_contract_api_response", side_effect=_respond),
            patch.object(b, "count_settlement") as mock_count,
        ):
            tx_list, included = _run_gen(b._get_offchain_tasks_deliver_data())

        assert [tx["data"] for tx in tx_list] == [b"\x01"]
        assert included == ["r-ok"]
        assert _charged(b) == []
        counts = _counts(mock_count)
        assert counts[(SETTLEMENT_OUTCOME_SIM_DEFERRED, "0xMECH")] == 1
        assert counts.get((SETTLEMENT_OUTCOME_SIM_FAILED, "0xMECH"), 0) == 0

    def test_offchain_revert_is_still_charged(self) -> None:
        """A conclusive failure keeps charging an attempt, unlike a timeout."""
        b = _make_sim_b([self._offchain_task("r-bad", "0xBAD")])
        msg = _state_contract_msg(_sim_body(b"\x02", ok=False))
        with patch.object(
            b, "get_contract_api_response", side_effect=_gen_returning(msg)
        ):
            result = _run_gen(b._get_offchain_tasks_deliver_data())
        assert result == ([], [])
        assert _charged(b) == ["r-bad"]

    def test_marketplace_timeout_defers_only_that_mech(self) -> None:
        """A timed-out mech group is deferred; the other mech is delivered."""
        tasks = [
            self._marketplace_task(1, "0xSLOW"),
            self._marketplace_task(2, "0xOK"),
        ]
        b = _make_sim_b(tasks)
        by_mech = {
            "0xSLOW": _state_contract_msg(_sim_body(b"\x01", False, timed_out=True)),
            "0xOK": _state_contract_msg(_sim_body(b"\x02", ok=True)),
        }

        def _respond(*_args: Any, **kwargs: Any) -> Any:
            return _gen_returning(by_mech[kwargs["contract_address"]])()

        with (
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(False)),
            patch.object(b, "get_contract_api_response", side_effect=_respond),
            patch.object(b, "count_settlement") as mock_count,
        ):
            tx_list, included = _run_gen(b._get_marketplace_tasks_deliver_data(tasks))

        assert [tx["to"] for tx in tx_list] == ["0xOK"]
        assert included == ["2"]
        assert _charged(b) == []
        assert _counts(mock_count)[(SETTLEMENT_OUTCOME_SIM_DEFERRED, "0xSLOW")] == 1

    def test_marketplace_simulation_gets_the_round_deadline(self) -> None:
        """The deadline from the round budget reaches the deliver-data call."""
        tasks = [self._marketplace_task(1, "0xOK")]
        b = _make_sim_b(tasks, round_timeout_seconds=4.0)
        b.start_simulation_budget()
        msg = _state_contract_msg(_sim_body(b"\x01", ok=True))
        with (
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(False)),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg)
            ) as mock_call,
        ):
            _run_gen(b._get_marketplace_tasks_deliver_data(tasks))
        deadline = mock_call.call_args.kwargs["deadline_seconds"]
        assert 0 < deadline <= 4.0 * SIMULATION_ROUND_BUDGET_FRACTION

    def test_spent_budget_defers_without_simulating(self) -> None:
        """Once the budget is spent no deliver-data call is made and the group is deferred."""
        b = _make_sim_b([self._offchain_task("r1", "0xSENDER")], 0.0)
        b.start_simulation_budget()
        with (
            patch.object(b, "get_contract_api_response") as mock_call,
            patch.object(b, "count_settlement") as mock_count,
        ):
            result = _run_gen(b._get_offchain_tasks_deliver_data())
        assert result == ([], [])
        mock_call.assert_not_called()
        assert _charged(b) == []
        assert _counts(mock_count)[(SETTLEMENT_OUTCOME_SIM_DEFERRED, "0xMECH")] == 1

    def _legacy_payload(
        self, b: Any, deliver_tx: Any = None, deliver: Any = None
    ) -> Tuple[str, MagicMock]:
        """Build the payload with only legacy delivers, from ``deliver_tx`` or ``deliver``."""
        usage_tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        with (
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(None)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b, "_get_deliver_tx", side_effect=deliver or _gen_returning(deliver_tx)
            ) as mock_deliver,
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(usage_tx)
            ),
            patch.object(b, "_to_multisend", side_effect=_gen_returning("encoded")),
        ):
            return _run_gen(b.get_payload_content()), mock_deliver

    def test_legacy_timeout_is_excluded_and_uncharged(self) -> None:
        """A timed-out legacy deliver is left out of the payload and not charged."""
        b = _make_sim_b([{"is_marketplace_mech": False, "request_id": "r1"}])
        deliver_tx = {"to": "0xMECH", "value": 0, "data": b"\x00"}
        deliver_tx.update(_sim_body(b"\x00", False, timed_out=True))
        result, _ = self._legacy_payload(b, deliver_tx)
        assert decode_tx_payload(result) == {
            "tx_hash": "encoded",
            "included_request_ids": [],
        }
        assert _charged(b) == []

    def test_payload_round_does_not_start_the_budget_eagerly(self) -> None:
        """Healthy simulations past the budget's length all reach the vote payload."""
        request_ids = ["r1", "r2", "r3", "r4"]
        tasks = [{"is_marketplace_mech": False, "request_id": r} for r in request_ids]
        b = _make_sim_b(tasks, round_timeout_seconds=150.0)
        seconds_per_call = 24.0
        clock = [0.0]

        def _deliver(_task: Any, deadline: float) -> Any:
            clock[0] += min(seconds_per_call, deadline)
            deliver_tx = {"to": "0xMECH", "value": 0, "data": b"\x00"}
            ok = deadline >= seconds_per_call
            deliver_tx.update(_sim_body(b"\x00", ok, timed_out=not ok))
            return _gen_returning(deliver_tx)()

        with patch.object(beh_mod.time, "monotonic", lambda: clock[0]):
            result, _ = self._legacy_payload(b, deliver=_deliver)
        assert decode_tx_payload(result) == {
            "tx_hash": "encoded",
            "included_request_ids": request_ids,
        }

    def test_payload_round_resets_a_spent_budget(self) -> None:
        """A budget spent in an earlier round does not carry into the next one."""
        b = _make_sim_b([{"is_marketplace_mech": False, "request_id": "r1"}], 150.0)
        b._simulation_budget_ends_at = time.monotonic() - 1.0
        deliver_tx = {"to": "0xMECH", "value": 0, "data": b"\x00"}
        deliver_tx.update(_sim_body(b"\x00", ok=True))
        result, mock_deliver = self._legacy_payload(b, deliver_tx)
        assert mock_deliver.call_args.args[1] == SIMULATION_RPC_DEADLINE_SECONDS
        assert decode_tx_payload(result) == {
            "tx_hash": "encoded",
            "included_request_ids": ["r1"],
        }

    def _run_offchain_with_clock(
        self, verdicts: Dict[str, Dict[str, Any]], seconds_per_call: float
    ) -> Tuple[Any, List[str]]:
        """Deliver one off-chain group per sender, each call advancing a fake clock."""
        tasks = [self._offchain_task(f"r-{s}", s) for s in verdicts]
        # Room for every group, so only the simulation budget limits the batch.
        b = _make_sim_b(
            tasks, round_timeout_seconds=150.0, manual_gas_limit=_UNBOUNDED_GAS_LIMIT
        )
        b.reset_simulation_budget()
        clock = [0.0]

        def _respond(*_args: Any, **kwargs: Any) -> Any:
            clock[0] += seconds_per_call
            return _gen_returning(_state_contract_msg(verdicts[kwargs["requester"]]))()

        with (
            patch.object(beh_mod.time, "monotonic", lambda: clock[0]),
            patch.object(b, "get_contract_api_response", side_effect=_respond),
            patch.object(b, "count_settlement"),
        ):
            _, included = _run_gen(b._get_offchain_tasks_deliver_data())
        return b, included

    def test_slow_conclusive_simulations_never_spend_the_budget(self) -> None:
        """Healthy calls past the budget's length are all delivered, since no budget runs."""
        ok = _sim_body(b"\x01", ok=True)
        verdicts = {"0xA": ok, "0xB": ok, "0xC": ok, "0xD": ok}
        b, included = self._run_offchain_with_clock(verdicts, seconds_per_call=24.0)
        assert included == ["r-0xA", "r-0xB", "r-0xC", "r-0xD"]
        assert b._simulation_budget_ends_at is None

    def test_first_inconclusive_simulation_starts_the_budget(self) -> None:
        """The budget runs from the first inconclusive verdict, so later groups are cut off."""
        ok = _sim_body(b"\x01", ok=True)
        # Requester groups settle in address order, so 0xB is the second call.
        verdicts = {
            "0xA": ok,
            "0xB": _sim_body(b"\x02", False, timed_out=True),
            "0xC": ok,
            "0xD": ok,
            "0xE": ok,
            "0xF": ok,
        }
        b, included = self._run_offchain_with_clock(verdicts, seconds_per_call=25.0)
        assert included == ["r-0xA", "r-0xC", "r-0xD", "r-0xE"]
        assert _charged(b) == []

    def test_inconclusive_split_profits_starts_the_budget(self) -> None:
        """An inconclusive payment simulation starts the budget like a deliver one."""
        b = _make_sim_b([], round_timeout_seconds=150.0)
        b.reset_simulation_budget()
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        payment_tx = {"to": "0xTRACK", "value": 0, "data": b"\x00"}
        payment_tx.update(_sim_body(b"\x00", False, timed_out=True))
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b, "_get_process_payment_tx", side_effect=_gen_returning(payment_tx)
            ),
        ):
            assert _run_gen(b.get_split_profit_txs()) is None
        assert b._simulation_budget_ends_at is not None

    def test_split_profits_skipped_when_budget_is_spent(self) -> None:
        """Profit splitting does not simulate once the round's budget is spent."""
        b = _make_sim_b([], round_timeout_seconds=0.0)
        b.start_simulation_budget()
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(b, "_get_process_payment_tx") as mock_payment,
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None
        mock_payment.assert_not_called()

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (_sim_body(b"\x01", False, timed_out=True), True),
            (_sim_body(b"\x01", ok=True), False),
            ({"data": b"\x01", "simulation_ok": True}, False),
        ],
    )
    def test_deliver_tx_carries_the_timeout_verdict(
        self, body: Dict[str, Any], expected: bool
    ) -> None:
        """The deliver tx reports the timeout flag, defaulting to conclusive when absent."""
        b = _make_sim_b([])
        task = {"mech_address": "0xMECH", "request_id": "r1", "task_result": b"\xaa"}
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_state_contract_msg(body)),
        ) as mock_call:
            tx = _run_gen(b._get_deliver_marketplace_tx(task, 3.5))
        assert tx[SIMULATION_TIMED_OUT_KEY] is expected
        assert mock_call.call_args.kwargs["deadline_seconds"] == 3.5


# ---------------------------------------------------------------------------
# TaskSubmissionRoundBehaviour class attributes
# ---------------------------------------------------------------------------


class TestTaskSubmissionRoundBehaviour:
    """Test Task Submission Round Behaviour."""

    def test_round_behaviour_composition(self) -> None:
        """Initial behaviour, app class, and behaviour set are wired correctly."""
        from packages.valory.skills.task_submission_abci.behaviours import (
            TransactionPreparationBehaviour,
        )
        from packages.valory.skills.task_submission_abci.rounds import (
            TaskSubmissionAbciApp,
        )

        assert (
            TaskSubmissionRoundBehaviour.initial_behaviour_cls is TaskPoolingBehaviour
        )
        assert TaskSubmissionRoundBehaviour.abci_app_cls is TaskSubmissionAbciApp
        assert (
            TransactionPreparationBehaviour in TaskSubmissionRoundBehaviour.behaviours
        )
        assert TaskPoolingBehaviour in TaskSubmissionRoundBehaviour.behaviours


# ---------------------------------------------------------------------------
# Tests for get_split_profit_txs in FundsSplittingBehaviour
# ---------------------------------------------------------------------------


class TestGetSplitProfitTxs:
    """Test Get Split Profit Txs."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_empty_list_when_no_split(self) -> None:
        """Test returns empty list when no split."""
        b = self._make_b()
        with patch.object(
            b, "_should_split_profits", side_effect=_gen_returning(False)
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result == []

    def test_returns_none_when_mech_info_unavailable(self) -> None:
        """Test returns none when mech info unavailable."""
        b = self._make_b()
        b.context.params.agent_mech_contract_addresses = ["0xMECH"]
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None

    def test_returns_none_when_profits_is_none(self) -> None:
        """Test returns none when profits is none."""
        b = self._make_b()
        # non-NVM mech type (plain bytes)
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(
                b, "_calculate_mech_profits", side_effect=_gen_returning(None)
            ),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None

    def test_returns_none_when_process_payment_tx_is_none(self) -> None:
        """Test returns none when process payment tx is none."""
        b = self._make_b()
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b, "_get_process_payment_tx", side_effect=_gen_returning(None)
            ),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None

    def test_returns_none_when_simulation_fails(self) -> None:
        """Test returns none when simulation fails."""
        b = self._make_b()
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": False,
        }
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b, "_get_process_payment_tx", side_effect=_gen_returning(process_tx)
            ),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None

    def test_returns_none_when_split_funds_is_none(self) -> None:
        """Test returns none when split funds is none."""
        b = self._make_b()
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None

    def test_returns_none_when_transfer_tx_is_none(self) -> None:
        """Test returns none when transfer tx is none."""
        b = self._make_b()
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"op0": 100}  # amount > 0 → need transfer tx
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
            patch.object(b, "_get_transfer_tx", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None

    def test_skips_zero_amount_receivers(self) -> None:
        """Test skips zero amount receivers."""
        b = self._make_b()
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"op0": 0}  # amount=0 → skip, no transfer tx needed
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
        ):
            result = _run_gen(b.get_split_profit_txs())
        # Only process_payment_tx (no transfer txs for zero amounts), but txs is empty if only zeros
        # Actually process_payment_tx IS appended before split_funds, so txs=[process_tx]
        assert result is not None

    def test_returns_txs_with_native_transfer(self) -> None:
        """Test returns txs with native transfer."""
        b = self._make_b()
        # Non-NVM, non-TOKEN mech type → uses _get_transfer_tx
        mech_info = (b"\x00" * 32, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"op0": 900}
        transfer_tx = {"to": "0xMECH", "value": 0, "data": b"\x01"}
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
            patch.object(
                b, "_get_transfer_tx", side_effect=_gen_returning(transfer_tx)
            ),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is not None
        assert len(result) == 2  # process_payment_tx + transfer_tx

    def test_nvm_mech_adjusts_balance(self) -> None:
        """Test nvm mech adjusts balance."""
        b = self._make_b()
        # NVM type - use PAYMENT_TYPE_NATIVE_NVM hex
        from packages.valory.skills.task_submission_abci.behaviours import (
            PAYMENT_TYPE_NATIVE_NVM,
        )

        nvm_type = bytes.fromhex(PAYMENT_TYPE_NATIVE_NVM)
        mech_info = (nvm_type, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"op0": 0}
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_adjust_mech_balance", side_effect=_gen_returning(500)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(400)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is not None  # process_tx was added

    def test_nvm_mech_returns_none_when_adjust_fails(self) -> None:
        """Test nvm mech returns none when adjust fails."""
        b = self._make_b()
        from packages.valory.skills.task_submission_abci.behaviours import (
            PAYMENT_TYPE_NATIVE_NVM,
        )

        nvm_type = bytes.fromhex(PAYMENT_TYPE_NATIVE_NVM)
        mech_info = (nvm_type, "0xTRACK", 1000)
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_adjust_mech_balance", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None


# ---------------------------------------------------------------------------
# _to_multisend full success path
# ---------------------------------------------------------------------------


class TestToMultisendSuccess:
    """Test To Multisend Success."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        ctx.params.manual_gas_limit = 0
        b = _DummyTransPrep(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        return b

    def _patch_sd(self, b: Any) -> Any:
        return contextlib.nullcontext()

    def test_to_multisend_full_success(self) -> None:
        """Test to multisend full success."""
        b = self._make_b()
        raw_msg = _raw_tx_contract_msg({"data": "0x" + "ab" * 8})
        tx_hash = "cd" * 32
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(raw_msg)
            ),
            patch.object(b, "_get_safe_tx_hash", side_effect=_gen_returning(tx_hash)),
            patch(
                "packages.valory.skills.task_submission_abci.behaviours.hash_payload_to_hex",
                return_value="encoded_payload",
            ),
        ):
            result = _run_gen(
                b._to_multisend([{"to": "0xA", "value": 0, "data": b"\x00"}])
            )
        assert result == "encoded_payload"


# ---------------------------------------------------------------------------
# TransactionPreparationBehaviour.get_payload_content
# ---------------------------------------------------------------------------


class TestTransactionPreparationGetPayloadContent:
    """Test Transaction Preparation Get Payload Content."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        mock_sd = MagicMock()
        mock_sd.done_tasks = []
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        return b

    def _patch_sd(self, b: Any) -> Any:
        return contextlib.nullcontext()

    def test_returns_error_payload_when_update_usage_tx_none(self) -> None:
        """Test returns error payload when update usage tx none."""
        b = self._make_b()
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(None)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(b, "get_update_usage_tx", side_effect=_gen_returning(None)),
        ):
            from packages.valory.skills.task_submission_abci.rounds import (
                TransactionPreparationRound,
            )

            result = _run_gen(b.get_payload_content())
        assert result == TransactionPreparationRound.ERROR_PAYLOAD

    def test_returns_error_payload_when_multisend_fails(self) -> None:
        """Test returns error payload when multisend fails."""
        b = self._make_b()
        usage_tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(None)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(usage_tx)
            ),
            patch.object(b, "_to_multisend", side_effect=_gen_returning(None)),
        ):
            from packages.valory.skills.task_submission_abci.rounds import (
                TransactionPreparationRound,
            )

            result = _run_gen(b.get_payload_content())
        assert result == TransactionPreparationRound.ERROR_PAYLOAD

    def test_returns_multisend_str_on_full_success(self) -> None:
        """Test returns multisend str on full success."""
        b = self._make_b()
        usage_tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        hash_tx = {"to": "0xMETA", "value": 0, "data": b"\x01"}
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(hash_tx)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(usage_tx)
            ),
            patch.object(
                b, "_to_multisend", side_effect=_gen_returning("encoded_multisend")
            ),
        ):
            result = _run_gen(b.get_payload_content())
        # The vote is the envelope, never the bare multisend string.
        assert result != "encoded_multisend"
        assert decode_tx_payload(result) == {
            "tx_hash": "encoded_multisend",
            "included_request_ids": [],
        }

    def test_included_ids_aggregate_across_all_three_deliver_paths(self) -> None:
        """Marketplace, legacy and off-chain ids all land in the envelope, in that order."""
        b = self._make_b()
        legacy = {"is_marketplace_mech": False, "request_id": "r-legacy"}
        b._synchronized_data.done_tasks = [legacy]
        deliver_tx = {
            "to": "0xMECH",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        usage_tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(None)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning(([{"to": "0xA"}], ["r-off"])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([{"to": "0xB"}], ["r-mkt"])),
            ),
            patch.object(
                b, "_get_deliver_tx", side_effect=_gen_returning(dict(deliver_tx))
            ),
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(usage_tx)
            ),
            patch.object(b, "_to_multisend", side_effect=_gen_returning("encoded")),
        ):
            result = _run_gen(b.get_payload_content())
        assert decode_tx_payload(result) == {
            "tx_hash": "encoded",
            "included_request_ids": ["r-mkt", "r-legacy", "r-off"],
        }

    def test_abandoned_offchain_batch_contributes_no_ids(self) -> None:
        """A ``(None, [])`` off-chain result adds nothing to the envelope."""
        b = self._make_b()
        usage_tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(None)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning((None, [])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(usage_tx)
            ),
            patch.object(b, "_to_multisend", side_effect=_gen_returning("encoded")),
        ):
            result = _run_gen(b.get_payload_content())
        assert decode_tx_payload(result) == {
            "tx_hash": "encoded",
            "included_request_ids": [],
        }

    def test_returns_error_when_deliver_tx_is_none(self) -> None:
        """Test returns error when deliver tx is none."""
        b = self._make_b()
        b._synchronized_data.done_tasks = [
            {"is_marketplace_mech": False, "request_id": "r1"}
        ]
        usage_tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(None)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(b, "_get_deliver_tx", side_effect=_gen_returning(None)),
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(usage_tx)
            ),
        ):
            from packages.valory.skills.task_submission_abci.rounds import (
                TransactionPreparationRound,
            )

            result = _run_gen(b.get_payload_content())
        assert result == TransactionPreparationRound.ERROR_PAYLOAD

    def test_skips_deliver_with_failed_simulation(self) -> None:
        """Test skips deliver with failed simulation."""
        b = self._make_b()
        task = {"is_marketplace_mech": False, "request_id": "r1"}
        b._synchronized_data.done_tasks = [task]
        b.context.shared_state[DONE_TASKS] = [dict(task)]
        deliver_tx = {
            "to": "0xMECH",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": False,
        }
        usage_tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(None)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b, "_get_deliver_tx", side_effect=_gen_returning(dict(deliver_tx))
            ),
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(usage_tx)
            ),
            patch.object(b, "_to_multisend", side_effect=_gen_returning("encoded")),
            patch.object(b, "note_settlement_skipped") as mock_skip,
        ):
            result = _run_gen(b.get_payload_content())
        # deliver skipped but the vote still completes, with the skipped
        # id absent from the envelope so it is not pruned as settled. The
        # task is retried through the same cap as the other two paths.
        assert decode_tx_payload(result) == {
            "tx_hash": "encoded",
            "included_request_ids": [],
        }
        mock_skip.assert_called_once_with(
            ["r1"], SOURCE_ONCHAIN, "0xmech", b.synchronized_data.period_count
        )

    def test_appends_response_tx_when_present(self) -> None:
        """Test appends response tx when present."""
        b = self._make_b()
        response_tx = {"to": "0xRESP", "value": 0, "data": b"\x02"}
        task = {
            "is_marketplace_mech": False,
            "request_id": "r1",
            "transaction": response_tx,
        }
        b._synchronized_data.done_tasks = [task]
        deliver_tx = {
            "to": "0xMECH",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        usage_tx = {"to": "0xHASH", "value": 0, "data": b"\x00"}
        with (
            self._patch_sd(b),
            patch.object(
                b, "get_mech_update_hash_tx", side_effect=_gen_returning(None)
            ),
            patch.object(b, "get_split_profit_txs", side_effect=_gen_returning([])),
            patch.object(
                b,
                "_get_offchain_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b,
                "_get_marketplace_tasks_deliver_data",
                side_effect=_gen_returning(([], [])),
            ),
            patch.object(
                b, "_get_deliver_tx", side_effect=_gen_returning(dict(deliver_tx))
            ),
            patch.object(
                b, "get_update_usage_tx", side_effect=_gen_returning(usage_tx)
            ),
            patch.object(b, "_to_multisend", side_effect=_gen_returning("encoded")),
        ):
            result = _run_gen(b.get_payload_content())
        assert decode_tx_payload(result) == {
            "tx_hash": "encoded",
            "included_request_ids": ["r1"],
        }


# ---------------------------------------------------------------------------
# _get_marketplace_tasks_deliver_data with NVM mech (lines 1801-1812)
# ---------------------------------------------------------------------------


class _DummyBaseNoMixin(TaskExecutionBaseBehaviour):
    """Dummy without mixin — for testing the real synchronized_data property."""

    matching_round: Type[AbstractRound] = _CAST_ROUND  # type: ignore

    def async_act(self) -> Generator[None, None, None]:
        yield from ()


class TestSynchronizedDataProperty:
    """Cover line 159: TaskExecutionBaseBehaviour.synchronized_data property."""

    def test_returns_synchronized_data_from_shared_state(self) -> None:
        """Test returns synchronized data from shared state."""
        ctx = _make_full_ctx()
        b = _DummyBaseNoMixin(name="b", skill_context=ctx)
        # ctx.state.synchronized_data is set in _make_full_ctx
        result = b.synchronized_data
        assert result is ctx.state.synchronized_data


class TestGetSplitProfitTxsTokenMech:
    """Cover lines 597-613, 630-631: token type mech path in get_split_profit_txs."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        return _DummyFunds(name="b", skill_context=ctx)

    def test_returns_none_when_no_mech_addresses(self) -> None:
        """Test returns none when no mech addresses."""
        b = self._make_b()
        b.context.params.agent_mech_contract_addresses = []
        with patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None  # txs=[] → return None

    def test_token_mech_returns_none_when_token_address_none(self) -> None:
        """Test token mech returns none when token address none."""
        b = self._make_b()
        from packages.valory.skills.task_submission_abci.behaviours import (
            PAYMENT_TYPE_TOKEN,
        )

        token_type = bytes.fromhex(PAYMENT_TYPE_TOKEN)
        mech_info = (token_type, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"op0": 500}  # non-zero amount triggers token path
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
            patch.object(b, "_get_token_address", side_effect=_gen_returning(None)),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is None

    def test_token_mech_success_with_token_transfer(self) -> None:
        """Test token mech success with token transfer."""
        b = self._make_b()
        from packages.valory.skills.task_submission_abci.behaviours import (
            PAYMENT_TYPE_TOKEN,
        )

        token_type = bytes.fromhex(PAYMENT_TYPE_TOKEN)
        mech_info = (token_type, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"op0": 500}
        token_transfer_tx = {"to": "0xMECH", "value": 0, "data": b"\x02"}
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
            patch.object(
                b, "_get_token_address", side_effect=_gen_returning("0xTOKEN")
            ),
            patch.object(
                b,
                "_get_token_transfer_tx",
                side_effect=_gen_returning(token_transfer_tx),
            ),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is not None
        assert len(result) == 2  # process_tx + token_transfer_tx

    def test_fixed_price_token_usdc_routes_to_erc20_branch(self) -> None:
        """USDC mech (FixedPriceTokenUSDC paymentType) must take the ERC20 branch.

        Guards against the regression where an unrecognised token-payment
        paymentType falls through to _get_transfer_tx and encodes a native
        transfer, which reverts on-chain because the mech contract holds the
        token but no native balance.
        """
        b = self._make_b()
        from packages.valory.skills.task_submission_abci.behaviours import (
            PAYMENT_TYPE_TOKEN_USDC,
        )

        usdc_type = bytes.fromhex(PAYMENT_TYPE_TOKEN_USDC)
        mech_info = (usdc_type, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"0xSERVICE_OWNER": 900}
        token_transfer_tx = {"to": "0xMECH", "value": 0, "data": b"\x02"}
        native_transfer_sentinel = MagicMock()
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
            patch.object(
                b, "_get_token_address", side_effect=_gen_returning("0xTOKEN")
            ),
            patch.object(
                b,
                "_get_token_transfer_tx",
                side_effect=_gen_returning(token_transfer_tx),
            ),
            patch.object(b, "_get_transfer_tx", native_transfer_sentinel),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is not None
        assert len(result) == 2  # process_tx + token_transfer_tx (not native)
        native_transfer_sentinel.assert_not_called()

    def test_unrecognised_payment_type_warns_before_native_fallback(self) -> None:
        """Unknown paymentType falls back to native transfer AND logs a warning.

        Guards against the regression where a new token rail is added to
        the ``PAYMENT_TYPE_*`` constants but forgotten in
        ``TOKEN_PAYMENT_TYPES`` — the withdraw path silently reverts
        on-chain with GS013. The warning surfaces the misconfiguration
        in agent logs before the on-chain revert lands.
        """
        b = self._make_b()
        unknown_type = bytes.fromhex(
            "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
        )
        mech_info = (unknown_type, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"0xSERVICE_OWNER": 900}
        native_transfer_tx = {"to": "0xSERVICE_OWNER", "value": 900, "data": b""}
        warn_spy = MagicMock()
        b.context.logger.warning = warn_spy  # type: ignore[assignment]
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
            patch.object(
                b, "_get_transfer_tx", side_effect=_gen_returning(native_transfer_tx)
            ),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is not None
        warn_spy.assert_called_once()
        warn_msg = warn_spy.call_args[0][0]
        assert "Unrecognised mech_type" in warn_msg
        assert unknown_type.hex() in warn_msg
        assert "TOKEN_PAYMENT_TYPES" in warn_msg

    def test_known_native_payment_type_does_not_warn(self) -> None:
        """Legitimate ``PAYMENT_TYPE_NATIVE`` mechs must not trip the warning.

        The unrecognised-mech-type warning is scoped to hashes outside
        both ``TOKEN_PAYMENT_TYPES`` and ``KNOWN_NATIVE_PAYMENT_TYPES``;
        a plain native rail is the intended path.
        """
        b = self._make_b()
        from packages.valory.skills.task_submission_abci.behaviours import (
            PAYMENT_TYPE_NATIVE,
        )

        native_type = bytes.fromhex(PAYMENT_TYPE_NATIVE)
        mech_info = (native_type, "0xTRACK", 1000)
        process_tx = {
            "to": "0xTRACK",
            "value": 0,
            "data": b"\x00",
            "simulation_ok": True,
        }
        split_funds = {"0xSERVICE_OWNER": 900}
        native_transfer_tx = {"to": "0xSERVICE_OWNER", "value": 900, "data": b""}
        warn_spy = MagicMock()
        b.context.logger.warning = warn_spy  # type: ignore[assignment]
        with (
            patch.object(b, "_should_split_profits", side_effect=_gen_returning(True)),
            patch.object(b, "_get_mech_info", side_effect=_gen_returning(mech_info)),
            patch.object(b, "_calculate_mech_profits", side_effect=_gen_returning(900)),
            patch.object(
                b,
                "_get_process_payment_tx",
                side_effect=_gen_returning(dict(process_tx)),
            ),
            patch.object(b, "_split_funds", side_effect=_gen_returning(split_funds)),
            patch.object(
                b, "_get_transfer_tx", side_effect=_gen_returning(native_transfer_tx)
            ),
        ):
            result = _run_gen(b.get_split_profit_txs())
        assert result is not None
        warn_spy.assert_not_called()


class TestMarketplaceNvmMechPath:
    """Test Marketplace Nvm Mech Path."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        return b

    def test_nvm_mech_encodes_data(self) -> None:
        """Test nvm mech encodes data."""
        b = self._make_b()
        task = {
            "mech_address": "0xMECH",
            "request_id": 12345,
            "requestId": 12345,
            "task_result": "de" * 16,
        }
        mock_sd = MagicMock()
        mock_sd.safe_contract_address = "0xSAFE"
        b._synchronized_data = mock_sd
        encoded_ids = [b"\x00" * 32]
        encoded_datas = [b"\xab" * 16]
        msg_deliver = _state_contract_msg({"data": b"\xdd", "simulation_ok": True})
        with (
            patch.object(b, "_get_is_nvm_mech", side_effect=_gen_returning(True)),
            patch.object(
                b,
                "_get_encoded_deliver_data",
                side_effect=_gen_returning((encoded_ids, encoded_datas)),
            ),
            patch.object(
                b, "get_contract_api_response", side_effect=_gen_returning(msg_deliver)
            ),
        ):
            tx_list, included = _run_gen(b._get_marketplace_tasks_deliver_data([task]))
        assert len(tx_list) == 1
        # NVM encoding rewrites the ABI ids; the reported ids stay the raw ones.
        assert included == ["12345"]


# ---------------------------------------------------------------------------
# FundsSplittingBehaviour — _should_split_profits / _split_funds
# (previously in test_funds_split.py; conftest fixtures are inlined here)
# ---------------------------------------------------------------------------


class TestFundsSplittingBehaviourSplit:
    """Tests for FundsSplittingBehaviour._should_split_profits and _split_funds."""

    @pytest.fixture
    def fs_ctx(self) -> SimpleNamespace:
        """Test fs ctx."""
        return _make_fs_ctx()

    @pytest.fixture
    def fs_behaviour(self, fs_ctx: SimpleNamespace) -> _DummyFunds:
        """Test fs behaviour."""
        return _DummyFunds(name="fs", skill_context=fs_ctx)

    @pytest.fixture
    def patch_mech_info(
        self, monkeypatch: pytest.MonkeyPatch, fs_behaviour: _DummyFunds
    ) -> Callable[[Dict[str, int]], None]:
        """Test patch mech info."""

        def _apply(balances_by_addr: Dict[str, int]) -> None:
            def _fake(
                self: _DummyFunds, mech_address: str
            ) -> Generator[None, None, Optional[Tuple[bytes, str, int]]]:
                if False:
                    yield
                bal = balances_by_addr.get(mech_address)
                if bal is None:
                    return None
                return b"\x00", "0xBalanceTracker", bal

            monkeypatch.setattr(_DummyFunds, "_get_mech_info", _fake)

        return _apply

    @pytest.fixture(autouse=True)
    def _no_agent_deficits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default: no agent needs funding; individual tests override via monkeypatch."""

        def _stub(self: _DummyFunds) -> Generator[None, None, Optional[Dict[str, int]]]:
            if False:
                yield
            return {}

        monkeypatch.setattr(_DummyFunds, "_get_agent_funding_amounts", _stub)

    def test_split_true_at_exact_threshold(
        self, fs_behaviour: _DummyFunds, fs_ctx: SimpleNamespace, patch_mech_info: Any
    ) -> None:
        """Return True when the mech balance equals the threshold."""
        fs_ctx.params.profit_split_balance = 10
        fs_ctx.params.agent_mech_contract_addresses = ["0xA"]
        patch_mech_info({"0xA": 10})
        assert _run_gen(fs_behaviour._should_split_profits()) is True

    def test_split_false_below_threshold(
        self, fs_behaviour: _DummyFunds, fs_ctx: SimpleNamespace, patch_mech_info: Any
    ) -> None:
        """Return False when the mech balance is below the threshold."""
        fs_ctx.params.profit_split_balance = 10
        fs_ctx.params.agent_mech_contract_addresses = ["0xA"]
        patch_mech_info({"0xA": 9})
        assert _run_gen(fs_behaviour._should_split_profits()) is False

    def test_balance_logic_avoids_old_modulo_flakiness(
        self, fs_behaviour: _DummyFunds, fs_ctx: SimpleNamespace, patch_mech_info: Any
    ) -> None:
        """Threshold logic triggers once balance surpasses target (avoids 9→11 miss)."""
        fs_ctx.params.profit_split_balance = 10
        fs_ctx.params.agent_mech_contract_addresses = ["0xA"]
        patch_mech_info({"0xA": 11})
        assert _run_gen(fs_behaviour._should_split_profits()) is True

    def test_error_on_missing_mech_info_returns_false(
        self, fs_behaviour: _DummyFunds, fs_ctx: SimpleNamespace, patch_mech_info: Any
    ) -> None:
        """If a mech returns None from _get_mech_info, method returns False."""
        fs_ctx.params.profit_split_balance = 10
        fs_ctx.params.agent_mech_contract_addresses = ["0xMissing"]
        patch_mech_info({})
        assert _run_gen(fs_behaviour._should_split_profits()) is False

    def test_agent_dips_below_minimum_triggers_split_via_deficit(
        self,
        fs_behaviour: _DummyFunds,
        fs_ctx: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When an agent needs funding, _should_split_profits() returns True immediately."""
        ONE_XDAI = 10**18
        fs_ctx.params.minimum_agent_balance = 10**17
        fs_ctx.params.agent_funding_amount = 2 * 10**17
        fs_ctx.params.profit_split_balance = ONE_XDAI
        fs_ctx.params.agent_mech_contract_addresses = ["0xMECH"]

        calls: Dict[str, int] = {"funds": 0}

        def _get_agent_funding_amounts_deficit(
            self: Any,
        ) -> Generator[None, None, Optional[Dict[str, int]]]:
            calls["funds"] += 1
            if False:
                yield
            return {"0xAGENT": fs_ctx.params.agent_funding_amount}

        monkeypatch.setattr(
            type(fs_behaviour),
            "_get_agent_funding_amounts",
            _get_agent_funding_amounts_deficit,
        )

        assert _run_gen(fs_behaviour._should_split_profits()) is True
        assert calls["funds"] == 1

    def test_owner_share_rounding_wei_error(
        self,
        fs_behaviour: _DummyFunds,
        fs_ctx: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """int(0.1 * profits) != profits // 10 for large integers — code uses //."""
        profits: int = 1_000_000_000_000_003_139
        fs_ctx.params.service_owner_share = 1000
        fs_ctx.params.on_chain_service_id = 1

        def _no_deficits(self: Any) -> Generator[None, None, Optional[Dict[str, int]]]:
            if False:
                yield
            return {}

        def _owner(self: Any, _sid: int) -> Generator[None, None, Optional[str]]:
            if False:
                yield
            return "0xOWNER"

        def _ops(
            self: Any, operator_share: int
        ) -> Generator[None, None, Optional[Dict[str, int]]]:
            if False:
                yield
            return {"0xOP": operator_share}

        monkeypatch.setattr(
            type(fs_behaviour), "_get_agent_funding_amounts", _no_deficits
        )
        monkeypatch.setattr(type(fs_behaviour), "_get_service_owner", _owner)
        monkeypatch.setattr(type(fs_behaviour), "_get_funds_by_operator", _ops)

        split = _run_gen(fs_behaviour._split_funds(profits))
        assert split is not None
        assert split["0xOWNER"] == profits // 10

    def test_split_exact_allocation_no_deficits_bps(
        self,
        fs_behaviour: _DummyFunds,
        fs_ctx: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """No agent deficits: owner gets bps share, operator gets remainder. Sum == profits."""
        profits: int = 1_000_000_000_000_003_139
        fs_ctx.params.service_owner_share = 1_000
        fs_ctx.params.on_chain_service_id = 1

        def _no_deficits(self: Any) -> Generator[None, None, Optional[Dict[str, int]]]:
            if False:
                yield
            return {}

        def _owner(self: Any, _sid: int) -> Generator[None, None, Optional[str]]:
            if False:
                yield
            return "0xOWNER"

        def _ops(
            self: Any, operator_share: int
        ) -> Generator[None, None, Optional[Dict[str, int]]]:
            if False:
                yield
            return {"0xOP": operator_share}

        monkeypatch.setattr(
            type(fs_behaviour), "_get_agent_funding_amounts", _no_deficits
        )
        monkeypatch.setattr(type(fs_behaviour), "_get_service_owner", _owner)
        monkeypatch.setattr(type(fs_behaviour), "_get_funds_by_operator", _ops)

        split = _run_gen(fs_behaviour._split_funds(profits))
        assert split is not None
        owner_expected = profits * fs_ctx.params.service_owner_share // 10_000
        operator_expected = profits - owner_expected
        assert split == {"0xOWNER": owner_expected, "0xOP": operator_expected}
        assert sum(split.values()) == profits

    def test_split_with_agent_deficits_exact_totals_bps(
        self,
        fs_behaviour: _DummyFunds,
        fs_ctx: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With agent deficits, agents funded first; remainder split owner/operator."""
        profits: int = 2_000_000_000_000_000_000
        fs_ctx.params.service_owner_share = 1_000
        fs_ctx.params.on_chain_service_id = 1

        agent_funding_amount = 200_000_000_000_000_000
        deficits_map: Dict[str, int] = {
            "0xA1": agent_funding_amount,
            "0xA2": agent_funding_amount,
        }
        total_deficits = sum(deficits_map.values())

        def _deficits(self: Any) -> Generator[None, None, Optional[Dict[str, int]]]:
            if False:
                yield
            return dict(deficits_map)

        def _owner(self: Any, _sid: int) -> Generator[None, None, Optional[str]]:
            if False:
                yield
            return "0xOWNER"

        def _ops(
            self: Any, operator_share: int
        ) -> Generator[None, None, Optional[Dict[str, int]]]:
            if False:
                yield
            return {"0xOP": operator_share}

        monkeypatch.setattr(type(fs_behaviour), "_get_agent_funding_amounts", _deficits)
        monkeypatch.setattr(type(fs_behaviour), "_get_service_owner", _owner)
        monkeypatch.setattr(type(fs_behaviour), "_get_funds_by_operator", _ops)

        split = _run_gen(fs_behaviour._split_funds(profits))
        assert split is not None
        remainder = profits - total_deficits
        owner_expected = remainder * fs_ctx.params.service_owner_share // 10_000
        operator_expected = remainder - owner_expected
        expected = dict(deficits_map)
        expected["0xOWNER"] = owner_expected
        expected["0xOP"] = operator_expected
        assert split == expected
        assert sum(split.values()) == profits

    def test_split_when_deficits_exceed_profits_proportional_only_to_agents(
        self,
        fs_behaviour: _DummyFunds,
        fs_ctx: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If total agent deficits > profits, split proportionally among agents only."""
        profits: int = 900
        deficits_map: Dict[str, int] = {"0xA": 600, "0xB": 600}

        def _deficits(self: Any) -> Generator[None, None, Optional[Dict[str, int]]]:
            if False:
                yield
            return dict(deficits_map)

        def _owner(self: Any, _sid: int) -> Generator[None, None, Optional[str]]:
            if False:
                yield
            return "0xOWNER"

        monkeypatch.setattr(type(fs_behaviour), "_get_agent_funding_amounts", _deficits)
        monkeypatch.setattr(type(fs_behaviour), "_get_service_owner", _owner)

        split = _run_gen(fs_behaviour._split_funds(profits))
        assert split is not None
        total_need = sum(deficits_map.values())
        expected_a = (deficits_map["0xA"] * profits) // total_need
        expected_b = (deficits_map["0xB"] * profits) // total_need
        assert "0xOWNER" not in split
        assert "0xOP" not in split
        assert split == {"0xA": expected_a, "0xB": expected_b}
        assert sum(split.values()) <= profits


# ---------------------------------------------------------------------------
# Tests for async_act: TaskPoolingBehaviour and TransactionPreparationBehaviour
# ---------------------------------------------------------------------------


class TestTaskPoolingBehaviourAsyncAct:
    """Drive TaskPoolingBehaviour.async_act through the real generator body."""

    def test_async_act_runs_to_done(self) -> None:
        """async_act builds a payload and marks itself done."""
        ctx = _make_benchmark_ctx()
        b = TaskPoolingBehaviour(name="b", skill_context=ctx)

        def _payload_content() -> Generator[None, None, str]:
            yield from ()
            return json.dumps([])

        with (
            patch.object(b, "handle_submitted_tasks", side_effect=_noop_gen),
            patch.object(b, "get_payload_content", side_effect=_payload_content),
            patch.object(b, "send_a2a_transaction", side_effect=_noop_gen_with_args),
            patch.object(b, "wait_until_round_end", side_effect=_noop_gen),
        ):
            _run_gen(b.async_act())

        assert b.is_done()


class TestPostTxSettlementBehaviourAsyncAct:
    """Drive PostTxSettlementBehaviour.async_act through the real generator body."""

    def test_confirmed_tx_releases_the_caps_of_its_requests(self) -> None:
        """Requests in the confirmed tx stop holding their caps; others keep theirs."""
        ctx = _make_benchmark_ctx()
        ctx.shared_state[RESERVED_CAPS_BY_SENDER] = {
            "0xa": {"r-settled": 100, "r-waiting": 200},
            "0xb": {"r-settled-b": 300},
        }
        b = PostTxSettlementBehaviour(name="b", skill_context=ctx)
        synced = SimpleNamespace(
            done_tasks=[],
            tx_included_request_ids=["r-settled", "r-settled-b"],
            final_tx_hash="0xTX",
        )

        with (
            patch.object(
                PostTxSettlementBehaviour,
                "synchronized_data",
                new_callable=PropertyMock,
                return_value=synced,
            ),
            patch.object(b, "_do_predict_api_write_best_effort", side_effect=_noop_gen),
            patch.object(b, "send_a2a_transaction", side_effect=_noop_gen_with_args),
            patch.object(b, "wait_until_round_end", side_effect=_noop_gen),
        ):
            _run_gen(b.async_act())

        assert b.is_done()
        assert ctx.shared_state[RESERVED_CAPS_BY_SENDER] == {"0xa": {"r-waiting": 200}}


class TestTransactionPreparationBehaviourAsyncAct:
    """Drive TransactionPreparationBehaviour.async_act through the real generator body."""

    def test_async_act_runs_to_done(self) -> None:
        """async_act builds a transaction payload and marks itself done."""
        ctx = _make_benchmark_ctx()
        b = TransactionPreparationBehaviour(name="b", skill_context=ctx)

        def _tx_hash() -> Generator[None, None, str]:
            yield from ()
            return "some_tx_hash"

        with (
            patch.object(b, "get_payload_content", side_effect=_tx_hash),
            patch.object(b, "send_a2a_transaction", side_effect=_noop_gen_with_args),
            patch.object(b, "wait_until_round_end", side_effect=_noop_gen),
        ):
            _run_gen(b.async_act())

        assert b.is_done()


# ---------------------------------------------------------------------------
# Contract API error-path tests
# ---------------------------------------------------------------------------


class TestFundsSplittingContractErrors:
    """Test contract API error branches in FundsSplittingBehaviour methods."""

    def _make_b(self) -> "_DummyFunds":
        ctx = _make_full_ctx()
        b = _DummyFunds(name="b", skill_context=ctx)
        b._synchronized_data = SimpleNamespace(
            safe_contract_address="0xSAFE",
            all_participants=frozenset(["0xA"]),
            done_tasks=[],
        )
        return b

    def test_get_mech_payment_type_contract_error(self) -> None:
        """Error from get_mech_type returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_mech_payment_type("0xOTHER"))
        assert result is None

    def test_get_balance_tracker_address_contract_error(self) -> None:
        """Error from get_balance_tracker_for_mech_type returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_balance_tracker_address(b"\x00" * 32))
        assert result is None

    def test_get_mech_info_contract_error_on_balance(self) -> None:
        """Error from get_mech_balance (3rd call in _get_mech_info) returns None."""
        b = self._make_b()
        with (
            patch.object(
                b, "_get_mech_payment_type", side_effect=_gen_returning(b"\x00" * 32)
            ),
            patch.object(
                b, "_get_balance_tracker_address", side_effect=_gen_returning("0xTRACK")
            ),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
        ):
            result = _run_gen(b._get_mech_info("0xMECH"))
        assert result is None

    def test_adjust_mech_balance_contract_error(self) -> None:
        """Error from get_token_credit_ratio returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._adjust_mech_balance("0xTRACKER", 100))
        assert result is None

    def test_get_process_payment_tx_contract_error(self) -> None:
        """Error from get_process_payment_tx returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_process_payment_tx("0xMECH", "0xTRACK"))
        assert result is None

    def test_get_fee_contract_error(self) -> None:
        """Error from get_fee returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_fee())
        assert result is None

    def test_get_max_fee_factor_contract_error(self) -> None:
        """Error from get_max_fee_factor returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_max_fee_factor("0xTRACK"))
        assert result is None

    def test_get_transfer_tx_contract_error(self) -> None:
        """Error from get_exec_tx_data returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_transfer_tx("0xMECH", "0xRECEIVER", 100))
        assert result is None

    def test_get_token_address_contract_error(self) -> None:
        """Error from get_token_address returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_token_address("0xTRACK"))
        assert result is None

    def test_get_token_transfer_tx_data_contract_error(self) -> None:
        """Error from get_transfer_tx_data returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(
                b._get_token_transfer_tx_data("0xTOKEN", "0xRECEIVER", 100)
            )
        assert result is None

    def test_get_token_transfer_tx_contract_error_on_exec(self) -> None:
        """Error from get_exec_tx_data (2nd call in _get_token_transfer_tx) returns None."""
        b = self._make_b()
        with (
            patch.object(
                b, "_get_token_transfer_tx_data", side_effect=_gen_returning(b"\xaa")
            ),
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
        ):
            result = _run_gen(
                b._get_token_transfer_tx("0xMECH", "0xTOKEN", "0xRECEIVER", 100)
            )
        assert result is None

    def test_accumulate_reqs_by_operator_contract_error(self) -> None:
        """Error from get_operators_mapping returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._accumulate_reqs_by_operator({"0xA": 5}))
        assert result is None


class TestTransPrepContractErrors:
    """Test contract API error branches in TransactionPreparationBehaviour methods."""

    def _make_b(self) -> "_DummyTransPrep":
        ctx = _make_full_ctx()
        b = _DummyTransPrep(name="b", skill_context=ctx)
        b._synchronized_data = SimpleNamespace(
            safe_contract_address="0xSAFE",
            all_participants=frozenset(["0xA"]),
            done_tasks=[],
            period_count=1,
        )
        return b

    def test_get_checkpoint_tx_contract_error(self) -> None:
        """Error from get_checkpoint_data returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_checkpoint_tx("0xHASH", "ab" * 16))
        assert result is None

    def test_get_latest_hash_contract_error(self) -> None:
        """Error from get_token_hash returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_latest_hash())
        assert result is None

    def test_get_mech_update_hash_tx_contract_error(self) -> None:
        """Error from get_update_hash_tx_data returns None."""
        b = self._make_b()
        # _should_update_hash needs to return True, so make latest_metadata_hash differ
        b.context.params.task_mutable_params.latest_metadata_hash = b"\x00" * 32
        with (
            _mock_to_multihash() as mtm,
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
        ):
            mtm.return_value = "ab" * 16
            result = _run_gen(b.get_mech_update_hash_tx())
        assert result is None

    def test_get_agent_mech_deliver_tx_contract_error(self) -> None:
        """Error from get_deliver_data returns None."""
        b = self._make_b()
        task_data = {
            "mech_address": "0xMECH",
            "request_id": "r1",
            "task_result": "deadbeef",
            "request_id_nonce": 0,
        }
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_agent_mech_deliver_tx(task_data))
        assert result is None

    def test_get_deliver_marketplace_tx_contract_error(self) -> None:
        """Error from get_deliver_to_market_tx returns None."""
        b = self._make_b()
        task_data = {
            "mech_address": "0xMECH",
            "request_id": "r1",
            "task_result": "deadbeef",
        }
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_deliver_marketplace_tx(task_data))
        assert result is None

    def test_get_offchain_tasks_deliver_data_contract_error(self) -> None:
        """Error from get_offchain_deliver_data returns None."""
        b = self._make_b()
        offchain_task = {
            "request_id": "r1",
            IS_OFFCHAIN: True,
            NONCE: 1,
            SENDER: "0xSENDER",
            OffchainDataValue.IPFS_HASH.value: "0x" + "aa" * 32,
            OffchainDataValue.SIGNATURE.value: "0x" + "bb" * 65,
            OffchainDataValue.TASK_RESULT.value: "cc" * 16,
            OffchainDataValue.DELIVERY_RATE.value: "10",
        }
        b._synchronized_data = SimpleNamespace(
            safe_contract_address="0xSAFE",
            done_tasks=[offchain_task],
            period_count=1,
        )
        b.context.shared_state[DONE_TASKS] = [dict(offchain_task)]
        with (
            patch.object(
                b,
                "get_contract_api_response",
                side_effect=_gen_returning(_error_contract_msg()),
            ),
            patch.object(b, "count_settlement") as mock_count,
        ):
            result = _run_gen(b._get_offchain_tasks_deliver_data())
        assert result == (None, [])
        # The failing group is charged an attempt (sim_failed); the batch
        # holds nothing else to count as contract_error.
        by_outcome = {c.args[0]: c.args[3] for c in mock_count.call_args_list}
        assert by_outcome == {
            SETTLEMENT_OUTCOME_SIM_FAILED: 1,
            SETTLEMENT_OUTCOME_DROPPED: 0,
            SETTLEMENT_OUTCOME_CONTRACT_ERROR: 0,
        }

    def test_get_is_nvm_mech_contract_error(self) -> None:
        """Error from get_is_nvm_mech returns None."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_is_nvm_mech("0xMECH"))
        assert result is None

    def test_get_encoded_deliver_data_contract_error(self) -> None:
        """Error from get_encoded_data_for_request returns (None, None)."""
        b = self._make_b()
        with patch.object(
            b,
            "get_contract_api_response",
            side_effect=_gen_returning(_error_contract_msg()),
        ):
            result = _run_gen(b._get_encoded_deliver_data([b"\x01"], [b"\x02"], [10]))
        assert result == (None, None)

    def test_get_marketplace_tasks_deliver_data_contract_error(self) -> None:
        """Error from get_marketplace_deliver_data returns None."""
        b = self._make_b()
        marketplace_tasks = [
            {
                MECH_ADDRESS: "0xMECH",
                "request_id": 1,
                MarketplaceData.REQUEST_ID.value: 1,
                MarketplaceData.TASK_RESULT.value: "aa" * 16,
            }
        ]
        # _get_is_nvm_mech must succeed (returning False so we skip encoding)
        # then get_contract_api_response for get_marketplace_deliver_data must fail
        call_count = 0

        def _side_effect(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call: _get_is_nvm_mech → STATE with is_nvm=False
                return _gen_returning(_state_contract_msg({"data": False}))(
                    *args, **kwargs
                )
            # Second call: get_marketplace_deliver_data → ERROR
            return _gen_returning(_error_contract_msg())(*args, **kwargs)

        b.context.shared_state[DONE_TASKS] = [dict(marketplace_tasks[0])]
        with (
            patch.object(b, "get_contract_api_response", side_effect=_side_effect),
            patch.object(b, "count_settlement") as mock_count,
        ):
            result = _run_gen(b._get_marketplace_tasks_deliver_data(marketplace_tasks))
        assert result == (None, [])
        # The failing mech group is charged an attempt (sim_failed); the
        # batch holds nothing else to count as contract_error.
        by_outcome = {c.args[0]: c.args[3] for c in mock_count.call_args_list}
        assert by_outcome == {
            SETTLEMENT_OUTCOME_SIM_FAILED: 1,
            SETTLEMENT_OUTCOME_DROPPED: 0,
            SETTLEMENT_OUTCOME_CONTRACT_ERROR: 0,
        }


# ---------------------------------------------------------------------------
# Contract-helper bytes-return invariant
# ---------------------------------------------------------------------------


class TestContractHelpersReturnBytes:
    """Pin the bytes-return invariant on tx-building contract helpers.

    Regression guard for the open-autonomy 0.21.18 refactor that removed the
    HexBytes(data) coercion inside multisend.encode_data. Both helpers below
    used to return the raw encode_abi str; the skill-level tests mock
    get_contract_api_response at the dispatcher boundary and do not exercise
    these helpers' real return shapes, so without this class a future revert
    of bytes.fromhex(data[2:]) would not be caught by CI.

    Lives here rather than under packages/valory/contracts/<name>/tests/
    because first-party contracts do not have their own tests/ infrastructure
    today; introducing it for only two contracts would establish a new
    convention mid-repo.
    """

    _SAMPLE_ENCODE_ABI = "0x5b34eba0" + "ab" * 32

    @staticmethod
    def _mock_contract_instance() -> MagicMock:
        instance = MagicMock()
        instance.encode_abi.return_value = (
            TestContractHelpersReturnBytes._SAMPLE_ENCODE_ABI
        )
        return instance

    def test_hash_checkpoint_get_checkpoint_data_returns_bytes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """HashCheckpointContract.get_checkpoint_data must return data as bytes."""
        monkeypatch.setattr(
            HashCheckpointContract,
            "get_instance",
            classmethod(lambda cls, *_, **__: self._mock_contract_instance()),
        )
        result = HashCheckpointContract.get_checkpoint_data(
            ledger_api=MagicMock(spec=EthereumApi),
            contract_address="0x0000000000000000000000000000000000000001",
            data=b"\xab" * 32,
        )
        assert isinstance(result["data"], bytes)
        assert result["data"].hex() == self._SAMPLE_ENCODE_ABI[2:]

    def test_complementary_service_metadata_get_update_hash_tx_data_returns_bytes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ComplementaryServiceMetadata.get_update_hash_tx_data must return data as bytes."""
        monkeypatch.setattr(
            ComplementaryServiceMetadata,
            "get_instance",
            classmethod(lambda cls, *_, **__: self._mock_contract_instance()),
        )
        result = ComplementaryServiceMetadata.get_update_hash_tx_data(
            ledger_api=MagicMock(spec=EthereumApi),
            contract_address="0x0000000000000000000000000000000000000002",
            service_id=42,
            metadata_hash=b"\xcd" * 32,
        )
        assert isinstance(result["data"], bytes)
        assert result["data"].hex() == self._SAMPLE_ENCODE_ABI[2:]


# ---------------------------------------------------------------------------
# Durable preimage stamps: the settlement skill marks each follow-up step on
# the off-chain record so a restart never replays work that already landed.
# ---------------------------------------------------------------------------

from packages.valory.skills.task_execution.utils import preimage  # noqa: E402

STAMP_REQUEST_ID = "r1"
STAMP_TX_HASH = "0x" + "cd" * 32
STAMP_SETTLED_AT = "2026-10-22T10:00:00.000000Z"
STAMP_SENDER = "0xSENDER"
STAMP_NONCE = 7


def _delivered_preimage_state(shared_state: Dict[str, Any]) -> None:
    """Switch retention on and seed one delivered record for ``STAMP_REQUEST_ID``."""
    preimage.init_shared_state(shared_state, retention_enabled=True)
    preimage.record_settlement(
        shared_state, STAMP_REQUEST_ID, "{}", "cid", preimage.STATUS_DELIVERED, 1.0
    )
    shared_state[preimage.PREIMAGE_WRITE_QUEUE].clear()


class TestRetryCapStampsAbandoned:
    """The tx-prep retry cap marks the dropped deliver on its preimage record."""

    PERIOD = 3

    def _make_b(self, attempts: int, offchain: bool = True) -> "_DummyTransPrep":
        task = {
            "request_id": STAMP_REQUEST_ID,
            IS_OFFCHAIN: offchain,
            SENDER: STAMP_SENDER,
            NONCE: STAMP_NONCE,
            SETTLEMENT_ATTEMPTS_KEY: attempts,
        }
        ctx = _make_full_ctx(done_tasks=[task])
        ctx.shared_state[SETTLING_NONCES_BY_SENDER] = {STAMP_SENDER: {STAMP_NONCE}}
        _delivered_preimage_state(ctx.shared_state)
        return _DummyTransPrep(name="b", skill_context=ctx)

    def _skip(self, b: Any) -> None:
        with patch.object(b, "count_settlement"):
            b.note_settlement_skipped(
                [STAMP_REQUEST_ID], SOURCE_OFFCHAIN, "0xMECH", self.PERIOD
            )

    def test_dropped_task_is_stamped_abandoned(self) -> None:
        """Reaching the cap stamps ``abandoned_at`` so the drainer never re-queues it."""
        b = self._make_b(attempts=MAX_SETTLEMENT_ATTEMPTS - 1)
        self._skip(b)
        record = b.context.shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]
        assert b.context.shared_state[DONE_TASKS] == []
        assert isinstance(record[preimage.FIELD_ABANDONED_AT], int)
        assert preimage.is_complete(record, require_posted=True) is True

    def test_onchain_drop_parks_nothing(self) -> None:
        """An on-chain task has no preimage row, so its drop never parks a stamp."""
        b = self._make_b(attempts=MAX_SETTLEMENT_ATTEMPTS - 1, offchain=False)
        b.context.shared_state[preimage.PREIMAGE_RECORDS].clear()
        self._skip(b)
        assert b.context.shared_state[DONE_TASKS] == []
        assert b.context.shared_state[preimage.PREIMAGE_PENDING_STAMPS] == {}

    def test_retried_task_is_not_stamped(self) -> None:
        """Below the cap the task stays queued and the record stays replayable."""
        b = self._make_b(attempts=0)
        self._skip(b)
        record = b.context.shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]
        assert len(b.context.shared_state[DONE_TASKS]) == 1
        assert record[preimage.FIELD_ABANDONED_AT] is None


class TestPostPredictApiBatchStampsPosted:
    """A 2xx on the delivered / replay batch stamps ``posted_at`` per event."""

    CHAIN_ID = 100

    @staticmethod
    def _event(request_id: str) -> Dict[str, Any]:
        return {
            "request": {"request_id": request_id, "chain_id": 100},
            "response": {"request_id": request_id, "delivery_tx_hash": None},
        }

    def _make_self(self, status_code: int) -> SimpleNamespace:
        shared_state: Dict[str, Any] = {}
        _delivered_preimage_state(shared_state)

        def _get_signature(*_a: Any, **_k: Any) -> Generator[None, None, str]:
            if False:  # pragma: no cover - generator shape only
                yield None
            return "0x" + "ab" * 65

        def _do_request(*_a: Any, **_k: Any) -> Generator[None, None, Any]:
            if False:  # pragma: no cover - generator shape only
                yield None
            return SimpleNamespace(status_code=status_code, body=b"{}")

        self_ = SimpleNamespace(
            context=SimpleNamespace(
                shared_state=shared_state,
                logger=SimpleNamespace(
                    info=lambda *a, **k: None,
                    warning=lambda *a, **k: None,
                    error=lambda *a, **k: None,
                    debug=lambda *a, **k: None,
                ),
                agent_address="0xAGENT",
            ),
            params=SimpleNamespace(predict_api_events_timeout_seconds=5.0),
            get_signature=_get_signature,
            _do_request=_do_request,
            _build_http_request_message=lambda **_k: (object(), object()),
            _drop_swept_from_pending=lambda _ids: None,
        )
        # Bind the real isolation helper so the unbound-method call resolves.
        self_._isolate_rejected_replay = lambda events, status: (
            beh_mod.PostTxSettlementBehaviour._isolate_rejected_replay(
                cast(beh_mod.PostTxSettlementBehaviour, self_), events, status
            )
        )
        return self_

    def _post(
        self,
        self_: SimpleNamespace,
        batch_label: str,
        events: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        gen = beh_mod.PostTxSettlementBehaviour._post_predict_api_batch(
            cast(beh_mod.PostTxSettlementBehaviour, self_),
            events=events if events is not None else [self._event(STAMP_REQUEST_ID)],
            mech_address="0x" + "11" * 20,  # EIP-712 encoder needs real addresses
            verifying_contract="0x" + "22" * 20,
            predict_api_url="https://example.invalid/events",
            batch_label=batch_label,
            swept_request_ids=None,
            stampable_request_ids={
                rid
                for rid in (
                    beh_mod._event_request_id(e)
                    for e in (events if events is not None else [])
                )
                if rid is not None
            }
            or {STAMP_REQUEST_ID},
        )
        _run_gen(gen)

    @pytest.mark.parametrize(
        "batch_label", [beh_mod.BATCH_LABEL_DELIVERED, beh_mod.BATCH_LABEL_REPLAY]
    )
    def test_2xx_stamps_posted_at(self, batch_label: str) -> None:
        """Delivered and replay batches stamp the record on success."""
        self_ = self._make_self(status_code=200)
        self._post(self_, batch_label)
        record = self_.context.shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]
        assert isinstance(record[preimage.FIELD_POSTED_AT], int)
        assert self_.context.shared_state[preimage.PREIMAGE_WRITE_QUEUE] == [
            STAMP_REQUEST_ID
        ]

    def test_sweep_batch_never_stamps(self) -> None:
        """Request-only sweep events are not deliveries; no posted stamp."""
        self_ = self._make_self(status_code=200)
        self._post(self_, beh_mod.BATCH_LABEL_SWEEP)
        record = self_.context.shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]
        assert record[preimage.FIELD_POSTED_AT] is None

    @staticmethod
    def _server_answered(self_: SimpleNamespace) -> None:
        """Mark that an earlier POST in this round returned 2xx."""
        self_.context.shared_state[beh_mod.PREDICT_API_ROUND_SERVER_OK] = True

    def test_4xx_on_a_multi_event_replay_shrinks_the_next_batch(self) -> None:
        """The server does not say which event it refused, so isolate by shrinking."""
        self_ = self._make_self(status_code=422)
        self._server_answered(self_)
        self._post(
            self_, beh_mod.BATCH_LABEL_REPLAY, [self._event("a"), self._event("b")]
        )
        ss = self_.context.shared_state
        assert ss[beh_mod.PREDICT_API_REPLAY_SHRINK] is True
        assert (
            ss[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID][preimage.FIELD_ABANDONED_AT]
            is None
        )

    def test_4xx_on_a_single_event_replay_marks_that_row_abandoned(self) -> None:
        """A refused one-event batch identifies the culprit; it stops blocking newer rows."""
        self_ = self._make_self(status_code=422)
        self._server_answered(self_)
        self._post(self_, beh_mod.BATCH_LABEL_REPLAY)
        record = self_.context.shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]
        assert isinstance(record[preimage.FIELD_ABANDONED_AT], int)
        assert preimage.is_complete(record, require_posted=True) is True

    @pytest.mark.parametrize("status_code", [401, 403, 404, 408, 429])
    def test_a_non_content_rejection_blames_no_row(self, status_code: int) -> None:
        """Statuses that are not about the payload refuse healthy rows too.

        A rate limit or a timeout can accept the delivered POST and refuse the
        replay POST seconds later, so the in-round 2xx is present and cannot
        carry the decision on its own. Blaming the row in flight would retire
        one good row per round for the length of the problem.

        :param status_code: the status the server returns for the replay batch.
        """
        self_ = self._make_self(status_code=status_code)
        self._server_answered(self_)
        self._post(self_, beh_mod.BATCH_LABEL_REPLAY)
        ss = self_.context.shared_state
        assert beh_mod.PREDICT_API_REPLAY_SHRINK not in ss
        assert (
            ss[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID][preimage.FIELD_ABANDONED_AT]
            is None
        )

    @pytest.mark.parametrize("status_code", [400, 413, 422])
    def test_rejection_without_a_successful_post_blames_no_row(
        self, status_code: int
    ) -> None:
        """A server-wide rejection answers every batch alike, so no row is at fault.

        Expired credentials, a revoked key or a rate limit refuse the healthy
        rows too. Attributing those to the single row in flight would retire
        one good row per round for the length of the outage and lose its
        analytics, which is the opposite of what the isolation is for.

        :param status_code: the status the server returns for every batch.
        """
        self_ = self._make_self(status_code=status_code)
        self._post(self_, beh_mod.BATCH_LABEL_REPLAY)
        ss = self_.context.shared_state
        assert beh_mod.PREDICT_API_REPLAY_SHRINK not in ss
        assert (
            ss[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID][preimage.FIELD_ABANDONED_AT]
            is None
        )

    def test_a_successful_post_does_not_carry_across_rounds(self) -> None:
        """The health signal is per round, so a later round cannot inherit it.

        Without the reset, one successful round would license every later
        round to blame a row for a server-wide rejection.
        """
        self_ = self._make_self(status_code=200)
        self._post(self_, beh_mod.BATCH_LABEL_DELIVERED)
        assert self_.context.shared_state[beh_mod.PREDICT_API_ROUND_SERVER_OK] is True

        # A fresh round over the same shared state, with nothing to post.
        next_round = SimpleNamespace(
            context=self_.context,
            params=SimpleNamespace(
                use_offchain=True,
                predict_api_events_url="https://example.invalid/events",
            ),
            synchronized_data=SimpleNamespace(done_tasks=[]),
            _extract_offchain_events=lambda: [],
            _sweep_pending_undelivered=lambda: ([], []),
            _replay_events_from_preimage=lambda _exclude: [],
        )
        _run_gen(
            beh_mod.PostTxSettlementBehaviour._do_predict_api_write_best_effort(
                cast(beh_mod.PostTxSettlementBehaviour, next_round)
            )
        )
        assert beh_mod.PREDICT_API_ROUND_SERVER_OK not in self_.context.shared_state

    def test_2xx_on_replay_clears_the_shrink_flag(self) -> None:
        """Once a replay batch lands, the batch size goes back to the configured value."""
        self_ = self._make_self(status_code=200)
        self_.context.shared_state[beh_mod.PREDICT_API_REPLAY_SHRINK] = True
        self._post(self_, beh_mod.BATCH_LABEL_REPLAY)
        assert beh_mod.PREDICT_API_REPLAY_SHRINK not in self_.context.shared_state

    @pytest.mark.parametrize(
        "batch_label, status_code",
        [
            (beh_mod.BATCH_LABEL_REPLAY, 503),  # retryable: no isolation
            (beh_mod.BATCH_LABEL_DELIVERED, 422),  # delivered batch is not replayed
        ],
    )
    def test_other_failures_do_not_isolate(
        self, batch_label: str, status_code: int
    ) -> None:
        """Only a 4xx on the replay batch triggers isolation."""
        self_ = self._make_self(status_code=status_code)
        self._post(self_, batch_label, [self._event("a"), self._event("b")])
        assert beh_mod.PREDICT_API_REPLAY_SHRINK not in self_.context.shared_state

    @pytest.mark.parametrize("status_code", [500, 422, 302])
    def test_non_2xx_never_stamps(self, status_code: int) -> None:
        """A rejected or failed POST leaves the record replayable."""
        self_ = self._make_self(status_code=status_code)
        self._post(self_, beh_mod.BATCH_LABEL_DELIVERED)
        record = self_.context.shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]
        assert record[preimage.FIELD_POSTED_AT] is None
        assert self_.context.shared_state[preimage.PREIMAGE_WRITE_QUEUE] == []


@pytest.mark.parametrize(
    "event, expected",
    [
        ({"request_id": 5, "response": {"request_id": "9"}}, "5"),
        ({"response": {"request_id": 9}}, "9"),
        ({"request": {"request_id": "3"}, "response": "not-a-dict"}, "3"),
        ({"request": "not-a-dict", "response": {}}, None),
        ({}, None),
    ],
)
def test_event_request_id_resolution_order(
    event: Dict[str, Any], expected: Any
) -> None:
    """Top-level id wins, then ``response``, then ``request``; non-dicts are skipped."""
    assert beh_mod._event_request_id(event) == expected


class TestReplayEventsFromPreimage:
    """``_replay_events_from_preimage`` re-sends settled-but-unposted rows."""

    def _make_self(
        self, shared_state: Dict[str, Any], batch_size: int = 50
    ) -> SimpleNamespace:
        infos: List[str] = []
        return SimpleNamespace(
            context=SimpleNamespace(
                shared_state=shared_state,
                logger=SimpleNamespace(
                    info=lambda msg, *a, **k: infos.append(msg % a if a else msg),
                    warning=lambda *a, **k: None,
                    debug=lambda *a, **k: None,
                    error=lambda *a, **k: None,
                ),
            ),
            params=SimpleNamespace(predict_api_replay_batch_size=batch_size),
            _infos=infos,
        )

    def test_events_are_copied_and_stamped_with_their_own_tx_hash(self) -> None:
        """Each replayed event carries the record's settlement hash; the record is untouched."""
        shared_state: Dict[str, Any] = {}
        _delivered_preimage_state(shared_state)
        record = shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]
        record[preimage.FIELD_SETTLED_TX_HASH] = STAMP_TX_HASH
        record[preimage.FIELD_SETTLED_TX_AT] = STAMP_SETTLED_AT
        record[preimage.FIELD_PREDICT_API_EVENT] = {
            "response": {"request_id": STAMP_REQUEST_ID, "delivery_tx_hash": None}
        }
        self_ = self._make_self(shared_state)
        events = beh_mod.PostTxSettlementBehaviour._replay_events_from_preimage(
            cast(beh_mod.PostTxSettlementBehaviour, self_), set()
        )
        assert events == [
            {
                "response": {
                    "request_id": STAMP_REQUEST_ID,
                    "delivery_tx_hash": STAMP_TX_HASH,
                    "settled_at": STAMP_SETTLED_AT,
                }
            }
        ]
        assert (
            record[preimage.FIELD_PREDICT_API_EVENT]["response"]["delivery_tx_hash"]
            is None
        )
        assert self_._infos == [
            "predict-api replay: 1 settled-but-unposted event(s) recovered from "
            "the preimage store."
        ]

    def test_an_excluded_id_is_dropped_but_others_stay_eligible(self) -> None:
        """An id the delivered batch is sending is skipped; leftovers are not.

        Excluding only this round's deliveries is what stops the double POST
        while still letting a delivered batch that failed in an earlier round
        get retried here.
        """
        shared_state: Dict[str, Any] = {}
        _delivered_preimage_state(shared_state)
        for rid in (STAMP_REQUEST_ID, "r-older"):
            if rid not in shared_state[preimage.PREIMAGE_RECORDS]:
                preimage.record_settlement(
                    shared_state, rid, "{}", "cid", preimage.STATUS_DELIVERED, 1.0
                )
            record = shared_state[preimage.PREIMAGE_RECORDS][rid]
            record[preimage.FIELD_SETTLED_TX_HASH] = STAMP_TX_HASH
            record[preimage.FIELD_PREDICT_API_EVENT] = {
                "response": {"request_id": rid, "delivery_tx_hash": None}
            }
        self_ = self._make_self(shared_state)

        both = beh_mod.PostTxSettlementBehaviour._replay_events_from_preimage(
            cast(beh_mod.PostTxSettlementBehaviour, self_), set()
        )
        assert {beh_mod._event_request_id(e) for e in both} == {
            STAMP_REQUEST_ID,
            "r-older",
        }

        remaining = beh_mod.PostTxSettlementBehaviour._replay_events_from_preimage(
            cast(beh_mod.PostTxSettlementBehaviour, self_), {STAMP_REQUEST_ID}
        )
        assert [beh_mod._event_request_id(e) for e in remaining] == ["r-older"]

    def test_no_rows_means_no_events_and_no_log(self) -> None:
        """An empty store is a quiet no-op."""
        shared_state: Dict[str, Any] = {}
        preimage.init_shared_state(shared_state, retention_enabled=True)
        self_ = self._make_self(shared_state)
        assert (
            beh_mod.PostTxSettlementBehaviour._replay_events_from_preimage(
                cast(beh_mod.PostTxSettlementBehaviour, self_), set()
            )
            == []
        )
        assert self_._infos == []


class TestCountSettledStampsSettlement:
    """``count_settled_from_synced_data`` stamps ``settled_tx_hash`` on own off-chain rows."""

    _ME = "0xSELF"

    def _make_self(self, done_tasks: List[Dict[str, Any]], included: List[str]) -> Any:
        shared_state: Dict[str, Any] = {}
        _delivered_preimage_state(shared_state)
        return SimpleNamespace(
            synchronized_data=SimpleNamespace(
                done_tasks=done_tasks,
                tx_included_request_ids=included,
                final_tx_hash=STAMP_TX_HASH,
            ),
            context=SimpleNamespace(agent_address=self._ME, shared_state=shared_state),
            count_settlement=MagicMock(),
            metrics_mech_label=lambda: "0xLABEL",
        )

    def _record(self, self_: Any) -> Dict[str, Any]:
        return self_.context.shared_state[preimage.PREIMAGE_RECORDS][STAMP_REQUEST_ID]

    def test_own_offchain_task_in_the_tx_is_stamped_in_the_confirming_round(
        self,
    ) -> None:
        """The stamp lands as soon as the tx confirms, not a period later."""
        task = {
            "request_id": STAMP_REQUEST_ID,
            "task_executor_address": self._ME,
            IS_OFFCHAIN: True,
        }
        self_ = self._make_self([task], included=[STAMP_REQUEST_ID])
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        assert self._record(self_)[preimage.FIELD_SETTLED_TX_HASH] == STAMP_TX_HASH
        assert self_.context.shared_state[preimage.PREIMAGE_WRITE_QUEUE] == [
            STAMP_REQUEST_ID
        ]

    @pytest.mark.parametrize(
        "task, included",
        [
            (
                {"request_id": STAMP_REQUEST_ID, "task_executor_address": "0xSELF"},
                [STAMP_REQUEST_ID],
            ),
            (
                {
                    "request_id": STAMP_REQUEST_ID,
                    "task_executor_address": "0xOTHER",
                    IS_OFFCHAIN: True,
                },
                [STAMP_REQUEST_ID],
            ),
            (
                {
                    "request_id": STAMP_REQUEST_ID,
                    "task_executor_address": "0xSELF",
                    IS_OFFCHAIN: True,
                },
                [],
            ),
        ],
        ids=["onchain", "other-agent", "not-in-tx"],
    )
    def test_other_tasks_are_not_stamped(
        self, task: Dict[str, Any], included: List[str]
    ) -> None:
        """On-chain, other agents' and not-yet-settled tasks leave the record alone."""
        self_ = self._make_self([task], included=included)
        beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        assert self._record(self_)[preimage.FIELD_SETTLED_TX_HASH] is None
        assert self_.context.shared_state[preimage.PREIMAGE_PENDING_STAMPS] == {}

    def test_absent_row_parks_the_stamp(self) -> None:
        """After a restart the row is not in memory yet; the stamp waits for hydrate."""
        task = {
            "request_id": "r-late",
            "task_executor_address": self._ME,
            IS_OFFCHAIN: True,
        }
        self_ = self._make_self([task], included=["r-late"])
        with patch.object(beh_mod, "_utc_now_iso", return_value=STAMP_SETTLED_AT):
            beh_mod.PostTxSettlementBehaviour.count_settled_from_synced_data(self_)
        assert self_.context.shared_state[preimage.PREIMAGE_PENDING_STAMPS] == {
            "r-late": {
                preimage.FIELD_SETTLED_TX_HASH: STAMP_TX_HASH,
                preimage.FIELD_SETTLED_TX_AT: STAMP_SETTLED_AT,
            }
        }


def test_replay_batch_is_capped_by_the_configured_size() -> None:
    """Only ``predict_api_replay_batch_size`` events go out per round, oldest first."""
    shared_state: Dict[str, Any] = {}
    preimage.init_shared_state(shared_state, retention_enabled=True)
    for rid, settled_at in (("c", 3.0), ("a", 1.0), ("b", 2.0)):
        preimage.record_settlement(
            shared_state, rid, "{}", "cid", preimage.STATUS_DELIVERED, settled_at
        )
        record = shared_state[preimage.PREIMAGE_RECORDS][rid]
        record[preimage.FIELD_SETTLED_TX_HASH] = "0x" + rid
        record[preimage.FIELD_PREDICT_API_EVENT] = {"response": {"request_id": rid}}
    self_ = TestReplayEventsFromPreimage()._make_self(shared_state, batch_size=2)
    events = beh_mod.PostTxSettlementBehaviour._replay_events_from_preimage(
        cast(beh_mod.PostTxSettlementBehaviour, self_), set()
    )
    assert [e["response"]["request_id"] for e in events] == ["a", "b"]
    # After a rejected replay batch the next one is a single event.
    shared_state[beh_mod.PREDICT_API_REPLAY_SHRINK] = True
    events = beh_mod.PostTxSettlementBehaviour._replay_events_from_preimage(
        cast(beh_mod.PostTxSettlementBehaviour, self_), set()
    )
    assert [e["response"]["request_id"] for e in events] == ["a"]
