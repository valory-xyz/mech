# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------------
#
#   Copyright 2023-2026 Valory AG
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

"""This package contains round behaviours of TaskSubmissionAbciApp."""

import json
import sys
import threading
import time
from abc import ABC
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from enum import Enum
from typing import (
    Any,
    Dict,
    Generator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Type,
    cast,
)

from aea.helpers.cid import CID, to_v1
from prometheus_client import Counter, Gauge, Histogram

from packages.valory.contracts.balance_tracker.contract import BalanceTrackerContract
from packages.valory.contracts.complementary_service_metadata.contract import (
    ComplementaryServiceMetadata,
)
from packages.valory.contracts.erc20.contract import ERC20TokenContract
from packages.valory.contracts.gnosis_safe.contract import (
    GnosisSafeContract,
    SafeOperation,
)
from packages.valory.contracts.hash_checkpoint.contract import HashCheckpointContract
from packages.valory.contracts.mech_marketplace.contract import MechMarketplaceContract
from packages.valory.contracts.multisend.contract import (
    MultiSendContract,
    MultiSendOperation,
)
from packages.valory.contracts.olas_mech.contract import (
    MechOperation,
    OlasMechContract,
    SIMULATION_RPC_DEADLINE_SECONDS,
    SIMULATION_TIMED_OUT_KEY,
)
from packages.valory.contracts.service_registry.contract import ServiceRegistryContract
from packages.valory.protocols.contract_api import ContractApiMessage
from packages.valory.protocols.ledger_api import LedgerApiMessage
from packages.valory.skills.abstract_round_abci.base import AbstractRound
from packages.valory.skills.abstract_round_abci.behaviours import (
    AbstractRoundBehaviour,
    BaseBehaviour,
)
from packages.valory.skills.abstract_round_abci.io_.store import SupportedFiletype
from packages.valory.skills.task_execution.behaviours import (
    ENQUEUED_AT_LOCAL,
    NONCE_MODE_EXPLICIT,
    NONCE_MODE_KEY,
    NONCE_MODE_SEQUENTIAL,
    PREDICT_API_EVENTS,
    SOURCE_OFFCHAIN,
    SOURCE_ONCHAIN,
    Source,
    _discard_settling_nonce,
    release_signed_caps,
)
from packages.valory.skills.task_execution.models import (
    metrics_mech_address,
    offchain_metric_labels,
)
from packages.valory.skills.task_execution.utils import preimage as preimage_buffer
from packages.valory.skills.task_execution.utils.ipfs import to_multihash
from packages.valory.skills.task_submission_abci.models import Params
from packages.valory.skills.task_submission_abci.payloads import (
    PostTxSettlementPayload,
    TransactionPayload,
)
from packages.valory.skills.task_submission_abci.predict_api_events_client import (
    build_typed_data,
    compute_batch_hash,
    compute_eip712_digest,
)
from packages.valory.skills.task_submission_abci.rounds import (
    PostTxSettlementRound,
    SynchronizedData,
    TaskPoolingPayload,
    TaskPoolingRound,
    TaskSubmissionAbciApp,
    TransactionPreparationRound,
    encode_tx_payload,
    extract_request_ids,
)
from packages.valory.skills.transaction_settlement_abci.payload_tools import (
    hash_payload_to_hex,
)

ZERO_ETHER_VALUE = 0
AUTO_GAS = SAFE_GAS = 0
DONE_TASKS = "ready_tasks"
DONE_TASKS_LOCK = "lock"
NO_DATA = b""
ZERO_IPFS_HASH = (
    "f017012200000000000000000000000000000000000000000000000000000000000000000"
)
FILENAME = "usage"
ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"
BLOCK_NUMBER_FIELD = "blockNumber"


PAYMENT_TYPE_NATIVE = (
    "ba699a34be8fe0e7725e93dcbce1701b0211a8ca61330aaeb8a05bf2ec7abed1"  # nosec
)
PAYMENT_TYPE_TOKEN = (
    "3679d66ef546e66ce9057c4a052f317b135bc8e8c509638f7966edfd4fcf45e9"  # nosec
)
PAYMENT_TYPE_NATIVE_NVM = (
    "803dd08fe79d91027fc9024e254a0942372b92f3ccabc1bd19f4a5c2b251c316"  # nosec
)
PAYMENT_TYPE_TOKEN_NVM = (
    "0d6fd99afa9c4c580fab5e341922c2a5c4b61d880da60506193d7bf88944dd14"  # nosec
)
PAYMENT_TYPE_TOKEN_USDC = (
    "6406bb5f31a732f898e1ce9fdd988a80a808d36ab5d9a4a4805a8be8d197d5e3"  # nosec
)

# Payment types that settle via ERC20 transfer. A new token rail must
# be added here alongside its ``PAYMENT_TYPE_*`` constant, otherwise
# the withdraw path falls through to the native branch and reverts
# on-chain with GS013 (the exact regression this list gates against).
TOKEN_PAYMENT_TYPES = frozenset(
    {PAYMENT_TYPE_TOKEN, PAYMENT_TYPE_TOKEN_NVM, PAYMENT_TYPE_TOKEN_USDC}
)
# Payment types that legitimately settle via a native transfer.
# Anything outside both sets is an unrecognised rail — the withdraw
# path still falls back to native but logs a warning so a new
# ``PAYMENT_TYPE_*`` constant added without a matching update to
# ``TOKEN_PAYMENT_TYPES`` surfaces before it reverts on-chain.
KNOWN_NATIVE_PAYMENT_TYPES = frozenset({PAYMENT_TYPE_NATIVE, PAYMENT_TYPE_NATIVE_NVM})

IS_MARKETPLACE_MECH_KEY = "is_marketplace_mech"

IS_OFFCHAIN = "is_offchain"
NONCE = "nonce"
SENDER = "sender"
REQUESTER_KEY = "requester"
MARKETPLACE_ADDRESS_KEY = "marketplace_address"

# predict-api analytics-write outcome counter. Labels:
#
# * ``batch_label``: ``"delivered"`` (this round's on-chain settled
#   events, sourced from ``synchronized_data.done_tasks``) or ``"sweep"``
#   (request-only events staged by the pending-task sweep).
# * ``outcome``: ``"ok"`` (server 2xx), ``"http_error"`` (non-2xx status
#   returned), ``"pre_flight_failed"`` (digest / signing / JSON build
#   raised before we hit the wire), ``"network_error"`` (HTTP transport
#   raised).
#
# Delivered events have no queue-side parking spot (they come from this
# round's ``synchronized_data.done_tasks`` and are not re-queued across
# rounds), so a transient predict-api failure silently discards the row —
# the replay buffer that would recover it is a future PR. This counter
# gives operators a signal before the buffer lands: sustained non-``ok``
# on ``batch_label="delivered"`` means the analytics lake is missing
# rows for that window.
mech_predict_api_events_total = Counter(
    "mech_predict_api_events_total",
    "predict-api analytics-write batch outcomes",
    labelnames=["batch_label", "outcome"],
)
# ``batch_label`` values. ``delivered`` is this round's settled deliveries,
# ``sweep`` the request-only events for on-chain tasks that aged out of the
# pending queue, ``replay`` the drainer's rows (settled before a restart,
# never posted) re-sent from the durable preimage store.
BATCH_LABEL_DELIVERED = "delivered"
BATCH_LABEL_SWEEP = "sweep"
BATCH_LABEL_REPLAY = "replay"
# Set after the server rejects a replay batch with a 4xx: the next replay
# batch is a single event, so the rejected row is isolated within a few
# rounds (a 4xx on a one-event batch marks that row abandoned) instead of
# the same oldest batch blocking every newer replay. Cleared on a 2xx.
PREDICT_API_REPLAY_SHRINK = "predict_api_replay_shrink"
# Set when any predict-api POST in the current round returned 2xx. A 4xx is
# only attributable to one replay row once the server has answered something
# successfully in the same round; without that, the rejection is server-wide
# (expired credentials, rate limit, a schema change) and no row is at fault.
# Reset at the top of each ``_do_predict_api_write_best_effort``.
PREDICT_API_ROUND_SERVER_OK = "predict_api_round_server_ok"
# Statuses that say the batch's own content is unacceptable, and so can be
# attributed to the single row in flight. Everything else a server can answer
# with (auth, rate limiting, timeouts, a wrong path) refuses healthy rows just
# the same, so those retry instead of retiring a row.
PREDICT_API_ROW_REJECTION_STATUSES = frozenset({400, 413, 422})

# ``SettlementOutcome`` is a ``Literal`` so a misspelt outcome fails mypy
# instead of silently minting a new label value.
SettlementOutcome = Literal[
    "settled", "sim_failed", "sim_deferred", "dropped", "contract_error"
]
SETTLEMENT_OUTCOME_SETTLED: SettlementOutcome = "settled"
SETTLEMENT_OUTCOME_SIM_FAILED: SettlementOutcome = "sim_failed"
SETTLEMENT_OUTCOME_SIM_DEFERRED: SettlementOutcome = "sim_deferred"
SETTLEMENT_OUTCOME_DROPPED: SettlementOutcome = "dropped"
SETTLEMENT_OUTCOME_CONTRACT_ERROR: SettlementOutcome = "contract_error"
mech_settlement_total = Counter(
    "mech_settlement_total",
    "Per-task delivery settlement outcomes, counted once by the executing agent. "
    "outcome=settled: deliver landed in a confirmed Safe tx. "
    "sim_failed: deliver simulation failed this period, task kept for retry. "
    "sim_deferred: deliver simulation inconclusive (RPC error or timeout, or the "
    "round's simulation budget ran out), task kept for retry without charging an "
    "attempt. "
    "dropped: skipped MAX_SETTLEMENT_ATTEMPTS periods, removed unpaid "
    "(one task per group per period, so the count includes collateral from "
    "a group-wide simulation failure). "
    "contract_error: deliver-data contract call failed, batch abandoned this period "
    "(the failing group itself is charged an attempt and counted sim_failed). "
    "A sim_failed burst of N is usually one failing requester or mech group.",
    labelnames=["outcome", "source", "chain", "mech_address"],
)
mech_offchain_unsettled_delivered = Gauge(
    "mech_offchain_unsettled_delivered",
    "Off-chain results served to the user but not yet settled on-chain, "
    "sampled from the local done tasks at pooling time",
    labelnames=["chain", "mech_address"],
)
mech_offchain_unsettled_oldest_age_seconds = Gauge(
    "mech_offchain_unsettled_oldest_age_seconds",
    "Age of the oldest off-chain result still awaiting on-chain settlement",
    labelnames=["chain", "mech_address"],
)
# Local retry bookkeeping on the executing agent's ``shared_state[DONE_TASKS]``
# entry. The keys also ride into the synced ``done_tasks`` through the
# pooling payload, but nothing reads them there.
SETTLEMENT_ATTEMPTS_KEY = "settlement_attempts"
SETTLEMENT_ATTEMPT_PERIOD_KEY = "settlement_attempt_period"
# Deliver simulation runs once per requester (off-chain) or per mech
# (on-chain), so a failure charges an attempt to every task in that group.
# At the cap only one task per group is dropped per period, so a group
# poisoned by a single request recovers within ``len(group)`` periods at
# the cost of up to that many good tasks.
MAX_SETTLEMENT_ATTEMPTS = 3
# Share of ``round_timeout_seconds`` that the deliver/payment simulations in one
# tx-preparation round may take once one of them is inconclusive; the rest is
# left for building the multisend and reaching consensus.
SIMULATION_ROUND_BUDGET_FRACTION = 0.5
# Most bytes of finished tasks the synchronized data may hold, measured as they
# are encoded in a consensus payload. The registration payload carries the
# ``done_tasks`` of every agent for every period in the db, and is capped at
# 1 MiB like any other payload.
MAX_SYNCED_TASKS_BYTES = 512 * 1024
# Periods in the db at once: the one kept by ``cleanup_history_depth`` and the
# current one.
SYNCED_PERIODS = 2
# Shared-state key holding the tx hash whose settled tasks were last
# counted, so a re-entered post-settlement round does not count twice.
SETTLED_COUNTED_TX_KEY = "settled_counted_tx_hash"
# The time this agent saw the latest settlement tx confirm, as
# ``{tx_hash: iso}``: one value per tx, however often the round re-runs.
SETTLED_AT_BY_TX_KEY = "settled_at_by_tx_hash"
# Grouping-dict key for the raw ``str`` request ids of a deliver group.
REQUEST_IDS_KEY = "request_ids"
MECH_ADDRESS = "mech_address"
LAST_TX = "last_tx"

# Shared-state key under which task_execution.handlers stores the
# mech's on-chain pending-task queue. Imported by reference rather than
# from task_execution to keep the dependency direction one-way (the
# post-tx behaviour reads, never writes).
PENDING_TASKS = "pending_tasks"
PAYMENT_MODEL = "payment_model"


class OffchainSimulation(NamedTuple):
    """One off-chain deliver call and its simulation verdict."""

    data: bytes
    ok: bool
    timed_out: bool


# Verdict for a simulation that never ran because the round's budget is spent.
_INCONCLUSIVE_SIMULATION = OffchainSimulation(data=b"", ok=False, timed_out=True)


class OffchainKeys(Enum):
    """enum for offchain delivery as per smart contract function input"""

    DELIVER_WITH_SIGNATURES = "deliverWithSignatures"
    DELIVERY_RATES = "delivery_rates"
    PAYMENT_DATA = "paymentData"
    DELIVERY_RATES_CAMEL = "deliveryRates"
    MAX_RATES = "max_rates"
    MAX_RATES_CAMEL = "maxRates"
    NONCES = "nonces"
    DEADLINES = "deadlines"


class OffchainDataKey(Enum):
    """enum for offchain delivery function's input list keys"""

    REQUEST_DATA_KEY = "requestData"
    SIGNATURE_KEY = "signature"
    DELIVERY_DATA = "deliveryData"


class OffchainDataValue(Enum):
    """enum for offchain delivery function's input list values"""

    IPFS_HASH = "ipfs_hash"
    SIGNATURE = "signature"
    TASK_RESULT = "task_result"
    DELIVERY_RATE = "delivery_rate"
    ACTUAL_DELIVERY_RATE = "actual_delivery_rate"


class MarketplaceKeys(Enum):
    """enum for marketplace delivery function's input keys"""

    REQUEST_IDS = "requestIds"
    DATAS = "datas"
    DELIVERY_RATES = "delivery_rates"


class MarketplaceData(Enum):
    """enum for marketplace delivery function's input values"""

    REQUEST_ID = "requestId"
    TASK_RESULT = "task_result"
    DYNAMIC_TOOL_COST = "dynamic_tool_cost"


class TaskExecutionBaseBehaviour(BaseBehaviour, ABC):
    """Base behaviour for the task_execution_abci skill."""

    _simulation_budget_ends_at: Optional[float] = None

    @property
    def synchronized_data(self) -> SynchronizedData:
        """Return the synchronized data."""
        return cast(SynchronizedData, super().synchronized_data)

    @property
    def params(self) -> Params:
        """Return the params."""
        return cast(Params, super().params)

    @property
    def done_tasks(self) -> List[Dict[str, Any]]:
        """
        Return the done (ready) tasks from shared state.

        Use with care, the returned data here is NOT synchronized with the rest of the agents.

        :returns: the tasks
        """
        done_tasks = deepcopy(self.context.shared_state.get(DONE_TASKS, []))
        return cast(List[Dict[str, Any]], done_tasks)

    @property
    def payment_model(self) -> None:
        """Get the mech's payment model."""
        return self.context.shared_state.get(PAYMENT_MODEL)

    def done_tasks_lock(self) -> threading.Lock:
        """Get done_tasks_lock."""
        return self.context.shared_state[DONE_TASKS_LOCK]

    def remove_tasks(self, submitted_tasks: List[Dict[str, Any]]) -> None:
        """
        Pop the tasks from shared state.

        :param submitted_tasks: the done tasks that have already been submitted
        """
        self.remove_tasks_by_id(extract_request_ids(submitted_tasks))

    def remove_tasks_by_id(self, submitted_ids: List[str]) -> List[Dict[str, Any]]:
        """Pop already-submitted tasks from shared state and return the pre-prune snapshot.

        Returning the snapshot lets a caller drive per-task metrics
        from the same list the prune ran on, without acquiring the
        lock twice or risking a torn read against the background
        executor. The snapshot is a ``deepcopy`` of the pre-prune
        ``shared_state[DONE_TASKS]``.

        :param submitted_ids: request ids of tasks already delivered.
        :return: the pre-prune snapshot of ``shared_state[DONE_TASKS]``.
        """
        submitted_id_set = set(submitted_ids)
        with self.done_tasks_lock():
            snapshot = self.done_tasks
            self.context.shared_state[DONE_TASKS] = [
                task
                for task in snapshot
                if str(task.get("request_id")) not in submitted_id_set
            ]
        return snapshot

    @property
    def mech_addresses(self) -> List[str]:
        """Get the addresses of the MECHs."""
        return self.params.agent_mech_contract_addresses

    def set_gauge(self, metric: Gauge, value: int, **labels: Any) -> None:
        """Set the Prometheus' guage metric"""
        if labels:
            metric.labels(**labels).set_to_current_time()
            metric.labels(**labels).set(value)
        else:
            metric.set_to_current_time()
            metric.set(value)

    def observe_histogram(self, metric: Histogram, value: float, **labels: Any) -> None:
        """Observe the Prometheus' histogram metric"""
        if labels:
            metric.labels(**labels).observe(value)
        else:
            metric.observe(value)

    def count_settlement(
        self,
        outcome: SettlementOutcome,
        source: Source,
        mech_address: str,
        amount: int = 1,
    ) -> None:
        """Increment ``mech_settlement_total`` by ``amount`` tasks.

        :param outcome: one of the ``SETTLEMENT_OUTCOME_*`` constants.
        :param source: ``SOURCE_OFFCHAIN`` or ``SOURCE_ONCHAIN``.
        :param mech_address: the mech the deliver targets; lower-cased for the
            label so it matches the task_execution series.
        :param amount: number of tasks sharing this outcome.
        """
        if amount <= 0:
            return
        mech_settlement_total.labels(
            outcome=outcome,
            source=source,
            chain=self.params.default_chain_id,
            mech_address=mech_address.lower(),
        ).inc(amount)

    def metrics_mech_label(self) -> str:
        """Return the ``mech_address`` label shared with the task_execution metrics.

        :return: the marketplace mech when one is configured, else the first mech.
        """
        return metrics_mech_address(self.params)

    def local_request_ids(self, request_ids: List[str]) -> Set[str]:
        """Return the subset of ``request_ids`` this agent holds in ``shared_state[DONE_TASKS]``.

        Every agent in the service runs the tx-prep behaviour over the same
        synced ``done_tasks``, but only the agent that executed a task holds
        it locally. Counting settlement outcomes only for local tasks keeps
        ``mech_settlement_total`` at one increment per task fleet-wide
        instead of one per agent.

        :param request_ids: candidate ``str`` request ids.
        :return: the ids present in this agent's local done tasks.
        """
        wanted = set(request_ids)
        if not wanted:
            return set()
        with self.done_tasks_lock():
            local = self.context.shared_state.get(DONE_TASKS, [])
            return {
                str(task.get("request_id"))
                for task in local
                if str(task.get("request_id")) in wanted
            }

    def count_local_settlement(
        self,
        outcome: SettlementOutcome,
        source: Source,
        mech_address: str,
        request_ids: List[str],
    ) -> None:
        """Count ``outcome`` for the tasks in ``request_ids`` this agent executed.

        :param outcome: one of the ``SETTLEMENT_OUTCOME_*`` constants.
        :param source: ``SOURCE_OFFCHAIN`` or ``SOURCE_ONCHAIN``.
        :param mech_address: the mech the deliver targets.
        :param request_ids: the task ids sharing this outcome.
        """
        self.count_settlement(
            outcome, source, mech_address, len(self.local_request_ids(request_ids))
        )

    def note_settlement_skipped(
        self,
        request_ids: List[str],
        source: Source,
        mech_address: str,
        period: int,
    ) -> None:
        """Record a failed deliver attempt for ``request_ids`` this period.

        Called when the group's deliver simulation failed, or when the
        deliver-data contract call itself failed for the group.

        The tasks stay in ``synchronized_data.done_tasks`` (so
        ``PostTxSettlementRound`` does not prune them) and, on the agent that
        executed them, the local ``shared_state[DONE_TASKS]`` entry is charged
        one attempt per ``period``. The tx-prep round can re-run within a
        period (it self-loops on timeout), so a task already charged for
        ``period`` is left untouched and not counted again.

        Once a task reaches ``MAX_SETTLEMENT_ATTEMPTS`` it is a candidate for
        dropping; only one candidate per call is removed (the lowest wire
        nonce, else the first), its settling nonce is released, and it is
        counted ``dropped``. The rest are counted ``sim_failed`` and retried.

        Agents that did not execute a task hold no local copy, change
        nothing, and count nothing.

        :param request_ids: ``str`` request ids in the skipped group.
        :param source: ``SOURCE_OFFCHAIN`` or ``SOURCE_ONCHAIN``.
        :param mech_address: the ``mech_address`` label value.
        :param period: the current ``synchronized_data.period_count``.
        """
        skipped = set(request_ids)
        if not skipped:
            return
        dropped: Optional[Dict[str, Any]] = None
        retried = 0
        with self.done_tasks_lock():
            local_tasks = self.context.shared_state.get(DONE_TASKS, [])
            candidates: List[Tuple[int, int, Dict[str, Any]]] = []
            for position, task in enumerate(local_tasks):
                if str(task.get("request_id")) not in skipped:
                    continue
                if task.get(SETTLEMENT_ATTEMPT_PERIOD_KEY) == period:
                    continue
                task[SETTLEMENT_ATTEMPT_PERIOD_KEY] = period
                attempts = int(task.get(SETTLEMENT_ATTEMPTS_KEY, 0)) + 1
                task[SETTLEMENT_ATTEMPTS_KEY] = attempts
                if attempts >= MAX_SETTLEMENT_ATTEMPTS:
                    candidates.append((_nonce_order(task), position, task))
                else:
                    retried += 1
            if candidates:
                candidates.sort(key=lambda item: item[:2])
                dropped = candidates[0][2]
                retried += len(candidates) - 1
                self.context.shared_state[DONE_TASKS] = [
                    task for task in local_tasks if task is not dropped
                ]
        if dropped is not None:
            _discard_settling_nonce(self.context.shared_state, dropped)
            if dropped.get(IS_OFFCHAIN):
                # Mark the durable record so the drainer does not re-queue a
                # deliver the cap already gave up on.
                preimage_buffer.record_stamp(
                    self.context.shared_state,
                    str(dropped.get("request_id")),
                    abandoned_at=int(time.time()),
                )
            self.context.logger.warning(
                "%s request_id=%s (sender=%s nonce=%s tool=%s) dropped after %d "
                "periods of failed deliver attempts; the delivery will not be "
                "settled on-chain.",
                source,
                dropped.get("request_id"),
                dropped.get(SENDER),
                dropped.get(NONCE),
                dropped.get("tool"),
                dropped.get(SETTLEMENT_ATTEMPTS_KEY),
            )
        self.count_settlement(
            SETTLEMENT_OUTCOME_DROPPED, source, mech_address, 1 if dropped else 0
        )
        self.count_settlement(
            SETTLEMENT_OUTCOME_SIM_FAILED, source, mech_address, retried
        )

    def drop_expired_explicit_tasks(
        self, tasks: List[Dict[str, Any]], mech_address: str
    ) -> List[Dict[str, Any]]:
        """Drop the explicit-nonce tasks whose signed deadline no longer allows settlement.

        The marketplace reverts a settlement past the deadline, so such a task
        can never be paid. Every agent leaves it out of the batch, judged
        against the consensus time of the last round transition so all agents
        build the same batch. Only the agent that executed it holds a local
        copy: that agent removes it, stamps its durable record abandoned,
        logs it and counts it ``dropped``, once fleet-wide.

        :param tasks: the off-chain done tasks of this period.
        :param mech_address: the ``mech_address`` label value.
        :return: ``tasks`` without the expired ones.
        """
        now = self._consensus_timestamp()
        margin = int(self.params.explicit_deadline_settlement_margin_seconds)
        expired = [
            task for task in tasks if _explicit_deadline_passed(task, now, margin)
        ]
        if not expired:
            return tasks
        expired_ids = {str(task.get("request_id")) for task in expired}
        local_ids = self.local_request_ids(sorted(expired_ids))
        if local_ids:
            with self.done_tasks_lock():
                local_tasks = self.context.shared_state.get(DONE_TASKS, [])
                self.context.shared_state[DONE_TASKS] = [
                    task
                    for task in local_tasks
                    if str(task.get("request_id")) not in local_ids
                ]
            for task in expired:
                if str(task.get("request_id")) not in local_ids:
                    continue
                preimage_buffer.record_stamp(
                    self.context.shared_state,
                    str(task.get("request_id")),
                    abandoned_at=now,
                )
                self.context.logger.warning(
                    "%s request_id=%s (sender=%s nonce=%s tool=%s) dropped: its "
                    "signed deadline %s leaves no time to settle; the delivery will "
                    "not be settled on-chain.",
                    SOURCE_OFFCHAIN,
                    task.get("request_id"),
                    task.get(SENDER),
                    task.get(NONCE),
                    task.get("tool"),
                    task.get(DEADLINE_KEY),
                )
        self.count_settlement(
            SETTLEMENT_OUTCOME_DROPPED, SOURCE_OFFCHAIN, mech_address, len(local_ids)
        )
        return [
            task for task in tasks if str(task.get("request_id")) not in expired_ids
        ]

    def _consensus_timestamp(self) -> int:
        """The Unix time of the last round transition, identical on every agent."""
        return int(self.round_sequence.last_round_transition_timestamp.timestamp())

    def defer_settlement(
        self,
        request_ids: List[str],
        source: Source,
        mech_address: str,
        reason: str,
    ) -> None:
        """Keep ``request_ids`` for the next period without charging an attempt.

        Used when the deliver simulation is inconclusive, so an RPC outage
        never counts towards ``MAX_SETTLEMENT_ATTEMPTS``. Starts the round's
        simulation budget if it is not running yet.

        :param request_ids: ``str`` request ids in the deferred group.
        :param source: ``SOURCE_OFFCHAIN`` or ``SOURCE_ONCHAIN``.
        :param mech_address: the ``mech_address`` label value.
        :param reason: why the simulation is inconclusive, for the log line.
        """
        self.context.logger.warning(
            f"Deferring {source} deliver of request_ids={request_ids} to the "
            f"next period: {reason}"
        )
        self.count_local_settlement(
            SETTLEMENT_OUTCOME_SIM_DEFERRED, source, mech_address, request_ids
        )
        self.start_simulation_budget()

    @property
    def simulation_budget_seconds(self) -> float:
        """Wall-clock seconds a round's simulations get once one is inconclusive."""
        return self.params.round_timeout_seconds * SIMULATION_ROUND_BUDGET_FRACTION

    def reset_simulation_budget(self) -> None:
        """Stop this round's simulation budget until a simulation is inconclusive."""
        self._simulation_budget_ends_at = None

    def start_simulation_budget(self) -> None:
        """Start this round's simulation budget unless it is already running.

        The budget starts at the first inconclusive simulation, not at round
        start: until then every agent has seen the same verdicts, so agents
        with different RPC latencies still stop at the same group.
        """
        if self._simulation_budget_ends_at is None:
            self._simulation_budget_ends_at = (
                time.monotonic() + self.simulation_budget_seconds
            )

    def next_simulation_deadline(self) -> Optional[float]:
        """Return the deadline for the next simulation, ``None`` once the budget is spent.

        :return: seconds the next simulation may take, at most
            ``SIMULATION_RPC_DEADLINE_SECONDS`` and the whole budget; ``None``
            when this round's budget is spent.
        """
        if self._simulation_budget_ends_at is None:
            remaining = self.simulation_budget_seconds
        else:
            remaining = self._simulation_budget_ends_at - time.monotonic()
        if remaining <= 0:
            return None
        return min(SIMULATION_RPC_DEADLINE_SECONDS, remaining)


def _event_request_id(event: Dict[str, Any]) -> Optional[str]:
    """Return the ``str`` request id a predict-api event is keyed on.

    ``_build_predict_api_event`` carries it under ``response.request_id``
    (and ``request.request_id``); a request-only sweep event carries the
    same shape. A top-level ``request_id`` is honoured first for forward
    compatibility.

    :param event: a ``MechEvent``-shaped dict.
    :return: the request id as ``str``, or ``None`` when absent.
    """
    for candidate in (
        event.get("request_id"),
        (
            (event.get("response") or {}).get("request_id")
            if isinstance(event.get("response"), dict)
            else None
        ),
        (
            (event.get("request") or {}).get("request_id")
            if isinstance(event.get("request"), dict)
            else None
        ),
    ):
        if candidate is not None:
            return str(candidate)
    return None


_DELIVER_LIST_KEYS = (
    OffchainKeys.DELIVER_WITH_SIGNATURES.value,
    OffchainKeys.DELIVERY_RATES_CAMEL.value,
    OffchainKeys.MAX_RATES_CAMEL.value,
    OffchainKeys.NONCES.value,
    OffchainKeys.DEADLINES.value,
)

DEADLINE_KEY = "deadline"


def _explicit_deadline_passed(task: Dict[str, Any], now: int, margin: int) -> bool:
    """Whether an explicit-nonce done task can no longer be settled in time.

    :param task: a done-task dict.
    :param now: the consensus Unix time the batch is built at.
    :param margin: seconds the settlement rounds need after the batch is built.
    :return: True for an explicit task whose deadline is missing, unreadable
        or less than ``margin`` ahead of ``now``.
    """
    if task.get(NONCE_MODE_KEY) != NONCE_MODE_EXPLICIT:
        return False
    try:
        deadline = int(task[DEADLINE_KEY])
    except (KeyError, TypeError, ValueError):
        return True
    return deadline < now + margin


def _slice_deliver_data(
    contract_data: Dict[str, Any], indices: List[int]
) -> Dict[str, Any]:
    """Return a copy of ``contract_data`` keeping only the listed positions.

    :param contract_data: deliver keyword arguments with aligned lists.
    :param indices: the positions to keep, in order.
    :return: the sliced copy; non-list keys are carried over unchanged.
    """
    sliced = dict(contract_data)
    for key in _DELIVER_LIST_KEYS:
        if key in sliced:
            sliced[key] = [sliced[key][i] for i in indices]
    return sliced


def _first_of_group(details: Dict[str, Any], count: int) -> Dict[str, Any]:
    """Return a copy of a requester group keeping its first ``count`` requests.

    :param details: a requester group whose values are aligned lists, in
        nonce order.
    :param count: how many leading requests to keep.
    :return: the trimmed copy.
    """
    return {key: value[:count] for key, value in details.items()}


def _trim_group(details: Dict[str, Any], nonce_mode: str, count: int) -> Dict[str, Any]:
    """Return a copy of a requester group cut down to ``count`` requests.

    A sequential group keeps its lowest nonces, since the contract consumes
    them in order. An explicit group keeps its earliest deadlines (ties by
    nonce), in nonce order, so the requests closest to expiry settle first.

    :param details: a requester group whose values are aligned lists, in
        nonce order.
    :param nonce_mode: the group's nonce mode.
    :param count: how many requests to keep.
    :return: the trimmed copy.
    """
    if nonce_mode != NONCE_MODE_EXPLICIT:
        return _first_of_group(details, count)
    deadlines = details[OffchainKeys.DEADLINES.value]
    nonces = details[OffchainKeys.NONCES.value]
    keep = sorted(
        sorted(range(len(nonces)), key=lambda i: (deadlines[i], nonces[i]))[:count]
    )
    return {key: [value[i] for i in keep] for key, value in details.items()}


def _order_groups_for_settlement(
    groups: Dict[Tuple[str, str], Dict[str, Any]],
) -> List[Tuple[Tuple[str, str], Dict[str, Any]]]:
    """Order off-chain requester groups for filling the settlement tx.

    Requesters go by their earliest signed deadline, then by address; a
    requester with no explicit-nonce request goes after every deadline.
    Within a requester the sequential group goes first.

    :param groups: ``{(sender, nonce_mode): details}`` with aligned lists.
    :return: the groups as ``((sender, nonce_mode), details)`` pairs, in order.
    """
    earliest: Dict[str, int] = {}
    for (sender, _), details in groups.items():
        for deadline in details[OffchainKeys.DEADLINES.value]:
            earliest[sender] = min(earliest.get(sender, deadline), deadline)

    def _key(
        item: Tuple[Tuple[str, str], Dict[str, Any]],
    ) -> Tuple[bool, int, str, bool]:
        sender, nonce_mode = item[0]
        return (
            sender not in earliest,
            earliest.get(sender, 0),
            sender,
            nonce_mode != NONCE_MODE_SEQUENTIAL,
        )

    return sorted(groups.items(), key=_key)


def _nonce_order(task: Dict[str, Any]) -> int:
    """Return the task's wire nonce for drop ordering, or a sentinel when absent.

    :param task: a done-task dict.
    :return: ``int(nonce)`` when present and numeric, else ``sys.maxsize``.
    """
    try:
        return int(task[NONCE])
    except (KeyError, TypeError, ValueError):
        return sys.maxsize


def _pooling_order(task: Dict[str, Any]) -> Tuple[int, int, int]:
    """Sort key for the tasks to pool first when they do not all fit.

    Follows the order tx preparation settles in: on-chain tasks, then
    explicit-nonce tasks by earliest signed deadline, then the rest by nonce,
    because a requester's sequential nonces only settle in order.

    :param task: a done-task dict.
    :return: the sort key.
    """
    if not task.get(IS_OFFCHAIN):
        return 0, 0, 0
    if task.get(NONCE_MODE_KEY) != NONCE_MODE_EXPLICIT:
        return 2, 0, _nonce_order(task)
    try:
        deadline = int(task[DEADLINE_KEY])
    except (KeyError, TypeError, ValueError):
        deadline = 0
    return 1, deadline, _nonce_order(task)


def _pooled_size(task: Dict[str, Any]) -> int:
    """Return the bytes a task takes in the pooling payload.

    The payload is JSON whose ``content`` field is itself a JSON string, so the
    task is escaped twice.

    :param task: a done-task dict.
    :return: the encoded size, list separator included.
    """
    return len(json.dumps(json.dumps(task)))


def _utc_now_iso() -> str:
    """The current UTC time as an ISO 8601 string with a ``Z`` suffix.

    :return: for example ``2026-10-22T10:00:00.123456Z``.
    """
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _settled_at_for(shared_state: Dict[str, Any], tx_hash: str) -> str:
    """The confirmation time for ``tx_hash``, taken once and reused after.

    Only the latest tx is kept: a new hash replaces it.

    :param shared_state: the skill's shared state dict.
    :param tx_hash: the confirmed settlement tx hash.
    :return: the ISO 8601 UTC time first recorded for that hash.
    """
    stamps = shared_state.get(SETTLED_AT_BY_TX_KEY) or {}
    if tx_hash not in stamps:
        stamps = {tx_hash: _utc_now_iso()}
        shared_state[SETTLED_AT_BY_TX_KEY] = stamps
    return stamps[tx_hash]


class TaskPoolingBehaviour(TaskExecutionBaseBehaviour, ABC):
    """TaskPoolingBehaviour"""

    matching_round: Type[AbstractRound] = TaskPoolingRound

    def async_act(self) -> Generator:  # pylint: disable=R0914,R0915
        """Do the act, supporting asynchronous execution."""
        with self.context.benchmark_tool.measure(self.behaviour_id).local():
            # clean up the queue based on the outcome of the previous period
            yield from self.handle_submitted_tasks()

            # sync new tasks
            payload_content = yield from self.get_payload_content()
            sender = self.context.agent_address
            payload = TaskPoolingPayload(sender=sender, content=payload_content)
        with self.context.benchmark_tool.measure(self.behaviour_id).consensus():
            yield from self.send_a2a_transaction(payload)
            yield from self.wait_until_round_end()
        self.set_done()

    def set_tx(self, last_tx: str) -> None:
        """Signal that the transaction was prepared."""
        now = time.time()
        # store the tx hash and the time it was stored
        self.context.shared_state[LAST_TX] = (last_tx, now)

    def get_payload_content(self) -> Generator[None, None, str]:
        """Get the payload content."""
        done_tasks = yield from self.get_done_tasks(self.params.task_wait_timeout)
        self.update_offchain_unsettled_gauges(done_tasks)
        return json.dumps(self._bounded_batch(done_tasks))

    def _pooling_limit(self) -> int:
        """Return the bytes of finished tasks this agent may pool per period."""
        agents = self.synchronized_data.max_participants
        return MAX_SYNCED_TASKS_BYTES // (SYNCED_PERIODS * agents)

    def _bounded_batch(self, done_tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return the tasks to pool this period, within ``_pooling_limit``.

        The batch is a prefix in ``_pooling_order``; the tasks after it stay in
        ``shared_state[DONE_TASKS]`` for a later period. A task over the limit
        on its own can never be pooled, so it is dropped.

        :param done_tasks: this agent's local done-task snapshot.
        :return: the tasks that fit.
        """
        limit = self._pooling_limit()
        batch: List[Dict[str, Any]] = []
        used = 0
        for task in sorted(done_tasks, key=_pooling_order):
            size = _pooled_size(task)
            if size > limit:
                self._drop_oversized_task(task, size, limit)
                continue
            if used + size > limit:
                self.context.logger.info(
                    f"Pooling {len(batch)} of {len(done_tasks)} finished tasks; "
                    "the rest wait for the next period."
                )
                break
            batch.append(task)
            used += size
        return batch

    def _drop_oversized_task(self, task: Dict[str, Any], size: int, limit: int) -> None:
        """Give up on a finished task that is over the pooling limit on its own.

        The local copy is removed and its settling nonce released. An off-chain
        task's durable record is stamped abandoned, so it is not queued again.

        :param task: the task to drop.
        :param size: the task's encoded size in bytes.
        :param limit: the pooling limit in bytes.
        """
        request_id = str(task.get("request_id"))
        self.remove_tasks_by_id([request_id])
        _discard_settling_nonce(self.context.shared_state, task)
        source = SOURCE_ONCHAIN
        if task.get(IS_OFFCHAIN):
            source = SOURCE_OFFCHAIN
            preimage_buffer.record_stamp(
                self.context.shared_state, request_id, abandoned_at=int(time.time())
            )
        self.context.logger.error(
            "%s request_id=%s (sender=%s nonce=%s tool=%s) dropped: it takes %d "
            "bytes, over the pooling limit of %d; the delivery will not be "
            "settled on-chain.",
            source,
            request_id,
            task.get(SENDER),
            task.get(NONCE),
            task.get("tool"),
            size,
            limit,
        )
        self.count_settlement(
            SETTLEMENT_OUTCOME_DROPPED,
            source,
            str(task.get(MECH_ADDRESS) or self.metrics_mech_label()),
        )

    def update_offchain_unsettled_gauges(
        self, done_tasks: List[Dict[str, Any]]
    ) -> None:
        """Publish the delivered-but-unsettled off-chain backlog.

        Every off-chain entry in ``done_tasks`` has already had its result
        written for ``/fetch_offchain_info`` but has not yet been paid for
        on-chain; the gauge pair makes a stuck settlement visible before
        the retry cap drops anything.

        :param done_tasks: this agent's local done-task snapshot.
        """
        offchain = [t for t in done_tasks if t.get(IS_OFFCHAIN)]
        labels = offchain_metric_labels(self.params)
        self.set_gauge(mech_offchain_unsettled_delivered, len(offchain), **labels)
        stamps = [
            float(t[ENQUEUED_AT_LOCAL])
            for t in offchain
            if isinstance(t.get(ENQUEUED_AT_LOCAL), (int, float))
        ]
        oldest_age = int(time.time() - min(stamps)) if stamps else 0
        self.set_gauge(mech_offchain_unsettled_oldest_age_seconds, oldest_age, **labels)

    def get_done_tasks(self, timeout: float) -> Generator[None, None, List[Dict]]:
        """Wait for tasks to get done in the specified timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if len(self.done_tasks) == 0:
                one_second = 1.0
                yield from self.sleep(one_second)
                continue
            # there are done tasks, return all of them
            return self.done_tasks

        # no tasks are ready for this agent
        self.context.logger.info("No tasks were ready within the timeout")
        return []

    def handle_submitted_tasks(self) -> Generator[None, None, None]:
        """Handle tasks that have been already submitted before (in a prev. period).

        Reads ``submitted_request_ids`` for the id list and prunes
        ``shared_state[DONE_TASKS]`` accordingly. Per-task
        ``tool_delivery_time`` metrics are read from
        ``shared_state[DONE_TASKS]`` since the id-only hand-off
        doesn't carry tool / start_time.

        :yield: AEA protocol messages while fetching the tx block number.
        """
        status, tx_hash = self.check_last_tx_status()
        self.context.logger.info(f"Last tx status is: {status}")
        if not status:
            return

        submitted_ids = self.synchronized_data.submitted_request_ids
        if len(submitted_ids) == 0:
            return

        # Prune + snapshot under one lock via ``remove_tasks_by_id``.
        # Sharing the snapshot with the metrics loop below keeps the
        # torn-read window closed (the background executor writes
        # ``shared_state[DONE_TASKS]`` under the same lock) and keeps
        # both paths on the single tested prune surface.
        shared_snapshot = self.remove_tasks_by_id(submitted_ids)
        # Prune must fire only after ``PostTxSettlementBehaviour`` has
        # POSTed. Do not move into ``remove_tasks_by_id``: its
        # pre-settlement caller strands the row otherwise.
        events_by_id = self.context.shared_state.get(PREDICT_API_EVENTS)
        if isinstance(events_by_id, dict):
            for rid in submitted_ids:
                events_by_id.pop(rid, None)
        self.context.logger.info(
            f"Pruned tasks with ids {submitted_ids} from shared state; "
            f"tx_hash={tx_hash}."
        )

        # Emit per-task delivery-time metrics from the same snapshot.
        # A task absent from the snapshot still counted toward the
        # prune above; the metric is skipped only because the local
        # timing data isn't available (the delivery already landed
        # on-chain).
        shared_done_tasks_by_id = {
            str(task.get("request_id")): task for task in shared_snapshot
        }
        for req_id in submitted_ids:
            task = shared_done_tasks_by_id.get(req_id)
            if task is None:
                self.context.logger.debug(
                    "tool_delivery_time skipped for request_id=%s: "
                    "not in shared_state[DONE_TASKS] snapshot",
                    req_id,
                )
                continue
            source: Source = (
                SOURCE_OFFCHAIN if task.get(IS_OFFCHAIN) else SOURCE_ONCHAIN
            )
            tool = task.get("tool")
            start_time = task.get("start_time")
            if tool is None or start_time is None:
                self.context.logger.debug(
                    "tool_delivery_time skipped for request_id=%s: "
                    "missing field(s) tool=%r start_time=%r",
                    req_id,
                    tool,
                    start_time,
                )
                continue
            tool_delivery_time_duration = time.perf_counter() - float(start_time)
            self.context.logger.info(
                f"Request id: {req_id} with tool: {tool} took "
                f"{tool_delivery_time_duration} seconds to complete delivery"
            )
            self.observe_histogram(
                self.shared_state.tool_delivery_time,
                tool_delivery_time_duration,
                tool=tool,
                source=source,
            )

        block_number = yield from self._fetch_tx_block_number(tx_hash)
        self.context.logger.info(
            f"Block number for tx hash: {tx_hash} is {block_number}"
        )
        if block_number:
            self.set_gauge(
                self.shared_state.mech_delivery_last_block_number, block_number
            )

    def check_last_tx_status(self) -> Tuple[bool, str]:
        """Check if the tx in the last round was successful or not"""
        # Try to fetch the final tx hash from the sync db
        # If the value exists and is not None, we return True, else False
        # ref: https://github.com/valory-xyz/open-autonomy/blob/main/packages/valory/skills/transaction_settlement_abci/rounds.py#L432-L434
        try:
            final_tx_hash = self.synchronized_data.final_tx_hash
            self.set_tx(final_tx_hash)
        except Exception as e:
            self.context.logger.error(e)
            return (False, "")
        else:
            if final_tx_hash is not None:
                return (True, final_tx_hash)
            else:
                return (False, "")

    def _fetch_tx_block_number(
        self, tx_hash: str
    ) -> Generator[None, None, Optional[int]]:
        response = yield from self.get_transaction_receipt(
            tx_digest=tx_hash,
            chain_id=self.params.default_chain_id,
        )
        if not response:
            self.context.logger.error("get_transaction_receipt unsuccessfull!!!")
            return None

        block_number_raw = response.get(BLOCK_NUMBER_FIELD)
        if block_number_raw is None:
            self.context.logger.warning(
                f"Missing {BLOCK_NUMBER_FIELD!r} in {response=}"
            )
            return None

        try:
            return int(block_number_raw)
        except (TypeError, ValueError):
            self.context.logger.warning(
                f"Invalid {BLOCK_NUMBER_FIELD!r} value: {block_number_raw}"
            )
            return None


class DeliverBehaviour(TaskExecutionBaseBehaviour, ABC):
    """Behaviour for tracking task delivery by the agents."""

    def _get_current_delivery_report(
        self,
    ) -> Generator[None, None, Optional[Dict[str, Any]]]:
        """Get the current ."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=self.params.hash_checkpoint_address,
            contract_id=str(HashCheckpointContract.contract_id),
            contract_callable="get_latest_hash",
            sender_address=self.synchronized_data.safe_contract_address,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_latest_hash unsuccessful!: {contract_api_msg}"
            )
            return None
        latest_ipfs_hash = cast(str, contract_api_msg.state.body["data"])
        self.context.logger.debug(f"Latest IPFS hash: {latest_ipfs_hash}")
        if latest_ipfs_hash == ZERO_IPFS_HASH:
            return {}
        # format the hash
        ipfs_hash = str(CID.from_string(latest_ipfs_hash))
        usage_data = yield from self.get_from_ipfs(
            ipfs_hash, filetype=SupportedFiletype.JSON
        )
        if usage_data is None:
            self.context.logger.warning(
                f"Could not get usage data from IPFS: {latest_ipfs_hash}"
            )
            return None
        return cast(Dict[str, Any], usage_data)

    def _update_current_delivery_report(
        self,
        current_usage: Dict[str, Any],
        done_tasks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Update the usage of the tool on IPFS."""
        for task in done_tasks:
            agent, tool = task["task_executor_address"], task["tool"]
            if agent not in current_usage:
                current_usage[agent] = {}
            if tool not in current_usage[agent]:
                current_usage[agent][tool] = 0
            current_usage[agent][tool] += 1
        return current_usage

    def get_delivery_report(self) -> Generator[None, None, Optional[Dict[str, Any]]]:
        """
        Get the task delivery report.

        This method returns a dictionary of the form:
        {
            "agent_address": {
                "tool_name": num_delivered_tasks
            }
        }

        Note that the report contains the tasks that are being delivered on-chain in the current period.

        :return: the delivery report:
        :yield: None
        """
        current_usage = yield from self._get_current_delivery_report()
        if current_usage is None:
            # something went wrong
            self.context.logger.warning("Could not get current usage.")
            return None

        done_tasks = self.synchronized_data.done_tasks
        updated_usage = self._update_current_delivery_report(current_usage, done_tasks)
        return updated_usage


class FundsSplittingBehaviour(DeliverBehaviour, ABC):
    """FundsSplittingBehaviour"""

    def _get_num_requests_delivered(self) -> Generator[None, None, Optional[int]]:
        """Return the total number of requests delivered."""
        reqs_by_agent = yield from self._get_num_reqs_by_agent()
        if reqs_by_agent is None:
            self.context.logger.warning(
                "Could not get number of requests delivered. Don't split profits."
            )
            return None

        total_reqs = sum(reqs_by_agent.values())
        return total_reqs

    def _get_num_reqs_by_agent(self) -> Generator[None, None, Optional[Dict[str, int]]]:
        """Return the total number of requests delivered."""
        delivery_report = yield from self.get_delivery_report()
        if delivery_report is None:
            self.context.logger.warning(
                "Could not get delivery report. Don't split profits."
            )
            return None

        # accumulate the number of requests delivered by each agent
        reqs_by_agent = {}
        for agent, tool_usage in delivery_report.items():
            reqs_by_agent[agent] = sum(tool_usage.values())

        return reqs_by_agent

    def _should_split_profits(self) -> Generator[None, None, bool]:
        """
        Returns true if profits from the mech should be split.

        Profits will be split based on the mech balance.
        I.e. We will be splitting if there is more than n balance. Where, n- is configurable

        :returns: True if profits should be split, False otherwise.
        :yields: None
        """
        # If any agent is under min, run the split now (best-effort).
        deficits = yield from self._get_agent_funding_amounts()
        if deficits and sum(deficits.values()) > 0:
            return True

        mech_balances = 0
        for mech_address in self.mech_addresses:
            mech_info = yield from self._get_mech_info(mech_address)
            if mech_info is None:
                self.context.logger.error(
                    f"Could not get data for mech {mech_address}. Skipping Profit Split."
                )
                return False
            _, _, mech_balance = mech_info
            mech_balances += mech_balance

        self.context.logger.info(f"Total mechs balances: {mech_balances}")
        self.context.logger.info(
            f"Profit split balance: {self.params.profit_split_balance}"
        )
        return mech_balances >= self.params.profit_split_balance

    def get_split_profit_txs(
        self,
    ) -> Generator[None, None, Optional[List[Dict[str, Any]]]]:
        """Get and split all the profits from all the mechs."""
        should_split_profits = yield from self._should_split_profits()
        if not should_split_profits:
            self.context.logger.info("Not splitting profits.")
            return []

        self.context.logger.info(f"Splitting profits {self.mech_addresses}.")
        txs = []
        for mech_address in self.mech_addresses:
            data = yield from self._get_mech_info(mech_address)
            if data is None:
                self.context.logger.error(
                    f"Could not get data for mech {mech_address}. Skipping Process Payment."
                )
                return None

            mech_type, balance_tracker_address, mech_balance = data
            final_mech_balance = mech_balance
            if mech_type.hex() in [PAYMENT_TYPE_NATIVE_NVM, PAYMENT_TYPE_TOKEN_NVM]:
                self.context.logger.info("NVM Mech detected, adjusting mech balance.")
                adjusted_balance = yield from self._adjust_mech_balance(
                    balance_tracker_address, mech_balance
                )
                if adjusted_balance is None:
                    self.context.logger.error(
                        f"Could not adjust balance for mech {mech_address}. "
                        f"Don't split profits."
                    )
                    return None
                final_mech_balance = adjusted_balance

            self.context.logger.info(
                f"Final mech balance to calculate profits is: {final_mech_balance}"
            )
            profits = yield from self._calculate_mech_profits(
                balance_tracker_address, final_mech_balance
            )
            if profits is None:
                self.context.logger.error(
                    f"Could not get profits for mech {mech_address}. "
                    f"Don't split profits."
                )
                return None

            deadline = self.next_simulation_deadline()
            if deadline is None:
                self.context.logger.warning(
                    "Simulation budget for this round is spent. "
                    "Skipping splitting profits."
                )
                return None
            process_payment_tx = yield from self._get_process_payment_tx(
                mech_address, balance_tracker_address, deadline
            )
            if process_payment_tx is None:
                self.context.logger.error(
                    f"Could not get process payment tx for mech {mech_address}. "
                    f"Don't split profits."
                )
                return None

            simulation_ok = process_payment_tx.pop("simulation_ok", False)
            if process_payment_tx.pop(SIMULATION_TIMED_OUT_KEY, False):
                self.start_simulation_budget()
            if not simulation_ok:
                # the simulation failed, log a warning and skip split profit
                self.context.logger.warning(
                    "Process Payment tx simulation failed. Skipping splitting profits."
                )
                return None

            txs.append(process_payment_tx)

            self.context.logger.info(f"Got {profits} profits from mech {mech_address}")
            split_funds = yield from self._split_funds(profits)
            if split_funds is None:
                self.context.logger.error(
                    f"Could not split profits from mech {mech_address}. Don't split profits."
                )
                return None

            self.context.logger.info(
                f"Split {profits} profits from mech {mech_address} into {split_funds}"
            )
            for receiver_address, amount in split_funds.items():
                if amount == 0:
                    continue

                if mech_type.hex() in TOKEN_PAYMENT_TYPES:
                    self.context.logger.info(
                        f"Token type mech detected {mech_address}. Preparing token transfer tx"
                    )
                    token_address = yield from self._get_token_address(
                        balance_tracker_address
                    )
                    if token_address is None:
                        self.context.logger.error(
                            f"Could not get token address for mech {mech_address}. "
                            f"Don't split profits."
                        )
                        return None

                    self.context.logger.info(
                        f"Found token address for mech {mech_address}: {token_address}"
                    )
                    tx = yield from self._get_token_transfer_tx(
                        mech_address, token_address, receiver_address, amount
                    )
                else:
                    if mech_type.hex() not in KNOWN_NATIVE_PAYMENT_TYPES:
                        self.context.logger.warning(
                            f"Unrecognised mech_type {mech_type.hex()} for {mech_address}; "
                            f"falling back to native transfer. If this is a new token rail, "
                            f"add it to TOKEN_PAYMENT_TYPES to avoid a GS013 revert on-chain."
                        )
                    tx = yield from self._get_transfer_tx(
                        mech_address, receiver_address, amount
                    )

                if tx is None:
                    self.context.logger.error(
                        f"Could not get transfer tx from mech {mech_address} to {receiver_address}. "
                        f"Don't split profits."
                    )
                    return None
                txs.append(tx)

        if len(txs) == 0:
            self.context.logger.info("No profits to split, all transfer amounts are 0.")
            return None
        return txs

    def _get_balance(self, address: str) -> Generator[None, None, Optional[int]]:
        """Get the balance for the provided address."""
        ledger_api_response = yield from self.get_ledger_api_response(
            performative=LedgerApiMessage.Performative.GET_STATE,  # type: ignore
            ledger_callable="get_balance",
            chain_id=self.params.default_chain_id,
            account=address,
        )
        if ledger_api_response.performative != LedgerApiMessage.Performative.STATE:
            return None
        balance = cast(int, ledger_api_response.state.body.get("get_balance_result"))
        return balance

    def _get_mech_info(
        self, address: str
    ) -> Generator[None, None, Optional[Tuple[bytes, str, int]]]:
        """Get mech balance from the balance tracker"""
        mech_type = yield from self._get_mech_payment_type(address)
        if mech_type is None:
            self.context.logger.error(
                f"Could not get mech type for {address}. Skipping process payment"
            )
            return None

        balance_tracker_address = yield from self._get_balance_tracker_address(
            mech_type
        )
        if balance_tracker_address is None:
            self.context.logger.error(
                f"Could not get mech balance tracker address for {address}. Skipping process payment"
            )
            return None

        self.context.logger.info(f"Fetching balance tracker balance for mech {address}")
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=balance_tracker_address,
            contract_id=str(BalanceTrackerContract.contract_id),
            contract_callable="get_mech_balance",
            mech_address=address,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_mech_balance unsuccessful!: {contract_api_msg}"
            )
            return None

        mech_balance = cast(int, contract_api_msg.state.body["mech_balance"])
        self.context.logger.info(
            f"Fetched balance tracker balance for mech {address}: {mech_balance}"
        )
        return mech_type, balance_tracker_address, mech_balance

    def _adjust_mech_balance(
        self, balance_tracker_address: str, mech_balance: int
    ) -> Generator[None, None, Optional[int]]:
        """Adjusts mech balance based on tokenCreditRatio for nvm mechs"""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=balance_tracker_address,
            contract_id=str(BalanceTrackerContract.contract_id),
            contract_callable="get_token_credit_ratio",
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_token_credit_ratio unsuccessful!: {contract_api_msg}"
            )
            return None

        token_credit_ratio = cast(
            int, contract_api_msg.state.body["token_credit_ratio"]
        )
        self.context.logger.info(f"Fetched token_credit_ratio: {token_credit_ratio}")
        adjusted_balance = (mech_balance * token_credit_ratio) // (10**18)
        self.context.logger.info(f"Adjusted mech balance is: {adjusted_balance}")
        return adjusted_balance

    def _get_mech_payment_type(
        self, address: str
    ) -> Generator[None, None, Optional[bytes]]:
        if self.payment_model and address == self.params.agent_mech_contract_address:
            return self.payment_model

        self.context.logger.info(f"Fetching mech type for mech {address}")
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=address,
            contract_id=str(OlasMechContract.contract_id),
            contract_callable="get_mech_type",
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_mech_type unsuccessful!: {contract_api_msg}"
            )
            return None

        mech_type = cast(bytes, contract_api_msg.state.body["mech_type"])
        self.context.logger.info(
            f"Fetched mech type for mech {address}: {mech_type.hex()}"
        )
        return mech_type

    def _get_balance_tracker_address(
        self, mech_type: bytes
    ) -> Generator[None, None, Optional[str]]:
        self.context.logger.info(
            f"Fetching balance tracker address for mech type {mech_type.hex()}"
        )
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=self.params.mech_marketplace_address,
            contract_id=str(MechMarketplaceContract.contract_id),
            contract_callable="get_balance_tracker_for_mech_type",
            mech_type=mech_type,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_balance_tracker_for_mech_type unsuccessful!: {contract_api_msg}"
            )
            return None

        balance_tracker_address = cast(str, contract_api_msg.state.body["data"])
        self.context.logger.info(
            f"Fetched balance tracker address: {balance_tracker_address}"
        )
        return balance_tracker_address

    def _get_process_payment_tx(
        self,
        address: str,
        balance_tracker: str,
        deadline_seconds: float = SIMULATION_RPC_DEADLINE_SECONDS,
    ) -> Generator[None, None, Optional[Dict[str, Any]]]:
        """Get the transfer tx."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=balance_tracker,
            contract_id=str(BalanceTrackerContract.contract_id),
            contract_callable="get_process_payment_tx",
            sender_address=self.synchronized_data.safe_contract_address,
            mech_address=address,
            deadline_seconds=deadline_seconds,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_process_payment_tx unsuccessful!: {contract_api_msg}"
            )
            return None

        body = contract_api_msg.state.body
        return {
            "to": balance_tracker,
            "value": ZERO_ETHER_VALUE,
            "data": cast(bytes, body["data"]),
            "simulation_ok": cast(bool, body["simulation_ok"]),
            SIMULATION_TIMED_OUT_KEY: bool(body.get(SIMULATION_TIMED_OUT_KEY, False)),
        }

    def _calculate_mech_profits(
        self, balance_tracker_address: str, mech_balance: int
    ) -> Generator[None, None, Optional[int]]:
        """Calculate mech profits"""
        fee = yield from self._get_fee()
        if fee is None:
            self.context.logger.error(
                "Could not get marketplace fee. Skipping profit split"
            )
            return None

        MAX_FEE_FACTOR = yield from self._get_max_fee_factor(balance_tracker_address)
        if MAX_FEE_FACTOR is None:
            self.context.logger.error(
                "Could not get MAX_FEE_FACTOR. Skipping profit split"
            )
            return None

        marketplace_fee = (mech_balance * fee + (MAX_FEE_FACTOR - 1)) // MAX_FEE_FACTOR
        profits = mech_balance - marketplace_fee

        self.context.logger.info(f"Contract Marketplace fee: {fee}")
        self.context.logger.info(f"MAX_FEE_FACTOR: {MAX_FEE_FACTOR}")
        self.context.logger.info(f"Calculated Marketplace fee: {marketplace_fee}")
        self.context.logger.info(f"Mech profits: {profits}")

        return profits

    def _get_fee(self) -> Generator[None, None, Optional[int]]:
        """Get the fee from marketplace."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=self.params.mech_marketplace_address,
            contract_id=str(MechMarketplaceContract.contract_id),
            contract_callable="get_fee",
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_mech_balance unsuccessful!: {contract_api_msg}"
            )
            return None

        fee = cast(int, contract_api_msg.state.body["data"])
        return fee

    def _get_max_fee_factor(
        self, balance_tracker_address: str
    ) -> Generator[None, None, Optional[int]]:
        """Get the MAX_FEE_FACTOR from balancetracker."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=balance_tracker_address,
            contract_id=str(BalanceTrackerContract.contract_id),
            contract_callable="get_max_fee_factor",
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_mech_balance unsuccessful!: {contract_api_msg}"
            )
            return None

        max_fee_factor = cast(int, contract_api_msg.state.body["max_fee_factor"])
        return max_fee_factor

    def _split_funds(
        self, profits: int
    ) -> Generator[None, None, Optional[Dict[str, int]]]:
        """
        Split the funds among the operators based on the number of txs their agents have made.

        :param profits: the amount of funds to split.
        :returns: a dictionary mapping operator addresses to the amount of funds they should receive.
        :yields: None
        """
        on_chain_id = cast(int, self.params.on_chain_service_id)
        service_owner = yield from self._get_service_owner(on_chain_id)
        if service_owner is None:
            self.context.logger.warning(
                "Could not get service owner. Don't split profits."
            )
            return None

        funds_by_address = {}
        agent_funding_amounts = yield from self._get_agent_funding_amounts()
        if agent_funding_amounts is None:
            self.context.logger.warning(
                "Could not get agent funding amounts. Don't split profits."
            )
            return None

        funds_by_address.update(agent_funding_amounts)
        total_required_amount_for_agents = sum(agent_funding_amounts.values())
        if total_required_amount_for_agents > profits:
            self.context.logger.warning(
                f"Total required amount for agents {total_required_amount_for_agents} is greater than profits {profits}. "
                f"Splitting all the funds among the agents."
            )
            # if it's the case that the required amount for the agents is greater than the profits
            # split all the funds among the agent, proportional to their intended funding amount
            for agent, amount in agent_funding_amounts.items():
                agent_share = (amount * profits) // total_required_amount_for_agents
                funds_by_address[agent] = agent_share

            # return here because we don't have any funds left to split
            return funds_by_address

        # if we have funds left after splitting among the agents,
        # split the rest among the service owner and the operator
        profits = profits - total_required_amount_for_agents

        service_owner_share = (profits * self.params.service_owner_share) // 10_000
        funds_by_address[service_owner] = service_owner_share
        operator_share = profits - service_owner_share
        funds_by_operator = yield from self._get_funds_by_operator(operator_share)
        if funds_by_operator is None:
            self.context.logger.warning(
                "Could not get funds by operator. Don't split profits."
            )
            return None

        # accumulate the funds
        funds_by_address.update(funds_by_operator)
        return funds_by_address

    def _get_transfer_tx(
        self, mech_address: str, receiver_address: str, amount: int
    ) -> Generator[None, None, Optional[Dict[str, Any]]]:
        """Get the transfer tx."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=mech_address,
            contract_id=str(OlasMechContract.contract_id),
            contract_callable="get_exec_tx_data",
            to=receiver_address,
            value=amount,
            data=NO_DATA,
            tx_gas=AUTO_GAS,
            operation=MechOperation.CALL.value,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_exec_tx_data unsuccessful!: {contract_api_msg}"
            )
            return None

        data = cast(bytes, contract_api_msg.state.body["data"])
        return {
            "to": mech_address,
            # the safe is not moving any funds, the mech contract is
            "value": ZERO_ETHER_VALUE,
            "data": data,
        }

    def _get_token_address(
        self, balance_tracker_address: str
    ) -> Generator[None, None, Optional[str]]:
        """Get the fee from marketplace."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=balance_tracker_address,
            contract_id=str(BalanceTrackerContract.contract_id),
            contract_callable="get_token_address",
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_token_address unsuccessful!: {contract_api_msg}"
            )
            return None

        token_address = cast(str, contract_api_msg.state.body["token_address"])
        return token_address

    def _get_token_transfer_tx_data(
        self, token_address: str, receiver_address: str, amount: int
    ) -> Generator[None, None, Optional[bytes]]:
        """Get the transfer tx."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=token_address,
            contract_id=str(ERC20TokenContract.contract_id),
            contract_callable="get_transfer_tx_data",
            receiver=receiver_address,
            amount=amount,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_transfer_tx_data unsuccessful!: {contract_api_msg}"
            )
            return None

        data = cast(bytes, contract_api_msg.state.body["data"])
        return data

    def _get_token_transfer_tx(
        self, mech_address: str, token_address: str, receiver_address: str, amount: int
    ) -> Generator[None, None, Optional[Dict[str, Any]]]:
        """Get the token transfer tx."""

        token_transfer_data = yield from self._get_token_transfer_tx_data(
            token_address, receiver_address, amount
        )
        if token_transfer_data is None:
            self.context.logger.warning(
                f"get_token_transfer_data unsuccessful!: {token_transfer_data}"
            )
            return None

        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=mech_address,
            contract_id=str(OlasMechContract.contract_id),
            contract_callable="get_exec_tx_data",
            to=token_address,
            value=ZERO_ETHER_VALUE,
            data=token_transfer_data,
            tx_gas=AUTO_GAS,
            operation=MechOperation.CALL.value,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_exec_tx_data unsuccessful!: {contract_api_msg}"
            )
            return None

        data = cast(bytes, contract_api_msg.state.body["data"])
        return {
            "to": mech_address,
            "value": ZERO_ETHER_VALUE,
            "data": data,
        }

    def _get_service_owner(
        self, service_id: int
    ) -> Generator[None, None, Optional[str]]:
        """Get the service owner address."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=self.params.service_registry_address,
            contract_id=str(ServiceRegistryContract.contract_id),
            contract_callable="get_service_owner",
            service_id=service_id,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_service_owner unsuccessful!: {contract_api_msg}"
            )
            return None
        return cast(str, contract_api_msg.state.body["service_owner"])

    def _get_funds_by_operator(
        self, operator_share: int
    ) -> Generator[None, None, Optional[Dict[str, int]]]:
        """Split the funds among the operators based on the number of txs their agents have made."""
        if operator_share == 0:
            # nothing to split, no need to get the number of txs
            return {}

        reqs_by_agent = yield from self._get_num_reqs_by_agent()
        if reqs_by_agent is None:
            self.context.logger.warning(
                "Could not get number of requests delivered. Don't split profits."
            )
            return None

        total_reqs = sum(reqs_by_agent.values())
        if total_reqs == 0:
            # nothing to split
            return {agent: 0 for agent in reqs_by_agent.keys()}

        accumulated_reqs_by_operator = yield from self._accumulate_reqs_by_operator(
            reqs_by_agent
        )
        if accumulated_reqs_by_operator is None:
            self.context.logger.warning(
                "Could not get number of requests delivered. Don't split profits."
            )
            return None

        # in case an agent maps to an operator that is the zero address
        # we need to remove it from the list of addresses that will receive funds
        # this can happen in case of changing agent instances in the service registry
        # old agent instances will map to the zero address, because they are still part of
        # usage history
        invalid_operator_reqs = accumulated_reqs_by_operator.pop(ZERO_ADDRESS, 0)

        # remove the invalid operator reqs from the total reqs,
        # so that we share 100% of the funds among the valid operators
        total_reqs -= invalid_operator_reqs

        for agent, reqs in accumulated_reqs_by_operator.items():
            share = (operator_share * reqs) // total_reqs
            accumulated_reqs_by_operator[agent] = share
        return accumulated_reqs_by_operator

    def _accumulate_reqs_by_operator(
        self, reqs_by_agent: Dict[str, int]
    ) -> Generator[None, None, Optional[Dict[str, int]]]:
        """Accumulate requests by operator."""
        agent_instances = list(reqs_by_agent.keys())
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=self.params.service_registry_address,
            contract_id=str(ServiceRegistryContract.contract_id),
            contract_callable="get_operators_mapping",
            agent_instances=agent_instances,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_operators_mapping unsuccessful!: {contract_api_msg}"
            )
            return None
        agent_to_operator = cast(Dict[str, str], contract_api_msg.state.body)

        # accumulate reqs by operator
        reqs_by_operator = {}
        for agent, reqs in reqs_by_agent.items():
            operator = agent_to_operator[agent]
            if operator not in reqs_by_operator:
                reqs_by_operator[operator] = reqs
            else:
                reqs_by_operator[operator] += reqs
        return reqs_by_operator

    def _get_agent_balances(self) -> Generator[None, None, Optional[Dict[str, int]]]:
        """Get the agent balances."""
        balances = {}
        for agent in self.synchronized_data.all_participants:
            balance = yield from self._get_balance(agent)
            if balance is None:
                self.context.logger.warning(
                    f"Could not get balance for agent {agent}. Skipping re-funding."
                )
                return None
            self.set_gauge(
                self.shared_state.mech_agent_balance,
                balance,
                chain=self.params.default_chain_id,
            )
            balances[agent] = balance

        return balances

    def _get_agent_funding_amounts(
        self,
    ) -> Generator[None, None, Optional[Dict[str, int]]]:
        """Get the agent balances."""
        agent_funding_amounts = {}
        agent_balances = yield from self._get_agent_balances()
        if agent_balances is None:
            self.context.logger.warning(
                "Could not get agent balances. Skipping re-funding."
            )
            return None

        for agent, balance in agent_balances.items():
            if balance < self.params.minimum_agent_balance:
                agent_funding_amounts[agent] = self.params.agent_funding_amount

        return agent_funding_amounts


class TrackingBehaviour(DeliverBehaviour, ABC):
    """Behaviour to track the execution of a task."""

    def _get_checkpoint_tx(
        self,
        hashcheckpoint_address: str,
        ipfs_hash: str,
    ) -> Generator[None, None, Optional[Dict[str, Any]]]:
        """Get the transfer tx."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=hashcheckpoint_address,
            contract_id=str(HashCheckpointContract.contract_id),
            contract_callable="get_checkpoint_data",
            data=bytes.fromhex(ipfs_hash),
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_checkpoint_data unsuccessful!: {contract_api_msg}"
            )
            return None

        data = cast(bytes, contract_api_msg.state.body["data"])
        return {
            "to": hashcheckpoint_address,
            "value": ZERO_ETHER_VALUE,
            "data": data,
        }

    def _save_usage_to_ipfs(
        self, current_usage: Dict[str, Any]
    ) -> Generator[None, None, Optional[str]]:
        """Save usage to ipfs."""
        ipfs_hash = yield from self.send_to_ipfs(
            FILENAME, current_usage, filetype=SupportedFiletype.JSON
        )
        if ipfs_hash is None:
            self.context.logger.warning("Could not update usage.")
            return None
        return ipfs_hash

    def get_update_usage_tx(self) -> Generator[None, None, Optional[Dict[str, Any]]]:
        """Get a tx to update the usage."""
        updated_usage = yield from self.get_delivery_report()
        if updated_usage is None:
            # something went wrong
            self.context.logger.warning("Could not get current usage.")
            return None

        ipfs_hash = yield from self._save_usage_to_ipfs(updated_usage)
        if ipfs_hash is None:
            # something went wrong
            self.context.logger.warning("Could not save usage to IPFS.")
            return None

        self.context.logger.info(f"Saved updated usage to IPFS: {ipfs_hash}")
        ipfs_hash = to_multihash(to_v1(ipfs_hash))
        tx = yield from self._get_checkpoint_tx(
            self.params.hash_checkpoint_address, ipfs_hash
        )
        return tx


class HashUpdateBehaviour(TaskExecutionBaseBehaviour, ABC):
    """HashUpdateBehaviour"""

    def _get_latest_hash(self) -> Generator[None, None, Optional[bytes]]:
        """Get latest update hash."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=self.params.complementary_service_metadata_address,
            contract_id=str(ComplementaryServiceMetadata.contract_id),
            contract_callable="get_token_hash",
            service_id=self.params.on_chain_service_id,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_token_hash unsuccessful!: {contract_api_msg}"
            )
            return None

        latest_hash = cast(bytes, contract_api_msg.state.body["data"])
        return latest_hash

    def _should_update_hash(self) -> Generator[None, None, bool]:
        """Check if the agent should update the hash."""
        if self.params.task_mutable_params.latest_metadata_hash is None:
            latest_hash = yield from self._get_latest_hash()
            if latest_hash is None:
                self.context.logger.warning(
                    "Could not get latest hash. Don't update the metadata."
                )
                return False
            self.params.task_mutable_params.latest_metadata_hash = latest_hash

        configured_hash = to_multihash(self.params.metadata_hash)
        if configured_hash == "":
            self.context.logger.warning("Could not calculate configured hash")
            return False
        latest_hash = self.params.task_mutable_params.latest_metadata_hash
        return configured_hash != latest_hash

    def get_mech_update_hash_tx(
        self,
    ) -> Generator[None, None, Optional[Dict[str, Any]]]:
        """Get the mech update hash tx."""
        should_update_hash = yield from self._should_update_hash()
        if not should_update_hash:
            return None

        self.context.logger.info("Updating metadata hash")
        # reset the latest hash, this will be updated after the tx is sent
        self.params.task_mutable_params.latest_metadata_hash = None

        metadata_str = to_multihash(self.params.metadata_hash)
        metadata = bytes.fromhex(metadata_str)
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=self.params.complementary_service_metadata_address,
            contract_id=str(ComplementaryServiceMetadata.contract_id),
            contract_callable="get_update_hash_tx_data",
            service_id=self.params.on_chain_service_id,
            metadata_hash=metadata,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_mech_update_hash unsuccessful!: {contract_api_msg}"
            )
            return None

        data = cast(bytes, contract_api_msg.state.body["data"])
        return {
            "to": self.params.complementary_service_metadata_address,
            "value": ZERO_ETHER_VALUE,
            "data": data,
        }


class TransactionPreparationBehaviour(
    FundsSplittingBehaviour, HashUpdateBehaviour, TrackingBehaviour
):
    """TransactionPreparationBehaviour"""

    matching_round: Type[AbstractRound] = TransactionPreparationRound

    def async_act(self) -> Generator:  # pylint: disable=R0914,R0915
        """Do the act, supporting asynchronous execution."""
        with self.context.benchmark_tool.measure(self.behaviour_id).local():
            payload_content = yield from self.get_payload_content()
            sender = self.context.agent_address
            payload = TransactionPayload(sender=sender, content=payload_content)
        with self.context.benchmark_tool.measure(self.behaviour_id).consensus():
            yield from self.send_a2a_transaction(payload)
            yield from self.wait_until_round_end()
        self.set_done()

    def get_payload_content(self) -> Generator[None, None, str]:
        """Prepare the transaction.

        :return: ``TransactionPreparationRound.ERROR_PAYLOAD`` on failure,
            otherwise the :func:`encode_tx_payload` envelope carrying the
            multisend hex and the request ids whose deliver it contains.
        :yield: AEA protocol messages while building the deliver txs.
        """
        all_txs = []
        included_request_ids: List[str] = []
        self.reset_simulation_budget()
        update_hash_tx = yield from self.get_mech_update_hash_tx()
        if update_hash_tx is not None:
            # in case of None, the agent should not update the hash
            # if this is caused by an error, the agent should still proceed with the rest
            # of the txs. The error will be logged.
            all_txs.append(update_hash_tx)

        split_profit_txs = yield from self.get_split_profit_txs()
        if split_profit_txs is not None:
            # in case of None, the agent should not update the hash
            # if this is caused by an error, the agent should still proceed with the rest
            # of the txs. The error will be logged.
            all_txs.extend(split_profit_txs)

        gas_left = self._settlement_gas_left(update_hash_tx, split_profit_txs)
        per_request = self.params.settlement_gas_per_request

        # On-chain requests go first: they are prepaid and bound by the
        # marketplace response timeout. Off-chain groups fill what is left.
        marketplace_done_tasks = [
            done_task
            for done_task in self.synchronized_data.done_tasks
            if done_task.get(IS_MARKETPLACE_MECH_KEY) and not done_task.get(IS_OFFCHAIN)
        ]
        (
            marketplace_deliver_txs,
            marketplace_included_ids,
        ) = yield from self._get_marketplace_tasks_deliver_data(
            marketplace_done_tasks, max(0, gas_left // per_request)
        )
        if marketplace_deliver_txs is not None:
            # in case of None, the agent will procced ahead as there are no marketplace tasks to deliver
            all_txs.extend(marketplace_deliver_txs)
            included_request_ids.extend(marketplace_included_ids)
            gas_left -= len(marketplace_included_ids) * per_request

        # filter out the remaining tasks
        remaining_tasks = [
            done_task
            for done_task in self.synchronized_data.done_tasks
            if not done_task.get(IS_MARKETPLACE_MECH_KEY)
        ]
        for position, task in enumerate(remaining_tasks):
            response_tx = task.get("transaction", None)
            task_gas = per_request + (
                self.params.settlement_legacy_response_gas
                if response_tx is not None
                else 0
            )
            if task_gas > gas_left:
                self.context.logger.info(
                    f"Requests {extract_request_ids(remaining_tasks[position:])} "
                    "held for the next period: the settlement tx is full."
                )
                break
            task_mech_label = str(task.get(MECH_ADDRESS) or self.metrics_mech_label())
            deadline = self.next_simulation_deadline()
            if deadline is None:
                self.defer_settlement(
                    extract_request_ids([task]),
                    SOURCE_ONCHAIN,
                    task_mech_label,
                    "simulation budget for this round is spent",
                )
                continue
            deliver_tx = yield from self._get_deliver_tx(task, deadline)
            if deliver_tx is None:
                # something went wrong, respond with ERROR payload for now
                # nothing should proceed if this happens
                return TransactionPreparationRound.ERROR_PAYLOAD

            simulation_ok = deliver_tx.pop("simulation_ok", False)
            if deliver_tx.pop(SIMULATION_TIMED_OUT_KEY, False):
                self.defer_settlement(
                    extract_request_ids([task]),
                    SOURCE_ONCHAIN,
                    task_mech_label,
                    "deliver simulation was inconclusive",
                )
                continue
            if not simulation_ok:
                # the simulation failed, log a warning and skip this deliver
                self.context.logger.warning(
                    f"Deliver tx simulation failed for task {task}. Skipping this deliver."
                )
                self.note_settlement_skipped(
                    extract_request_ids([task]),
                    SOURCE_ONCHAIN,
                    task_mech_label,
                    self.synchronized_data.period_count,
                )
                continue

            all_txs.append(deliver_tx)
            included_request_ids.extend(extract_request_ids([task]))
            gas_left -= task_gas
            if response_tx is not None:
                all_txs.append(response_tx)

        (
            offchain_deliver_txs,
            offchain_included_ids,
        ) = yield from self._get_offchain_tasks_deliver_data(
            gas_left, follows_deliveries=bool(included_request_ids)
        )
        if offchain_deliver_txs is not None:
            # in case of None, the agent will procced ahead as there are no offchain tasks to deliver
            all_txs.extend(offchain_deliver_txs)
            included_request_ids.extend(offchain_included_ids)

        update_usage_tx = yield from self.get_update_usage_tx()
        if update_usage_tx is None:
            # something went wrong, respond with ERROR payload for now
            # in case we cannot update the usage, we should not proceed with the rest of the txs
            return TransactionPreparationRound.ERROR_PAYLOAD

        all_txs.append(update_usage_tx)
        multisend_tx_str = yield from self._to_multisend(all_txs)
        if multisend_tx_str is None:
            # something went wrong, respond with ERROR payload for now
            return TransactionPreparationRound.ERROR_PAYLOAD

        return encode_tx_payload(multisend_tx_str, included_request_ids)

    def _settlement_request_capacity(self) -> int:
        """How many delivered requests one settlement tx carries within the gas limit.

        Derived from config only, so every agent builds the same batch. Requests
        beyond it stay in the done tasks and settle in a later period.

        :return: the number of requests that fit under ``manual_gas_limit``.
        """
        spare = self.params.manual_gas_limit - self.params.settlement_base_gas
        return max(0, spare // self.params.settlement_gas_per_request)

    def _settlement_gas_left(
        self,
        update_hash_tx: Optional[Dict[str, Any]],
        split_profit_txs: Optional[List[Dict[str, Any]]],
    ) -> int:
        """Gas left for deliveries once the other txs of the multisend are budgeted.

        A profit split holds one process-payment tx per mech, then transfers.

        :param update_hash_tx: the metadata hash tx, or None when not sent.
        :param split_profit_txs: the profit split txs, or None/empty when not sent.
        :return: ``manual_gas_limit`` minus the base and every other tx's budget.
        """
        params = self.params
        gas = params.manual_gas_limit - params.settlement_base_gas
        if update_hash_tx is not None:
            gas -= params.settlement_metadata_hash_gas
        if split_profit_txs:
            payments = min(len(self.mech_addresses), len(split_profit_txs))
            gas -= payments * params.settlement_process_payment_gas
            gas -= (
                len(split_profit_txs) - payments
            ) * params.settlement_profit_transfer_gas
        return max(0, gas)

    def _to_multisend(
        self, transactions: List[Dict]
    ) -> Generator[None, None, Optional[str]]:
        """Transform payload to MultiSend."""
        multi_send_txs = []
        for transaction in transactions:
            transaction = {
                "operation": transaction.get("operation", MultiSendOperation.CALL),
                "to": transaction["to"],
                "value": transaction["value"],
                "data": transaction.get("data", b""),
            }
            multi_send_txs.append(transaction)

        response = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_RAW_TRANSACTION,  # type: ignore
            contract_address=self.params.multisend_address,
            contract_id=str(MultiSendContract.contract_id),
            contract_callable="get_tx_data",
            multi_send_txs=multi_send_txs,
            chain_id=self.params.default_chain_id,
        )
        if response.performative != ContractApiMessage.Performative.RAW_TRANSACTION:
            self.context.logger.error(
                f"Couldn't compile the multisend tx. "
                f"Expected performative {ContractApiMessage.Performative.RAW_TRANSACTION.value}, "  # type: ignore
                f"received {response.performative.value}. Response: {response}"
            )
            return None

        # strip "0x" from the response
        multisend_data_str = cast(str, response.raw_transaction.body["data"])[2:]
        tx_data = bytes.fromhex(multisend_data_str)
        tx_hash = yield from self._get_safe_tx_hash(tx_data)
        if tx_hash is None:
            # something went wrong
            return None

        payload_data = hash_payload_to_hex(
            safe_tx_hash=tx_hash,
            ether_value=ZERO_ETHER_VALUE,
            safe_tx_gas=SAFE_GAS,
            operation=SafeOperation.DELEGATE_CALL.value,
            to_address=self.params.multisend_address,
            data=tx_data,
            gas_limit=self.params.manual_gas_limit,
        )
        return payload_data

    def _get_safe_tx_hash(self, data: bytes) -> Generator[None, None, Optional[str]]:
        """
        Prepares and returns the safe tx hash.

        This hash will be signed later by the agents, and submitted to the safe contract.
        Note that this is the transaction that the safe will execute, with the provided data.

        :param data: the safe tx data.
        :yield: messages exchanged with the contract API.
        :return: the tx hash
        """
        response = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=self.synchronized_data.safe_contract_address,
            contract_id=str(GnosisSafeContract.contract_id),
            contract_callable="get_raw_safe_transaction_hash",
            to_address=self.params.multisend_address,  # we send the tx to the multisend address
            value=ZERO_ETHER_VALUE,
            data=data,
            safe_tx_gas=SAFE_GAS,
            operation=SafeOperation.DELEGATE_CALL.value,
            chain_id=self.params.default_chain_id,
        )

        if response.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.error(
                f"Couldn't get safe hash. "
                f"Expected response performative {ContractApiMessage.Performative.STATE.value}, "  # type: ignore
                f"received {response.performative.value}."
            )
            return None

        # strip "0x" from the response hash
        tx_hash = cast(str, response.state.body["tx_hash"])[2:]
        return tx_hash

    def _get_agent_mech_deliver_tx(
        self,
        task_data: Dict[str, Any],
        deadline_seconds: float = SIMULATION_RPC_DEADLINE_SECONDS,
    ) -> Generator[None, None, Optional[Dict]]:
        """Get the deliver tx for the mech delivery."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=task_data["mech_address"],
            contract_id=str(OlasMechContract.contract_id),
            contract_callable="get_deliver_data",
            sender_address=self.synchronized_data.safe_contract_address,
            request_id=task_data["request_id"],
            data=task_data["task_result"],
            request_id_nonce=task_data["request_id_nonce"],
            deadline_seconds=deadline_seconds,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_deliver_data unsuccessful!: {contract_api_msg}"
            )
            return None

        return self._deliver_tx_from_body(
            task_data["mech_address"], contract_api_msg.state.body
        )

    def _get_deliver_marketplace_tx(
        self,
        task_data: Dict[str, Any],
        deadline_seconds: float = SIMULATION_RPC_DEADLINE_SECONDS,
    ) -> Generator[None, None, Optional[Dict]]:
        """Get the deliver tx for the marketplace delivery."""
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=task_data["mech_address"],
            contract_id=str(OlasMechContract.contract_id),
            contract_callable="get_deliver_to_market_tx",
            request_id=task_data["request_id"],
            sender_address=self.synchronized_data.safe_contract_address,
            data=task_data["task_result"],
            mech_staking_instance=self.params.mech_staking_instance_address,
            mech_service_id=self.params.on_chain_service_id,
            deadline_seconds=deadline_seconds,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_deliver_data unsuccessful!: {contract_api_msg}"
            )
            return None

        return self._deliver_tx_from_body(
            task_data["mech_address"], contract_api_msg.state.body
        )

    @staticmethod
    def _deliver_tx_from_body(to: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Build a deliver tx dict from a deliver-data contract response body.

        :param to: the mech the deliver targets.
        :param body: the contract response body.
        :return: the tx dict, carrying the simulation verdict.
        """
        return {
            "to": to,
            "value": ZERO_ETHER_VALUE,
            "data": cast(bytes, body["data"]),
            "simulation_ok": cast(bool, body["simulation_ok"]),
            SIMULATION_TIMED_OUT_KEY: bool(body.get(SIMULATION_TIMED_OUT_KEY, False)),
        }

    def _get_deliver_tx(
        self,
        task_data: Dict[str, Any],
        deadline_seconds: float = SIMULATION_RPC_DEADLINE_SECONDS,
    ) -> Generator[None, None, Optional[Dict]]:
        """Get the deliver tx."""
        is_marketplace_mech = task_data.get("is_marketplace_mech", False)
        request_id = task_data["request_id"]
        if is_marketplace_mech:
            self.context.logger.info(
                f"Delivering reqId {request_id} to marketplace mech contract."
            )
            return self._get_deliver_marketplace_tx(task_data, deadline_seconds)

        return self._get_agent_mech_deliver_tx(task_data, deadline_seconds)

    def _actual_delivery_rate(self, done_task: Dict[str, Any], max_rate: int) -> int:
        """The rate to charge for one off-chain request under cap-and-actual.

        :param done_task: the pooled done task; its ``actual_delivery_rate`` is
            the price task_execution stored, taken only as a non-negative int.
        :param max_rate: the rate the requester signed.
        :return: the stored price clamped to ``max_rate``; ``max_rate`` itself,
            with a warning, when the stored value is missing or unusable.
        """
        actual = done_task.get(OffchainDataValue.ACTUAL_DELIVERY_RATE.value)
        if isinstance(actual, bool) or not isinstance(actual, int) or actual < 0:
            self.context.logger.warning(
                f"Unusable actual_delivery_rate {actual!r} on done task "
                f"{done_task.get('request_id')}; charging the signed cap {max_rate}."
            )
            return max_rate
        return min(actual, max_rate)

    def _get_offchain_tasks_deliver_data(
        self, gas_budget: Optional[int] = None, follows_deliveries: bool = False
    ) -> Generator[None, None, Tuple[Optional[List[Dict[str, Any]]], List[str]]]:
        """Build the off-chain deliver txs, one per requester.

        Groups are taken in order while they fit ``gas_budget``; a group costs
        ``settlement_gas_per_request`` per request, plus
        ``settlement_gas_per_requester_group`` unless it is the first
        delivery call in the tx. A group that does not fit whole is cut by
        :func:`_trim_group`. The rest are held for a later period, not
        counted as failed attempts.

        :param gas_budget: the gas the txs may use; None for a tx carrying
            nothing but off-chain deliveries.
        :param follows_deliveries: whether the tx already holds a delivery
            call, so that even the first group pays its group budget.
        :return: ``(tx_list, included_request_ids)``. ``tx_list`` is ``None``
            when the deliver-data contract call failed (the whole off-chain
            batch is abandoned this period); ``included_request_ids`` holds
            only the ids whose deliver simulation passed and is therefore
            in the returned txs.
        :yield: AEA protocol messages while simulating each requester's deliver.
        """
        done_tasks_list = self.synchronized_data.done_tasks
        offchain_done_tasks_list = [
            done_task
            for done_task in done_tasks_list
            if done_task.get(IS_OFFCHAIN) is True
        ]
        tx_list: List[Dict[str, Any]] = []
        included_request_ids: List[str] = []
        counted_request_ids: Set[str] = set()

        if len(offchain_done_tasks_list) > 0:
            # uses the first mech in config as marketplace mech
            mech_address = self.mech_addresses[0]
            offchain_done_tasks_list = self.drop_expired_explicit_tasks(
                offchain_done_tasks_list, mech_address
            )
        if len(offchain_done_tasks_list) > 0:
            self.context.logger.info(
                f"{len(offchain_done_tasks_list)} Offchain Requests Found. Preparing deliver onchain tx(s)"
            )
            self.context.logger.info(f"{offchain_done_tasks_list=}")
            tx_list_sorted_by_nonce = sorted(
                offchain_done_tasks_list, key=lambda x: x[NONCE]
            )

            # One contract call per (requester, nonce mode): sequential-nonce
            # tasks go to the counter-based overloads, explicit-nonce tasks to
            # the deadline-carrying one, and the two never share a call.
            offchain_list_by_sender: Dict[Tuple[str, str], Dict] = defaultdict(
                lambda: {
                    OffchainKeys.DELIVER_WITH_SIGNATURES.value: [],
                    OffchainKeys.MAX_RATES.value: [],
                    OffchainKeys.DELIVERY_RATES.value: [],
                    OffchainKeys.NONCES.value: [],
                    OffchainKeys.DEADLINES.value: [],
                    REQUEST_IDS_KEY: [],
                }
            )
            for data in tx_list_sorted_by_nonce:
                sender = data[SENDER]
                nonce_mode = data.get(NONCE_MODE_KEY, NONCE_MODE_SEQUENTIAL)
                group = offchain_list_by_sender[(sender, nonce_mode)]
                group[REQUEST_IDS_KEY].append(str(data["request_id"]))
                group[OffchainKeys.NONCES.value].append(int(data[NONCE]))
                if nonce_mode == NONCE_MODE_EXPLICIT:
                    group[OffchainKeys.DEADLINES.value].append(int(data[DEADLINE_KEY]))
                group[OffchainKeys.DELIVER_WITH_SIGNATURES.value].append(
                    {
                        OffchainDataKey.REQUEST_DATA_KEY.value: bytes.fromhex(
                            data[OffchainDataValue.IPFS_HASH.value][2:]
                        ),
                        OffchainDataKey.SIGNATURE_KEY.value: bytes.fromhex(
                            data[OffchainDataValue.SIGNATURE.value][2:]
                        ),
                        OffchainDataKey.DELIVERY_DATA.value: bytes.fromhex(
                            data[OffchainDataValue.TASK_RESULT.value]
                        ),
                    }
                )
                # The per-request value in the signed message is the cap the
                # requester signed over, so it feeds maxRates. The contract
                # recomputes requestId with maxRates[i], not deliveryRates[i].
                max_rate = int(data[OffchainDataValue.DELIVERY_RATE.value])
                group[OffchainKeys.MAX_RATES.value].append(max_rate)
                # Flag off: the legacy 4-arg call charges the signed value.
                group[OffchainKeys.DELIVERY_RATES.value].append(
                    self._actual_delivery_rate(data, max_rate)
                    if self.params.cap_and_actual_enabled
                    else max_rate
                )

            # Requesters fill the tx by earliest signed deadline, and a
            # requester's sequential group goes first. Each deliver is
            # simulated alone against the live balance, so a second group of
            # the same requester joins only when both charges fit together.
            ordered_groups = _order_groups_for_settlement(offchain_list_by_sender)
            included_charge: Dict[str, int] = {}
            gas_left = (
                self._settlement_gas_left(None, None)
                if gas_budget is None
                else gas_budget
            )
            per_group = self.params.settlement_gas_per_requester_group
            per_request = self.params.settlement_gas_per_request
            for (sender, nonce_mode), details in ordered_groups:
                self.context.logger.info(
                    f"Preparing deliver data for requester: {sender} ({nonce_mode})"
                )
                group_request_ids = details[REQUEST_IDS_KEY]
                if (
                    nonce_mode == NONCE_MODE_EXPLICIT
                    and not self.params.cap_and_actual_enabled
                ):
                    # The explicit-nonce overload ships with the cap-and-actual
                    # upgrade; with the flag off these tasks cannot be settled
                    # and must not be folded into the sequential call.
                    self.context.logger.warning(
                        f"Explicit-nonce requests {group_request_ids} for {sender} "
                        "skipped: cap_and_actual_enabled is off."
                    )
                    self.note_settlement_skipped(
                        group_request_ids,
                        SOURCE_OFFCHAIN,
                        mech_address,
                        self.synchronized_data.period_count,
                    )
                    counted_request_ids.update(group_request_ids)
                    continue
                group_gas = per_group if tx_list or follows_deliveries else 0
                remaining = max(0, (gas_left - group_gas) // per_request)
                if len(group_request_ids) > remaining:
                    if remaining > 0:
                        details = _trim_group(details, nonce_mode, remaining)
                    kept = details[REQUEST_IDS_KEY] if remaining > 0 else []
                    self.context.logger.info(
                        f"Requests {[r for r in group_request_ids if r not in kept]} "
                        f"for {sender} ({nonce_mode}) held for the next period: "
                        "the settlement tx is full."
                    )
                    if remaining <= 0:
                        continue
                    group_request_ids = kept
                group_charge = sum(details[OffchainKeys.DELIVERY_RATES.value])
                if sender in included_charge:
                    total = included_charge[sender] + group_charge
                    balance = yield from self._get_offchain_requester_balance(
                        mech_address, sender
                    )
                    if balance is None or total > balance:
                        self.context.logger.info(
                            f"Requests {group_request_ids} for {sender} ({nonce_mode}) "
                            f"held for the next period: combined charge {total} "
                            f"against balance {balance}."
                        )
                        continue

                deliver_with_signatures = details[
                    OffchainKeys.DELIVER_WITH_SIGNATURES.value
                ]
                max_rates = details[OffchainKeys.MAX_RATES.value]

                contract_data: Dict[str, Any] = {
                    SENDER: self.synchronized_data.safe_contract_address,
                    REQUESTER_KEY: sender,
                    OffchainKeys.DELIVER_WITH_SIGNATURES.value: deliver_with_signatures,
                    OffchainKeys.DELIVERY_RATES_CAMEL.value: details[
                        OffchainKeys.DELIVERY_RATES.value
                    ],
                    OffchainKeys.PAYMENT_DATA.value: b"",
                }
                contract_callable = "get_offchain_deliver_data"
                if self.params.cap_and_actual_enabled:
                    contract_data[OffchainKeys.MAX_RATES_CAMEL.value] = max_rates
                    contract_data[MARKETPLACE_ADDRESS_KEY] = (
                        self.params.mech_marketplace_address
                    )
                    contract_callable = "get_offchain_deliver_data_with_cap"
                if nonce_mode == NONCE_MODE_EXPLICIT:
                    contract_data[OffchainKeys.NONCES.value] = details[
                        OffchainKeys.NONCES.value
                    ]
                    contract_data[OffchainKeys.DEADLINES.value] = details[
                        OffchainKeys.DEADLINES.value
                    ]
                    contract_callable = "get_offchain_deliver_data_with_nonces"

                self.context.logger.info(
                    f"Preparing deliver with signature data: {contract_data}"
                )
                deadline = self.next_simulation_deadline()
                if deadline is None:
                    self.defer_settlement(
                        group_request_ids,
                        SOURCE_OFFCHAIN,
                        mech_address,
                        "simulation budget for this round is spent",
                    )
                    counted_request_ids.update(group_request_ids)
                    continue

                simulated = yield from self._simulate_offchain_deliver(
                    mech_address, contract_callable, contract_data, deadline
                )
                if (
                    simulated is not None
                    and not simulated.ok
                    and not simulated.timed_out
                    and nonce_mode == NONCE_MODE_EXPLICIT
                ):
                    # Explicit nonces carry no order, so one bad request must
                    # not take the group down: keep what settles alone.
                    split = yield from self._settle_explicit_group_per_request(
                        mech_address,
                        contract_callable,
                        contract_data,
                        group_request_ids,
                    )
                    if split is None:
                        simulated = None
                    else:
                        kept, failed_ids = split
                        if failed_ids:
                            self.note_settlement_skipped(
                                failed_ids,
                                SOURCE_OFFCHAIN,
                                mech_address,
                                self.synchronized_data.period_count,
                            )
                            counted_request_ids.update(failed_ids)
                        group_request_ids = [
                            rid for rid in group_request_ids if rid not in failed_ids
                        ]
                        if not group_request_ids:
                            continue
                        if kept is not None:
                            simulated = kept
                if simulated is None:
                    # Simulation errors come back inconclusive, so an ERROR
                    # here is this group's own data; charge an attempt so
                    # the cap can drop a row that never encodes.
                    self.note_settlement_skipped(
                        group_request_ids,
                        SOURCE_OFFCHAIN,
                        mech_address,
                        self.synchronized_data.period_count,
                    )
                    counted_request_ids.update(group_request_ids)
                    # Every other off-chain task in this period's batch is
                    # abandoned (including groups already appended to
                    # ``tx_list``, since the caller discards it on None),
                    # except ids already counted above.
                    self.count_local_settlement(
                        SETTLEMENT_OUTCOME_CONTRACT_ERROR,
                        SOURCE_OFFCHAIN,
                        mech_address,
                        [
                            rid
                            for rid in extract_request_ids(offchain_done_tasks_list)
                            if rid not in counted_request_ids
                        ],
                    )
                    return None, []

                data_, simulation_ok = simulated.data, simulated.ok
                if simulated.timed_out:
                    self.defer_settlement(
                        group_request_ids,
                        SOURCE_OFFCHAIN,
                        mech_address,
                        "deliver simulation was inconclusive",
                    )
                    counted_request_ids.update(group_request_ids)
                    continue
                if not simulation_ok:
                    self.context.logger.info(
                        f"Simulation failed for offchain deliver of request_ids="
                        f"{group_request_ids}; skipping this period: {contract_data}"
                    )
                    self.note_settlement_skipped(
                        group_request_ids,
                        SOURCE_OFFCHAIN,
                        mech_address,
                        self.synchronized_data.period_count,
                    )
                    counted_request_ids.update(group_request_ids)
                    continue
                included_request_ids.extend(group_request_ids)
                included_charge[sender] = included_charge.get(sender, 0) + group_charge
                gas_left -= group_gas + len(group_request_ids) * per_request
                tx_list.append(
                    {
                        "to": mech_address,
                        "value": ZERO_ETHER_VALUE,
                        "data": data_,
                        "simulation_ok": simulation_ok,
                    }
                )

        return tx_list, included_request_ids

    def _simulate_offchain_deliver(
        self,
        mech_address: str,
        contract_callable: str,
        contract_data: Dict[str, Any],
        deadline_seconds: float = SIMULATION_RPC_DEADLINE_SECONDS,
    ) -> Generator[None, None, Optional[OffchainSimulation]]:
        """Encode and simulate one off-chain deliver call.

        :param mech_address: the mech contract the deliver goes through.
        :param contract_callable: the ``OlasMechContract`` wrapper to use.
        :param contract_data: the wrapper's keyword arguments.
        :param deadline_seconds: wall-clock bound for the simulation.
        :return: the calldata and the simulation verdict, or None on a
            contract error.
        :yield: AEA protocol messages.
        """
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=mech_address,
            contract_id=str(OlasMechContract.contract_id),
            contract_callable=contract_callable,
            **contract_data,
            deadline_seconds=deadline_seconds,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"{contract_callable} unsuccessful!: {contract_api_msg}"
            )
            return None
        body = contract_api_msg.state.body
        return OffchainSimulation(
            data=cast(bytes, body["data"]),
            ok=cast(bool, body["simulation_ok"]),
            timed_out=bool(body.get(SIMULATION_TIMED_OUT_KEY, False)),
        )

    def _get_offchain_requester_balance(
        self, mech_address: str, requester: str
    ) -> Generator[None, None, Optional[int]]:
        """Read a requester's balance in the tracker of the mech's payment type.

        :param mech_address: the mech whose payment type selects the tracker.
        :param requester: the requester address.
        :return: the balance in asset units, or None when any read fails.
        :yield: AEA protocol messages.
        """
        mech_type = yield from self._get_mech_payment_type(mech_address)
        if mech_type is None:
            return None
        tracker = yield from self._get_balance_tracker_address(mech_type)
        if tracker is None:
            return None
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=tracker,
            contract_id=str(BalanceTrackerContract.contract_id),
            contract_callable="get_requester_balance",
            requester=requester,
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_requester_balance unsuccessful!: {contract_api_msg}"
            )
            return None
        return cast(int, contract_api_msg.state.body["requester_balance"])

    def _settle_explicit_group_per_request(
        self,
        mech_address: str,
        contract_callable: str,
        contract_data: Dict[str, Any],
        request_ids: List[str],
    ) -> Generator[
        None, None, Optional[Tuple[Optional[OffchainSimulation], List[str]]]
    ]:
        """Simulate each request of a failed explicit group alone and rebuild it.

        A single simulation that is inconclusive, or a spent simulation budget,
        stops the split: the group comes back inconclusive with no failed ids,
        so it is deferred whole.

        :param mech_address: the mech contract the deliver goes through.
        :param contract_callable: the ``OlasMechContract`` wrapper to use.
        :param contract_data: the failed group's keyword arguments; its list
            arguments are positionally aligned.
        :param request_ids: the group's request ids, aligned with the lists.
        :return: ``(simulation of the rebuilt group, or None when nothing was
            removed or nothing is left; ids that fail alone)``; None on a
            contract error.
        :yield: AEA protocol messages.
        """
        n = len(contract_data[OffchainKeys.DELIVER_WITH_SIGNATURES.value])
        kept: List[int] = []
        failed_ids: List[str] = []
        for i in range(n):
            deadline = self.next_simulation_deadline()
            if deadline is None:
                return _INCONCLUSIVE_SIMULATION, []
            single = yield from self._simulate_offchain_deliver(
                mech_address,
                contract_callable,
                _slice_deliver_data(contract_data, [i]),
                deadline,
            )
            if single is None:
                return None
            if single.timed_out:
                return single, []
            if single.ok:
                kept.append(i)
            else:
                failed_ids.append(request_ids[i])
        if not kept:
            return None, failed_ids
        if len(kept) == n:
            return None, []
        deadline = self.next_simulation_deadline()
        if deadline is None:
            return _INCONCLUSIVE_SIMULATION, failed_ids
        rebuilt = yield from self._simulate_offchain_deliver(
            mech_address,
            contract_callable,
            _slice_deliver_data(contract_data, kept),
            deadline,
        )
        if rebuilt is None:
            return None
        return rebuilt, failed_ids

    def _get_is_nvm_mech(self, mech: str) -> Generator[None, None, Optional[bool]]:
        contract_api_msg = yield from self.get_contract_api_response(
            performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
            contract_address=mech,
            contract_id=str(OlasMechContract.contract_id),
            contract_callable="get_is_nvm_mech",
            chain_id=self.params.default_chain_id,
        )
        if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
            self.context.logger.warning(
                f"get_is_nvm_mech unsuccessful!: {contract_api_msg}"
            )
            return None

        is_nvm_mech = cast(bool, contract_api_msg.state.body["data"])
        return is_nvm_mech

    def _get_encoded_deliver_data(
        self, request_ids: List, datas: List, delivery_rates: List
    ) -> Generator[None, None, Tuple]:
        final_request_ids = []
        final_datas = []
        for request_id, data, delivery_rate in zip(request_ids, datas, delivery_rates):
            contract_api_msg = yield from self.get_contract_api_response(
                performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
                contract_address=self.params.mech_marketplace_address,
                contract_id=str(MechMarketplaceContract.contract_id),
                contract_callable="get_encoded_data_for_request",
                request_id=request_id,
                data=data,
                delivery_rate=delivery_rate,
                chain_id=self.params.default_chain_id,
            )
            if contract_api_msg.performative != ContractApiMessage.Performative.STATE:
                self.context.logger.warning(
                    f"get_encoded_data_for_request unsuccessful!: {contract_api_msg}"
                )
                return (None, None)

            encoded_data = cast(bytes, contract_api_msg.state.body["data"])
            final_request_ids.append(request_id)
            final_datas.append(encoded_data)

        return final_request_ids, final_datas

    def _get_marketplace_tasks_deliver_data(
        self,
        marketplace_done_tasks: List[Dict[str, Any]],
        capacity: Optional[int] = None,
    ) -> Generator[None, None, Tuple[Optional[List[Dict[str, Any]]], List[str]]]:
        """Build the on-chain marketplace deliver txs, one per mech.

        Mechs are taken in order while their requests fit ``capacity``; the
        rest are held for a later period, not counted as failed attempts.

        :param marketplace_done_tasks: on-chain marketplace done tasks.
        :param capacity: the most requests the txs may deliver; None for the
            whole settlement capacity.
        :return: ``(tx_list, included_request_ids)``; same contract as
            :meth:`_get_offchain_tasks_deliver_data`.
        :yield: AEA protocol messages while simulating each mech's deliver.
        """
        tx_list = []
        included_request_ids: List[str] = []
        counted_request_ids: Set[str] = set()
        if len(marketplace_done_tasks) > 0:
            self.context.logger.info(
                f"{len(marketplace_done_tasks)} Marketplace Tasks Found. Preparing deliver onchain tx(s)"
            )

            marketplace_deliver_by_mech: Dict[str, Dict] = defaultdict(
                lambda: {
                    MarketplaceKeys.REQUEST_IDS.value: [],
                    MarketplaceKeys.DATAS.value: [],
                    MarketplaceKeys.DELIVERY_RATES.value: [],
                    REQUEST_IDS_KEY: [],
                }
            )

            def _num_to_bytes(value: int) -> bytes:
                num_in_bytes = value.to_bytes(32, byteorder="big")
                return num_in_bytes

            for data in marketplace_done_tasks:
                mech = data[MECH_ADDRESS]
                marketplace_deliver_by_mech[mech][REQUEST_IDS_KEY].append(
                    str(data["request_id"])
                )
                marketplace_deliver_by_mech[mech][
                    MarketplaceKeys.REQUEST_IDS.value
                ].append(_num_to_bytes(data[MarketplaceData.REQUEST_ID.value]))
                marketplace_deliver_by_mech[mech][MarketplaceKeys.DATAS.value].append(
                    bytes.fromhex(data[MarketplaceData.TASK_RESULT.value])
                )
                # A task without a tool floor delivers at the mech's max
                # delivery rate: an NVM mech lists every served tool in
                # tools_to_pricing or none, and an invalid response for an
                # unavailable tool has no floor either.
                marketplace_deliver_by_mech[mech][
                    MarketplaceKeys.DELIVERY_RATES.value
                ].append(
                    data.get(
                        MarketplaceData.DYNAMIC_TOOL_COST.value,
                        self.params.mech_max_delivery_rate,
                    )
                )

            remaining = (
                self._settlement_request_capacity() if capacity is None else capacity
            )
            for mech, details in marketplace_deliver_by_mech.items():
                self.context.logger.info(f"Preparing deliver data for mech: {mech}")
                if len(details[REQUEST_IDS_KEY]) > remaining:
                    self.context.logger.info(
                        f"Requests {details[REQUEST_IDS_KEY][max(remaining, 0):]} "
                        f"for {mech} held for the next period: the settlement tx "
                        "is full."
                    )
                    if remaining <= 0:
                        continue
                    details = _first_of_group(details, remaining)

                request_ids = details[MarketplaceKeys.REQUEST_IDS.value]
                deliver_datas = details[MarketplaceKeys.DATAS.value]
                delivery_rates = details[MarketplaceKeys.DELIVERY_RATES.value]

                # check if mech is nvm mech or not
                # if yes, encode delivery rate and deliver data
                is_nvm_mech = yield from self._get_is_nvm_mech(mech)

                if is_nvm_mech:
                    self.context.logger.info(
                        "NVM Mech Deliver detected. Encoding deliver datas"
                    )
                    (
                        final_request_ids,
                        final_datas,
                    ) = yield from self._get_encoded_deliver_data(
                        request_ids, deliver_datas, delivery_rates
                    )
                    if final_request_ids and final_datas:
                        request_ids = final_request_ids
                        deliver_datas = final_datas

                contract_data = {
                    SENDER: self.synchronized_data.safe_contract_address,
                    MarketplaceKeys.REQUEST_IDS.value: request_ids,
                    MarketplaceKeys.DATAS.value: deliver_datas,
                }
                self.context.logger.info(
                    f"Preparing marketplace deliver with data: {contract_data}"
                )
                group_request_ids = details[REQUEST_IDS_KEY]
                deadline = self.next_simulation_deadline()
                if deadline is None:
                    self.defer_settlement(
                        group_request_ids,
                        SOURCE_ONCHAIN,
                        mech,
                        "simulation budget for this round is spent",
                    )
                    counted_request_ids.update(group_request_ids)
                    continue

                contract_api_msg = yield from self.get_contract_api_response(
                    performative=ContractApiMessage.Performative.GET_STATE,  # type: ignore
                    contract_address=mech,
                    contract_id=str(OlasMechContract.contract_id),
                    contract_callable="get_marketplace_deliver_data",
                    **contract_data,
                    deadline_seconds=deadline,
                    chain_id=self.params.default_chain_id,
                )
                if (
                    contract_api_msg.performative
                    != ContractApiMessage.Performative.STATE
                ):
                    self.context.logger.warning(
                        f"get_marketplace_deliver_data unsuccessful!: {contract_api_msg}"
                    )
                    self.note_settlement_skipped(
                        group_request_ids,
                        SOURCE_ONCHAIN,
                        mech,
                        self.synchronized_data.period_count,
                    )
                    counted_request_ids.update(group_request_ids)
                    for (
                        failed_mech,
                        failed_details,
                    ) in marketplace_deliver_by_mech.items():
                        self.count_local_settlement(
                            SETTLEMENT_OUTCOME_CONTRACT_ERROR,
                            SOURCE_ONCHAIN,
                            failed_mech,
                            [
                                rid
                                for rid in failed_details[REQUEST_IDS_KEY]
                                if rid not in counted_request_ids
                            ],
                        )
                    return None, []

                data_ = cast(bytes, contract_api_msg.state.body["data"])
                simulation_ok = cast(bool, contract_api_msg.state.body["simulation_ok"])
                if contract_api_msg.state.body.get(SIMULATION_TIMED_OUT_KEY, False):
                    self.defer_settlement(
                        group_request_ids,
                        SOURCE_ONCHAIN,
                        mech,
                        "deliver simulation was inconclusive",
                    )
                    counted_request_ids.update(group_request_ids)
                    continue
                if not simulation_ok:
                    self.context.logger.info(
                        f"Simulation failed for onchain deliver of request_ids="
                        f"{group_request_ids}; skipping this period: {contract_data}"
                    )
                    self.note_settlement_skipped(
                        group_request_ids,
                        SOURCE_ONCHAIN,
                        mech,
                        self.synchronized_data.period_count,
                    )
                    counted_request_ids.update(group_request_ids)
                    continue
                included_request_ids.extend(group_request_ids)
                remaining -= len(group_request_ids)
                tx_list.append(
                    {
                        "to": mech,
                        "value": ZERO_ETHER_VALUE,
                        "data": data_,
                        "simulation_ok": simulation_ok,
                    }
                )

        return tx_list, included_request_ids


class PostTxSettlementBehaviour(TaskExecutionBaseBehaviour):
    """Runs once on-chain settlement of the round's tx confirms.

    Iterates ``synchronized_data.done_tasks`` for the just-settled cycle
    and, for each entry, looks up its ``predict_api_event`` in
    agent-local ``shared_state[PREDICT_API_EVENTS]`` (keyed by
    ``str(request_id)``, populated on the offchain path inside
    :py:meth:`task_execution.behaviours._build_predict_api_event`).
    Each cache entry is a ``{event, written_at}`` wrapper so the TTL
    sweep on write in
    :py:meth:`task_execution.behaviours.TaskExecutionBehaviour._finalize_done_task`
    can drop stale entries. Only the agent that executed a task locally
    has its event; other agents skip and rely on the executor to POST.
    The predict-api server is idempotent on ``request_id``, so a single
    POST per task is sufficient — each agent posts only the subset it
    executed, under its own EOA signature; the per-EOA rate limiter on
    the server keeps the co-owners in separate budgets.

    The behaviour is fail-soft by construction. A predict-api outage / 5xx
    / network drop does NOT stop the FSM — the settlement already landed
    on-chain, the analytics row just arrives later. For Phase 1 dark
    rollout, failures are logged and dropped; the replay buffer (kv_store
    backed, scheduled drainer) stacks on top of the open mech#455 PR and
    lands in a follow-up. ``use_offchain=False`` short-circuits
    the whole behaviour to a fixed "done" payload.
    """

    matching_round: Type[AbstractRound] = PostTxSettlementRound

    def async_act(self) -> Generator:
        """Release settled caps, count settled deliveries, POST the events, then advance."""
        with self.context.benchmark_tool.measure(self.behaviour_id).local():
            release_signed_caps(
                self.context.shared_state,
                self.synchronized_data.tx_included_request_ids,
            )
            self.count_settled_from_synced_data()
            yield from self._do_predict_api_write_best_effort()
            payload = PostTxSettlementPayload(
                sender=self.context.agent_address, content="done"
            )

        with self.context.benchmark_tool.measure(self.behaviour_id).consensus():
            yield from self.send_a2a_transaction(payload)
            yield from self.wait_until_round_end()
            self.set_done()

    def count_settled_from_synced_data(self) -> None:
        """Count ``settled`` for the tasks this agent executed in the confirmed tx.

        Reads the synced ``done_tasks`` and ``tx_included_request_ids`` rather
        than the local ``shared_state[DONE_TASKS]``: the local queue is
        in-memory and empties on a process restart, whereas the synced copy
        carries ``task_executor_address`` for the rest of the period. Each
        task is still counted exactly once fleet-wide, by its executor, and
        once per confirmed tx hash on that agent.
        """
        included = set(self.synchronized_data.tx_included_request_ids)
        if not included:
            return
        # The round self-loops on NO_MAJORITY / timeout and re-runs this
        # behaviour; the confirmed tx hash is stable across those re-entries.
        tx_hash = self.synchronized_data.final_tx_hash
        if self.context.shared_state.get(SETTLED_COUNTED_TX_KEY) == tx_hash:
            return
        self.context.shared_state[SETTLED_COUNTED_TX_KEY] = tx_hash
        me = self.context.agent_address
        for task in self.synchronized_data.done_tasks:
            if str(task.get("request_id")) not in included:
                continue
            if task.get("task_executor_address") != me:
                continue
            source: Source = (
                SOURCE_OFFCHAIN if task.get(IS_OFFCHAIN) else SOURCE_ONCHAIN
            )
            self.count_settlement(
                SETTLEMENT_OUTCOME_SETTLED,
                source,
                str(task.get(MECH_ADDRESS) or self.metrics_mech_label()),
            )
            if task.get(IS_OFFCHAIN):
                # Stamp the settlement on the durable preimage record now,
                # in the round that confirmed the tx, so a restart before
                # the next period's prune cannot replay this deliver. Only
                # this agent's off-chain rows exist in this agent's store.
                preimage_buffer.record_stamp(
                    self.context.shared_state,
                    str(task.get("request_id")),
                    settled_tx_hash=tx_hash,
                    settled_tx_at=_settled_at_for(self.context.shared_state, tx_hash),
                )

    # Note on the two ``mech_events_chain_id`` params: task_execution's
    # copy powers delivered events; task_submission_abci's copy powers
    # sweep events. A drift is visible in the sweep batch's chain_id=0
    # short-circuit (WARNING log inside ``_post_predict_api_batch``) and
    # does not affect delivered under the split-batch design. An earlier
    # revision of this file also tried a cross-skill consistency check
    # here via ``self.context.skills.task_execution.models.params``, but
    # AEA's SkillContext does not expose sibling skills that way, so the
    # check crashed PostTxSettlement on every round. Dropped in favour
    # of the per-batch short-circuit log.

    def _do_predict_api_write_best_effort(self) -> Generator:
        """Best-effort predict-api write. Never raises; logs failure paths.

        Three short-circuit returns before any work:

            1. The feature flag is off (the default during Phase 1).
            2. The skill has no predict-api URL configured.
            3. No local ``shared_state[PREDICT_API_EVENTS]`` entries
               match the round's ``done_tasks`` (this agent didn't
               execute any of them; other agents will POST their own)
               and the pending-task sweep produced no request-only
               events (a truly quiet round).

        :yield: AEA protocol messages (signing dialogue, HTTP request) via
            the underlying generator-based helpers; this method does not
            ``return`` anything.
        """
        if not self.params.use_offchain:
            # Divergence safety net: the ingress side wrote events into
            # local shared_state but the egress side has the flag off.
            if self.context.shared_state.get(PREDICT_API_EVENTS):
                self.context.logger.warning(
                    "predict_api_event entries present in shared_state but "
                    "task_submission_abci.use_offchain is False — the "
                    "ingress-side (task_execution) and egress-side "
                    "(task_submission_abci) use_offchain flags are "
                    "diverging. Dropping the batch. Align both skill "
                    "configs to eliminate the ingress work."
                )
            return
        predict_api_url = getattr(self.params, "predict_api_events_url", "") or ""
        if not predict_api_url:
            self.context.logger.debug(
                "use_offchain set but predict_api_events_url empty; "
                "skipping post-tx predict-api write."
            )
            return

        delivered_events = self._extract_offchain_events()
        # On-chain pending-task sweep: request-only events for tasks that
        # have sat in the queue past the operator's max age.
        # ``_sweep_pending_undelivered`` returns the swept ``request_id``s
        # alongside the events but does NOT mutate the pending queue: any
        # guard-skip or POST failure below would otherwise drop the tasks
        # with no re-queue and no written row. The queue is only mutated
        # once the predict-api POST has confirmed a 2xx (or a terminal 4xx —
        # see ``_post_predict_api_batch`` for the poison-drop rationale).
        request_only_events, swept_request_ids = self._sweep_pending_undelivered()
        delivered_request_ids = {
            rid
            for rid in (_event_request_id(e) for e in delivered_events)
            if rid is not None
        }
        # Only off-chain requests have a row in this agent's preimage store.
        # The delivered batch also carries on-chain marketplace deliveries.
        offchain_request_ids = {
            str(task.get("request_id"))
            for task in self.synchronized_data.done_tasks
            if isinstance(task, dict) and task.get(IS_OFFCHAIN)
        }
        replay_events = self._replay_events_from_preimage(delivered_request_ids)
        self.context.shared_state.pop(PREDICT_API_ROUND_SERVER_OK, None)
        if not delivered_events and not request_only_events and not replay_events:
            self.context.logger.debug(
                "No local predict_api_event entries in "
                "shared_state[PREDICT_API_EVENTS] matched this round's "
                "done_tasks (executed by other agents or absent), no "
                "swept pending tasks and no drainer replay rows; post-tx "
                "predict-api write is a no-op for this round."
            )
            return

        # The signed typed-data carries the on-chain MECH CONTRACT address
        # (the ``OlasMech`` deployed via ``MechFactory`` and known to
        # ``MechMarketplace.checkMech``), not the Safe / operator multisig.
        # The server resolves the multisig via ``checkMech(mech_address)``
        # and uses it for the ``Safe.getOwners`` lookup. Signing the Safe
        # would make the server-side ``checkMech`` revert (its lookup
        # keys on the mech contract).
        #
        # Read from ``params.agent_mech_contract_address`` which is the
        # default mech contract this service operates against — same
        # field used elsewhere in the skill for on-chain interactions.
        mech_address = getattr(self.params, "agent_mech_contract_address", "") or ""
        if not mech_address:
            self.context.logger.warning(
                "No agent_mech_contract_address available; skipping predict-api write."
            )
            return

        verifying_contract = getattr(self.params, "mech_marketplace_address", "") or ""
        if not verifying_contract:
            self.context.logger.warning(
                "No mech_marketplace_address on params; skipping predict-api write."
            )
            return

        # Delivered and sweep events are posted as TWO INDEPENDENT batches
        # rather than merged into one. A permanently-rejected sweep event
        # would otherwise kill the whole atomic batch (server 4xx or a
        # digest/JSON-build failure on requester-influenced content) and
        # take real delivered events down with it. Because delivered
        # events are NOT retried across rounds (they come from this
        # round's ``synchronized_data.done_tasks``), those already-settled
        # deliveries would be silently and permanently lost, and every
        # round the same poison sweep task would repeat the drain. Two
        # batches isolate the failure modes: a bad sweep can never cost
        # us a real delivered row.
        if delivered_events:
            # Stamp the settlement tx hash on every delivered event
            # before signing. This runs post-tx-settlement (the
            # transaction-submission behaviour has already resolved
            # ``synchronized_data.final_tx_hash``), so all events in
            # this round share the same settlement tx by
            # construction. For batched off-chain settlement one tx
            # covers every request_id in the batch — consumers must
            # not dedup by tx hash alone. Predict-api / mech-analytics
            # tolerate ``None`` on either side, so if the FSM slot is
            # unexpectedly unset we ship the batch anyway and let the
            # backfill fill the gap rather than dropping settled
            # deliveries.
            #
            # ``final_tx_hash`` is a property whose backing DB access
            # raises ``ValueError`` when the key is absent (see
            # ``rounds.py::SynchronizedData.final_tx_hash``). On a cold
            # entry into PostTxSettlementRound (first boot, no prior
            # settlement in this period) that raise would escape this
            # method — which the docstring at the top of
            # ``_do_predict_api_write_best_effort`` promises never to
            # do — and wedge the FSM in a re-entering loop. Narrowly
            # catch ``ValueError`` (documented behaviour) at ``debug``
            # so a broader FSM regression (``AttributeError`` from a
            # property-chain refactor, ``TypeError`` from a corrupted
            # DB) bubbles up as a real error rather than getting
            # silently reported as "no settlement tx hash resolved".
            try:
                final_tx_hash = self.synchronized_data.final_tx_hash
            except ValueError as exc:
                self.context.logger.debug(
                    "final_tx_hash unavailable: %s",
                    exc,
                )
                final_tx_hash = None
            # No stale-hash guard: every edge into ``PostTxSettlementRound``
            # comes from a settlement-confirmed round, and predict-api's
            # UPSERT is one-directional idempotent (``EXCLUDED.delivery_tx_hash
            # IS NOT NULL AND stored delivery_tx_hash IS NULL``) so a
            # re-POST with the same hash can never clobber. A cross-period
            # "stale hash" isn't reachable on the FSM graph and the
            # in-memory-only marker that used to guard it was empty
            # right after the restart it claimed to protect (see the
            # PR#481 review thread for the full trace).
            if final_tx_hash is None:
                self.context.logger.info(
                    "predict-api write: no settlement tx hash resolved "
                    "for this batch; delivery_tx_hash left NULL, "
                    "backfill will fill later."
                )
            elif not final_tx_hash:
                # Guard on ``is not None`` upstream and truthiness here
                # so an empty string (never a valid tx hash) surfaces as
                # a warning rather than being silently indistinguishable
                # from "unset" or landing on the wire.
                self.context.logger.warning(
                    "predict-api write: final_tx_hash resolved to %r "
                    "(non-None, falsy); skipping enrichment. "
                    "Investigate upstream FSM.",
                    final_tx_hash,
                )
            else:
                shared_state = self.context.shared_state
                settled_at = _settled_at_for(shared_state, final_tx_hash)
                records = shared_state.get(preimage_buffer.PREIMAGE_RECORDS, {})
                for event in delivered_events:
                    response = event.get("response")
                    if isinstance(response, dict):
                        response["delivery_tx_hash"] = final_tx_hash
                        # An off-chain row's record holds the time its replay
                        # will carry; live and replayed posts send the same.
                        record = records.get(_event_request_id(event) or "", {})
                        response["settled_at"] = (
                            record.get(preimage_buffer.FIELD_SETTLED_TX_AT)
                            or settled_at
                        )
                    else:
                        # Non-dict ``response`` is a shape bug upstream:
                        # ``_build_predict_api_event`` always emits a
                        # dict, but the batch is composed from
                        # ``synchronized_data.done_tasks`` which was
                        # serialised across an FSM boundary. Log so the
                        # bad event is visible; don't skip the batch —
                        # the mech-side loss is a NULL delivery_tx_hash
                        # on that one row, which the backfill fills.
                        self.context.logger.warning(
                            "predict-api write: event dropped from "
                            "tx-hash enrichment: response is %r (not a "
                            "dict); shipping event unstamped.",
                            type(response).__name__,
                        )
            yield from self._post_predict_api_batch(
                events=delivered_events,
                mech_address=mech_address,
                verifying_contract=verifying_contract,
                predict_api_url=predict_api_url,
                batch_label=BATCH_LABEL_DELIVERED,
                swept_request_ids=None,  # delivered has no queue-side state
                stampable_request_ids=offchain_request_ids,
            )
        if replay_events:
            # Rows settled before a restart and never posted; isolated like
            # the other two batches.
            yield from self._post_predict_api_batch(
                events=replay_events,
                mech_address=mech_address,
                verifying_contract=verifying_contract,
                predict_api_url=predict_api_url,
                batch_label=BATCH_LABEL_REPLAY,
                swept_request_ids=None,
                stampable_request_ids={
                    rid
                    for rid in (_event_request_id(e) for e in replay_events)
                    if rid is not None
                },
            )
        if request_only_events:
            yield from self._post_predict_api_batch(
                events=request_only_events,
                mech_address=mech_address,
                verifying_contract=verifying_contract,
                predict_api_url=predict_api_url,
                batch_label=BATCH_LABEL_SWEEP,
                swept_request_ids=swept_request_ids,
            )

    def _post_predict_api_batch(  # noqa: C901
        self,
        events: List[Dict[str, Any]],
        mech_address: str,
        verifying_contract: str,
        predict_api_url: str,
        batch_label: str,
        swept_request_ids: Optional[List[str]],
        stampable_request_ids: Optional[Set[str]] = None,
    ) -> Generator:
        """Hash, sign, and POST one predict-api batch. Post-write side effects vary by outcome.

        Called separately for the delivered-events batch and the
        sweep-events batch so a poison sweep event can't take real
        delivered rows down with it.

        Post-batch side effects, when ``swept_request_ids`` is not None
        (i.e. this is a sweep batch):

          * On 2xx — the server accepted the batch and wrote every row;
            drop the swept tasks from ``PENDING_TASKS``.
          * On terminal 4xx (or a 3xx / signer-not-owner / allowlist miss)
            — the server will keep rejecting these events on every retry.
            Drop the swept tasks anyway to avoid a livelock where the
            same poison event is re-swept + re-POSTed every settlement
            round, spamming warnings and growing ``PENDING_TASKS``
            unbounded. The undelivered signal is lost, but that beats a
            self-reinforcing drain.
          * On retryable 5xx / network / pre-sign failure — leave the
            swept tasks on the queue so the next FSM cycle re-attempts.

        For the delivered batch (``swept_request_ids is None``): the events
        come from this round's ``synchronized_data.done_tasks`` and there is
        no queue-side state to reconcile. We log the outcome and return.

        :param events: the ordered event dicts for THIS batch (delivered
            only, or sweep only — never mixed).
        :param mech_address: on-chain mech contract for the signed typed-data.
        :param verifying_contract: marketplace contract for the EIP-712 domain.
        :param predict_api_url: server endpoint (``POST /mech/events``).
        :param batch_label: ``"delivered"`` or ``"sweep"``, used in log lines.
        :param swept_request_ids: request-ids to drop from ``PENDING_TASKS``
            on outcome-appropriate paths. ``None`` for the delivered batch.
        :param stampable_request_ids: the ids in this batch that have a
            preimage row in this agent's store, and so can carry a
            ``posted_at`` stamp. The delivered batch also carries on-chain
            marketplace deliveries, which have no row.
        :yield: AEA protocol messages (signing dialogue, HTTP request).
        """
        # The EIP-712 domain.chainId binds the signature to one chain. Read
        # it from the first event's ``request.chain_id`` — every event in
        # the batch was built by either ``task_execution._build_predict_api_event``
        # (delivered) or ``self._build_request_only_event`` (sweep) against
        # the corresponding skill's ``mech_events_chain_id`` param. The
        # value-by-construction check below rejects a heterogeneous batch
        # defensively; the ``mech_events_chain_id`` param NOW lives on
        # BOTH task_execution.Params and task_submission_abci.Params, so
        # an operator that sets one but forgets the other produces a
        # chain-id split between the two batches (delivered would carry
        # the real chain id, sweep would carry 0 and short-circuit at
        # the ``chain_id == 0`` guard below with a clear log). See the
        # class-level comment on the two-params trade-off.
        chain_id = int(events[0].get("request", {}).get("chain_id", 0) or 0)
        if any(
            int(e.get("request", {}).get("chain_id", 0) or 0) != chain_id
            for e in events
        ):
            self.context.logger.warning(
                "predict-api %s batch contains events from multiple chains; "
                "skipping. A single Safe should only ever build events for "
                "one chain — check the mech_events_chain_id param on both "
                "task_execution and task_submission_abci.",
                batch_label,
            )
            return
        # Short-circuit before the signing round-trip when the chain id is
        # unconfigured: chain_id=0 lands in no marketplace allowlist on the
        # server, so the batch is guaranteed to be rejected. Bail with a
        # clear log instead of spending a signing dialogue + HTTP POST.
        # This is a config-driven fail; sweep tasks stay on the queue so
        # a subsequent config fix picks them up.
        if chain_id == 0:
            self.context.logger.warning(
                "mech_events_chain_id is 0 (unconfigured) for the %s "
                "batch; skipping predict-api write. If this is the sweep "
                "batch, the task_submission_abci copy of the param is the "
                "usual culprit — task_execution's copy fills the delivered "
                "batch's chain id independently.",
                batch_label,
            )
            return

        try:
            batch_hash_hex = compute_batch_hash(events)
            typed_data = build_typed_data(
                mech_address=mech_address,
                chain_id=chain_id,
                verifying_contract=verifying_contract,
                batch_hash_hex=batch_hash_hex,
            )
            # EIP-712 digest: build the standard 32-byte digest
            # (``keccak(0x19 || 0x01 || domainSep || hashStruct)``) via the
            # shared helper, then raw-sign it via ``is_deprecated_mode=True``
            # so the AEA signer hashes the bytes without the EIP-191
            # personal-sign prefix. Signing just ``signable.body`` (the
            # message hashStruct alone) would omit the domain separator and
            # produce a signature the server's standard ``ecrecover``
            # recovers to a different address; the helper exists to keep
            # this exact bytes contract testable.
            digest = compute_eip712_digest(typed_data)
        except Exception as exc:
            # Catch broadly: ``compute_batch_hash`` / ``build_typed_data`` /
            # ``compute_eip712_digest`` all depend on event content that's
            # ultimately requester-influenced (``raw_content``, ``params``,
            # response body), and any of them can raise ``ValueError`` /
            # ``KeyError`` / ``TypeError`` on a malformed payload. The
            # round is designed fail-soft (settlement already confirmed),
            # so any pre-signing crash drops the batch with a log. Sweep
            # tasks stay on the queue (retryable — a subsequent FSM cycle
            # may see clean content).
            self.context.logger.warning(
                "predict-api %s EIP-712 digest build failed; dropping batch: %s",
                batch_label,
                exc,
            )
            mech_predict_api_events_total.labels(
                batch_label=batch_label, outcome="pre_flight_failed"
            ).inc()
            return
        try:
            signature_hex = yield from self.get_signature(
                digest, is_deprecated_mode=True
            )
        except Exception as exc:
            self.context.logger.warning(
                "predict-api %s EIP-712 signing failed; dropping batch this round: %s",
                batch_label,
                exc,
            )
            mech_predict_api_events_total.labels(
                batch_label=batch_label, outcome="pre_flight_failed"
            ).inc()
            return

        try:
            body = json.dumps(
                {
                    "typed_data": typed_data,
                    "signature": signature_hex,
                    "events": events,
                }
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            # ``events`` carries requester-influenced content; a non-JSON-
            # serialisable value (leaked ``bytes``, ``float('inf')``, etc.)
            # would otherwise escape ``async_act`` as a crash. Leave sweep
            # tasks on the queue: silent eviction of the whole swept set
            # over one poison event is strictly worse than the visible
            # loop (see the class-level note on the queue-eviction
            # trade-off). The next FSM cycle may see clean content, and
            # ``PENDING_TASKS`` is task_execution's live work queue —
            # analytics-side ergonomics should not delete rows that
            # still need to run.
            self.context.logger.warning(
                "predict-api %s batch JSON serialisation failed; dropping this "
                "round (sweep tasks stay on the queue for retry): %s",
                batch_label,
                exc,
            )
            mech_predict_api_events_total.labels(
                batch_label=batch_label, outcome="pre_flight_failed"
            ).inc()
            return

        # Build the request with an explicit short timeout. ``get_http_response``
        # doesn't surface a timeout kwarg, so go one level lower: a slow or
        # hung predict-api endpoint must not pin this behaviour until the
        # round timeout fires; the analytics write is best-effort and a
        # missed batch is recoverable, but a stuck round is not.
        http_message, http_dialogue = self._build_http_request_message(
            method="POST",
            url=predict_api_url,
            content=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            response = yield from self._do_request(
                http_message,
                http_dialogue,
                timeout=float(
                    getattr(self.params, "predict_api_events_timeout_seconds", 5.0)
                ),
            )
        except Exception as exc:
            # Network-level failures are retryable — the server may come
            # back, so leave sweep tasks on the queue for the next cycle.
            self.context.logger.warning(
                "predict-api %s POST raised; dropping batch this round "
                "(follow-up PR adds kv_store replay buffer): %s",
                batch_label,
                exc,
            )
            mech_predict_api_events_total.labels(
                batch_label=batch_label, outcome="network_error"
            ).inc()
            return

        status = getattr(response, "status_code", None)
        if status is not None and 200 <= status < 300:
            self.context.logger.info(
                "predict-api %s batch POST OK (status=%s batch_size=%d signer-eoa=%s)",
                batch_label,
                status,
                len(events),
                self.context.agent_address,
            )
            mech_predict_api_events_total.labels(
                batch_label=batch_label, outcome="ok"
            ).inc()
            self.context.shared_state[PREDICT_API_ROUND_SERVER_OK] = True
            if batch_label == BATCH_LABEL_REPLAY:
                self.context.shared_state.pop(PREDICT_API_REPLAY_SHRINK, None)
            if batch_label in (BATCH_LABEL_DELIVERED, BATCH_LABEL_REPLAY):
                # Stamp the predict-api row on each durable preimage record
                # (no-op unless retention is on) so the sweeper can retire
                # the row and the drainer never re-POSTs it.
                posted_at = int(time.time())
                stampable = stampable_request_ids or set()
                for event in events:
                    request_id = _event_request_id(event)
                    if request_id is not None and request_id in stampable:
                        preimage_buffer.record_stamp(
                            self.context.shared_state,
                            request_id,
                            posted_at=posted_at,
                        )
            if swept_request_ids:
                # Server confirmed the batch; drop the swept undelivered
                # tasks from the pending queue now. Deferring to a
                # confirmed 2xx (rather than mutating inside
                # ``_sweep_pending_undelivered``) ensures every early-
                # return path above leaves the sweep at-least-once.
                #
                # 2xx is the ONLY path that mutates ``PENDING_TASKS``.
                # Non-2xx (including 4xx) leaves the queue alone — see
                # the block below for the trade-off rationale.
                #
                # Advisory: this drops the WHOLE swept set on any 2xx.
                # If the server ever adopts a partial-upsert semantic
                # (returns 200 but rejects a subset), we would need to
                # parse a per-event ack out of ``response.body`` and only
                # drop confirmed ids. Today the server writes all-or-
                # nothing per batch, so this is exact.
                self._drop_swept_from_pending(swept_request_ids)
            return

        # Non-2xx: NEVER mutate ``PENDING_TASKS``. An earlier revision
        # narrowed "terminal" to 4xx / 3xx and dropped swept tasks on that
        # path to break a livelock in which the same poison sweep event
        # re-POSTed every settlement round. That was strictly worse than
        # the loop:
        #
        # * ``PENDING_TASKS`` is task_execution's LIVE WORK QUEUE (same
        #   shared_state key; the executor pops from the same list).
        #   Evicting entries removes work the executor would run.
        # * Because ``_handle_get_undelivered_reqs`` advances ``from_block``
        #   past those requests, they're never re-scanned — the eviction
        #   is silent and irreversible.
        # * ``mech_events_sweep_max_age_seconds`` is a LOCAL proxy for the
        #   contract's ``responseTimeout``; a mis-set value below the
        #   real timeout would evict tasks the mech could still legally
        #   deliver, discarding paid work.
        # * The 4xx causes we care about — allowlist miss (401/403),
        #   429 rate-limit, ``BATCH_HASH_MISMATCH`` — are SYSTEMIC, so
        #   the drop policy would evict every sweep task every round for
        #   the whole rollout window, not just individual poison rows.
        #
        # A visible livelock is better than a silent, irreversible drain.
        # Sweep tasks stay on the queue on every non-2xx path; a genuine
        # per-event terminal rejection (e.g. server 422 on a subset) is
        # left as future work (needs a per-event ack from the server).
        self.context.logger.warning(
            "predict-api %s POST returned non-success (status=%s); dropping "
            "this round, sweep tasks stay on the queue for retry. "
            "batch_size=%d signer-eoa=%s body_preview=%s",
            batch_label,
            status,
            len(events),
            self.context.agent_address,
            response.body[:512] if hasattr(response, "body") else "?",
        )
        mech_predict_api_events_total.labels(
            batch_label=batch_label, outcome="http_error"
        ).inc()
        if (
            batch_label == BATCH_LABEL_REPLAY
            and status in PREDICT_API_ROW_REJECTION_STATUSES
        ):
            self._isolate_rejected_replay(events, status)

    def _isolate_rejected_replay(
        self, events: List[Dict[str, Any]], status: int
    ) -> None:
        """Keep one rejected replay row from blocking every newer one.

        The server writes a batch all-or-nothing, so a 4xx does not say
        which event it refused. Shrink the next replay batch to one event;
        once a single-event batch is refused, that row is the culprit and is
        marked abandoned so it retires on the normal window.

        Both steps need another POST in the same round to have returned 2xx.
        A server-wide rejection answers every batch the same way, so without
        that evidence no row can be blamed and the batch is left to retry at
        full size.

        :param events: the rejected batch.
        :param status: the HTTP status the server returned.
        """
        shared_state = self.context.shared_state
        if not shared_state.get(PREDICT_API_ROUND_SERVER_OK):
            self.context.logger.info(
                "predict-api refused the replay batch (status=%s) and no "
                "other POST succeeded this round; treating it as a "
                "server-side problem and retrying in full next round.",
                status,
            )
            return
        if len(events) > 1:
            shared_state[PREDICT_API_REPLAY_SHRINK] = True
            return
        request_id = _event_request_id(events[0]) if events else None
        if request_id is None:
            return
        self.context.logger.warning(
            "predict-api rejected the replay of request_id=%s on its own "
            "(status=%s); marking the row abandoned so it stops blocking "
            "newer replays.",
            request_id,
            status,
        )
        preimage_buffer.record_stamp(
            shared_state, request_id, abandoned_at=int(time.time())
        )

    def _replay_events_from_preimage(
        self, exclude_request_ids: Set[str]
    ) -> List[Dict[str, Any]]:
        """Return the drainer's settled-but-unposted events, tx hash stamped.

        A row this round is already delivering is excluded: its settlement
        stamp lands before the delivered POST, so it would otherwise qualify
        as settled-but-unposted and be sent twice. Rows left over from an
        earlier round stay eligible, which is what retries a delivered batch
        that failed then.

        :param exclude_request_ids: request ids the delivered batch is sending.
        :return: an ordered list of ``MechEvent``-shaped dicts.
        """
        events: List[Dict[str, Any]] = []
        limit = (
            1
            if self.context.shared_state.get(PREDICT_API_REPLAY_SHRINK)
            else self.params.predict_api_replay_batch_size
        )
        for request_id, event, tx_hash in preimage_buffer.replayable_events(
            self.context.shared_state,
            limit=limit,
        ):
            if request_id in exclude_request_ids:
                continue
            replayed = deepcopy(event)
            response = replayed.get("response")
            if isinstance(response, dict):
                response["delivery_tx_hash"] = tx_hash
                record = self.context.shared_state.get(
                    preimage_buffer.PREIMAGE_RECORDS, {}
                ).get(request_id, {})
                response["settled_at"] = record.get(preimage_buffer.FIELD_SETTLED_TX_AT)
            events.append(replayed)
        if events:
            self.context.logger.info(
                "predict-api replay: %d settled-but-unposted event(s) "
                "recovered from the preimage store.",
                len(events),
            )
        return events

    def _extract_offchain_events(self) -> List[Dict[str, Any]]:
        """Return every locally-cached ``predict_api_event`` for the round's settled tasks.

        Only tasks whose deliver was actually included in this period's
        multisend (``synchronized_data.tx_included_request_ids``) are
        reported: a task skipped at tx-prep because its simulation failed
        is still in ``done_tasks`` but was not delivered under this tx hash.

        :return: an ordered list of ``MechEvent``-shaped dicts.
        """
        done_tasks = cast(List[Dict[str, Any]], self.synchronized_data.done_tasks)
        included_ids = set(self.synchronized_data.tx_included_request_ids)
        events_by_id: Dict[str, Dict[str, Any]] = self.context.shared_state.get(
            PREDICT_API_EVENTS, {}
        )
        agent_address = self.context.agent_address
        events: List[Dict[str, Any]] = []
        for task in done_tasks:
            req_id = task.get("request_id")
            if req_id is None:
                continue
            if str(req_id) not in included_ids:
                self.context.logger.debug(
                    "request_id=%s not in this period's settled tx; "
                    "predict-api delivered event deferred",
                    req_id,
                )
                continue
            entry = events_by_id.get(str(req_id))
            event = entry.get("event") if isinstance(entry, dict) else None
            if isinstance(event, dict):
                events.append(event)
                continue
            if task.get("task_executor_address") == agent_address:
                self.context.logger.warning(
                    "no local predict_api_event for request_id=%s but this "
                    "agent executed it — event dropped before POST",
                    req_id,
                )
            else:
                self.context.logger.debug(
                    "no local predict_api_event for request_id=%s; "
                    "executed by another agent",
                    req_id,
                )
        return events

    def _sweep_pending_undelivered(
        self,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Walk the on-chain pending-tasks queue and stage request-only events for stale tasks.

        Returns request-only events for any task that has sat in the
        queue past the operator-configured sweep window, alongside the
        ``request_id``s of the swept tasks so the caller can remove them
        from the queue AFTER the predict-api POST confirms success.

        The sweep does NOT mutate ``PENDING_TASKS``. Dropping tasks here
        (as an earlier revision of this PR did) would lose the
        undelivered signal on any of the six early-return paths below
        the caller — missing mech address, missing marketplace, mixed
        chains, unconfigured chain id, digest-build failure, or the POST
        itself failing — because ``PENDING_TASKS`` is the only record
        the mech has for a task that never got delivered (unlike a
        delivered event, which is anchored on-chain). Deferring the
        queue mutation to a confirmed 2xx keeps the sweep at-least-once
        rather than at-most-once and lets a transient POST failure
        recover on the next FSM cycle.

        The sweep is the mech side of the on-chain write path's
        undelivered-request capture. Local-clock comparison only: the
        contract's ``mapRequestIdInfos.responseTimeout`` is the
        authoritative timeout, but reading it per task is one RPC per
        sweep that we explicitly want to avoid (see
        ``autonolas-marketplace/docs/onchain_write_path_scope.md`` §3.2).
        Instead, ``filter_requests`` in task_execution.handlers stamps
        ``enqueued_at_local`` at enqueue time, and the sweep here treats
        any pending task older than ``mech_events_sweep_max_age_seconds``
        as undelivered. The DB's race-safe ``ON CONFLICT (request_id)
        DO UPDATE ... WHERE delivery_mech IS NULL`` clause (predict-api
        side) reconciles the lake to the right row if step-in delivers
        the request after the sweep — see §3.4.

        Gated on ``mech_events_sweep_pending_enabled`` so operators can
        roll this out independently from the delivered-event write
        (which is what ``use_offchain`` already gates). A
        request-only event always carries ``source='mech_onchain'``;
        off-chain tasks are skipped, since they have no on-chain request
        to report as undelivered.

        :return: a ``(events, swept_request_ids)`` tuple. ``events`` is
            an ordered list of request-only event dicts ready to append
            to the batch; ``swept_request_ids`` is the ordered list of
            ``request_id`` strings the caller should drop from
            ``PENDING_TASKS`` if the predict-api POST returns 2xx. Empty
            lists on any short-circuit or when nothing timed out.
        """
        if not self.params.use_offchain:
            return [], []
        if not getattr(self.params, "mech_events_sweep_pending_enabled", False):
            return [], []
        max_age = float(
            getattr(self.params, "mech_events_sweep_max_age_seconds", 3600.0)
        )
        if max_age <= 0:
            return [], []
        pending = self.context.shared_state.get(PENDING_TASKS)
        if not isinstance(pending, list) or not pending:
            return [], []

        now_ts = time.time()
        request_only_events: List[Dict[str, Any]] = []
        swept_request_ids: List[str] = []
        for task in pending:
            if not isinstance(task, dict):
                # Anything that isn't a dict shouldn't be in
                # pending_tasks. Leave it alone — whatever bug put it
                # there is not this sweep's problem.
                continue
            if task.get(IS_OFFCHAIN):
                continue
            enqueued_at = task.get("enqueued_at_local")
            if not isinstance(enqueued_at, (int, float)):
                # Older entries (pre-sweep deployment) won't carry the
                # stamp. Leave them alone; they'll be picked up on the
                # next enqueue or when the handler stamps fresh.
                continue
            if now_ts - float(enqueued_at) < max_age:
                continue
            event = self._build_request_only_event(task, now_ts)
            if event is None:
                # If we can't build a valid event from a stale task,
                # leave it on the queue rather than silently dropping —
                # better a re-attempted sweep than a lost write.
                continue
            request_only_events.append(event)
            swept_request_ids.append(str(event["request"].get("request_id")))
            self.context.logger.info(
                "predict-api sweep: staging request-only event for "
                "timed-out task request_id=%s, age=%.0fs "
                "(queue not mutated until POST succeeds)",
                event["request"].get("request_id"),
                now_ts - float(enqueued_at),
            )

        return request_only_events, swept_request_ids

    def _drop_swept_from_pending(self, swept_request_ids: List[str]) -> None:
        """Remove the swept tasks from ``PENDING_TASKS`` after a confirmed predict-api write.

        Mutates the shared list in place: other consumers (the task
        picker in task_execution) hold the same reference and would not
        see a rebinding.

        :param swept_request_ids: ``request_id`` strings returned by
            :py:meth:`_sweep_pending_undelivered` alongside the
            request-only events; empty list = no-op.
        """
        if not swept_request_ids:
            return
        pending = self.context.shared_state.get(PENDING_TASKS)
        if not isinstance(pending, list) or not pending:
            return
        drop_set = set(swept_request_ids)
        pending[:] = [
            task
            for task in pending
            if not (
                isinstance(task, dict) and str(task.get("requestId") or "") in drop_set
            )
        ]

    def _build_request_only_event(
        self, task: Dict[str, Any], now_ts: float
    ) -> Optional[Dict[str, Any]]:
        """Build a request-only ``MechEvent``-shaped dict for a timed-out pending task.

        The pending-task dict carries the on-chain bits the marketplace
        knows (request_id, requester, priority_mech, delivery_rate,
        content_cid) but not the IPFS-resolved fields (prompt, tool,
        model). Those would require an IPFS fetch at sweep time, which
        we explicitly do not do; placeholders keep the predict-api schema
        happy. The lake's analytics-side undelivered signal — the
        absence of a ``mech_responses`` row — does not depend on those
        fields, so the placeholder values do not corrupt downstream
        analytics. If a richer fill-in becomes load-bearing later, the
        sweep can lazily resolve IPFS at sweep time; v1 trades fidelity
        for predictability.

        :param task: one entry from ``shared_state[PENDING_TASKS]``.
        :param now_ts: ``time.time()`` value captured by the caller so
            every event in the sweep shares the same ``requested_at``
            fallback if the task carries no local timestamp.
        :return: a dict with the same shape as the off-chain
            ``_build_predict_api_event`` return, but with ``response: None``
            and ``source: 'mech_onchain'``; or ``None`` if the task
            doesn't have the minimum fields the predict-api server
            requires.
        """
        request_id = task.get("requestId")
        if not request_id:
            self.context.logger.warning(
                "Pending sweep: skipping task with no requestId: %s", task
            )
            return None
        # Undelivered marketplace tasks hold ``requestId`` as raw bytes
        # (the int conversion happens later, once the task actually runs
        # in task_execution). A plain ``str(bytes)`` would produce
        # ``"b'\\x12\\x34...'"`` — completely different from the decimal
        # string the delivered event uses, so predict-api's ON CONFLICT
        # would never reconcile the two rows and a request that later
        # gets delivered would stay marked undelivered forever. Coerce
        # bytes → int → str here to match the delivered shape.
        if isinstance(request_id, (bytes, bytearray)):
            request_id_str = str(int.from_bytes(request_id, "big"))
        else:
            request_id_str = str(request_id)
        priority_mech = str(task.get("priorityMech") or "")
        requester = str(task.get("requester") or "")
        if not priority_mech or not requester:
            self.context.logger.warning(
                "Pending sweep: skipping task with missing priority_mech "
                "or requester: %s",
                request_id_str,
            )
            return None
        # ``data`` on the pending-task dict is the IPFS CID for the
        # request body (raw bytes from the contract event). Surface it
        # as ``content_cid`` for the lake; downstream consumers can
        # resolve later if they need the body, but the lake row itself
        # doesn't need it.
        content_cid_raw = task.get("data")
        if isinstance(content_cid_raw, (bytes, bytearray)):
            content_cid = "0x" + content_cid_raw.hex()
        elif isinstance(content_cid_raw, str):
            content_cid = content_cid_raw
        else:
            content_cid = None

        # ``enqueued_at_local`` is monotonic-ish ``time.time()`` from
        # the handler; the predict-api ``requested_at`` is the requester's
        # signed-header timestamp on the off-chain path. The on-chain
        # path's request timestamp is the block.timestamp, which we
        # don't have here without a contract read; use the local stamp
        # as a stand-in. Skew is bounded by the gap between request
        # submission and the mech seeing the event (typically seconds).
        enqueued_at_raw = task.get("enqueued_at_local") or now_ts
        try:
            requested_at_iso = (
                datetime.fromtimestamp(float(enqueued_at_raw), tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
        except (TypeError, ValueError, OverflowError, OSError):
            requested_at_iso = (
                datetime.fromtimestamp(now_ts, tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )

        delivery_rate_raw = task.get("request_delivery_rate")
        delivery_rate_str = (
            str(delivery_rate_raw) if delivery_rate_raw is not None else None
        )

        # The predict-api server requires ``prompt`` to be a non-empty
        # string and ``tool`` to be a non-empty string. Placeholders
        # match the off-chain build's pattern ("[offchain request]")
        # so a reader can spot a sweep-emitted row from the value.
        prompt = "[onchain undelivered]"
        tool = "unknown"
        chain_id = int(getattr(self.params, "mech_events_chain_id", 0) or 0)
        marketplace_address = str(
            getattr(self.params, "mech_marketplace_address", "") or ""
        )

        return {
            "request": {
                "request_id": request_id_str,
                "chain_id": chain_id,
                "marketplace_address": marketplace_address,
                "requester": requester,
                "priority_mech": priority_mech,
                # Request-only events carry no delivery_mech: no one
                # delivered. The lake column stays NULL until a stepper
                # writes the delivered event, at which point the
                # ON CONFLICT DO UPDATE fills it in.
                "delivery_mech": None,
                "payment_type": None,
                "delivery_rate": delivery_rate_str,
                "nonce": None,
                "content_cid": content_cid,
                "prompt": prompt,
                "tool": tool,
                "model": None,
                "tool_params": None,
                "raw_content": {
                    "note": "request-only event; IPFS body not resolved",
                    "request_id": request_id_str,
                },
                "requested_at": requested_at_iso,
            },
            "response": None,
            "source": "mech_onchain",
        }


class TaskSubmissionRoundBehaviour(AbstractRoundBehaviour):
    """TaskSubmissionRoundBehaviour"""

    initial_behaviour_cls = TaskPoolingBehaviour
    abci_app_cls = TaskSubmissionAbciApp
    behaviours: Set[Type[BaseBehaviour]] = {
        TaskPoolingBehaviour,  # type: ignore
        TransactionPreparationBehaviour,  # type: ignore
        PostTxSettlementBehaviour,
    }
