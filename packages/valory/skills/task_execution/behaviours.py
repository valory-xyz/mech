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

"""This package contains the implementation of ."""

import functools
import json
import math
import os
import re
import threading
import time
from asyncio import Future
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from enum import Enum
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple, cast

from aea.helpers.cid import to_v1
from aea.mail.base import EnvelopeContext
from aea.protocols.base import Message
from aea.protocols.dialogue.base import Dialogue
from aea.skills.behaviours import SimpleBehaviour
from eth_utils import to_checksum_address
from pebble import ProcessPool
from prometheus_client import Counter, Gauge, Histogram

from packages.valory.connections.ipfs.connection import IpfsDialogues
from packages.valory.connections.ipfs.connection import PUBLIC_ID as IPFS_CONNECTION_ID
from packages.valory.connections.kv_store.connection import (
    PUBLIC_ID as KV_STORE_CONNECTION_PUBLIC_ID_OBJ,
)
from packages.valory.connections.ledger.connection import (
    PUBLIC_ID as LEDGER_CONNECTION_PUBLIC_ID,
)
from packages.valory.connections.p2p_libp2p_client.connection import (
    PUBLIC_ID as P2P_CLIENT_PUBLIC_ID,
)
from packages.valory.contracts.mech_marketplace.contract import MechMarketplaceContract
from packages.valory.contracts.olas_mech.contract import (
    OlasMechContract,
    PAYMENT_TYPE_NATIVE_NVM,
    PAYMENT_TYPE_TOKEN_NVM,
)
from packages.valory.protocols.acn_data_share import AcnDataShareMessage
from packages.valory.protocols.acn_data_share.dialogues import AcnDataShareDialogues
from packages.valory.protocols.contract_api import ContractApiMessage
from packages.valory.protocols.ipfs import IpfsMessage
from packages.valory.protocols.ipfs.dialogues import IpfsDialogue
from packages.valory.protocols.kv_store.message import KvStoreMessage
from packages.valory.protocols.ledger_api import LedgerApiMessage
from packages.valory.skills.task_execution.models import (
    PRICING_CAP_AND_ACTUAL,
    PRICING_FAILED_FLOOR,
    PRICING_NVM_FLOOR,
    PRICING_ONCHAIN_MAX,
    PRICING_SIGNED_CAP,
    Params,
    accepted_minimum_cap,
    fixed_share_in_asset_units,
    gross_up_for_fee,
    is_partial_floor_map,
    minimum_charge,
    offchain_metric_labels,
    prompt_byte_length,
)
from packages.valory.skills.task_execution.utils import preimage as preimage_buffer
from packages.valory.skills.task_execution.utils.apis import KeyChain
from packages.valory.skills.task_execution.utils.benchmarks import TokenCounterCallback
from packages.valory.skills.task_execution.utils.ipfs import (
    ComponentPackageLoader,
    ensure_v1,
    get_ipfs_file_hash,
    to_multihash,
)
from packages.valory.skills.task_execution.utils.local_cid import compute_cidv1
from packages.valory.skills.task_execution.utils.request_id import to_request_id_bytes32
from packages.valory.skills.task_execution.utils.request_metadata import (
    load_request_metadata,
)
from packages.valory.skills.task_execution.utils.task import AnyToolAsTask, ToolError

PENDING_TASKS = "pending_tasks"
WAIT_FOR_TIMEOUT = "wait_for_timeout"
UNPROCESSED_TIMED_OUT_TASKS = "unprocessed_timed_out_tasks"
TIMED_OUT_TASKS = "timed_out_tasks"
DONE_TASKS = "ready_tasks"
IPFS_TASKS = "ipfs_tasks"
DONE_TASKS_LOCK = "lock"
PAYMENT_MODEL = "payment_model"
PAYMENT_INFO = "payment_info"
LAST_SUCCESSFUL_EXECUTED_TASK = "last_successful_executed_task"
LAST_READ_ATTEMPT_TS = "last_read_attempt_ts"
INFLIGHT_READ_TS = "inflight_read_ts"
# The chain head read just before a marketplace scan is dispatched, and the
# block the scan's bookmark advances to when the scan finds nothing. Cleared
# when that scan's reply lands, so every scan is paired with its own head.
MARKETPLACE_SCAN_HEAD = "marketplace_scan_head"
# How far below a paired head the bookmark is allowed to go. The head block
# itself is not proven scanned: the contract's batch loop has an exclusive
# upper bound, so it stops one block below the head it read whenever the span
# is an exact multiple of the window, and a head read from a load-balanced
# endpoint can come from a node a block ahead of the one the scan ran on. The
# margin also absorbs a short reorg. These blocks are left to the next scan
# rather than skipped.
SCAN_HEAD_LAG_BLOCKS = 5
REQUEST_ID_TO_DELIVERY_RATE_INFO = "request_id_to_delivery_rate_info"
# The request-body fields of a task: the raw on-chain pointer bytes and the
# inline off-chain request JSON.
REQUEST_BODY_KEYS = ("data", "ipfs_data")
PREDICT_API_EVENTS = "predict_api_events"
PREDICT_API_EVENT_TTL_SECONDS = 24 * 60 * 60
# Shared-state keys owned by the MechHttpHandler (handlers.py); mirrored here
# because the off-chain finalize path writes the response envelope for the
# ``/fetch_offchain_info`` polling endpoint and clears the buffered request
# metadata from the behaviour side.
OFFCHAIN_REQUEST_RESPONSES = "offchain_request_responses"
IN_MEMORY_REQUESTS = "in_memory_requests"
# Shared-state keys owned by the MechHttpHandler; mirrored here because
# the off-chain finalize / rejection paths need to move the sender's
# wire-nonce entry across the accepted→settling boundary so the
# handler-side admission gate on subsequent accepts computes the
# correct next-expected slot across the release/settlement gap.
ACCEPTED_NONCES_BY_SENDER = "accepted_nonces_by_sender"
SETTLING_NONCES_BY_SENDER = "settling_nonces_by_sender"
# Kept as an alias for consumers still referring to the pre-split name.
OUTSTANDING_NONCES_BY_SENDER = ACCEPTED_NONCES_BY_SENDER
# Signed caps of the off-chain requests each sender has not paid for yet,
# keyed by lowercase sender then by request id. Written by the handler at
# acceptance; an entry is dropped as soon as its settlement is confirmed
# (``release_signed_caps``), and on read once its request is neither in
# ``in_memory_requests`` nor in ``DONE_TASKS`` (rejection, eviction).
RESERVED_CAPS_BY_SENDER = "reserved_caps_by_sender"
# Wire-body keys copied through into the pending task dict at accept time.
# Kept as literals here (rather than importing from handlers) so the
# behaviour does not add a cross-module import for a handful of string
# constants shared across the accept and finalize sides.
_SENDER_KEY = "sender"
_NONCE_KEY = "nonce"
# Wall-clock receive stamp set by ``handlers._enqueue_offchain_request`` on
# every off-chain pending task (``time.time()``); used for the end-to-end
# off-chain latency histogram. Never mix with the ``perf_counter`` fields.
ENQUEUED_AT_LOCAL = "enqueued_at_local"
# ``source`` label values for the per-tool task metrics. Single
# definition for the whole agent: ``task_submission_abci`` imports these
# rather than restating them, so the two skills cannot drift.
Source = Literal["onchain", "offchain"]
SOURCE_ONCHAIN: Source = "onchain"
SOURCE_OFFCHAIN: Source = "offchain"
# Bounded ``reason`` label values for ``mech_tasks_failed_total``. The log
# line keeps the full human-readable message (with request id / prices);
# the label must not, or every failure mints a new time series.
FailureReason = Literal[
    "tool_not_installed", "pricing_invalid", "tool_invalid", "execution_failed"
]
FAILURE_REASON_TOOL_NOT_INSTALLED: FailureReason = "tool_not_installed"
FAILURE_REASON_PRICING_INVALID: FailureReason = "pricing_invalid"
FAILURE_REASON_TOOL_INVALID: FailureReason = "tool_invalid"
FAILURE_REASON_EXECUTION_FAILED: FailureReason = "execution_failed"
# Bounded ``reason`` label values for ``mech_offchain_failures_total``.
OffchainFailureReason = Literal[
    "execution_failed",
    "no_result",
    "cid_failed",
    "tool_not_installed",
    "invalid_request",
    "invalid_done_task",
]
OFFCHAIN_FAILURE_EXECUTION_FAILED: OffchainFailureReason = "execution_failed"
OFFCHAIN_FAILURE_NO_RESULT: OffchainFailureReason = "no_result"
OFFCHAIN_FAILURE_CID_FAILED: OffchainFailureReason = "cid_failed"
OFFCHAIN_FAILURE_TOOL_NOT_INSTALLED: OffchainFailureReason = "tool_not_installed"
OFFCHAIN_FAILURE_INVALID_REQUEST: OffchainFailureReason = "invalid_request"
OFFCHAIN_FAILURE_INVALID_DONE_TASK: OffchainFailureReason = "invalid_done_task"
# Who caused a failed off-chain run. A client fault is charged the signed cap,
# a mech fault the mech's minimum charge.
Fault = Literal["client", "mech"]
FAULT_CLIENT: Fault = "client"
FAULT_MECH: Fault = "mech"
# Class name of the exception a tool raises for a request it cannot serve as
# written. Matched by name only: tool code is not importable here.
CLIENT_FAULT_EXCEPTION = "InvalidRequestError"
NO_RESULT_ERROR = "tool returned no result"
INITIAL_DEADLINE = 1200.0  # 20mins of deadline
SUBSEQUENT_DEADLINE = 300.0  # 5min of deadline
REQUEST_DATA_FETCH_DEADLINE = 60.0
STATUS_CHECK_INTERVAL = 600.0  # 10min interval
RESPONSE_SCHEMA_VERSION = "2.0"
IPFS_MAX_TASK_BYTES = 1_048_576  # 1MB cap on attacker-controlled task payload
# Cap on the ``prompt`` field of a predict-api event. Independent of the
# ``max_prompt_bytes`` param, which bounds the prompt a request may carry.
MAX_EVENT_PROMPT_BYTES = 100_000
# Longest ``tool`` and ``model`` names accepted in the request metadata.
MAX_TOOL_CHARS = 256
MAX_MODEL_CHARS = 256
# Wire field selecting the settlement path. Explicit-nonce tasks never touch
# the sequential accepted/settling nonce sets: their replay protection is the
# marketplace's per-request-id record, not the shared counter.
NONCE_MODE_KEY = "nonce_mode"
NONCE_MODE_SEQUENTIAL = "sequential"
NONCE_MODE_EXPLICIT = "explicit"


def is_explicit_nonce_task(task: Optional[Dict[str, Any]]) -> bool:
    """Whether ``task`` settles through the explicit-nonce path."""
    return task is not None and task.get(NONCE_MODE_KEY) == NONCE_MODE_EXPLICIT


def _find_sender_key(
    nonces_by_sender: Dict[str, Any],
    sender: Any,
) -> Optional[str]:
    """Return the checksum-cased key in ``nonces_by_sender`` that matches ``sender``.

    ``sender`` on ``executing_task`` is the raw wire value; the
    admission gate keys on the checksum-cased address, so a
    ``dict[sender]`` lookup would miss a mixed-case wire value.
    Compare case-insensitively via the lowercase 0x-address form.

    :param nonces_by_sender: the per-sender nonce map.
    :param sender: the raw wire sender value.
    :return: the matching key from ``nonces_by_sender``, or None.
    """
    if not nonces_by_sender or sender is None:
        return None
    sender_str = str(sender).lower()
    for key in list(nonces_by_sender.keys()):
        if key.lower() == sender_str:
            return key
    return None


def drop_request_body(task: Dict[str, Any]) -> None:
    """Remove the request body from a task that has already run.

    Finished tasks are replicated through consensus, where every payload is
    size-capped, so they carry only the fields settlement reads.

    :param task: the finished task, modified in place.
    """
    for key in REQUEST_BODY_KEYS:
        task.pop(key, None)


def _release_outstanding_nonce(
    shared_state: Dict[str, Any],
    executing_task: Optional[Dict[str, Any]],
) -> None:
    """Move the sender+nonce entry from the accepted set to the settling set.

    Called when a task moves from ``pending_tasks`` to ``done_tasks``
    (``_finalize_done_task``). The wire nonce transitions from
    "accepted, not-yet-done" to "done, not-yet-settled". The
    handler-side admission gate computes the next-expected slot as
    ``on_chain_mapNonces + len(accepted) + len(settling)``; leaving
    the entry in ``accepted`` after the release would double-count
    it when the on-chain counter also reflected the same nonce.
    Removing it from both without adding to ``settling`` would
    UNDER-count during the release/settlement gap (typically several
    ABCI rounds) — the same window where the pre-split code let a
    duplicate wire nonce re-enter under a colliding request_id.

    The settling entry is drained later by the pruning pass in
    ``_bind_wire_nonce_to_chain`` when the on-chain
    ``mapNonces[sender]`` advances past the nonce.

    Idempotent on missing keys: the on-chain path never populates
    either set, and a rollback that ran before this call already
    cleared its own entry from ``accepted``.

    :param shared_state: the AEA shared-state dict.
    :param executing_task: the just-done task dict (or None). Read
        the sender + nonce pair off it because the request-id string
        is not enough — the maps are keyed by sender checksum, and
        the wire nonce (int) is the entry inside the per-sender set.
    """
    if not executing_task or is_explicit_nonce_task(executing_task):
        return
    sender = executing_task.get(_SENDER_KEY)
    nonce = executing_task.get(_NONCE_KEY)
    if sender is None or nonce is None:
        return
    try:
        wire_nonce = int(nonce)
    except (TypeError, ValueError):
        return
    accepted_all = shared_state.get(ACCEPTED_NONCES_BY_SENDER)
    settling_all = shared_state.setdefault(SETTLING_NONCES_BY_SENDER, {})
    accepted_key = _find_sender_key(accepted_all or {}, sender)
    if accepted_key is None:
        # No accepted entry to move (already rolled back, on-chain
        # path, or crash-recovery). Canonicalise the settling key to
        # the EIP-55 checksum form so it agrees with the key shape
        # the handler-side maps and their exact-lookup consumers
        # use. A raw wire ``sender`` that is not a valid address
        # cannot be canonicalised and the release becomes a no-op.
        try:
            settling_key = _find_sender_key(
                settling_all, sender
            ) or to_checksum_address(str(sender))
        except (TypeError, ValueError):
            return
    else:
        entries = accepted_all[accepted_key]  # type: ignore[index]
        entries.discard(wire_nonce)
        if not entries:
            accepted_all.pop(accepted_key, None)  # type: ignore[union-attr]
        settling_key = accepted_key
    settling_all.setdefault(settling_key, set()).add(wire_nonce)


def _discard_outstanding_nonce(
    shared_state: Dict[str, Any],
    executing_task: Optional[Dict[str, Any]],
) -> None:
    """Drop the sender+nonce from the accepted set.

    Used on the rejection / failure paths (``_record_offchain_failure``,
    and the defensive release inside ``_reset_executing_task`` for
    off-chain drops that skip both ``_finalize_done_task`` and
    ``_record_offchain_failure``). Different from
    :func:`_release_outstanding_nonce`, which moves the entry from
    accepted to settling so settlement can eventually drain it. Only
    the accepted set is touched here: the settling set is by
    definition "released and awaiting chain" — clearing it here would
    undo a release that has already happened on the finalise path and
    collapse the admission gate's three-state accounting back into a
    two-state one.

    :param shared_state: the AEA shared-state dict.
    :param executing_task: the failed task dict (or None).
    """
    if not executing_task or is_explicit_nonce_task(executing_task):
        return
    sender = executing_task.get(_SENDER_KEY)
    nonce = executing_task.get(_NONCE_KEY)
    if sender is None or nonce is None:
        return
    try:
        wire_nonce = int(nonce)
    except (TypeError, ValueError):
        return
    target = shared_state.get(ACCEPTED_NONCES_BY_SENDER)
    if not target:
        return
    sender_key = _find_sender_key(target, sender)
    if sender_key is None:
        return
    entries = target[sender_key]
    entries.discard(wire_nonce)
    if not entries:
        target.pop(sender_key, None)


def _discard_settling_nonce(
    shared_state: Dict[str, Any],
    done_task: Optional[Dict[str, Any]],
) -> None:
    """Drop the sender+nonce from the settling set.

    Counterpart of :func:`_discard_outstanding_nonce` for a task that
    already went through ``_finalize_done_task`` (its nonce sits in
    ``settling``, not ``accepted``) and is then abandoned before the
    chain ever consumes the slot: the tx-prep retry cap in
    ``task_submission_abci`` gives up on an off-chain deliver whose
    simulation keeps failing. Leaving the entry in ``settling`` would
    keep the admission gate's next-expected slot one ahead of the
    on-chain ``mapNonces`` for that sender, so their next legitimate
    request would be rejected as ``NONCE_BELOW_EXPECTED`` until the
    reconcile pass happens to drain it.

    :param shared_state: the AEA shared-state dict.
    :param done_task: the abandoned done-task dict (or None).
    """
    if not done_task or is_explicit_nonce_task(done_task):
        return
    sender = done_task.get(_SENDER_KEY)
    nonce = done_task.get(_NONCE_KEY)
    if sender is None or nonce is None:
        return
    try:
        wire_nonce = int(nonce)
    except (TypeError, ValueError):
        return
    target = shared_state.get(SETTLING_NONCES_BY_SENDER)
    if not target:
        return
    sender_key = _find_sender_key(target, sender)
    if sender_key is None:
        return
    entries = target[sender_key]
    entries.discard(wire_nonce)
    if not entries:
        target.pop(sender_key, None)


def release_signed_caps(shared_state: Dict[str, Any], request_ids: List[str]) -> None:
    """Drop the reserved caps of ``request_ids``, whose settlement is confirmed.

    A settled request is paid, so it no longer counts against its sender's
    balance at acceptance.

    :param shared_state: the AEA shared-state dict.
    :param request_ids: ``str`` request ids included in a confirmed tx.
    """
    reserved = shared_state.get(RESERVED_CAPS_BY_SENDER)
    settled = {str(request_id) for request_id in request_ids}
    if not reserved or not settled:
        return
    for sender in list(reserved):
        entries = reserved[sender]
        for request_id in settled.intersection(entries):
            del entries[request_id]
        if not entries:
            del reserved[sender]


def _opt_int_str(value: Any) -> Optional[str]:
    """An integer as the decimal string the predict-api wire carries, or None.

    :param value: an int, or None.
    :return: ``str(value)`` or None.
    """
    return None if value is None else str(int(value))


def _source_label(task: Optional[Dict[str, Any]]) -> Source:
    """Return the ``source`` label value for a task dict.

    :param task: a pending / executing / done task dict (or None).
    :return: ``SOURCE_OFFCHAIN`` when the task carries ``is_offchain``, else ``SOURCE_ONCHAIN``.
    """
    if task and task.get("is_offchain"):
        return SOURCE_OFFCHAIN
    return SOURCE_ONCHAIN


def _parse_timestamp(value: Any) -> Optional[datetime]:
    """Parse Unix seconds or an ISO 8601 string into an aware UTC datetime.

    :param value: the raw timestamp from a request body, a response or a task dict.
    :return: the parsed datetime, or ``None`` when the value is not usable.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            return None
    if isinstance(value, str) and value:
        try:
            # Python 3.10's ``fromisoformat`` rejects a trailing ``Z``.
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            # ``astimezone`` overflows for wall-clock values at the edge of
            # the representable range combined with a large offset.
            return parsed.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            return None
    return None


def _iso_z(dt: datetime) -> str:
    """Render a timezone-aware datetime as ISO 8601 with the ``Z`` suffix.

    Normalises through ``astimezone(timezone.utc)`` so a datetime with any
    UTC offset (``+00:00``, ``+05:30``, ``-08:00``) emits the same canonical
    string for the same wall-clock instant. The predict-api server's Pydantic
    ``AwareDatetime`` round-trips through ``model_dump(mode="json")`` which
    emits ``...Z`` for UTC; the mech's ``batch_hash`` recompute on the
    server side compares byte-for-byte against ours, so leaving the offset
    unconverted breaks the equality at the canonical-JSON layer (this was
    the original ``+00:00`` → ``Z`` mismatch that dropped every offchain
    delivery with ``400 BATCH_HASH_MISMATCH``).

    Naive datetimes are rejected. Python 3.6+'s ``astimezone`` silently
    coerces a naive value to the system's local timezone, which would
    swap the canonical byte string between dev machines and CI without a
    clear failure signal. The caller must attach a tz explicitly (always
    ``timezone.utc`` in this module).

    :param dt: a timezone-aware ``datetime``.
    :return: ISO 8601 string of the same instant in UTC, suffixed with ``Z``.
    :raises ValueError: if ``dt.tzinfo`` is None (naive datetime).
    """
    if dt.tzinfo is None:
        raise ValueError("_iso_z requires a timezone-aware datetime; got a naive value")
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


# Cap on the JSON-serialised size of each ``raw_content`` blob attached to
# a predict-api event. The blob rides Tendermint consensus replication into
# ``synchronized_data`` on every agent and the field is requester-influenced
# (``params``, ``model``, response body), so an uncapped large payload would
# inflate per-node state. 256 KiB matches the predict-api server's ``_MAX_TEXT``
# cap on individual TEXT columns; the analytics ETL drops the row to a
# truncated sentinel when the cap is hit so the rest of the event still
# lands.
MAX_RAW_CONTENT_BYTES = 262_144  # 256 KiB


def _cap_raw_content(blob: Dict[str, Any]) -> Dict[str, Any]:
    """Bound the JSON-serialised size of a ``raw_content`` blob.

    The full request/response payload rides Tendermint consensus
    replication via ``synchronized_data.done_tasks`` to every agent, and
    its contents (``params``, ``model``, response body) are
    requester-influenced. An uncapped large payload would inflate
    per-node state on every offchain delivery. When the serialised size
    exceeds :data:`MAX_RAW_CONTENT_BYTES`, return a sentinel dict noting
    the truncation and the size so the analytics ETL can flag the row
    rather than silently store half of it.

    :param blob: the raw request- or response-side payload dict.
    :return: ``blob`` itself when under the cap, or a truncated sentinel.
    """
    try:
        size = len(json.dumps(blob).encode("utf-8"))
    except (TypeError, ValueError):
        return {"truncated": True, "reason": "non_json_serialisable"}
    if size <= MAX_RAW_CONTENT_BYTES:
        return blob
    return {"truncated": True, "size_bytes": size, "cap_bytes": MAX_RAW_CONTENT_BYTES}


# Cap on the tool error text a requester sees. Room for a provider's own error
# message; a tool that echoes a whole response body into its exception cannot
# grow the failure envelope or the delivered result past it.
MAX_TOOL_ERROR_CHARS = 500
TOOL_ERROR_REDACTED = "[redacted]"
# Keychain values shorter than this are settings (``google``, ``true``,
# ``raw``), not secrets, and are left in the message.
MIN_SECRET_CHARS = 12
# Provider account identifiers: OpenAI organization, project and user ids,
# provider-style secret keys, and UUIDs (Anthropic names its organization by
# one).
ACCOUNT_ID_PATTERN = re.compile(
    r"\b(?:org|user)-[A-Za-z0-9]{8,}"
    r"|\bproj_[A-Za-z0-9]{8,}"
    r"|\bsk-[A-Za-z0-9_-]{8,}"
    r"|\b[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\b"
)


def _redact_secrets(message: str, keychain: Optional[KeyChain]) -> str:
    """Mask configured secrets and provider account identifiers in ``message``.

    Longer secrets are replaced first, so a secret that contains another one
    is masked whole.

    :param message: the text to scrub.
    :param keychain: the configured API keys, or ``None`` when not loaded.
    :return: ``message`` with every secret and account id replaced.
    """
    services = keychain.services if keychain is not None else {}
    secrets = {
        key
        for keys in services.values()
        for key in keys
        if isinstance(key, str) and len(key) >= MIN_SECRET_CHARS
    }
    for secret in sorted(secrets, key=len, reverse=True):
        message = message.replace(secret, TOOL_ERROR_REDACTED)
    return ACCOUNT_ID_PATTERN.sub(TOOL_ERROR_REDACTED, message)


def _tool_error_reason(exc: BaseException, keychain: Optional[KeyChain]) -> str:
    """Describe a tool exception for the requester: its type and message only.

    No traceback and no call arguments. Secrets and account identifiers are
    masked (``_redact_secrets``) before the text is cut to MAX_TOOL_ERROR_CHARS.

    :param exc: the exception the tool raised.
    :param keychain: the configured API keys, or ``None`` when not loaded.
    :return: ``"<ExceptionType>: <message>"``, redacted and capped.
    """
    try:
        message = str(exc)
    except Exception:  # pylint: disable=W0718
        message = ""
    message = _redact_secrets(message, keychain)
    name = _exception_type_name(exc)
    reason = f"{name}: {message}" if message else name
    return reason[:MAX_TOOL_ERROR_CHARS]


def _exception_type_name(exc: BaseException) -> str:
    """Return the class name of the exception a tool raised.

    :param exc: the exception from the tool future.
    :return: the tool's own class name for a ``ToolError``, else the class name.
    """
    if isinstance(exc, ToolError):
        return exc.type_name
    return type(exc).__name__


def _failed_response(
    response: Dict[str, Any], error: str, fault: Fault
) -> Dict[str, Any]:
    """Return the response object committed for a failed off-chain run.

    :param response: the response built so far for the run.
    :param error: the error the requester sees.
    :param fault: who caused the failure.
    :return: ``response`` with no result and the error and fault set.
    """
    return {**response, "result": None, "error": error, "fault": fault}


PAYMENT_MODEL_REQUEST_TIMEOUT = 60.0  # reset stuck payment-model in_flight_req
# Reset PREIMAGE_KV_IN_FLIGHT if no kv_store reply arrives within this many
# seconds. Without this watchdog a lost SUCCESS/ERROR (connection drop, dropped
# envelope, exception in the connection's send path) wedges the flag True
# forever — the preimage loop stops draining and PREIMAGE_RECORDS /
# PREIMAGE_WRITE_QUEUE grow unbounded until restart, silently. Sized for a
# local SQLite kv_store (sub-ms replies in the healthy case); 5s is huge
# headroom for a real reply and tight enough that a single lost reply only
# stalls the preimage pipeline for one act() tick or two.
PREIMAGE_KV_REQUEST_TIMEOUT = 5.0

LEDGER_API_ADDRESS = str(LEDGER_CONNECTION_PUBLIC_ID)
# Routing target for kv_store messages (the preimage buffer). Built from the
# public id string rather than imported from the connection package so the
# skill (and its unit tests) don't pull in the connection's runtime deps.
KV_STORE_CONNECTION_PUBLIC_ID = str(KV_STORE_CONNECTION_PUBLIC_ID_OBJ)


class RequestType(Enum):
    """Request Types"""

    LEGACY = "legacy"
    MARKETPLACE = "marketplace"
    SCAN_HEAD = "scan_head"


@dataclass(init=False)
class MechMetrics:
    """Prometheus Metrics for mech"""

    mech_pending_queue_len: Gauge
    mech_timed_out_queue_len: Gauge
    mech_wait_for_time_out_queue_len: Gauge
    mech_tasks_started_total: Counter
    mech_tasks_completed_total: Counter
    mech_tasks_failed_total: Counter
    mech_tasks_timed_out_total: Counter
    mech_tasks_inflight: Gauge
    mech_tool_preparation_time: Histogram
    mech_tool_execution_time: Histogram
    mech_offchain_pending_requests: Gauge
    mech_offchain_pending_oldest_age_seconds: Gauge
    mech_offchain_deliveries_total: Counter
    mech_offchain_failures_total: Counter
    mech_offchain_delivery_latency_seconds: Histogram

    DURATION_BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600)

    def __init__(self) -> None:
        """Define Prometheus metrics"""
        self.mech_pending_queue_len = Gauge(
            "mech_pending_queue_len", "Total pending tasks in the mech agent"
        )
        self.mech_timed_out_queue_len = Gauge(
            "mech_timed_out_queue_len", "Total timed out tasks in the mech agent"
        )
        self.mech_wait_for_time_out_queue_len = Gauge(
            "mech_wait_for_time_out_queue_len",
            "Total wait for time out tasks in the mech agent",
        )
        self.mech_tasks_started_total = Counter(
            "mech_tasks_started_total", "Total tasks worked on by the mech"
        )
        # ``source`` (onchain / offchain) splits every per-tool series by
        # request path; see ``_source_label``.
        self.mech_tasks_completed_total = Counter(
            "mech_tasks_completed_total",
            "Total tasks completed by the mech",
            labelnames=["tool", "source"],
        )
        self.mech_tasks_failed_total = Counter(
            "mech_tasks_failed_total",
            "Total tasks failed in mech with tool and reason "
            "(reason is one of the FAILURE_REASON_* constants)",
            labelnames=["tool", "reason", "source"],
        )
        self.mech_tasks_timed_out_total = Counter(
            "mech_tasks_timed_out_total",
            "Total tasks timed out during execution",
            labelnames=["tool", "source"],
        )
        self.mech_tasks_inflight = Gauge(
            "mech_tasks_inflight",
            "Current task in execution",
        )
        self.mech_tool_preparation_time = Histogram(
            "mech_tool_preparation_time",
            "Duration taken by tool from preparation till execution",
            labelnames=["tool", "source"],
            buckets=self.DURATION_BUCKETS,
        )
        self.mech_tool_execution_time = Histogram(
            "mech_tool_execution_time",
            "Duration taken by tool from execution till completion",
            labelnames=["tool", "source"],
            buckets=self.DURATION_BUCKETS,
        )
        # Off-chain (HTTP) request path. ``chain`` / ``mech_address`` line the
        # series up with mech-scanner's per-mech on-chain metrics.
        self.mech_offchain_pending_requests = Gauge(
            "mech_offchain_pending_requests",
            "Accepted off-chain requests waiting for execution",
            labelnames=["chain", "mech_address"],
        )
        self.mech_offchain_pending_oldest_age_seconds = Gauge(
            "mech_offchain_pending_oldest_age_seconds",
            "Age of the oldest off-chain request still waiting for execution",
            labelnames=["chain", "mech_address"],
        )
        self.mech_offchain_deliveries_total = Counter(
            "mech_offchain_deliveries_total",
            "Off-chain results made available to the requester via /fetch_offchain_info "
            "(not yet settled on-chain; see mech_settlement_total)",
            labelnames=["tool", "chain", "mech_address"],
        )
        self.mech_offchain_failures_total = Counter(
            "mech_offchain_failures_total",
            "Off-chain requests that failed after being accepted, by tool (reason "
            "is one of the OFFCHAIN_FAILURE_* constants, fault is client or mech)",
            labelnames=["tool", "reason", "fault", "chain", "mech_address"],
        )
        self.mech_offchain_delivery_latency_seconds = Histogram(
            "mech_offchain_delivery_latency_seconds",
            "Wall-clock seconds from HTTP receipt to the result being fetchable",
            labelnames=["tool", "chain", "mech_address"],
            buckets=self.DURATION_BUCKETS,
        )

    def set_gauge(self, metric: Gauge, value: int, **labels: Any) -> None:
        """Set the Prometheus' guage metric"""
        if labels:
            metric.labels(**labels).set_to_current_time()
            metric.labels(**labels).set(value)
        else:
            metric.set_to_current_time()
            metric.set(value)

    def inc_counter(self, metric: Counter, value: float = 1, **labels: Any) -> None:
        """Increment the Prometheus' counter metric"""
        if labels:
            metric.labels(**labels).inc(value)
        else:
            metric.inc(value)

    def observe_histogram(self, metric: Histogram, value: float, **labels: Any) -> None:
        """Observe the Prometheus' histogram metric"""
        if labels:
            metric.labels(**labels).observe(value)
        else:
            metric.observe(value)


class TaskExecutionBehaviour(SimpleBehaviour):
    """A class to execute tasks."""

    def __init__(self, **kwargs: Any):
        """Initialise the agent."""
        super().__init__(**kwargs)
        # we only want to execute one task at a time, for the time being
        self._executor = ProcessPool(max_workers=1)
        self._executing_task: Optional[Dict[str, Any]] = None
        self._current_request_id: Optional[int] = None
        self._tools_to_package_hash: Dict[str, str] = {}
        self._tools_to_pricing: Dict[str, int] = {}
        self._all_tools: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}
        self._decimals_warned: bool = False
        self._inflight_tool_req: Optional[str] = None
        self._inflight_ipfs_req: Optional[str] = None
        self._task_ipfs_nonce: Optional[str] = None
        self._request_data: Dict[Any, Dict[str, Any]] = {}
        self._prefetch_request_id: Optional[Any] = None
        self._prefetch_nonce: Optional[str] = None
        self._prefetch_deadline: float = 0.0
        self._done_task: Optional[Dict[str, Any]] = None
        self._request_handling_deadline: Optional[float] = None
        self._invalid_request = False
        self._ipfs_error_reason: Optional[str] = None
        # Message of the exception the current task's tool raised, if any.
        self._tool_error_reason: Optional[str] = None
        # Error and metric reason when the current task failed because of
        # what the request asked for; None otherwise.
        self._client_fault: Optional[Tuple[str, OffchainFailureReason]] = None
        # Whether the current task's failure is already in mech_tasks_failed_total.
        self._task_failure_counted = False
        self._async_result: Optional[Future] = None
        self._keychain: Optional[KeyChain] = None
        self._ignored_request_ids: Set[int] = set()
        self._payment_model_request_sent_at: Optional[float] = None
        # We fetch the requests and their status on the startup so this should be fairly accurate
        self.last_status_check_time: float = time.time()
        self.tool_preparation_start_time: float = 0.0
        self.tool_execution_start_time: float = 0.0

        # Prometheus metrics
        self.mech_metrics = MechMetrics()

    def _request_payment_model(self) -> None:
        """Request the mech's payment model."""
        contract_api_msg, _ = self.context.contract_dialogues.create(
            performative=ContractApiMessage.Performative.GET_STATE,
            contract_address=self.params.agent_mech_contract_address,
            contract_id=str(OlasMechContract.contract_id),
            callable="get_mech_type",
            kwargs=ContractApiMessage.Kwargs(
                dict(
                    chain_id=self.params.default_chain_id,
                )
            ),
            counterparty=LEDGER_API_ADDRESS,
            ledger_id=self.context.default_ledger_id,
        )
        self.context.outbox.put_message(message=contract_api_msg)
        self.params.in_flight_req = True
        self._payment_model_request_sent_at = time.time()

    def setup(self) -> None:
        """Implement the setup."""
        self.context.logger.info("Setting up TaskExecutionBehaviour")
        self._tools_to_package_hash = self.params.tools_to_package_hash
        self._tools_to_pricing = self.params.tools_to_pricing
        self._keychain = KeyChain(self.params.api_keys)
        if self.params.openai_base_url:
            os.environ["OPENAI_BASE_URL"] = self.params.openai_base_url
        # Initialise the off-chain preimage buffer's shared-state keys so the
        # accept hook (handler side), the sweeper (here) and the settlement
        # skill's stamps can read/write them. The retention flag is mirrored
        # into shared_state because task_submission_abci has no copy of it.
        preimage_buffer.init_shared_state(
            self.context.shared_state,
            retention_enabled=self.params.preimage_retention_enabled,
        )

    def _ensure_payment_model(self) -> bool:
        """Set the mech's payment model."""
        if not self.params.use_mech_marketplace:
            return True

        if self.payment_model:
            self._payment_model_request_sent_at = None
            self._require_whole_floor_map_on_nvm()
            return True

        if self.params.in_flight_req:
            sent_at = self._payment_model_request_sent_at
            if (
                sent_at is not None
                and time.time() - sent_at > PAYMENT_MODEL_REQUEST_TIMEOUT
            ):
                self.context.logger.warning(
                    f"Payment-model request has been in flight for "
                    f">{PAYMENT_MODEL_REQUEST_TIMEOUT}s with no response. "
                    f"Resetting in_flight_req so it can be retried."
                )
                self.params.in_flight_req = False
                self._payment_model_request_sent_at = None
            return False

        self.context.logger.info("Setting the mech's payment model...")
        self._request_payment_model()
        return False

    def _require_whole_floor_map_on_nvm(self) -> None:
        """Refuse a ``tools_to_pricing`` map that floors only some tools on an NVM mech.

        An NVM deliver carries the tool floor as its rate and falls back to the
        mech's max delivery rate without one, so the map lists every served
        tool or none. The payment type is read from the chain, so this runs
        once it is known rather than at params validation.

        :raises ValueError: for a partial map on an NVM mech.
        """
        if self._mech_is_nvm() and is_partial_floor_map(
            self.params.tools_to_pricing, self.params.tools_to_package_hash
        ):
            unlisted = sorted(
                set(self.params.tools_to_package_hash)
                - set(self.params.tools_to_pricing)
            )
            raise ValueError(
                "tools_to_pricing must list every served tool, or none, on an "
                f"NVM mech; missing: {', '.join(unlisted)}"
            )

    def act(self) -> None:
        """Implement the act."""
        self._download_tools()
        if not self._ensure_payment_model():
            return
        self._execute_ipfs_tasks()
        self._prefetch_request_data()
        self._execute_task()
        self._check_for_new_marketplace_reqs()
        self._filter_out_incompatible_reqs()
        self._update_pending_tasks()
        self._process_preimage_buffer()

    @property
    def marketplace_scan_head(self) -> Optional[int]:
        """Get the chain head paired with the next marketplace scan."""
        return self.context.shared_state.get(MARKETPLACE_SCAN_HEAD)

    @property
    def payment_model(self) -> Optional[Any]:
        """Get the mech's payment model."""
        return self.context.shared_state.get(PAYMENT_MODEL)

    @property
    def payment_info(self) -> Dict[str, Any]:
        """Get the cached mechs' payment info."""
        return self.context.shared_state.get(PAYMENT_INFO, {})

    @property
    def done_tasks_lock(self) -> threading.Lock:
        """Get done_tasks_lock."""
        return self.context.shared_state[DONE_TASKS_LOCK]

    @property
    def params(self) -> Params:
        """Get the parameters."""
        return cast(Params, self.context.params)

    @property
    def request_id_to_num_timeouts(self) -> Dict[int, int]:
        """Maps the request id to the number of times it has timed out."""
        return self.params.request_id_to_num_timeouts

    def count_timeout(self, request_id: int) -> None:
        """Increase the timeout for a request."""
        self.request_id_to_num_timeouts[request_id] += 1

    def timeout_limit_reached(self, request_id: int) -> bool:
        """Check if the timeout limit has been reached."""
        return self.params.timeout_limit <= self.request_id_to_num_timeouts[request_id]

    @property
    def pending_tasks(self) -> List[Dict[str, Any]]:
        """Get pending_tasks."""
        return self.context.shared_state[PENDING_TASKS]

    @property
    def wait_for_timeout_tasks(self) -> List[Dict[str, Any]]:
        """Get pending_tasks from other mechs"""
        return self.context.shared_state[WAIT_FOR_TIMEOUT]

    @property
    def timed_out_tasks(self) -> List[Dict[str, Any]]:
        """Get timed_out_tasks for other mechs."""
        return self.context.shared_state[TIMED_OUT_TASKS]

    @timed_out_tasks.setter
    def timed_out_tasks(self, tasks: List[Dict[str, Any]]) -> None:
        """Set timed_out_tasks for other mechs."""
        self.context.shared_state[TIMED_OUT_TASKS] = tasks

    @property
    def unprocessed_timed_out_tasks(self) -> List[Dict[str, Any]]:
        """Get unprocessed timed_out_tasks for other mechs."""
        return self.context.shared_state[UNPROCESSED_TIMED_OUT_TASKS]

    @unprocessed_timed_out_tasks.setter
    def unprocessed_timed_out_tasks(self, tasks: List[Dict[str, Any]]) -> None:
        """Set unprocessed timed_out_tasks for other mechs."""
        self.context.shared_state[UNPROCESSED_TIMED_OUT_TASKS] = tasks

    @property
    def done_tasks(self) -> List[Dict[str, Any]]:
        """Get done_tasks."""
        return self.context.shared_state[DONE_TASKS]

    @property
    def ipfs_tasks(self) -> List[Dict[str, Any]]:
        """Get ipfs_tasks."""
        return self.context.shared_state[IPFS_TASKS]

    @property
    def last_status_check(self) -> float:
        """Get last status check time."""
        return self.last_status_check_time

    @property
    def request_id_to_delivery_rate_info(self) -> Dict[int, int]:
        """Get request_id_to_delivery_rate_info.

        Both writer (``_prepare_task``) and reader (tool-price gate
        inside ``_handle_get_task``, the
        ``req_id_delivery_rate < tool_pricing`` check) key by
        ``executing_task["requestId"]`` which is ``int`` for both
        on-chain (``int.from_bytes(bytes32, "big")``) and off-chain
        (``int(request_id)`` from the ingress coercion in
        ``task_execution.handlers._enqueue_offchain_request``) tasks. The
        annotation used to be ``Dict[str, int]`` — self-consistent at
        runtime but wrong on paper.

        :return: the shared-state dict mapping ``requestId`` (``int``) to
            the requester-signed ``delivery_rate`` (``int``).
        """
        return self.context.shared_state[REQUEST_ID_TO_DELIVERY_RATE_INFO]

    def _should_poll(self, req_type: str) -> bool:
        """If we should poll the contract."""
        last_polling = self.params.req_params.last_polling.get(req_type, None)

        if last_polling is None:
            return True
        return last_polling + self.params.polling_interval <= time.time()

    def _fetch_deadline(self) -> float:
        if self.params.is_cold_start:
            return time.time() + INITIAL_DEADLINE
        return time.time() + SUBSEQUENT_DEADLINE

    def _is_executing_task_ready(self) -> bool:
        """Check if the executing task is ready."""
        if self._executing_task is None or self._async_result is None:
            return False
        return self._async_result.done()

    def _has_executing_task_timed_out(self) -> bool:
        """Check if the executing task timed out."""
        if self._executing_task is None:
            return False
        timeout_deadline = self._executing_task.get("timeout_deadline", None)
        if timeout_deadline is None:
            return False
        return timeout_deadline <= time.time()

    def set_last_executed_task(self, request_id: int) -> None:
        """Set the last executed task."""
        self.context.shared_state[LAST_SUCCESSFUL_EXECUTED_TASK] = (
            request_id,
            time.time(),
        )

    def _download_tools(self) -> None:
        """Download tools."""
        if self._inflight_tool_req is not None:
            # there already is a req in flight
            return
        if len(self._tools_to_package_hash) == len(self._all_tools):
            # we already have all the tools
            return
        for tool, file_hash in self._tools_to_package_hash.items():
            if tool in self._all_tools:
                continue
            # read one at a time
            ipfs_msg, message = self._build_ipfs_get_file_req(file_hash)
            self._inflight_tool_req = tool
            self.send_message(ipfs_msg, message, self._handle_get_tool)
            return

    def _handle_get_tool(self, message: IpfsMessage, dialogue: Dialogue) -> None:
        """Handle get tool response"""
        component_yaml, tool_py, callable_method = ComponentPackageLoader.load(
            message.files
        )
        tool_req = cast(str, self._inflight_tool_req)
        self._all_tools[tool_req] = tool_py, callable_method, component_yaml
        self._inflight_tool_req = None

    def _request_latest_block(self) -> None:
        """Put a ``get_block("latest")`` request on the outbox."""
        ledger_api_msg, _ = self.context.ledger_dialogues.create(
            performative=LedgerApiMessage.Performative.GET_STATE,
            callable="get_block",
            kwargs=LedgerApiMessage.Kwargs(
                dict(block_identifier="latest", chain_id=self.params.default_chain_id)
            ),
            counterparty=LEDGER_API_ADDRESS,
            ledger_id=self.context.default_ledger_id,
            args=(),
        )
        self.context.outbox.put_message(message=ledger_api_msg)

    def _populate_from_block(self) -> None:
        """Populate from_block"""
        self.params.req_type = RequestType.MARKETPLACE.value
        self._request_latest_block()
        self.params.in_flight_req = True

    def _request_scan_head(self) -> None:
        """Read the chain head the next marketplace scan will start from.

        The head is read before the scan is dispatched, so it is never
        ahead of the head the contract reads for itself. The bookmark can
        therefore be advanced to it on a scan that returned no requests
        without skipping a block: whatever is mined between the two reads
        falls inside the next scan's range.
        """
        self.params.req_type = RequestType.SCAN_HEAD.value
        self._request_latest_block()
        self.params.in_flight_read_req = True

    def _get_payment_types(self) -> bool:
        """Get the payment types of the mechs in the timed out tasks, if not available in the cache."""
        if self.params.in_flight_req or self.params.in_flight_read_req:
            return False

        to_request = {
            mech_address
            for task in self.unprocessed_timed_out_tasks
            if (mech_address := task["priorityMech"]) not in self.payment_info
            and mech_address != self.params.agent_mech_contract_address
        }

        if not to_request:
            return True

        self.context.logger.info(
            f"Getting mech types for addresses {to_request} not found in cache."
        )

        contract_api_msg, _ = self.context.contract_dialogues.create(
            performative=ContractApiMessage.Performative.GET_STATE,
            contract_address=self.params.agent_mech_contract_address,
            contract_id=str(OlasMechContract.contract_id),
            callable="get_mech_types",
            kwargs=ContractApiMessage.Kwargs(
                dict(mech_addresses=to_request, chain_id=self.params.default_chain_id)
            ),
            counterparty=LEDGER_API_ADDRESS,
            ledger_id=self.context.default_ledger_id,
        )
        self.context.outbox.put_message(message=contract_api_msg)
        self.params.in_flight_req = True
        return False

    def _filter_out_incompatible_reqs(self) -> None:
        """Filter out incompatible requests based on the payment model."""
        if not self.params.use_mech_marketplace:
            return

        done = self._get_payment_types()
        if not done:
            return

        same_payment_type = []
        while self.unprocessed_timed_out_tasks:
            task = self.unprocessed_timed_out_tasks.pop()
            req_mech = task["priorityMech"]
            if req_mech not in self.payment_info:
                # not stepping in for self
                if req_mech != self.params.agent_mech_contract_address:
                    # this should not happen
                    self.context.logger.warning(
                        f"A mech address for which there is no payment type information was found in pending {task=}! Dropping the task."
                    )
                continue

            req_mech_pm = self.payment_info[req_mech]
            if req_mech_pm == self.payment_model:
                # the timed out task can be processed by this mech as they share the same payment type model
                same_payment_type.append(task)
                continue

            self.context.logger.info(
                f"Filtering out incompatible request {task}. "
                f"Requested mech's payment model: {req_mech_pm} != {self.payment_model}."
            )

        self.timed_out_tasks = same_payment_type[: self.params.step_in_list_size]

    def _check_for_new_marketplace_reqs(self) -> None:
        """Check for new reqs."""
        now = time.time()

        # This prevents readiness from going stale while we're legitimately busy.
        if self.params.in_flight_req or self.params.in_flight_read_req:
            self.context.shared_state[INFLIGHT_READ_TS] = now
            return

        # If we're within our polling cadence, record an "attempt tick" so readiness
        # can treat this as fresh enough even though we didn't touch the dependency yet.
        if not self._should_poll(RequestType.MARKETPLACE.value):
            self.context.shared_state[LAST_READ_ATTEMPT_TS] = now
            return

        from_block = self.params.req_params.from_block.get(
            RequestType.MARKETPLACE.value, None
        )
        self.context.logger.info(
            f"Checking for new marketplace requests from block {from_block}..."
        )
        if from_block is None:
            # set the initial from block
            self._populate_from_block()
            self.context.shared_state[LAST_READ_ATTEMPT_TS] = now
            return

        # We are actually going to poll → stamp both attempt and inflight.
        self.context.shared_state[LAST_READ_ATTEMPT_TS] = now
        self.context.shared_state[INFLIGHT_READ_TS] = now

        if self.marketplace_scan_head is None:
            # Pair the scan with a head read first. ``last_polling`` is
            # stamped only once the scan itself goes out, so the next tick
            # still sees a poll as due and dispatches it.
            self._request_scan_head()
            return

        self._check_undelivered_reqs_marketplace()
        self.params.in_flight_read_req = True
        self.params.req_params.last_polling[RequestType.MARKETPLACE.value] = time.time()

    def _check_undelivered_reqs_marketplace(self) -> None:
        """Check for undelivered mech reqs."""
        if not self.params.use_mech_marketplace:
            return

        contract_api_msg, _ = self.context.contract_dialogues.create(
            performative=ContractApiMessage.Performative.GET_STATE,
            contract_address=self._get_designated_marketplace_mech_address(),
            contract_id=str(MechMarketplaceContract.contract_id),
            callable="get_marketplace_undelivered_reqs",
            kwargs=ContractApiMessage.Kwargs(
                dict(
                    from_block=self.params.req_params.from_block.get(
                        RequestType.MARKETPLACE.value
                    ),
                    chain_id=self.params.default_chain_id,
                    max_block_window=self.params.max_block_window,
                    marketplace_address=self.params.mech_marketplace_address,
                    wait_for_timeout_tasks=self.wait_for_timeout_tasks,
                    timeout_tasks=self.timed_out_tasks,
                )
            ),
            counterparty=LEDGER_API_ADDRESS,
            ledger_id=self.context.default_ledger_id,
        )
        self.params.req_type = RequestType.MARKETPLACE.value
        self.context.outbox.put_message(message=contract_api_msg)

    def _execute_ipfs_tasks(self) -> None:
        """Execute IPFS tasks."""

        if (
            self._inflight_ipfs_req
            or self._inflight_tool_req
            or self.params.in_flight_req
            or self.ipfs_tasks is None
            or len(self.ipfs_tasks) == 0
        ):
            return

        self.context.logger.info(f"Found {len(self.ipfs_tasks)} IPFS tasks.")
        ipfs_task = self.ipfs_tasks.pop(0)
        request_id = ipfs_task["request_id"]
        ipfs_data = ipfs_task["ipfs_data"]
        self.context.logger.info(
            f"Preparing ipfs task for request id {request_id} with data: {ipfs_data}"
        )
        self._inflight_ipfs_req = request_id
        msg, dialogue = self._build_ipfs_store_file_req({"metadata.json": ipfs_data})
        self.send_message(msg, dialogue, self._handle_ipfs_tasks_response)

    def _ensure_deadline(self) -> None:
        """Set a deadline if not set already, otherwise continue."""
        if self._request_handling_deadline is None:
            self._request_handling_deadline = self._fetch_deadline()
            self.context.logger.info(
                f"Deadline set to {self._request_handling_deadline} for task {self._executing_task}."
            )

    def _offchain_metric_labels(self) -> Dict[str, str]:
        """Return the ``chain`` / ``mech_address`` labels shared by the off-chain metrics.

        :return: the label kwargs.
        """
        return offchain_metric_labels(self.params)

    def _update_queue_gauges(self) -> None:
        """Publish queue depths, including the off-chain split.

        Runs on every ``act`` tick, before the in-flight early returns, so
        the gauges do not go stale for the duration of a long tool run.
        """
        pending = self.pending_tasks
        self.mech_metrics.set_gauge(
            self.mech_metrics.mech_pending_queue_len, len(pending)
        )
        self.mech_metrics.set_gauge(
            self.mech_metrics.mech_timed_out_queue_len, len(self.timed_out_tasks)
        )
        self.mech_metrics.set_gauge(
            self.mech_metrics.mech_wait_for_time_out_queue_len,
            len(self.wait_for_timeout_tasks),
        )
        offchain = [t for t in pending if t.get("is_offchain")]
        labels = self._offchain_metric_labels()
        self.mech_metrics.set_gauge(
            self.mech_metrics.mech_offchain_pending_requests, len(offchain), **labels
        )
        stamps = [
            float(t[ENQUEUED_AT_LOCAL])
            for t in offchain
            if isinstance(t.get(ENQUEUED_AT_LOCAL), (int, float))
        ]
        oldest_age = int(time.time() - min(stamps)) if stamps else 0
        self.mech_metrics.set_gauge(
            self.mech_metrics.mech_offchain_pending_oldest_age_seconds,
            oldest_age,
            **labels,
        )

    def _execute_task(self) -> None:
        """Execute tasks."""
        self._update_queue_gauges()
        # check if there is a task already executing
        if self.params.in_flight_req:
            # there is an in flight request

            if self._executing_task:
                self._ensure_deadline()

            # check if the executing task is within deadline or not
            if self._executing_task and time.time() > cast(
                float, self._request_handling_deadline
            ):
                # Deadline reached, restart the task execution
                self.context.logger.info(
                    f"Request handling deadline reached for task {self._executing_task}. Restarting task execution..."
                )
                self._handle_timeout_task()
            return

        if self._executing_task is not None:
            req_id = self._executing_task.get("requestId", None)
            if self._current_request_id != req_id:
                self._current_request_id = req_id
                self.context.logger.info(f"Waiting for task: {self._executing_task}")

            if self._is_executing_task_ready() or self._invalid_request:
                task_result = self._get_executing_task_result()
                self._handle_done_task(task_result)
            elif self._has_executing_task_timed_out():
                self._handle_timeout_task()
            return

        ready = self._next_ready_task()
        if ready is None:
            return
        task_data, request_data = ready
        self.context.logger.info(f"Preparing task with data: {task_data}")
        # Start the time counter to measure time taken to prepare the task
        self.tool_preparation_start_time = time.perf_counter()
        self.mech_metrics.inc_counter(self.mech_metrics.mech_tasks_started_total)
        # convert request id to int if it's bytes
        if type(task_data.get("requestId")) == bytes:
            request_id = task_data["requestId"]
            task_data["requestId"] = int.from_bytes(request_id, byteorder="big")

        request_id = task_data["requestId"]
        self.mech_metrics.set_gauge(
            self.mech_metrics.mech_tasks_inflight,
            request_id,
        )
        delivery_rate = task_data["request_delivery_rate"]
        self.request_id_to_delivery_rate_info[request_id] = delivery_rate
        self._executing_task = task_data
        self._request_handling_deadline = None
        self._tool_error_reason = None
        self._client_fault = None
        self._task_failure_counted = False

        # Off-chain path: prompt JSON is already inline in ``task_data["ipfs_data"]``
        # (set by the handler in ``_enqueue_offchain_request`` and mirrored to
        # ``in_memory_requests``). Skip the IPFS GET round-trip entirely and feed
        # a synthetic message straight to ``_handle_get_task`` so the rest of the
        # pipeline (validation + pebble dispatch) is unchanged. Matches the design
        # intent of #457 ("off-chain path skips the IPFS upload"); the GET half
        # was left in place by oversight.
        if task_data.get("is_offchain"):
            inline_payload = task_data.get("ipfs_data")
            if not isinstance(inline_payload, str):
                self.context.logger.warning(
                    f"Off-chain request {request_id} missing inline ipfs_data; "
                    f"skipping."
                )
                self._invalid_request = True
                return
            try:
                task_data["request_cid"] = ensure_v1(
                    get_ipfs_file_hash(task_data["data"])
                )
            except Exception as e:  # pylint: disable=W0718
                self.context.logger.warning(
                    f"Could not derive request CID for offchain request "
                    f"{request_id}: {e}."
                )
                task_data["request_cid"] = None
            self._handle_get_task(
                cast(Any, SimpleNamespace(files={"metadata.json": inline_payload})),
                cast(Any, None),
            )
            return

        try:
            ipfs_hash = get_ipfs_file_hash(task_data["data"])
        except Exception as e:  # pylint: disable=W0718
            self.context.logger.warning(
                f"Malformed IPFS data for request {request_id}: {e}. "
                f"Skipping request."
            )
            self._invalid_request = True
            return
        try:
            task_data["request_cid"] = ensure_v1(ipfs_hash)
        except Exception as e:  # pylint: disable=W0718
            self.context.logger.warning(
                f"Could not normalise request CID for request {request_id}: {e}."
            )
            task_data["request_cid"] = ipfs_hash
        self.context.logger.info(f"IPFS hash: {ipfs_hash}")
        if "files" in request_data:
            self._handle_get_task(
                cast(Any, SimpleNamespace(files=request_data["files"])),
                cast(Any, None),
            )
            return
        if "error" in request_data:
            self._handle_ipfs_error(cast(str, request_data["error"]))
            return
        ipfs_msg, message = self._build_ipfs_get_file_req(ipfs_hash)
        self._task_ipfs_nonce = self.send_message(
            ipfs_msg,
            message,
            self._handle_get_task,
            self._handle_ipfs_error,
        )

    def _next_ready_task(self) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Pop the next task that can run now, with its downloaded request data.

        A pending task runs first: an off-chain one carries its request
        inline, an on-chain one is ready once its request data download has
        ended. A timed-out task of another mech runs only while nothing is
        pending, and downloads its request data in the slot.

        :return: the task and its stored download outcome (empty when it has
            none), or None when no queued task is ready.
        """
        for index, task in enumerate(self.pending_tasks):
            if task.get("is_offchain"):
                return self.pending_tasks.pop(index), {}
            if task["requestId"] in self._request_data:
                request_data = self._request_data.pop(task["requestId"])
                return self.pending_tasks.pop(index), request_data
        if self.pending_tasks or not self.timed_out_tasks:
            return None
        return self.timed_out_tasks.pop(0), {}

    def _prefetch_request_data(self) -> None:
        """Download the IPFS request data of the next pending on-chain task.

        One download runs at a time, outside the task slot: it never sets
        ``in_flight_req``, so off-chain tasks are not held up by it. Only one
        downloaded task waits for the slot, which bounds the data held. A
        download still unanswered at ``REQUEST_DATA_FETCH_DEADLINE`` is marked
        timed out on the next ``act()``; the task slot retries it. A download
        whose task has left the queue is dropped.
        """
        queued = [task for task in self.pending_tasks if not task.get("is_offchain")]
        queued_ids = {task["requestId"] for task in queued}
        if self._prefetch_nonce is not None:
            if self._prefetch_request_id not in queued_ids:
                self._end_prefetch()
            elif time.time() <= self._prefetch_deadline:
                return
            else:
                self._end_prefetch({"error": "request data download timed out"})
        self._request_data = {
            request_id: data
            for request_id, data in self._request_data.items()
            if request_id in queued_ids
        }
        if self._request_data or not queued:
            return
        task = queued[0]
        request_id = task["requestId"]
        try:
            ipfs_hash = get_ipfs_file_hash(task["data"])
        except Exception:  # pylint: disable=W0718
            # The task slot reports the malformed hash when the task runs.
            self._request_data[request_id] = {}
            return
        message, dialogue = self._build_ipfs_get_file_req(
            ipfs_hash, timeout=REQUEST_DATA_FETCH_DEADLINE
        )
        nonce = dialogue.dialogue_label.dialogue_reference[0]
        self._prefetch_request_id = request_id
        self._prefetch_nonce = nonce
        self._prefetch_deadline = time.time() + REQUEST_DATA_FETCH_DEADLINE
        self.params.background_ipfs_nonces.add(nonce)
        self.params.req_to_callback[nonce] = (
            lambda reply, _dialogue: self._store_request_data(
                nonce, {"files": reply.files}
            )
        )
        self.params.req_to_error_callback[nonce] = (
            lambda reason: self._store_request_data(nonce, {"error": reason})
        )
        self.params.req_to_deadline[nonce] = self._prefetch_deadline
        self.context.outbox.put_message(message=message)

    def _store_request_data(self, nonce: str, request_data: Dict[str, Any]) -> None:
        """Record the outcome of the current request data download.

        :param nonce: the nonce of the download the outcome belongs to.
        :param request_data: ``{"files": ...}`` or ``{"error": reason}``.
        """
        if nonce != self._prefetch_nonce:
            return
        self._request_data[self._prefetch_request_id] = request_data
        self._prefetch_request_id = None
        self._prefetch_nonce = None

    def _end_prefetch(self, outcome: Optional[Dict[str, Any]] = None) -> None:
        """End the current download without its reply; a later reply is dropped.

        :param outcome: what to record for the task, or None to record nothing.
        """
        nonce = cast(str, self._prefetch_nonce)
        self.params.req_to_callback.pop(nonce, None)
        self.params.req_to_error_callback.pop(nonce, None)
        self.params.req_to_deadline.pop(nonce, None)
        self.params.background_ipfs_nonces.discard(nonce)
        if outcome is not None:
            self._request_data[self._prefetch_request_id] = outcome
        self._prefetch_request_id = None
        self._prefetch_nonce = None

    def _update_pending_tasks(self) -> None:
        if not self.params.use_mech_marketplace:
            return

        # there is an in flight request
        if self.params.in_flight_req or self.params.in_flight_read_req:
            return

        # status check interval not reached
        if self.last_status_check + STATUS_CHECK_INTERVAL > time.time():
            return

        # no pending tasks to check
        if len(self.pending_tasks) == 0:
            return

        pending_tasks_request_ids = [
            to_request_id_bytes32(t["requestId"])
            for t in self.pending_tasks
            if not t.get("is_offchain")
        ]
        # All-offchain queue: nothing to send but stamp the throttle so
        # ``act()`` doesn't re-enter every tick.
        if not pending_tasks_request_ids:
            self.last_status_check_time = time.time()
            return

        self.context.logger.info(
            f"Checking status change for {len(pending_tasks_request_ids)} "
            "pending tasks..."
        )
        contract_api_msg, _ = self.context.contract_dialogues.create(
            performative=ContractApiMessage.Performative.GET_STATE,
            contract_address=self.params.mech_marketplace_address,
            contract_id=str(MechMarketplaceContract.contract_id),
            callable="fetch_batch_request_id_status",
            kwargs=ContractApiMessage.Kwargs(
                dict(
                    request_ids=pending_tasks_request_ids,
                    chain_id=self.params.default_chain_id,
                )
            ),
            counterparty=LEDGER_API_ADDRESS,
            ledger_id=self.context.default_ledger_id,
        )
        self.params.req_type = RequestType.MARKETPLACE.value
        self.context.outbox.put_message(message=contract_api_msg)
        self.params.in_flight_req = True
        self.last_status_check_time = time.time()

    def send_message(
        self,
        msg: Message,
        dialogue: Dialogue,
        callback: Callable,
        error_callback: Optional[Callable] = None,
    ) -> str:
        """Send an IPFS request and register its callbacks.

        :param msg: the request.
        :param dialogue: the request's dialogue.
        :param callback: called with the reply.
        :param error_callback: called with the reason of an ERROR reply.
        :return: the nonce the request's callbacks are registered under.
        """
        self.context.outbox.put_message(message=msg)
        nonce = dialogue.dialogue_label.dialogue_reference[0]
        self.params.req_to_callback[nonce] = callback
        if error_callback is not None:
            self.params.req_to_error_callback[nonce] = error_callback
        self._ensure_deadline()
        self.params.req_to_deadline[nonce] = cast(
            float, self._request_handling_deadline
        )
        self.params.in_flight_req = True
        return nonce

    def _drop_task_ipfs_request(self) -> None:
        """Forget the executing task's pending IPFS request.

        A reply that arrives after the task gave up finds no callback and is
        dropped, so it cannot run against the task that holds the slot by then.
        """
        nonce = self._task_ipfs_nonce
        self._task_ipfs_nonce = None
        if nonce is None:
            return
        self.params.req_to_callback.pop(nonce, None)
        self.params.req_to_error_callback.pop(nonce, None)
        self.params.req_to_deadline.pop(nonce, None)

    def _handle_ipfs_error(self, reason: str) -> None:
        """Handle an IPFS error reported by the handler.

        Classify the error: a reason containing the substring "timed out"
        is treated as a transient socket-level timeout from the IPFS
        client and routed through :meth:`_handle_timeout_task`, so the
        task is retried up to ``timeout_limit`` times before a terminal
        error is delivered on-chain. Everything else (malformed content,
        gateway HTTP errors, missing content) is a terminal failure and
        marks the request invalid on the first attempt.

        The "timed out" substring is the message forwarded verbatim by
        ``aea_cli_ipfs.ipfs_client.TimeoutError``, which wraps the
        underlying ``socket.timeout`` or ``urllib`` timeout. See
        ``plugins/aea-cli-ipfs/aea_cli_ipfs/ipfs_client.py`` in open-aea
        for the producing sites.

        :param reason: the error reason from the IPFS connection.
        """
        full_reason = (
            f"Request data could not be retrieved from IPFS (detail: {reason})"
        )
        if reason and "timed out" in reason.lower():
            # Transient timeout: retry via the existing timeout machinery.
            # Pass full_reason so terminal delivery (if timeout_limit is
            # reached) reflects the IPFS detail.
            self._handle_timeout_task(error_reason=full_reason)
            return
        self._ipfs_error_reason = full_reason
        self._invalid_request = True

    def _get_designated_marketplace_mech_address(self) -> str:
        """Get the designated mech address."""
        for mech, config in self.params.mech_to_config.items():
            if config.is_marketplace_mech:
                return mech

        raise ValueError("No marketplace mech address found")

    def _handle_done_task(self, task_result: Any) -> None:
        """Handle done tasks"""
        executed_at = _iso_z(datetime.now(timezone.utc))
        executing_task = cast(Dict[str, Any], self._executing_task)
        self.context.logger.info(f"Handling done task {executing_task}.")
        req_id = executing_task.get("requestId", None)
        request_id_nonce = executing_task.get("requestIdWithNonce", None)
        mech_address = (
            executing_task.get("contract_address", None)
            or self._get_designated_marketplace_mech_address()
        )
        tool = executing_task.get("tool", None)
        model = executing_task.get("model", None)
        tool_params = executing_task.get("params", None)
        is_offchain = executing_task.get("is_offchain", False)
        client_error = (
            self._client_fault[0]
            if self._client_fault is not None and is_offchain
            else None
        )
        result_msg = (
            self._ipfs_error_reason
            or client_error
            or self._tool_error_reason
            or "Invalid response"
        )
        response = {
            "schema_version": RESPONSE_SCHEMA_VERSION,
            "requestId": req_id,
            "result": result_msg,
            "tool": tool,
            "executed_at": executed_at,
        }
        task_executor = self.context.agent_address
        self._done_task = {
            "request_id": req_id,
            "mech_address": mech_address,
            "task_executor_address": task_executor,
            "tool": tool,
            "request_id_nonce": request_id_nonce,
            "is_offchain": is_offchain,
            **executing_task,
        }

        # compute tool execution duration before building metadata
        # if tool exec start time is 0.0, set to current time
        # it can be 0.0 if _prepare_task was not called due to other checks such as tool not valid
        # or stepping in but tool not found or tool to pricing not found for dynamic mechs
        tool_exec_time_duration = time.perf_counter() - (
            self.tool_execution_start_time or time.perf_counter()
        )

        execution_succeeded = task_result is not None and len(task_result) >= 5
        if execution_succeeded:
            # task succeeded — unpack based on tuple length
            # 6-tuple: tool returned used_params (new contract)
            # 5-tuple: tool did not return used_params (old contract)
            if len(task_result) == 6:
                (
                    deliver_msg,
                    prompt,
                    transaction,
                    counter_callback,
                    used_params,
                    keychain,
                ) = task_result
            else:
                deliver_msg, prompt, transaction, counter_callback, keychain = (
                    task_result
                )
                used_params = None
            cost_dict = {}
            actual_model = None
            if counter_callback is not None:
                cost_dict = cast(TokenCounterCallback, counter_callback).cost_dict
                actual_model = cast(TokenCounterCallback, counter_callback).actual_model
            # prefer runtime params reported by the tool, fall back to component.yaml
            resolved_params = used_params if used_params is not None else tool_params
            metadata = {
                "model": actual_model or model,
                "tool": tool,
                "tool_hash": self._tools_to_package_hash.get(tool or ""),
                "execution_latency_ms": int(tool_exec_time_duration * 1000),
            }
            if resolved_params is not None:
                metadata["params"] = resolved_params
            response = {
                **response,
                "result": deliver_msg,
                "prompt": prompt,
                "cost_dict": cost_dict,
                "metadata": metadata,
                "is_offchain": is_offchain,
            }
            self._done_task["transaction"] = transaction

            # update the keychain, it's possible that rotations happened
            # we want to use the most up-to-date key priority
            self._keychain = keychain
        self.context.logger.info(
            f"Request id {req_id!r} with {tool=}, took {tool_exec_time_duration} seconds to complete execution. "
            f"Request's result:\n{task_result}"
        )
        # reset the time counter used to measure time taken to execute the task
        self.tool_execution_start_time = 0.0
        source = _source_label(executing_task)
        self.mech_metrics.observe_histogram(
            self.mech_metrics.mech_tool_execution_time,
            tool_exec_time_duration,
            tool=tool,
            source=source,
        )
        # Start the time counter to measure time taken to deliver the task
        self.tool_deliver_start_time = time.perf_counter()
        self.mech_metrics.inc_counter(
            self.mech_metrics.mech_tasks_completed_total, tool=tool, source=source
        )
        run_failed = (
            self._invalid_request
            or not execution_succeeded
            or response.get("result") is None
        )
        if run_failed and not self._task_failure_counted:
            self._count_task_failure(tool, FAILURE_REASON_EXECUTION_FAILED)

        if is_offchain:
            # Off-chain path: skip the IPFS upload so the response stays private
            # and commit a locally-computed CIDv1 instead. This is a bare
            # single-block file CID; it intentionally differs from the on-chain
            # path's directory-wrapped CID (see utils/local_cid.py). The on-chain
            # commitment derivation (to_multihash, inside _finalize_done_task) is
            # otherwise identical.
            # A run without an answer still settles: the requester is charged
            # by who caused the failure (``_price_failed_run``) and polls the
            # error, not a result.
            fault: Optional[Fault] = None
            metric_reason = OFFCHAIN_FAILURE_EXECUTION_FAILED
            error = ""
            if self._invalid_request or not execution_succeeded:
                if self._client_fault is not None:
                    fault, metric_reason = FAULT_CLIENT, self._client_fault[1]
                else:
                    fault = FAULT_MECH
                error = cast(str, response.get("result") or "task execution failed")
            elif response.get("result") is None:
                fault, metric_reason, error = (
                    FAULT_MECH,
                    OFFCHAIN_FAILURE_NO_RESULT,
                    NO_RESULT_ERROR,
                )
            failure_base = dict(response)
            if fault is not None:
                response = _failed_response(response, error, fault)
            try:
                # content_bytes is exactly what the CID commits to. The serving
                # payload below carries this same object verbatim under
                # "response" (envelope fields hang outside it), so a client that
                # re-derives compute_cidv1(json.dumps(stored["response"]))
                # reproduces content_cid byte-for-byte and can verify the
                # delivery against the on-chain commitment. json.dumps round-trips
                # stably here (default separators, dict insertion order is
                # preserved through JSON), matching the on-chain path which also
                # content-addresses json.dumps(response).
                content_bytes = json.dumps(response).encode("utf-8")
                local_cid = compute_cidv1(content_bytes)
            except (ValueError, TypeError) as exc:
                # compute_cidv1 raises ValueError above the single-block bound;
                # json.dumps raises TypeError (non-serializable) / ValueError
                # (circular ref). The run then settles as a mech-fault failure
                # whose response holds only the scalar envelope fields and a
                # capped error. Only if even that cannot be addressed is the
                # request rejected, uncharged.
                self.context.logger.error(
                    f"Off-chain CID computation failed for request {req_id}: {exc}"
                )
                fault, metric_reason = FAULT_MECH, OFFCHAIN_FAILURE_CID_FAILED
                error = f"cid computation failed: {exc}"[:MAX_TOOL_ERROR_CHARS]
                base = {
                    key: failure_base.get(key)
                    for key in ("schema_version", "requestId", "tool", "executed_at")
                }
                response = _failed_response(base, error, fault)
                try:
                    content_bytes = json.dumps(response).encode("utf-8")
                    local_cid = compute_cidv1(content_bytes)
                except (ValueError, TypeError):
                    self._record_offchain_failure(
                        str(req_id), error, metric_reason=OFFCHAIN_FAILURE_CID_FAILED
                    )
                    return
            self.context.logger.info(
                f"Off-chain response for request {req_id} kept private; "
                f"local CID {local_cid}."
            )
            # Off-chain return channel: the response was not uploaded to IPFS, so
            # persist it under offchain_request_responses for /fetch_offchain_info
            # to serve. The committed object is kept verbatim under "response"
            # (the exact bytes hashed into content_cid); request_id / status /
            # content_cid are envelope fields kept outside it so they don't
            # perturb the hash. Without this the poll falls back to the done_task,
            # which carries the CID/multihash but not the result/prompt/cost_dict.
            # ``req_id`` is now an ``int`` for off-chain tasks (see the
            # ingress-coercion comment in
            # :mod:`task_execution.handlers._enqueue_offchain_request`),
            # so the previous ``cast(str, req_id)`` was a runtime no-op
            # that let an ``int`` land as the key of a ``str``-typed
            # dict — ``/fetch_offchain_info`` then couldn't find the
            # response and the requester polled ``{}`` forever while
            # ``deliverWithSignatures`` still charged them on chain.
            # ``str(req_id)`` performs the real conversion.
            request_id_str = str(req_id)
            envelope: Dict[str, Any] = {"request_id": request_id_str, "status": "ok"}
            if fault is not None:
                envelope = {
                    "request_id": request_id_str,
                    "status": "failed",
                    "error": error,
                    "fault": fault,
                }
            self.context.shared_state.setdefault(OFFCHAIN_REQUEST_RESPONSES, {})[
                request_id_str
            ] = {**envelope, "content_cid": local_cid, "response": response}
            if fault is None:
                self._record_offchain_delivery(executing_task, tool)
            else:
                self._count_offchain_failure(metric_reason, fault, tool)
            # Mirror the (request, response) preimage into the durable buffer
            # after the in-memory return channel is populated. The response
            # stays private (not on IPFS), so this is the operator's only audit
            # copy; the sweeper prunes it after the retention window. No-op
            # unless preimage retention is enabled; failures are logged but
            # don't block the in-memory return channel above.
            self._buffer_preimage_settlement(
                request_id_str,
                content_bytes.decode("utf-8", errors="replace"),
                local_cid,
                preimage_buffer.STATUS_DELIVERED,
            )
            self._finalize_done_task(local_cid, response=response, fault=fault)
            return

        msg, dialogue = self._build_ipfs_store_file_req(
            {str(req_id): json.dumps(response)}
        )
        callback = functools.partial(
            self._handle_store_response, response=response, req_id=req_id
        )
        self._task_ipfs_nonce = self.send_message(msg, dialogue, callback)

    def _restart_executor(self) -> None:
        """Restarts the executor."""
        self._executor.stop()
        self._executor.join(timeout=10.0)
        # create a new executor
        self._executor = ProcessPool(max_workers=1)

    def _handle_timeout_task(self, error_reason: Optional[str] = None) -> None:
        """Handle timeout tasks.

        :param error_reason: optional underlying error reason (e.g. an IPFS
            timeout detail) to include in the terminal delivery when
            ``timeout_limit`` has been reached. When provided, this takes
            precedence over any previously set ``_ipfs_error_reason``.
        :returns: None
        """
        # Preserve the reason across the reset below so that, if we end
        # up delivering a terminal result due to timeout_limit, the
        # message reflects the underlying cause instead of only the
        # generic "timed out N times" string.
        preserved_reason = error_reason or self._ipfs_error_reason
        self._drop_task_ipfs_request()
        self.params.in_flight_req = False
        self.params.is_cold_start = False
        self._request_handling_deadline = None
        self._ipfs_error_reason = None
        # reset all times
        self.tool_preparation_start_time = 0.0
        self.tool_execution_start_time = 0.0

        executing_task = cast(Dict[str, Any], self._executing_task)
        req_id = executing_task.get("requestId", None)

        # Off-chain ``requestId`` is coerced to ``int`` at accept time
        # (see ``handlers._enqueue_offchain_request``), so a wire
        # ``request_id`` of ``"0"`` is falsy under this check.
        # Routing through ``_reset_executing_task`` keeps the
        # accepted-nonce discard uniform across every drop path.
        if not req_id:
            self.context.logger.error(
                "Request id not found inside executing task for handle timedout task."
            )
            self._reset_executing_task()
            return None

        # Prometheus has no way to remove/clear metrics, so we set to default 0
        self.mech_metrics.set_gauge(
            self.mech_metrics.mech_tasks_inflight,
            0,
        )
        tool = executing_task.get("tool", None)
        self.count_timeout(req_id)
        self.context.logger.info(f"Task timed out for request {req_id}")
        self.context.logger.info(
            f"Task {req_id} has timed out {self.request_id_to_num_timeouts[req_id]} times."
        )
        self.mech_metrics.inc_counter(
            metric=self.mech_metrics.mech_tasks_timed_out_total,
            tool=tool,
            source=_source_label(executing_task),
        )
        if self._async_result:
            async_result = cast(Future, self._async_result)
            async_result.cancel()

        # we restart the executor in case of a timeout.
        # we do this because its possible the .cancel() call above is not respected
        # by the executor. Since we only have 1 process running at a time, this would
        # mean that the task being executed next would be queued. We want to avoid this.
        self.context.logger.info("Restarting executor.")
        self._restart_executor()

        # check if we can add the task to the end of the queue
        if self.timeout_limit_reached(req_id):
            # added to end of queue
            self.context.logger.info(
                f"Task {req_id} has reached the timeout limit of{self.params.timeout_limit}. "
                f"It won't be added to the end of the queue again."
            )
            base_msg = (
                f"Task timed out {self.params.timeout_limit} times during execution."
            )
            terminal_msg = (
                f"{base_msg} Last detail: {preserved_reason}"
                if preserved_reason
                else f"{base_msg} "
            )
            # _handle_done_task uses _ipfs_error_reason as the "result"
            # field of the on-chain response on the failure path.
            self._ipfs_error_reason = terminal_msg
            task_result = (
                terminal_msg,
                "",
                None,
                None,
            )
            return self._handle_done_task(task_result)

        self.context.logger.info(f"Adding task {req_id} to the end of the queue.")
        self.pending_tasks.append(executing_task)
        self._executing_task = None
        self._async_result = None
        return None

    def _handle_get_task(self, message: IpfsMessage, dialogue: Dialogue) -> None:
        """Handle the response from ipfs for a task request."""
        if (
            self._request_handling_deadline
            and time.time() > self._request_handling_deadline
        ):
            self.context.logger.warning(
                "Task data arrived after deadline. "
                "Skipping tool execution and cleaning up."
            )
            # Route through ``_reset_executing_task`` so the accepted-
            # nonce discard runs on this drop branch, matching every
            # other terminal branch on the off-chain path.
            self.tool_preparation_start_time = 0.0
            self._reset_executing_task()
            return

        executing_task = cast(Dict[str, Any], self._executing_task)
        req_id = executing_task.get("requestId", "unknown")
        total_bytes = sum(
            (
                len(content)
                if isinstance(content, (bytes, bytearray))
                else len(content.encode("utf-8"))
            )
            for content in message.files.values()
        )
        if total_bytes > IPFS_MAX_TASK_BYTES:
            self.context.logger.warning(
                f"IPFS task payload for request {req_id} is "
                f"{total_bytes} bytes, exceeds cap of {IPFS_MAX_TASK_BYTES}. "
                f"Skipping request."
            )
            self._fail_as_client_fault(
                f"request metadata is {total_bytes} bytes, over the "
                f"{IPFS_MAX_TASK_BYTES} byte limit"
            )
            return

        try:
            task_data = [
                load_request_metadata(content) for content in message.files.values()
            ][0]
        except (ValueError, IndexError, TypeError) as e:
            self.context.logger.warning(
                f"Malformed IPFS content for request {req_id}: {e}. "
                f"Skipping request."
            )
            self._fail_as_client_fault("request metadata is not valid JSON")
            return
        is_data_valid = (
            task_data
            and isinstance(task_data, dict)
            and isinstance(task_data.get("prompt"), str)
            and isinstance(task_data.get("tool"), str)
        )  # pylint: disable=C0301

        if not is_data_valid:
            self.context.logger.warning(f"Invalid {task_data=} for {executing_task=}.")
            self._fail_as_client_fault(
                "request metadata must be a JSON object with string "
                "'prompt' and 'tool' fields"
            )
            return

        prompt_bytes = prompt_byte_length(task_data["prompt"])
        max_prompt_bytes = self.params.max_prompt_bytes
        if prompt_bytes > max_prompt_bytes:
            self.context.logger.warning(
                f"Prompt for request {req_id} is {prompt_bytes} bytes, "
                f"exceeds cap of {max_prompt_bytes}. Skipping request."
            )
            self._fail_as_client_fault(
                f"prompt is {prompt_bytes} bytes, over the {max_prompt_bytes} "
                "byte limit"
            )
            return

        if len(task_data["tool"]) > MAX_TOOL_CHARS:
            self.context.logger.warning(
                f"Invalid tool field for request {req_id}. Skipping request."
            )
            self._fail_as_client_fault(
                f"tool must be a string of at most {MAX_TOOL_CHARS} characters"
            )
            return

        # ``None`` counts as no model named.
        model = task_data.get("model")
        if model is not None and (
            not isinstance(model, str) or len(model) > MAX_MODEL_CHARS
        ):
            self.context.logger.warning(
                f"Invalid model field for request {req_id}. Skipping request."
            )
            self._fail_as_client_fault(
                f"model must be a string of at most {MAX_MODEL_CHARS} characters"
            )
            return

        self.context.shared_state.setdefault(IN_MEMORY_REQUESTS, {})[str(req_id)] = (
            json.dumps(task_data)
        )

        my_mech = self._get_designated_marketplace_mech_address().lower()
        exec_prio = str(executing_task.get("priorityMech", "")).lower()
        # Off-chain tasks never carry ``priorityMech`` (the field is set
        # by the on-chain contract call reader; the accept path does not
        # populate it), so ``stepping_in`` evaluates to True for every
        # off-chain task and the tool-not-installed drop below always
        # fires for a typo'd tool name. Off-chain that request settles as a
        # client-fault failure, so the client polls a definitive outcome and
        # the sender's nonce moves on to the settling set like any other.
        stepping_in = exec_prio != my_mech
        tool_name = task_data["tool"]
        if stepping_in and tool_name not in self._tools_to_package_hash:
            rid = int(executing_task["requestId"])
            self._ignored_request_ids.add(rid)
            reason = f"Cannot step in. Tool {tool_name} is not installed. Ignoring request {rid}."
            self.context.logger.info(reason)
            self._count_task_failure(tool_name, FAILURE_REASON_TOOL_NOT_INSTALLED)
            if bool(executing_task.get("is_offchain", False)):
                self._fail_as_client_fault(
                    f"tool {tool_name} is not available on this mech",
                    OFFCHAIN_FAILURE_TOOL_NOT_INSTALLED,
                )
                self.tool_preparation_start_time = 0.0
                return
            # Prometheus has no way to remove/clear metrics, so we set to default 0
            self.mech_metrics.set_gauge(
                self.mech_metrics.mech_tasks_inflight,
                0,
            )
            self._reset_executing_task()
            # reset the time counter used to measure time taken to prepare the task
            self.tool_preparation_start_time = 0.0
            return

        if tool_name in self._tools_to_package_hash:
            tool_pricing = self._tools_to_pricing.get(tool_name)
            if tool_pricing is not None:
                req_id_delivery_rate = self.request_id_to_delivery_rate_info[
                    executing_task["requestId"]
                ]
                if req_id_delivery_rate < tool_pricing:
                    reason = f"Requested pricing invalid. Actual {req_id_delivery_rate}, needed {tool_pricing}."
                    self.context.logger.warning(reason)
                    self._count_task_failure(tool_name, FAILURE_REASON_PRICING_INVALID)
                    self._fail_as_mech_fault(
                        f"tool {tool_name} is priced at {tool_pricing}, above "
                        f"the signed delivery rate {req_id_delivery_rate}"
                    )
                    # reset the time counter used to measure time taken to prepare the task
                    self.tool_preparation_start_time = 0.0
                    return

            rid = int(executing_task["requestId"])
            # fetch the time duration for tool preparation to complete
            tool_prep_time_duration = (
                time.perf_counter() - self.tool_preparation_start_time
            )
            self.context.logger.info(
                f"Request id {rid} with {tool_name=} took {tool_prep_time_duration} seconds to prepare."
            )
            # reset the time counter used to measure time taken to prepare the task
            self.tool_preparation_start_time = 0.0
            self.mech_metrics.observe_histogram(
                self.mech_metrics.mech_tool_preparation_time,
                tool_prep_time_duration,
                tool=tool_name,
                source=_source_label(executing_task),
            )
            # Start the time counter to measure time taken to execute the task
            self.tool_execution_start_time = time.perf_counter()
            self._prepare_task(task_data)
        else:
            # Unknown tool and we're the priority mech -> store stub (existing behavior)
            executing_task["tool"] = tool_name
            reason = f"Tool {tool_name} is not valid."
            self.context.logger.warning(reason)
            self._count_task_failure(tool_name, FAILURE_REASON_TOOL_INVALID)
            self._fail_as_client_fault(reason)
            # reset the time counter used to measure time taken to prepare the task
            self.tool_preparation_start_time = 0.0

    def _count_task_failure(self, tool: Optional[str], reason: FailureReason) -> None:
        """Count the current task once in ``mech_tasks_failed_total``.

        :param tool: the tool the task named.
        :param reason: bounded ``reason`` label value.
        """
        self.mech_metrics.inc_counter(
            metric=self.mech_metrics.mech_tasks_failed_total,
            tool=tool,
            reason=reason,
            source=_source_label(self._executing_task),
        )
        self._task_failure_counted = True

    def _fail_as_client_fault(
        self,
        error: str,
        metric_reason: OffchainFailureReason = OFFCHAIN_FAILURE_INVALID_REQUEST,
    ) -> None:
        """Mark the executing task failed because of what the request asked for.

        The task skips execution. Off-chain it settles as a client-fault
        failure carrying ``error``.

        :param error: the error the requester sees.
        :param metric_reason: bounded ``reason`` label for the failure counter.
        """
        self._client_fault = (error, metric_reason)
        self._invalid_request = True

    def _fail_as_mech_fault(self, error: str) -> None:
        """Mark the executing task failed, before it ran, for a mech-side reason.

        Requests whose signed rate is below the tool price are refused at
        acceptance, so a price above the signed rate at run time means the
        operator changed pricing in between. Off-chain the task settles as a
        mech-fault failure carrying ``error``; the on-chain text is unchanged.

        :param error: the error an off-chain requester sees.
        """
        if self._executing_task is not None and self._executing_task.get(
            "is_offchain", False
        ):
            self._tool_error_reason = error
        self._invalid_request = True

    def _submit_task(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Submit a task with a hard per-call timeout via Pebble."""
        try:
            return self._executor.schedule(  # type: ignore[attr-defined]
                fn,
                args=args,
                kwargs=kwargs,
                timeout=float(self.params.task_deadline),
            )
        except Exception:
            self.context.logger.warning("Executor is broken. Restarting...")
            self._restart_executor()
            return self._executor.schedule(  # type: ignore[attr-defined]
                fn,
                args=args,
                kwargs=kwargs,
                timeout=float(self.params.task_deadline),
            )

    def _get_executing_task_result(self) -> Any:
        """Get the executing task result (convert Pebble errors to your 5-tuple)."""
        if self._executing_task is None:
            self.context.logger.warning("No executing task found to get a result from.")
            return None

        if self._invalid_request:
            self.context.logger.warning(
                "Cannot get executing task result for invalid request."
            )
            return None

        if self._async_result is None:
            self.context.logger.warning(
                f"No result found for the executing task: {self._executing_task}."
            )
            return None

        try:
            return self._async_result.result()
        except TimeoutError as e:
            self.context.logger.warning(f"Task expired: {e}")
        except Exception as e:
            self.context.logger.error(f"Exception during task: {e}")
            self._tool_error_reason = _tool_error_reason(e, self._keychain)
            if _exception_type_name(e) == CLIENT_FAULT_EXCEPTION:
                self._client_fault = (
                    self._tool_error_reason,
                    OFFCHAIN_FAILURE_INVALID_REQUEST,
                )

    def _prepare_task(self, task_data: Dict[str, Any]) -> None:
        """Prepare the task."""
        executing_task = cast(Dict[str, Any], self._executing_task)
        self.context.logger.info(
            f"Preparing tool task: {executing_task} with data: {task_data}"
        )
        tool_task = AnyToolAsTask()
        tool_py, callable_method, component_yaml = self._all_tools[task_data["tool"]]
        tool_params = component_yaml.get("params", {})
        task_data["tool_py"] = tool_py
        task_data["callable_method"] = callable_method
        task_data["api_keys"] = self._keychain
        task_data["counter_callback"] = TokenCounterCallback()
        task_data["model"] = task_data.get(
            "model", tool_params.get("default_model", None)
        )
        future = self._submit_task(tool_task.execute, **task_data)
        executing_task["timeout_deadline"] = time.time() + self.params.task_deadline
        executing_task["tool"] = task_data["tool"]
        executing_task["model"] = task_data.get(
            "model", tool_params.get("default_model", None)
        )
        executing_task["params"] = tool_params
        self._async_result = cast(Optional[Future], future)

    def _build_ipfs_message(
        self,
        performative: IpfsMessage.Performative,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Tuple[IpfsMessage, IpfsDialogue]:
        """Builds an IPFS message."""
        ipfs_dialogues = cast(IpfsDialogues, self.context.ipfs_dialogues)
        message, dialogue = ipfs_dialogues.create(
            counterparty=str(IPFS_CONNECTION_ID),
            performative=performative,
            timeout=timeout,
            **kwargs,
        )
        return message, dialogue

    def _build_ipfs_store_file_req(  # pylint: disable=too-many-arguments
        self,
        filename_to_obj: Dict[str, str],
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Tuple[IpfsMessage, IpfsDialogue]:
        """Builds a STORE_FILES ipfs message."""
        message, dialogue = self._build_ipfs_message(
            performative=IpfsMessage.Performative.STORE_FILES,  # type: ignore
            files=filename_to_obj,
            timeout=timeout,
            **kwargs,
        )
        return message, dialogue

    def _build_ipfs_get_file_req(
        self,
        ipfs_hash: str,
        timeout: Optional[float] = None,
    ) -> Tuple[IpfsMessage, IpfsDialogue]:
        """
        Builds a GET_FILES IPFS request.

        :param ipfs_hash: the ipfs hash of the file/dir to download.
        :param timeout: timeout for the request.
        :returns: the ipfs message, and its corresponding dialogue.
        """
        message, dialogue = self._build_ipfs_message(
            performative=IpfsMessage.Performative.GET_FILES,  # type: ignore
            ipfs_hash=ipfs_hash,
            timeout=timeout,
        )
        return message, dialogue

    def _handle_store_response(
        self,
        message: IpfsMessage,
        dialogue: Dialogue,
        response: Optional[Dict[str, Any]] = None,
        req_id: Any = None,
    ) -> None:
        """Handle the response from ipfs for a store response request."""
        if not self._executing_task:
            self.context.logger.error(
                "No executing task found while trying to handle a store response from IPFS."
            )
            return

        live_req_id = self._executing_task["requestId"]
        if req_id is not None and live_req_id != req_id:
            # Stale callback from a previously-executed task that has since been
            # timed out or swapped out. Dropping it prevents cross-task
            # misattribution of the response and the CID.
            self.context.logger.warning(
                "Discarding stale IPFS store callback for request %s; "
                "current executing task is %s.",
                req_id,
                live_req_id,
            )
            return

        ipfs_hash = to_v1(message.ipfs_hash)
        self.context.logger.info(
            f"Response for request {live_req_id} stored on IPFS with hash {ipfs_hash}."
        )
        self._finalize_done_task(ipfs_hash, response=response)

    def _measured_cost_in_asset_units(self, done_task: Dict[str, Any]) -> Optional[int]:
        """Tool spend from ``cost_dict`` in payment-asset units; None if none reported."""
        cost_dict = done_task.get("cost_dict")
        if not isinstance(cost_dict, dict):
            return None
        total_cost = cost_dict.get("total_cost")
        if total_cost is None:
            return None
        if (
            isinstance(total_cost, bool)
            or not isinstance(total_cost, (int, float))
            or not math.isfinite(total_cost)
            or total_cost < 0
        ):
            self.context.logger.warning(
                f"Ignoring unusable total_cost {total_cost!r} for request "
                f"{done_task.get('request_id')}."
            )
            return None
        # A callback the tool never invoked still carries the zeroed default
        # dict; that is "not measured", not a free run.
        if total_cost == 0 and not cost_dict.get("total_tokens"):
            return None
        # A call the table could not price, and that reported no cost of its
        # own, leaves the sum short: treat the whole measurement as missing.
        if cost_dict.get("unpriced_calls"):
            self.context.logger.warning(
                f"Cost for request {done_task.get('request_id')} is incomplete: "
                f"{cost_dict['unpriced_calls']} call(s) to an unpriced model; "
                "charging the floor or the least accepted for the tool."
            )
            return None
        usd = Decimal(str(total_cost))
        scaled = usd * (10**self.params.payment_token_decimals)
        return int(scaled.to_integral_value(rounding=ROUND_CEILING))

    def _price_done_task(
        self, done_task: Dict[str, Any], cap: Optional[int]
    ) -> Optional[int]:
        """Price for a done task: the grossed-up cost or the tool floor, up to the cap.

        A run with neither a measured cost nor a floor is charged the least
        the mech accepts for the tool (``accepted_minimum_cap``): an unmeasured
        cost says nothing about what the run cost. No run is priced below the
        minimum charge.

        :param done_task: the done task, carrying ``cost_dict`` (V), ``tool``
            and ``dynamic_tool_cost`` (the floor) when set.
        :param cap: the rate the requester signed, or None when unknown.
        :return: the rate in payment-asset units, at least the minimum charge
            and never above ``cap``; None without a cap.
        """
        if cap is None:
            return None
        request_id = done_task.get("request_id")
        candidates: List[int] = []
        measured = self._measured_cost_in_asset_units(done_task)
        decimals = self.params.payment_token_decimals
        fixed = fixed_share_in_asset_units(self.params)
        fee_bp = self.params.marketplace_fee_bp
        floor = done_task.get("dynamic_tool_cost")
        done_task["pricing"] = {
            "measured_cost": measured,
            "fixed_cost": fixed,
            "marketplace_fee_bp": fee_bp,
            "tool_floor": None if floor is None else int(floor),
            "payment_token_decimals": decimals,
        }
        if measured is not None:
            candidates.append(gross_up_for_fee(measured + fixed, fee_bp))
        if floor is not None:
            candidates.append(int(floor))
        tool = done_task.get("tool")
        if not candidates:
            accepted = accepted_minimum_cap(
                self.params,
                tool,
                self._marketplace_mech_delivery_rate(),
                bool(
                    self.context.shared_state.get(
                        preimage_buffer.CAP_AND_ACTUAL_ENABLED, False
                    )
                ),
            )
            self.context.logger.info(
                f"No measured cost or tool floor for request {request_id}; "
                f"charging the least accepted for the tool, {accepted}."
            )
            candidates.append(accepted)
        price = max(candidates + [minimum_charge(self.params, tool)])
        if price > cap:
            self.context.logger.warning(
                f"Price {price} for request {request_id} exceeds the signed cap "
                f"{cap}; clamping to the cap."
            )
            return cap
        return price

    def _marketplace_mech_delivery_rate(self) -> Optional[int]:
        """Return the marketplace mech's configured delivery rate, if any."""
        try:
            mech = self._get_designated_marketplace_mech_address()
        except ValueError:
            return None
        rates = {
            address.lower(): rate
            for address, rate in self.params.mech_to_max_delivery_rate.items()
        }
        rate = rates.get(mech.lower())
        return None if rate is None else int(rate)

    def _price_failed_run(
        self, done_task: Dict[str, Any], cap: Optional[int], fault: Fault
    ) -> Optional[int]:
        """Price for an off-chain run that produced no answer, set by its fault.

        A client fault is charged the signed cap. A mech fault is charged the
        mech's minimum charge (``minimum_charge``), never above the cap; what
        the tool reported spending is not counted. A run skipped before the
        tool started is not charged the tool floor.

        :param done_task: the done task, carrying ``tool`` and
            ``dynamic_tool_cost`` (the floor) when set.
        :param cap: the rate the requester signed, or None when unknown.
        :param fault: who caused the failure.
        :return: the rate in payment-asset units; None without a cap.
        """
        if cap is None:
            return None
        tool_ran = not self._invalid_request
        floor = done_task.get("dynamic_tool_cost") if tool_ran else None
        done_task["pricing"] = {
            "measured_cost": None,
            "fixed_cost": fixed_share_in_asset_units(self.params),
            "marketplace_fee_bp": self.params.marketplace_fee_bp,
            "tool_floor": None if floor is None else int(floor),
            "payment_token_decimals": self.params.payment_token_decimals,
        }
        if fault == FAULT_CLIENT:
            return cap
        tool = done_task.get("tool")
        charged_tool = tool if tool and tool_ran else None
        return min(minimum_charge(self.params, charged_tool), cap)

    def _charged_delivery_rate(
        self,
        done_task: Dict[str, Any],
        is_offchain: bool,
        cap: Optional[int],
        price: Optional[int],
        fault: Optional[Fault] = None,
    ) -> Tuple[Optional[int], Optional[str]]:
        """The rate settlement will charge for this task, and the rule that set it.

        :param done_task: the done task, carrying ``dynamic_tool_cost`` when set.
        :param is_offchain: whether the task settles through a signed delivery.
        :param cap: the rate the requester signed, or None when unknown.
        :param price: the cap-and-actual price, already clamped to ``cap``.
        :param fault: who caused the failure of a run with no answer, if any.
        :return: the amount the matching settlement path charges and its
            ``pricing_mode`` label; ``(None, None)`` without a signed rate.
        """
        if cap is None:
            return None, None
        if is_offchain:
            cap_and_actual = self.context.shared_state.get(
                preimage_buffer.CAP_AND_ACTUAL_ENABLED, False
            )
            if cap_and_actual and price is not None:
                if fault == FAULT_MECH:
                    return price, PRICING_FAILED_FLOOR
                if fault == FAULT_CLIENT:
                    return price, PRICING_SIGNED_CAP
                return price, PRICING_CAP_AND_ACTUAL
            return cap, PRICING_SIGNED_CAP
        # On-chain, only the NVM deliver carries a per-request rate (the tool
        # floor); every other mech is charged its own max delivery rate.
        floor = done_task.get("dynamic_tool_cost")
        if floor is not None and self._mech_is_nvm():
            return int(floor), PRICING_NVM_FLOOR
        max_rates = self.params.mech_to_max_delivery_rate
        rate = int(next(iter(max_rates.values()))) if max_rates else cap
        return rate, PRICING_ONCHAIN_MAX

    def _warn_once_on_default_decimals(self, is_offchain: bool) -> None:
        """Warn once when cap-and-actual prices with the default 18 decimals.

        18 is right for native and 18-decimal tokens and wrong for USDC-like
        assets, so a deployment that never set ``PAYMENT_TOKEN_DECIMALS`` is
        called out the first time the flag-on price path runs.

        :param is_offchain: whether the task settles through a signed delivery.
        """
        if self._decimals_warned or not is_offchain:
            return
        if not self.context.shared_state.get(preimage_buffer.CAP_AND_ACTUAL_ENABLED):
            return
        self._decimals_warned = True
        if self.params.payment_token_decimals == 18:
            self.context.logger.warning(
                "cap_and_actual_enabled is on with payment_token_decimals=18 (the "
                "default); confirm this matches the mech's payment asset."
            )

    def _mech_is_nvm(self) -> bool:
        """Whether the mech's payment type is one of the NVM subscription types."""
        payment_model = self.payment_model
        if not isinstance(payment_model, (bytes, bytearray)):
            return False
        return payment_model.hex() in (PAYMENT_TYPE_NATIVE_NVM, PAYMENT_TYPE_TOKEN_NVM)

    def _finalize_done_task(
        self,
        cid: str,
        response: Optional[Dict[str, Any]] = None,
        fault: Optional[Fault] = None,
    ) -> None:
        """Apply the CID to the in-flight done_task and publish it.

        Shared by the on-chain path (CID from a real IPFS store response) and the
        off-chain path (CID computed locally). Updates pricing / mech address /
        task_result, appends to done_tasks under the lock, and resets the
        executing-task slot. The CID is converted to the multihash shape only
        after the done_task validity check passes, so an invalid done_task takes
        the early-reset branch cleanly.

        :param cid: the multibase-encoded CIDv1 to record on chain via
            ``task_result``.
        :param response: the tool response envelope the predict-api event builder
            needs. Both call sites pass this in so the value flows down the
            synchronous stack rather than round-tripping through ``shared_state``.
        :param fault: who caused the failure of an off-chain run that produced
            no answer; None for a run with an answer and on the on-chain path.
        """
        executing_task = self._executing_task
        if executing_task is None:
            # Two entry points call this now; if the slot was already cleared
            # there is nothing to finalize. Guard turns a None-deref into a log.
            self.context.logger.warning(
                "_finalize_done_task called with no executing task; skipping."
            )
            return
        req_id = cast(Dict[str, Any], executing_task)["requestId"]
        is_offchain = bool(executing_task.get("is_offchain", False))
        self.set_last_executed_task(req_id)
        done_task = cast(Dict[str, Any], self._done_task)
        if done_task is None or not isinstance(done_task, Dict):
            self.context.logger.error(
                f"Invalid done task format. Expected Dict. Actual: {done_task}"
            )
            if is_offchain:
                # On-chain has other fallbacks; off-chain the polling client would
                # otherwise never learn this failed, so emit a definitive
                # rejection (which also resets the task slot).
                self._record_offchain_failure(
                    str(req_id),
                    "invalid done task",
                    metric_reason=OFFCHAIN_FAILURE_INVALID_DONE_TASK,
                )
                return
            self._reset_executing_task()
            return

        task_result = to_multihash(cid)
        # The run's cost and the tool floor are the mech's own values, or absent.
        done_task.pop("cost_dict", None)
        done_task.pop("dynamic_tool_cost", None)
        if response is not None and isinstance(response.get("cost_dict"), dict):
            done_task["cost_dict"] = response["cost_dict"]
        tool = str(done_task.get("tool"))
        dynamic_tool_cost = self._tools_to_pricing.get(tool)
        if dynamic_tool_cost is not None:
            self.context.logger.info(
                f"Tools to pricing found for tool {tool}. "
                f"Adding dynamic pricing of {dynamic_tool_cost} for request id {req_id}."
            )
            done_task["dynamic_tool_cost"] = dynamic_tool_cost
        signed_rate = executing_task.get(
            "request_delivery_rate", executing_task.get("delivery_rate")
        )
        cap = None if signed_rate is None else int(signed_rate)
        self._warn_once_on_default_decimals(is_offchain)
        if fault is None:
            price = self._price_done_task(done_task, cap)
        else:
            price = self._price_failed_run(done_task, cap, fault)
        if price is not None and "pricing" in done_task:
            done_task["pricing"]["computed_price"] = price
        actual_delivery_rate, pricing_mode = self._charged_delivery_rate(
            done_task, is_offchain, cap, price, fault
        )
        if actual_delivery_rate is not None:
            done_task["actual_delivery_rate"] = actual_delivery_rate
            done_task["pricing"]["pricing_mode"] = pricing_mode
            computed = (
                "" if price == actual_delivery_rate else f" (computed price {price})"
            )
            failed = "" if fault is None else f" (failed run, {fault} fault)"
            self.context.logger.info(
                f"Delivery rate for task {req_id}: "
                f"{actual_delivery_rate}{computed}{failed}."
            )
            offchain_entry = self.context.shared_state.get(
                OFFCHAIN_REQUEST_RESPONSES, {}
            ).get(str(req_id))
            if offchain_entry is not None:
                offchain_entry["delivery_rate"] = actual_delivery_rate
        mech_address = self._get_designated_marketplace_mech_address()
        mech_config = self.params.mech_to_config[mech_address.lower()]
        done_task["is_marketplace_mech"] = mech_config.is_marketplace_mech
        done_task["task_result"] = task_result
        # store the time the task was added to done task list
        done_task["start_time"] = time.perf_counter()
        drop_request_body(done_task)
        predict_api_mode_enabled = self.params.use_offchain
        is_marketplace_delivery = bool(done_task.get("is_marketplace_mech"))
        predict_api_event: Optional[Dict[str, Any]] = None
        if predict_api_mode_enabled and (is_offchain or is_marketplace_delivery):
            event = self._build_predict_api_event(
                done_task=done_task,
                cid=cid,
                executing_task=cast(Dict[str, Any], executing_task),
                response=response,
            )
            events_by_id = self.context.shared_state.setdefault(PREDICT_API_EVENTS, {})
            # TTL sweep on write bounds cache growth even if settlement
            # is stuck and no post-settlement prune ever fires.
            cutoff = time.time() - PREDICT_API_EVENT_TTL_SECONDS
            stale = [
                rid
                for rid, entry in events_by_id.items()
                if not isinstance(entry, dict)
                or not isinstance(entry.get("written_at"), (int, float))
                or float(entry["written_at"]) < cutoff
            ]
            for rid in stale:
                events_by_id.pop(rid, None)
            events_by_id[str(req_id)] = {
                "event": event,
                "written_at": time.time(),
            }
            predict_api_event = event
        if is_offchain:
            # Attach the replay inputs to the durable preimage record (no-op
            # unless retention is enabled) so a restart between here and the
            # on-chain settlement / predict-api POST can re-run those steps
            # from disk. Must run before the append below: the done_task is
            # mutated in place by the settlement retry bookkeeping later.
            self._buffer_replay_inputs(str(req_id), done_task, predict_api_event)
        # add to done tasks, in thread safe way
        with self.done_tasks_lock:
            self.done_tasks.append(done_task)
        self.context.logger.info(f"Done task added to done tasks list: {done_task}.")
        # Off-chain success: drop the buffered request metadata so it can't grow
        # unbounded (on-chain tasks never populate it, so this is a no-op there).
        # .get keeps this safe if the handler-owned key was never initialised.
        # ``req_id`` is ``int`` post ingress coercion; the buffer is
        # ``str``-keyed by the handler (``Dict[str, str]`` at
        # ``handlers.py:776``), so the pop needs the ``str`` form or it
        # silently misses and leaks the full request JSON.
        self.context.shared_state.get(IN_MEMORY_REQUESTS, {}).pop(str(req_id), None)
        # Free the sender's outstanding-nonce slot so the handler-side
        # admission gate on the sender's next accept computes the correct
        # next-expected value (on_chain + outstanding_count). A no-op on
        # the on-chain path (which never populates the set).
        _release_outstanding_nonce(self.context.shared_state, executing_task)
        self._reset_executing_task()

    def _parse_timestamp_field(
        self, value: Any, field: str, req_id: Any
    ) -> Optional[datetime]:
        """Parse a timestamp field, warning when it is present but unusable.

        :param value: the raw value; ``None`` and ``""`` count as absent.
        :param field: the field name for the warning line.
        :param req_id: the request id for the warning line.
        :return: the parsed datetime, or ``None`` when absent or unusable.
        """
        parsed = _parse_timestamp(value)
        if parsed is None and value is not None and value != "":
            self.context.logger.warning(
                "%s=%r for req_id=%s is not a usable timestamp.", field, value, req_id
            )
        return parsed

    def _build_predict_api_event(
        self,
        *,
        done_task: Dict[str, Any],
        cid: str,
        executing_task: Dict[str, Any],
        response: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build the structured predict-api event payload from on-hand data.

        The post-settlement behaviour batches every event from one FSM round
        into a single signed POST to the predict-api data lake. Fields are
        populated best-effort from the buffered request metadata
        (``IN_MEMORY_REQUESTS``), the tool ``response`` dict threaded down
        from the caller, the in-flight ``executing_task``, and skill params.
        Optional fields that aren't readily available are left ``None``; the
        predict-api server accepts a NULL there. Required fields default to
        safe placeholders rather than blocking the row: a malformed event
        surfaces as a 422 when the predict-api write fires (and lands in the
        local replay buffer so it's recoverable), which is preferable to
        silently dropping analytics data.

        Datetimes are emitted as ISO 8601 strings with UTC offset so the
        predict-api ``AwareDatetime`` parser accepts them; mech ints (Unix
        seconds) are converted here so the structured event can ride the
        FSM consensus channel without round-tripping through a custom
        codec.

        :param done_task: the done-task dict appended to ``done_tasks``.
        :param cid: the locally-computed multibase CIDv1 for the response.
        :param executing_task: the original request dict from the handler.
        :param response: the tool response envelope threaded from the caller;
            carries ``result``, ``executed_at``, ``metadata`` and ``cost_dict``
            for the current task. Kept as a parameter so the value flows down
            the synchronous stack instead of round-tripping through
            ``shared_state``, which would otherwise open a stale-callback
            misattribution window.
        :return: a ``MechSettlementEvent``-shaped dict ready for FSM consensus
            replication and downstream signing in the post-tx behaviour.
        """
        req_id = done_task["request_id"]
        pricing = done_task.get("pricing") or {}
        request_id_str = str(req_id)
        # ``IN_MEMORY_REQUESTS`` is ``str``-keyed by the handler; ``req_id``
        # is ``int`` for off-chain tasks (see ingress coercion in
        # ``task_execution.handlers._enqueue_offchain_request``). Use the
        # ``str`` key or the get returns ``{}`` and the analytics row loses
        # the prompt / tool params / requested_at, falling back to safe
        # placeholders.
        request_data_raw = self.context.shared_state.get(IN_MEMORY_REQUESTS, {}).get(
            request_id_str, {}
        )
        # IPFS_DATA can land as either a parsed dict (normal handler path)
        # or a JSON-encoded string (some test fixtures and the historical
        # backfill path); normalise to dict here so downstream ``.get``
        # calls don't crash on a string.
        if isinstance(request_data_raw, (bytes, bytearray)):
            try:
                request_data_raw = request_data_raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                self.context.logger.warning(
                    "request_data for req_id=%s is non-UTF-8 bytes; "
                    "using empty payload: %s",
                    req_id,
                    exc,
                )
                request_data_raw = ""
        if isinstance(request_data_raw, str):
            try:
                request_data = (
                    load_request_metadata(request_data_raw) if request_data_raw else {}
                )
                if not isinstance(request_data, dict):
                    request_data = {"raw": request_data_raw}
            except (ValueError, TypeError):
                request_data = {"raw": request_data_raw}
        elif isinstance(request_data_raw, dict):
            request_data = request_data_raw
        else:
            request_data = {}
        # ``response`` is threaded from the caller (both off-chain and on-chain
        # finalize paths pass it in). Keeping the read local avoids the
        # stale-callback / cross-task misattribution window that a round-trip
        # through ``shared_state`` would open.
        response_data = response if isinstance(response, dict) else {}
        tool = str(done_task.get("tool") or "unknown")
        delivery_mech = str(
            done_task.get("mech_address") or self.params.mech_marketplace_address or ""
        )
        # The predict-api ``source`` derives from the per-task ``is_offchain``
        # flag: True → ``mech_offchain`` (paid HTTP path); False →
        # ``mech_onchain`` (the on-chain marketplace rails). This is the
        # only field that disambiguates the two paths on the predict-api
        # side; the per-row ``is_offchain`` boolean stays on the
        # response payload as well (the lake keeps both because the
        # ipfs_historical backfill describes either path).
        is_offchain_task = bool(executing_task.get("is_offchain", False))
        predict_api_source = "mech_offchain" if is_offchain_task else "mech_onchain"

        # `start_time` is a perf_counter() value (monotonic, not wall-clock),
        # not suitable as a delivered_at timestamp. Use the current wall-clock
        # at finalize as the best-effort delivered_at; the analytics ETL can
        # cross-correlate against the on-chain block timestamp if needed.
        # All three timestamps go through ``_iso_z`` so the canonical-JSON
        # bytes match the server's Pydantic round-trip (see helper docstring).
        now_iso = _iso_z(datetime.now(timezone.utc))
        executed_at_dt = self._parse_timestamp_field(
            response_data.get("executed_at"), "executed_at", req_id
        )
        executed_at_iso = now_iso if executed_at_dt is None else _iso_z(executed_at_dt)
        requested_at_dt = self._parse_timestamp_field(
            executing_task.get("enqueued_at_local"), "enqueued_at_local", req_id
        )
        if requested_at_dt is None:
            requested_at_dt = self._parse_timestamp_field(
                request_data.get("datetime") or request_data.get("requested_at"),
                "requested_at",
                req_id,
            )
        if requested_at_dt is None:
            self.context.logger.warning(
                "No usable requested_at for req_id=%s; using executed_at.", req_id
            )
            requested_at_iso = executed_at_iso
        else:
            requested_at_iso = _iso_z(requested_at_dt)

        # ``or``-chain would discard a legitimate ``0`` value (which is
        # both falsy and a valid nonce / delivery rate); use an explicit
        # ``in`` probe so a zero in the canonical key wins over a fallback
        # ``None`` in the legacy key.
        if "request_delivery_rate" in executing_task:
            delivery_rate_raw = executing_task["request_delivery_rate"]
        else:
            delivery_rate_raw = executing_task.get("delivery_rate")
        delivery_rate_str = (
            str(delivery_rate_raw) if delivery_rate_raw is not None else None
        )
        if "request_id_nonce" in executing_task:
            nonce_raw = executing_task["request_id_nonce"]
        else:
            nonce_raw = executing_task.get("nonce")
        try:
            nonce_int = int(nonce_raw) if nonce_raw is not None else None
        except (TypeError, ValueError):
            nonce_int = None
        # Three legitimate shapes on the way in:
        #
        # 1. ``request_data == {}`` — the mech never received any IPFS
        #    content (handler couldn't populate ``IN_MEMORY_REQUESTS``).
        #    Row lands at predict-api with no request-side context;
        #    stand-in placeholder makes the miss legible.
        # 2. ``request_data == {"raw": ...}`` — the payload was
        #    non-JSON, or was valid JSON but not a dict (see the
        #    ``json.loads`` / ``isinstance`` fallback ~line 1895 above).
        #    Non-empty dict but no ``prompt`` key. The previous check
        #    (``if not request_data``) missed this case and the row
        #    shipped ``prompt=""``, losing the "we couldn't parse
        #    this" signal in downstream analytics — same class of bug
        #    the empty-dict placeholder guards against, just moved to
        #    a different bucket. Emit a distinct marker.
        # 3. ``request_data`` present with ``prompt`` explicitly ``""``
        #    or absent-and-present-key — a legitimate shape for
        #    ``propose-question`` and other tools that generate their
        #    own question. Empty string ships as-is.
        #
        # Enforce the cap on the UTF-8 BYTE length, not on ``len()``
        # (code points) — a CJK prompt of 50k code points encodes to
        # ~150 KB and would otherwise sail past the 100 KB cap;
        # matches how ``IPFS_MAX_TASK_BYTES`` is enforced elsewhere
        # in this file.
        if not request_data:
            prompt = "[offchain request]"
        elif "prompt" not in request_data:
            prompt = "[unparseable payload]"
        else:
            prompt = str(request_data.get("prompt") or "")
        prompt_bytes = prompt.encode("utf-8")
        if len(prompt_bytes) > MAX_EVENT_PROMPT_BYTES:
            prompt = prompt_bytes[:MAX_EVENT_PROMPT_BYTES].decode(
                "utf-8", errors="ignore"
            )
        invalid = (
            bool(self._invalid_request)
            or self._tool_error_reason is not None
            or self._client_fault is not None
        )
        result_text = response_data.get("result") if response_data else None
        status = "failed" if invalid or result_text is None else "complete"
        # Failed-row ``error`` carries the available diagnostic, regardless
        # of which branch put us on the failed arm. When ``invalid`` is set
        # but no ``result_text`` is available (the tool produced no
        # response object), the field is ``None``; the predict-api server's
        # CHECK allows a ``failed`` row with empty error so the row still
        # lands as a settled failure.
        # An off-chain failure carries its error in ``error``; the on-chain
        # failure arm carries it in ``result``.
        error_source = (response_data.get("error") if response_data else None) or (
            result_text
        )
        error_text = str(error_source) if status == "failed" and error_source else None
        # Strip the result from the failed arm so the predict-api's
        # status/error/result shape CHECK accepts the row.
        result_value: Optional[str] = (
            None if status == "failed" else (str(result_text) if result_text else "")
        )
        tool_hash = self._tools_to_package_hash.get(tool)
        cost_dict = (
            done_task.get("cost_dict")
            if isinstance(done_task.get("cost_dict"), dict)
            else None
        )
        # Tool run time measured in ``_handle_done_task`` and carried on the
        # response metadata; absent on the failure arm.
        metadata = response_data.get("metadata")
        latency_raw = (
            metadata.get("execution_latency_ms") if isinstance(metadata, dict) else None
        )
        execution_latency_ms: Optional[int] = None
        if (
            isinstance(latency_raw, (int, float))
            and not isinstance(latency_raw, bool)
            and math.isfinite(latency_raw)
            and latency_raw >= 0
        ):
            execution_latency_ms = int(latency_raw)
        elif latency_raw is not None:
            self.context.logger.warning(
                "execution_latency_ms=%r for req_id=%s is not a non-negative "
                "finite number; writing NULL.",
                latency_raw,
                req_id,
            )

        return {
            "request": {
                "request_id": request_id_str,
                "chain_id": int(getattr(self.params, "mech_events_chain_id", 0) or 0),
                "marketplace_address": str(
                    getattr(self.params, "mech_marketplace_address", "") or ""
                ),
                # ``sender`` is the off-chain HTTP path's requester key
                # (set from the signed request body in
                # ``task_execution.handlers._enqueue_offchain_request``).
                # Marketplace pending tasks come from
                # ``MechMarketplaceContract.get_marketplace_undelivered_reqs``
                # which keys the requester as ``requester`` and carries no
                # ``sender`` field. This block now runs for on-chain
                # marketplace deliveries too, so falling back to
                # ``requester`` keeps the predict-api row correctly populated
                # instead of writing an empty ``requester``.
                "requester": str(
                    executing_task.get("sender")
                    or executing_task.get("requester")
                    or ""
                ),
                "priority_mech": str(
                    executing_task.get("priority_mech") or delivery_mech
                ),
                "delivery_mech": delivery_mech,
                "payment_type": (
                    self.payment_model.hex() if self.payment_model else None
                ),
                "delivery_rate": delivery_rate_str,
                "nonce": nonce_int,
                "content_cid": executing_task.get("request_cid") or cid,
                # The on-chain tx that emitted the ``MarketplaceRequest``
                # event. Both marketplace-contract event readers
                # (``get_marketplace_request_events`` and
                # ``get_marketplace_undelivered_reqs`` in
                # ``packages/valory/contracts/mech_marketplace/contract.py``)
                # write ``tx_hash`` onto every task they emit, and the
                # WebSocket ingestion path in
                # ``contract_subscription/handlers.py::_get_tx_args``
                # threads it through the primary write path. Off-chain
                # requests legitimately have no on-chain request event
                # so this field is absent — predict-api stores None → NULL.
                "request_tx_hash": executing_task.get("tx_hash"),
                "prompt": prompt,
                "tool": tool,
                "model": (
                    str(request_data.get("model"))
                    if request_data.get("model")
                    else None
                ),
                "tool_params": (
                    request_data.get("params")
                    if isinstance(request_data.get("params"), dict)
                    else None
                ),
                "raw_content": _cap_raw_content(
                    request_data
                    if isinstance(request_data, dict)
                    else {"prompt": prompt, "tool": tool}
                ),
                "requested_at": requested_at_iso,
            },
            "response": {
                "request_id": request_id_str,
                "delivery_mech": delivery_mech,
                "schema_version": RESPONSE_SCHEMA_VERSION,
                "result": result_value,
                "status": status,
                "error": error_text,
                "executed_at": executed_at_iso,
                "cost_dict": cost_dict,
                "actual_delivery_rate": (
                    str(done_task["actual_delivery_rate"])
                    if done_task.get("actual_delivery_rate") is not None
                    else None
                ),
                # Integers travel as strings, like the rates.
                "measured_cost": _opt_int_str(pricing.get("measured_cost")),
                "fixed_cost": _opt_int_str(pricing.get("fixed_cost")),
                "marketplace_fee_bp": pricing.get("marketplace_fee_bp"),
                "tool_floor": _opt_int_str(pricing.get("tool_floor")),
                # What cap-and-actual pricing charges for this run, at or below
                # the signed cap; with the flag off it differs from the charge.
                "computed_price": _opt_int_str(pricing.get("computed_price")),
                "payment_token_decimals": pricing.get("payment_token_decimals"),
                "pricing_mode": pricing.get("pricing_mode"),
                "is_offchain": is_offchain_task,
                "tool_hash": tool_hash,
                "execution_latency_ms": execution_latency_ms,
                "params_used": (
                    done_task.get("used_params")
                    if isinstance(done_task.get("used_params"), dict)
                    else None
                ),
                "raw_content": _cap_raw_content(
                    response_data
                    if isinstance(response_data, dict)
                    else {"result": result_value or "", "status": status}
                ),
                "response_cid": cid,
                # Placeholder. The settlement tx isn't known here —
                # the post-tx behaviour stamps it from
                # ``synchronized_data.final_tx_hash`` on every
                # delivered event before signing the batch. Left as
                # ``None`` so pydantic on the server side accepts the
                # payload if the enricher never ran (retry-safe).
                "delivery_tx_hash": None,
                "settled_at": None,
                "delivered_at": now_iso,
            },
            "source": predict_api_source,
        }

    def _reset_executing_task(self) -> None:
        """Reset the in-flight task slot so the next task can be picked up.

        Belt-and-braces: any off-chain task still bound to the slot at
        reset time gets its nonce dropped from both the accepted and
        settling sets, so any drop path a future refactor forgets to
        thread ``_record_offchain_failure`` / ``_release_outstanding_nonce``
        through cannot leak the sender's outstanding-nonce entry.
        No-op on on-chain tasks (they never populate either set) and
        no-op when the slot is already empty. The primary release
        paths (``_finalize_done_task`` → ``_release_outstanding_nonce``
        and ``_record_offchain_failure`` → ``_discard_outstanding_nonce``)
        run BEFORE this method, so this discard is guaranteed to be a
        no-op on the happy paths.
        """
        # Discard before clearing the slot so ``_executing_task`` still
        # carries the sender + nonce pair the discard reads off.
        if self._executing_task is not None and bool(
            self._executing_task.get("is_offchain", False)
        ):
            _discard_outstanding_nonce(self.context.shared_state, self._executing_task)
        # Prometheus has no clear; set the in-flight gauge back to 0.
        self.mech_metrics.set_gauge(self.mech_metrics.mech_tasks_inflight, 0)
        self._executing_task = None
        self._done_task = None
        self._invalid_request = False
        self._ipfs_error_reason = None
        self._tool_error_reason = None
        self._client_fault = None
        self._task_failure_counted = False
        self._request_handling_deadline = None
        self._async_result = None

    def _record_offchain_delivery(
        self, executing_task: Dict[str, Any], tool: Optional[str]
    ) -> None:
        """Count an off-chain result becoming fetchable and observe its latency.

        Latency is wall-clock from the HTTP receive stamp
        (``ENQUEUED_AT_LOCAL``) to now. Skipped, not zeroed, when the stamp
        is missing or malformed so a bad row cannot drag the histogram.

        :param executing_task: the task whose response was just stored.
        :param tool: the tool that produced the result.
        """
        labels = self._offchain_metric_labels()
        self.mech_metrics.inc_counter(
            self.mech_metrics.mech_offchain_deliveries_total,
            1,
            tool=str(tool or "unknown"),
            chain=labels["chain"],
            mech_address=labels["mech_address"],
        )
        received_at = executing_task.get(ENQUEUED_AT_LOCAL)
        if not isinstance(received_at, (int, float)):
            self.context.logger.debug(
                "offchain delivery latency skipped for request %s: no receive stamp",
                executing_task.get("requestId"),
            )
            return
        latency = time.time() - float(received_at)
        if latency < 0:
            return
        self.mech_metrics.observe_histogram(
            self.mech_metrics.mech_offchain_delivery_latency_seconds,
            latency,
            tool=str(tool or "unknown"),
            **labels,
        )

    def _count_offchain_failure(
        self, metric_reason: OffchainFailureReason, fault: Fault, tool: Optional[str]
    ) -> None:
        """Count one off-chain request that failed after it was accepted.

        The ``tool`` label is the tool name only when the mech serves it, else
        ``"unknown"``, so a request cannot add series.

        :param metric_reason: bounded ``reason`` label value.
        :param fault: who caused the failure.
        :param tool: the tool the request named.
        """
        labels = self._offchain_metric_labels()
        self.mech_metrics.inc_counter(
            self.mech_metrics.mech_offchain_failures_total,
            1,
            tool=tool if tool in self._tools_to_package_hash else "unknown",
            reason=metric_reason,
            fault=fault,
            chain=labels["chain"],
            mech_address=labels["mech_address"],
        )

    def _record_offchain_failure(
        self,
        req_id: str,
        reason: str,
        metric_reason: OffchainFailureReason = OFFCHAIN_FAILURE_EXECUTION_FAILED,
    ) -> None:
        """Record an off-chain request failure and reset the task slot.

        Writes the same ``{request_id, status, reason}`` shape the HTTP handler's
        rejection path uses, so a poll of ``GET /fetch_offchain_info`` returns a
        definitive rejection instead of an empty "still processing" body forever.

        :param req_id: the off-chain request id that failed.
        :param reason: a short human-readable failure reason.
        :param metric_reason: bounded ``reason`` label value (one of the
            ``OFFCHAIN_FAILURE_*`` constants) for ``mech_offchain_failures_total``.
        """
        # setdefault / get keep this safe if the handler-owned shared-state keys
        # were never initialised (e.g. on-chain-only deployments, unit tests).
        self.context.shared_state.setdefault(OFFCHAIN_REQUEST_RESPONSES, {})[req_id] = {
            "request_id": req_id,
            "status": "rejected",
            "reason": reason,
        }
        tool = (self._executing_task or {}).get("tool")
        self._count_offchain_failure(metric_reason, FAULT_MECH, tool)
        # Capture the rejection in the durable preimage buffer (no-op unless
        # off-chain preimage retention is enabled).
        self._buffer_preimage_settlement(
            req_id, reason, None, preimage_buffer.STATUS_REJECTED
        )
        self.context.shared_state.get(IN_MEMORY_REQUESTS, {}).pop(req_id, None)
        # Release the accepted-set entry: every caller runs before
        # ``_finalize_done_task``, so the nonce has not moved to ``settling``
        # yet. A rejection after finalize would need
        # ``_discard_settling_nonce`` instead (see the retry-cap drop in
        # ``task_submission_abci``).
        _discard_outstanding_nonce(self.context.shared_state, self._executing_task)
        self._reset_executing_task()

    # --- off-chain preimage buffer (kv_store) -----------------------------

    def _buffer_preimage_settlement(
        self,
        req_id: str,
        response_payload: str,
        response_cid: Optional[str],
        status: str,
    ) -> None:
        """Record an off-chain request's settled outcome in the preimage buffer.

        No-op unless off-chain preimage retention is enabled. The actual
        kv_store write is flushed asynchronously by ``_process_preimage_buffer``.

        :param req_id: the off-chain request id.
        :param response_payload: the delivered response, or the failure reason.
        :param response_cid: the local CID of the response, when delivered.
        :param status: one of the preimage STATUS_* terminal values.
        """
        if not self.params.preimage_retention_enabled:
            return
        preimage_buffer.record_settlement(
            self.context.shared_state,
            str(req_id),
            response_payload,
            response_cid,
            status,
            time.time(),
        )

    def _buffer_replay_inputs(
        self,
        req_id: str,
        done_task: Dict[str, Any],
        predict_api_event: Optional[Dict[str, Any]],
    ) -> None:
        """Attach JSON copies of the done_task and event to the preimage record.

        No-op unless off-chain preimage retention is enabled.

        :param req_id: the off-chain request id.
        :param done_task: the consensus-ready done_task dict.
        :param predict_api_event: the built event, or ``None`` when the
            predict-api write is off.
        """
        if not self.params.preimage_retention_enabled:
            return
        try:
            done_task_copy = json.loads(json.dumps(done_task))
            event_copy = (
                json.loads(json.dumps(predict_api_event))
                if predict_api_event is not None
                else None
            )
        except (TypeError, ValueError) as exc:
            self.context.logger.warning(
                "Replay inputs for request_id=%s are not JSON serialisable "
                "(%s); the record will not be replayable after a restart.",
                req_id,
                exc,
            )
            return
        preimage_buffer.record_replay_inputs(
            self.context.shared_state, req_id, done_task_copy, event_copy
        )

    def _process_preimage_buffer(self) -> None:
        """Flush buffered preimage writes/deletes and periodically sweep.

        No-op unless off-chain preimage retention is enabled. At most one
        kv_store request is in flight at a time (a flag separate from the task
        executor's ``in_flight_req``), so this never blocks task execution.
        Per tick it does the first of: flush one queued write, continue or
        start a due sweep (LIST by prefix), or flush a batch of expired
        deletes. Writes go first because they carry settlement-critical
        state (the delivered record and its stamps); a sweep walk or a large
        delete backlog must never hold them back.
        """
        if not self.params.preimage_retention_enabled:
            return
        shared_state = self.context.shared_state
        now = time.time()
        if shared_state.get(preimage_buffer.PREIMAGE_KV_IN_FLIGHT):
            sent_at = shared_state.get(preimage_buffer.PREIMAGE_INFLIGHT_SENT_AT)
            if sent_at is not None and now - sent_at > PREIMAGE_KV_REQUEST_TIMEOUT:
                # The reply for this kv op never came back (connection drop,
                # dropped envelope, etc). Clear the gate so the loop can drain.
                # An in-flight write has already been pop(0)'d off the write
                # queue (see below), so it lives in neither the queue nor the
                # in-flight slot — without an explicit re-enqueue here a
                # terminal write (settle followed by a stuck CREATE_OR_UPDATE)
                # would leak: the double-settle guard in record_settlement
                # blocks the only other re-enqueue path. enqueue_write dedupes,
                # so this is safe even if a settle already re-enqueued it.
                # Read INFLIGHT_OP before the cleanup so we can route the
                # timeout to the right counter — LIST timeouts mustn't be
                # treated like writes (INFLIGHT_WRITE is None for LIST and
                # DELETE), and DELETE timeouts have no counter at all.
                inflight_op = shared_state.get(preimage_buffer.PREIMAGE_INFLIGHT_OP)
                inflight = shared_state.get(preimage_buffer.PREIMAGE_INFLIGHT_WRITE)
                timeouts = (
                    shared_state.get(
                        preimage_buffer.PREIMAGE_KV_TIMEOUTS_SINCE_REPLY, 0
                    )
                    + 1
                )
                shared_state[preimage_buffer.PREIMAGE_KV_TIMEOUTS_SINCE_REPLY] = (
                    timeouts
                )
                if (
                    not shared_state.get(preimage_buffer.PREIMAGE_KV_REPLY_SEEN)
                    and timeouts >= self.params.preimage_max_write_attempts
                ):
                    shared_state[preimage_buffer.PREIMAGE_KV_IN_FLIGHT] = False
                    shared_state[preimage_buffer.PREIMAGE_INFLIGHT_WRITE] = None
                    shared_state[preimage_buffer.PREIMAGE_INFLIGHT_OP] = None
                    shared_state[preimage_buffer.PREIMAGE_INFLIGHT_SENT_AT] = None
                    self._disable_retention_unreachable_store(timeouts)
                    return
                if inflight is not None:
                    # Mirror the ERROR-branch retry cap so a kv_store that
                    # times out instead of replying ERROR can't bypass the
                    # per-id cap and retry forever. enqueue_write dedupes,
                    # so this is safe even if a settle already re-enqueued.
                    attempts: Dict[str, int] = shared_state.setdefault(
                        preimage_buffer.PREIMAGE_WRITE_ATTEMPTS, {}
                    )
                    attempts[inflight] = attempts.get(inflight, 0) + 1
                    if attempts[inflight] >= self.params.preimage_max_write_attempts:
                        self.context.logger.warning(
                            "Preimage write for request_id=%s timed out "
                            "%d times with no kv_store reply; dropping record.",
                            inflight,
                            attempts[inflight],
                        )
                        shared_state.get(preimage_buffer.PREIMAGE_RECORDS, {}).pop(
                            inflight, None
                        )
                        attempts.pop(inflight, None)
                    else:
                        preimage_buffer.enqueue_write(shared_state, inflight)
                elif inflight_op == preimage_buffer.OP_LIST:
                    # Mirror the LIST ERROR cap so a kv_store that hangs on
                    # LIST (stops replying instead of erroring) can't re-LIST
                    # every PREIMAGE_KV_REQUEST_TIMEOUT seconds forever and
                    # starve the write/delete drain. Same cap as the ERROR
                    # path (preimage_max_list_attempts): at the limit, clear
                    # the cursor + stamp LAST_SWEEP so the next attempt is
                    # gated by preimage_sweep_interval (the natural backoff).
                    list_attempts = (
                        shared_state.get(preimage_buffer.PREIMAGE_LIST_ATTEMPTS, 0) + 1
                    )
                    shared_state[preimage_buffer.PREIMAGE_LIST_ATTEMPTS] = list_attempts
                    if list_attempts >= self.params.preimage_max_list_attempts:
                        self.context.logger.warning(
                            "Preimage sweep LIST timed out %d times in a row "
                            "with no kv_store reply; giving up the current "
                            "walk. Next attempt in preimage_sweep_interval.",
                            list_attempts,
                        )
                        shared_state[preimage_buffer.PREIMAGE_LIST_CURSOR] = None
                        shared_state[preimage_buffer.PREIMAGE_LAST_SWEEP] = now
                        shared_state[preimage_buffer.PREIMAGE_LIST_ATTEMPTS] = 0
                self.context.logger.warning(
                    "Preimage kv op has been in flight for "
                    f">{PREIMAGE_KV_REQUEST_TIMEOUT}s with no reply. "
                    "Resetting PREIMAGE_KV_IN_FLIGHT so the loop can retry."
                )
                shared_state[preimage_buffer.PREIMAGE_KV_IN_FLIGHT] = False
                shared_state[preimage_buffer.PREIMAGE_INFLIGHT_WRITE] = None
                shared_state[preimage_buffer.PREIMAGE_INFLIGHT_OP] = None
                shared_state[preimage_buffer.PREIMAGE_INFLIGHT_DELETE_COUNT] = 0
                # NOTE: keep PREIMAGE_INFLIGHT_DIALOGUE around — clearing it
                # here would silently let a slow reply for the timed-out op
                # match against the next op (no expected ref → no guard).
                # The next _send_kv_* overwrites it with the new dialogue ref,
                # and any reply arriving in between sees a stale expected
                # and is correctly rejected by the handler's mismatch check.
                shared_state[preimage_buffer.PREIMAGE_INFLIGHT_SENT_AT] = None
            else:
                return

        write_queue: List[str] = shared_state.get(
            preimage_buffer.PREIMAGE_WRITE_QUEUE, []
        )
        while write_queue:
            request_id = write_queue.pop(0)
            record = shared_state.get(preimage_buffer.PREIMAGE_RECORDS, {}).get(
                request_id
            )
            if record is None:
                # Already pruned (e.g. duplicate enqueue); skip to the next.
                continue
            self._send_kv_write(request_id, record)
            return

        # A non-empty cursor means the previous LIST_RESPONSE returned
        # ``next_cursor`` — i.e. the namespace has more pages. Keep paging on
        # every tick (deletes wait until the namespace is fully walked) so
        # retention pruning isn't stuck on the first page when the namespace
        # has more than preimage_list_page_size entries.
        if shared_state.get(preimage_buffer.PREIMAGE_LIST_CURSOR):
            self._send_kv_list()
            return

        last_sweep = shared_state.get(preimage_buffer.PREIMAGE_LAST_SWEEP, 0.0)
        if now - last_sweep >= self.params.preimage_sweep_interval:
            # The sweep timestamp is stamped on a successful LIST_RESPONSE
            # with an empty next_cursor (in KvStoreHandler), not here, so a
            # transient LIST ERROR doesn't stall sweeping for a full sweep
            # interval, and a multi-page sweep doesn't reset the clock
            # mid-walk.
            self._send_kv_list()
            return

        delete_queue: List[str] = shared_state.get(
            preimage_buffer.PREIMAGE_DELETE_QUEUE, []
        )
        if delete_queue:
            # Chunk the DELETE to preimage_list_page_size per tick. A single
            # bulk DELETE of every expired key would blow past SQLite's
            # bound-parameter cap (`SQLITE_MAX_VARIABLE_NUMBER`, typically
            # 999/32766) once the backlog is large — an agent down longer
            # than the retention window comes back, every key expires at
            # once, and an unbounded DELETE fails outright. Failed deletes
            # aren't retried in this branch, so the next sweep would just
            # rebuild the identical oversized batch and fail the same way:
            # retention pruning would permanently stall and the db would
            # grow without bound. Slicing matches the LIST page size so a
            # full namespace walk drains a whole expired set within one
            # sweep cycle.
            page = self.params.preimage_list_page_size
            keys = delete_queue[:page]
            del delete_queue[:page]
            self._send_kv_delete(keys)
            return

    def _preimage_prefix(self) -> str:
        """Return this agent's key namespace in the preimage store.

        The operator prefix is extended with the agent's own address so the
        agents of one service can share a volume (the service deployment
        mounts the same host directory into every agent) without seeing,
        replaying or pruning each other's rows.

        :return: the namespaced key prefix, ending in ``/``.
        """
        return f"{self.params.preimage_key_prefix}{self.context.agent_address}/"

    def _disable_retention_unreachable_store(self, timeouts: int) -> None:
        """Switch retention off for this process: the kv_store never answered.

        :param timeouts: the consecutive timeouts observed.
        """
        shared_state = self.context.shared_state
        self.context.logger.warning(
            "Preimage retention disabled for this process: %d consecutive "
            "kv_store requests got no reply and none ever has. Add the "
            "valory/kv_store connection to the agent (and a persistent "
            "volume at its store_path) or set preimage_retention_enabled "
            "to false to silence this.",
            timeouts,
        )
        self.params.preimage_retention_enabled = False
        shared_state[preimage_buffer.PREIMAGE_RETENTION_ACTIVE] = False
        shared_state[preimage_buffer.PREIMAGE_WRITE_QUEUE] = []
        shared_state[preimage_buffer.PREIMAGE_DELETE_QUEUE] = []
        shared_state[preimage_buffer.PREIMAGE_RECORDS] = {}
        shared_state[preimage_buffer.PREIMAGE_PENDING_STAMPS] = {}
        shared_state[preimage_buffer.PREIMAGE_PENDING_STAMPS_AT] = {}
        shared_state[preimage_buffer.PREIMAGE_WRITE_ATTEMPTS] = {}
        shared_state[preimage_buffer.PREIMAGE_LIST_CURSOR] = None

    def _send_kv_write(self, request_id: str, record: Dict[str, Any]) -> None:
        """Upsert one preimage record into the kv_store.

        :param request_id: the off-chain request id (used to build the key).
        :param record: the preimage record to persist.
        """
        key = preimage_buffer.preimage_key(self._preimage_prefix(), request_id)
        msg, dlg = self.context.kv_store_dialogues.create(
            counterparty=KV_STORE_CONNECTION_PUBLIC_ID,
            performative=KvStoreMessage.Performative.CREATE_OR_UPDATE_REQUEST,
            data={key: preimage_buffer.serialize(record)},
        )
        self.context.outbox.put_message(message=msg)
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_WRITE] = request_id
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_OP] = (
            preimage_buffer.OP_WRITE
        )
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_DIALOGUE] = (
            dlg.dialogue_label.dialogue_reference
        )
        self.context.shared_state[preimage_buffer.PREIMAGE_KV_IN_FLIGHT] = True
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_SENT_AT] = (
            time.time()
        )

    def _send_kv_delete(self, keys: List[str]) -> None:
        """Delete a batch of expired preimage keys from the kv_store.

        :param keys: the fully-namespaced kv_store keys to delete.
        """
        msg, dlg = self.context.kv_store_dialogues.create(
            counterparty=KV_STORE_CONNECTION_PUBLIC_ID,
            performative=KvStoreMessage.Performative.DELETE_REQUEST,
            keys=tuple(keys),
        )
        self.context.outbox.put_message(message=msg)
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_WRITE] = None
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_OP] = (
            preimage_buffer.OP_DELETE
        )
        # Surfaced to the handler so a failed DELETE can log "N keys dropped"
        # — operators otherwise can't see DELETE failures distinctly from
        # WRITE/LIST failures (all three return ERROR with the same shape).
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_DELETE_COUNT] = len(
            keys
        )
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_DIALOGUE] = (
            dlg.dialogue_label.dialogue_reference
        )
        self.context.shared_state[preimage_buffer.PREIMAGE_KV_IN_FLIGHT] = True
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_SENT_AT] = (
            time.time()
        )

    def _send_kv_list(self) -> None:
        """List a page of the preimage namespace.

        The cursor carries across ticks so the sweep covers every entry past
        ``preimage_list_page_size``. ``cursor=""`` (the protobuf default)
        means "start from the beginning of the namespace"; the handler
        records ``next_cursor`` for the next tick and only stamps
        ``PREIMAGE_LAST_SWEEP`` when ``next_cursor`` comes back empty —
        i.e. the namespace has been walked end to end.
        """
        cursor = (
            self.context.shared_state.get(preimage_buffer.PREIMAGE_LIST_CURSOR) or ""
        )
        msg, dlg = self.context.kv_store_dialogues.create(
            counterparty=KV_STORE_CONNECTION_PUBLIC_ID,
            performative=KvStoreMessage.Performative.LIST_REQUEST,
            key_prefix=self._preimage_prefix(),
            limit=self.params.preimage_list_page_size,
            cursor=cursor,
        )
        self.context.outbox.put_message(message=msg)
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_WRITE] = None
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_OP] = (
            preimage_buffer.OP_LIST
        )
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_DIALOGUE] = (
            dlg.dialogue_label.dialogue_reference
        )
        self.context.shared_state[preimage_buffer.PREIMAGE_KV_IN_FLIGHT] = True
        self.context.shared_state[preimage_buffer.PREIMAGE_INFLIGHT_SENT_AT] = (
            time.time()
        )

    def _handle_ipfs_tasks_response(
        self, message: IpfsMessage, dialogue: Dialogue
    ) -> None:
        """Handle the response from ipfs for a stored request."""
        request_id = cast(str, self._inflight_ipfs_req)
        ipfs_hash = to_v1(message.ipfs_hash)
        self.context.logger.info(
            f"Response for request {request_id} stored on IPFS with hash {ipfs_hash}."
        )
        # remove the uploaded request from the IPFS tasks
        self.context.shared_state[IPFS_TASKS] = [
            t for t in self.ipfs_tasks if t.get("request_id") != request_id
        ]
        self._inflight_ipfs_req = None

    def send_data_via_acn(
        self,
        sender_address: str,
        request_id: str,
        data: Any,
    ) -> None:
        """Handle callbacks."""
        self.context.logger.info(
            f"Sending data to {sender_address} via ACN for request ID {request_id}"
        )
        response, _ = cast(
            AcnDataShareDialogues, self.context.acn_data_share_dialogues
        ).create(
            counterparty=sender_address,
            performative=AcnDataShareMessage.Performative.DATA,
            request_id=request_id,
            content=data,
        )
        self.context.outbox.put_message(
            message=response,
            context=EnvelopeContext(connection_id=P2P_CLIENT_PUBLIC_ID),
        )
