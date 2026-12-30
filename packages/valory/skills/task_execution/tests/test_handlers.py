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

"""This package contains the tests for the handlers."""

import json
import time
import urllib.parse
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, cast
from unittest.mock import MagicMock, patch

import pytest

import packages.valory.skills.task_execution.handlers as hmod
from packages.valory.protocols.contract_api import ContractApiMessage
from packages.valory.protocols.http.message import HttpMessage
from packages.valory.protocols.ipfs import IpfsMessage
from packages.valory.protocols.ledger_api import LedgerApiMessage
from packages.valory.skills.task_execution import models
from packages.valory.skills.task_execution.behaviours import release_signed_caps
from packages.valory.skills.task_execution.handlers import (
    ContractHandler,
    HttpCode,
    IpfsHandler,
    LedgerHandler,
    MechHttpHandler,
)
from packages.valory.skills.task_execution.tests.utils.test_eip1271 import (
    _make_ledger_api as _make_eip1271_ledger_api,
)
from packages.valory.skills.task_execution.utils.eip1271 import (
    Eip1271Verdict as _Eip1271Verdict,
)
from packages.valory.skills.task_execution.utils.ipfs import (
    to_multihash as _to_multihash,
)
from packages.valory.skills.task_execution.utils.local_cid import (
    compute_cidv1 as _compute_cidv1,
)


def _ipfs_hash_for(ipfs_data: str) -> str:
    """Compute the 32-byte-form wire ``ipfs_hash`` for an ``ipfs_data`` payload.

    :param ipfs_data: the raw JSON string carried inline in the signed body.
    :return: the 0x-prefixed 64-hex-char SHA-256 digest form of the
        computed CID, matched by the handler's accept-time CID-binding
        check. The 34-byte multihash form is exercised separately.
    """
    return "0x" + _to_multihash(_compute_cidv1(ipfs_data.encode("utf-8")))


# The canonical test-payload / hash pair used by every downstream test
# whose focus is NOT the CID-binding check itself. Precomputed once at
# module import so the fixtures can reference it as a plain constant.
_DEFAULT_IPFS_DATA = '{"foo":"bar"}'
_DEFAULT_IPFS_HASH = _ipfs_hash_for(_DEFAULT_IPFS_DATA)


@pytest.mark.parametrize(
    "reason",
    [
        "protobuf: (PBNode) invalid wireType, expected 2, got 3",
        "Failed to download: bafybeiabc123",
        "custom IPFS node error: connection refused to /ip4/127.0.0.1",
    ],
)
def test_ipfs_handler_error_triggers_error_callback(
    handler_context: Any, reason: str
) -> None:
    """IPFS ERROR triggers error callback with the reason preserved verbatim."""
    handler: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    handler.setup()

    captured: Dict[str, Any] = {"called": False, "reason": None}

    def error_cb(r: str) -> None:
        captured["called"] = True
        captured["reason"] = r

    handler_context.params.in_flight_req = True
    handler_context.params.req_to_callback["nonce-1"] = lambda *_: None
    handler_context.params.req_to_error_callback["nonce-1"] = error_cb
    handler_context.params.req_to_deadline["nonce-1"] = 999.0

    msg: SimpleNamespace = SimpleNamespace(
        performative=IpfsMessage.Performative.ERROR,
        reason=reason,
    )

    handler.handle(msg)

    assert handler_context.params.in_flight_req is False
    assert "nonce-1" not in handler_context.params.req_to_callback
    assert "nonce-1" not in handler_context.params.req_to_error_callback
    assert "nonce-1" not in handler_context.params.req_to_deadline
    assert captured["called"] is True
    assert captured["reason"] == reason


def test_ipfs_handler_calls_callback_and_clears(
    handler_context: Any, monkeypatch: Any
) -> None:
    """Invoke the stored IPFS callback and clear bookkeeping afterward."""
    handler: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    handler.setup()

    called = {"ok": False}
    handler_context.params.req_to_callback["nonce-1"] = (
        lambda _msg, _dlg: called.__setitem__("ok", True)
    )
    handler_context.params.req_to_error_callback["nonce-1"] = lambda *_: None
    handler_context.params.req_to_deadline["nonce-1"] = time.time() + 999.0
    handler_context.params.is_cold_start = True
    handler_context.params.in_flight_req = True

    msg: SimpleNamespace = SimpleNamespace(
        performative=IpfsMessage.Performative.GET_FILES
    )

    handler.handle(msg)

    assert called["ok"] is True
    assert handler_context.params.in_flight_req is False
    assert handler_context.params.is_cold_start is False
    assert "nonce-1" not in handler_context.params.req_to_callback
    assert "nonce-1" not in handler_context.params.req_to_error_callback
    assert "nonce-1" not in handler_context.params.req_to_deadline


def _untracked(handler_context: Any, monkeypatch: Any) -> IpfsHandler:
    """Return an IPFS handler whose dialogues no longer track any reply.

    :param handler_context: the handler context fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :return: the handler.
    """
    handler: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    handler.setup()
    monkeypatch.setattr(handler_context.ipfs_dialogues, "update", lambda _msg: None)
    return handler


def test_ipfs_reply_without_a_tracked_dialogue_runs_its_callback(
    handler_context: Any, monkeypatch: Any
) -> None:
    """A reply whose dialogue was cleaned up reaches a callback with no error callback."""
    handler = _untracked(handler_context, monkeypatch)
    received: List[Any] = []
    handler_context.params.req_to_callback["nonce-1"] = (
        lambda msg, dialogue: received.append((msg, dialogue))
    )
    handler_context.params.req_to_deadline["nonce-1"] = time.time() + 999.0
    handler_context.params.in_flight_req = True
    handler_context.params.is_cold_start = True
    count_before = handler_context.params.request_count

    msg: SimpleNamespace = SimpleNamespace(
        performative=IpfsMessage.Performative.FILES,
        dialogue_reference=("nonce-1", "x"),
    )
    handler.handle(msg)

    assert received == [(msg, None)]
    assert handler_context.params.in_flight_req is False
    assert handler_context.params.is_cold_start is False
    assert handler_context.params.request_count == count_before + 1
    assert "nonce-1" not in handler_context.params.req_to_callback
    assert "nonce-1" not in handler_context.params.req_to_deadline


def test_ipfs_error_reply_without_a_tracked_dialogue_runs_the_error_callback(
    handler_context: Any, monkeypatch: Any
) -> None:
    """An ERROR reply whose dialogue was cleaned up reports its own reason."""
    handler = _untracked(handler_context, monkeypatch)
    calls: Dict[str, Any] = {"callback": False, "error": None}
    handler_context.params.req_to_callback["nonce-1"] = lambda *_: calls.__setitem__(
        "callback", True
    )
    handler_context.params.req_to_error_callback["nonce-1"] = (
        lambda reason: calls.__setitem__("error", reason)
    )
    handler_context.params.req_to_deadline["nonce-1"] = time.time() + 999.0
    handler_context.params.in_flight_req = True

    handler.handle(
        SimpleNamespace(
            performative=IpfsMessage.Performative.ERROR,
            reason="content unpinned",
            dialogue_reference=("nonce-1", "x"),
        )
    )

    assert calls == {"callback": False, "error": "content unpinned"}
    assert handler_context.params.in_flight_req is False
    assert "nonce-1" not in handler_context.params.req_to_error_callback


@pytest.mark.parametrize("tracked", [True, False])
def test_ipfs_reply_with_no_pending_request_is_dropped(
    handler_context: Any, monkeypatch: Any, tracked: bool
) -> None:
    """A reply for a request that already gave up leaves the slot's request alone."""
    handler: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    handler.setup()
    if not tracked:
        monkeypatch.setattr(handler_context.ipfs_dialogues, "update", lambda _msg: None)
    called = {"other": False}
    handler_context.params.req_to_callback["nonce-2"] = lambda *_: called.__setitem__(
        "other", True
    )
    handler_context.params.in_flight_req = True
    handler_context.params.is_cold_start = True

    handler.handle(
        SimpleNamespace(
            performative=IpfsMessage.Performative.FILES,
            dialogue_reference=("nonce-1", "x"),
        )
    )

    assert called["other"] is False
    assert handler_context.params.in_flight_req is True
    assert handler_context.params.is_cold_start is True
    assert "nonce-2" in handler_context.params.req_to_callback


def test_background_ipfs_reply_leaves_the_slot_flags(
    handler_context: Any,
) -> None:
    """A reply for a background download does not clear the slot's request flags."""
    handler: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    handler.setup()
    called = {"ok": False}
    handler_context.params.req_to_callback["nonce-1"] = lambda *_: called.__setitem__(
        "ok", True
    )
    handler_context.params.req_to_deadline["nonce-1"] = time.time() + 999.0
    handler_context.params.background_ipfs_nonces.add("nonce-1")
    handler_context.params.in_flight_req = True
    handler_context.params.is_cold_start = True

    handler.handle(SimpleNamespace(performative=IpfsMessage.Performative.FILES))

    assert called["ok"] is True
    assert handler_context.params.in_flight_req is True
    assert handler_context.params.is_cold_start is True
    assert "nonce-1" not in handler_context.params.background_ipfs_nonces


def test_background_ipfs_error_reply_leaves_the_slot_flags(
    handler_context: Any,
) -> None:
    """An error reply for a background download reaches its error callback only."""
    handler: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    handler.setup()
    reasons: List[str] = []
    handler_context.params.req_to_callback["nonce-1"] = lambda *_: None
    handler_context.params.req_to_error_callback["nonce-1"] = reasons.append
    handler_context.params.background_ipfs_nonces.add("nonce-1")
    handler_context.params.in_flight_req = True

    handler.handle(
        SimpleNamespace(performative=IpfsMessage.Performative.ERROR, reason="unpinned")
    )

    assert reasons == ["unpinned"]
    assert handler_context.params.in_flight_req is True
    assert "nonce-1" not in handler_context.params.background_ipfs_nonces


def test_ipfs_reply_after_its_request_gave_up_is_dropped(
    handler_context: Any,
) -> None:
    """A reply whose callback was already removed is dropped without touching the slot."""
    handler: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    handler.setup()
    handler_context.params.in_flight_req = True

    handler.handle(SimpleNamespace(performative=IpfsMessage.Performative.FILES))

    assert handler_context.params.in_flight_req is True


def test_ipfs_handler_deadline_expired_still_invokes_callback(
    handler_context: Any,
) -> None:
    """Invoke the callback even when the deadline has expired, so task state is cleaned up."""
    handler: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    handler.setup()

    called = {"ok": False}
    handler_context.params.req_to_callback["nonce-1"] = lambda *_: called.__setitem__(
        "ok", True
    )
    handler_context.params.req_to_error_callback["nonce-1"] = lambda *_: None
    handler_context.params.req_to_deadline["nonce-1"] = time.time() - 1.0
    handler_context.params.in_flight_req = True
    handler_context.params.is_cold_start = True

    msg: SimpleNamespace = SimpleNamespace(
        performative=IpfsMessage.Performative.STORE_FILES
    )
    handler.handle(msg)

    assert called["ok"] is True  # callback must run for cleanup
    assert not handler_context.params.in_flight_req  # flag cleared via normal path
    assert not handler_context.params.is_cold_start  # set False via normal path
    assert "nonce-1" not in handler_context.params.req_to_callback
    assert "nonce-1" not in handler_context.params.req_to_error_callback
    assert "nonce-1" not in handler_context.params.req_to_deadline


def test_contract_handler_setup_initializes_shared(
    handler_context: Any,
) -> None:
    """Initialize `shared_state` collections on setup."""
    ch: ContractHandler = ContractHandler(
        name="contract", skill_context=handler_context
    )
    ch.setup()

    ss: Dict[str, Any] = handler_context.shared_state
    assert hmod.PENDING_TASKS in ss and isinstance(ss[hmod.PENDING_TASKS], list)
    assert hmod.DONE_TASKS in ss and isinstance(ss[hmod.DONE_TASKS], list)
    assert hmod.DONE_TASKS_LOCK in ss
    assert hmod.REQUEST_ID_TO_DELIVERY_RATE_INFO in ss and isinstance(
        ss[hmod.REQUEST_ID_TO_DELIVERY_RATE_INFO], dict
    )


def test_contract_handler_state_enqueues_and_updates_from_block(
    handler_context: SimpleNamespace,
) -> None:
    """Enqueue filtered requests and update `from_block` on STATE (marketplace shape)."""
    params: Any = handler_context.params
    params.in_flight_req = True
    params.num_agents = 2
    params.agent_index = 1
    params.req_type = "marketplace"
    params.req_params.from_block["marketplace"] = 0

    # Make priorityMech match our mech so it goes to pending_tasks (not wait list)
    my_mech = params.agent_mech_contract_addresses[0]

    # Build marketplace-shaped body: each item has arrays requestIds/requestDatas
    reqs: List[Dict[str, Any]] = [
        {
            "tx_hash": "0xaaa",
            "block_number": 10,  # 10 % 2 == 0 -> filtered out by shard
            "priorityMech": my_mech,
            "requester": "0xR1",
            "numRequests": 1,
            "requestIds": [b"\x01" * 32],
            "requestDatas": [b"\x02" * 32],
            "status": 2,
            "request_delivery_rate": 100,
        },
        {
            "tx_hash": "0xbbb",
            "block_number": 11,  # 11 % 2 == 1 -> kept by shard
            "priorityMech": my_mech,
            "requester": "0xR2",
            "numRequests": 1,
            "requestIds": [b"\x03" * 32],
            "requestDatas": [b"\x04" * 32],
            "status": 2,
            "request_delivery_rate": 100,
        },
    ]
    body: Dict[str, Any] = {"data": reqs}

    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()

    msg = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=body),
    )

    ch.handle(msg)

    # from_block should advance to max(block_number)+1 == 12
    assert params.req_params.from_block["marketplace"] == 12

    # Sharding keeps only block 11; and priorityMech == our mech puts it into pending_tasks
    assert len(ch.pending_tasks) == 1
    kept = ch.pending_tasks[0]
    assert kept["block_number"] == 11
    assert kept["priorityMech"] == my_mech
    assert kept["request_delivery_rate"] == 100

    # in_flight flag must be cleared
    assert params.in_flight_req is False


def test_contract_handler_other_mech_goes_to_wait_list(
    handler_context: SimpleNamespace,
) -> None:
    """Requests for a different mech go to wait_for_timeout_tasks (status == 2)."""
    params: Any = handler_context.params
    params.in_flight_req = True
    params.req_type = "marketplace"
    params.req_params.from_block["marketplace"] = 0

    other_mech: str = "0xDEAD"  # different from our mech
    my_mech: str = params.agent_mech_contract_addresses[0]
    assert other_mech != my_mech

    body: Dict[str, List[Dict[str, Any]]] = {
        "data": [
            {
                "tx_hash": "0xccc",
                "block_number": 21,
                "priorityMech": other_mech,
                "requester": "0xR3",
                "numRequests": 1,
                "requestIds": [b"\xaa" * 32],
                "requestDatas": [b"\xbb" * 32],
                "status": 2,  # kept in wait_for_timeout_tasks
                "request_delivery_rate": 50,
            }
        ]
    }

    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()

    msg: SimpleNamespace = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=body),
    )

    ch.handle(msg)

    assert params.req_params.from_block["marketplace"] == 22
    assert len(ch.pending_tasks) == 0
    assert len(ch.unprocessed_timed_out_tasks) == 1
    assert ch.unprocessed_timed_out_tasks[0]["priorityMech"] == other_mech
    assert params.in_flight_req is False


def test_contract_handler_non_state_sets_flag(handler_context: SimpleNamespace) -> None:
    """Clear `in_flight_req` on non-STATE performative."""
    params: Any = handler_context.params
    params.in_flight_req = True

    ch: ContractHandler = ContractHandler(
        name="contract", skill_context=handler_context
    )
    ch.setup()

    msg: SimpleNamespace = SimpleNamespace(
        performative=ContractApiMessage.Performative.GET_STATE
    )
    ch.handle(msg)

    assert params.in_flight_req is False


def test_ledger_handler_updates_from_block(handler_context: SimpleNamespace) -> None:
    """Update `from_block` from a ledger STATE message."""
    params: Any = handler_context.params
    params.in_flight_req = True
    params.req_type = "legacy"
    params.from_block_range = 500

    lh: LedgerHandler = LedgerHandler(name="ledger", skill_context=handler_context)
    lh.setup()

    msg: SimpleNamespace = SimpleNamespace(
        performative=LedgerApiMessage.Performative.STATE,
        state=SimpleNamespace(body={"number": 12345}),
    )
    lh.handle(msg)

    assert params.req_params.from_block["legacy"] == 12345 - 500
    assert params.in_flight_req is False


def test_ledger_handler_non_state_sets_flag(handler_context: SimpleNamespace) -> None:
    """Clear `in_flight_req` when a non-STATE ledger message is handled."""
    params: SimpleNamespace = handler_context.params
    params.in_flight_req = True

    lh: LedgerHandler = LedgerHandler(name="ledger", skill_context=handler_context)
    lh.setup()

    msg: SimpleNamespace = SimpleNamespace(
        performative=LedgerApiMessage.Performative.GET_STATE
    )
    lh.handle(msg)

    assert params.in_flight_req is False


def make_http_msg(body_dict: Dict[str, str], headers: str = "") -> SimpleNamespace:
    """
    Build a minimal HttpMessage-like object for handler tests.

    :param body_dict: Key–value form fields to be URL-encoded into the request body.
    :type body_dict: Dict[str, str]
    :param headers: Optional raw headers string to attach to the message.
    :type headers: str
    :returns: An object with the fields used by `MechHttpHandler`.
    :rtype: SimpleNamespace
    """
    body = urllib.parse.urlencode(body_dict).encode("utf-8")
    return SimpleNamespace(
        body=body,
        version="1.1",
        headers=headers,
        performative=HttpMessage.Performative.REQUEST,
    )


@pytest.mark.parametrize(
    "balance_status,available_offset,request_id,expected_http_code,enqueued,"
    "expected_resp_status,expected_resp_reason",
    [
        pytest.param(
            "ok",
            1,
            # Numeric decimal string — matches the wire format mech-client
            # sends (``getRequestId`` returns a uint256; mech-client
            # form-encodes it to decimal). Post the ingress coercion in
            # ``_enqueue_offchain_request`` non-numeric placeholders like
            # ``"req-1"`` no longer round-trip: ``int("req-1")`` raises.
            "1",
            HttpCode.OK_CODE.value,
            True,
            None,
            None,
            id="success",
        ),
        pytest.param(
            "ok",
            -1,
            "2",
            HttpCode.PAYMENT_REQUIRED_CODE.value,
            False,
            "rejected",
            "insufficient balance",
            id="insufficient_balance",
        ),
        pytest.param(
            "unavailable",
            -123,
            "3",
            HttpCode.SERVICE_UNAVAILABLE_CODE.value,
            False,
            "rejected",
            "balance check unavailable",
            id="balance_check_unavailable",
        ),
    ],
)
def test_signed_requests_balance_scenarios(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    balance_status: str,
    available_offset: int,
    request_id: str,
    expected_http_code: int,
    enqueued: bool,
    expected_resp_status: Any,
    expected_resp_reason: Any,
) -> None:
    """Test balance-check outcomes: success, insufficient balance, and unavailable."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: {
            "status": balance_status,
            "required_amount": int(delivery_rate),
            "available_amount": int(delivery_rate) + available_offset,
            "reason": (
                "balance check completed"
                if balance_status == "ok"
                else "rpc unavailable"
            ),
            "balance_tracker_address": "0xBalanceTracker",
            "payment_type": "0xpaymenttype",
            "chain_id": 100,
        },
    )
    mh.setup()
    _install_verify_ok(mh, monkeypatch)

    ipfs_data: str = _DEFAULT_IPFS_DATA
    ipfs_hash: str = _DEFAULT_IPFS_HASH
    body: Dict[str, str] = {
        "ipfs_hash": ipfs_hash,
        "request_id": request_id,
        "ipfs_data": ipfs_data,
        "delivery_rate": "123",
        "sender": "0x0000000000000000000000000000000000000001",
        "signature": "0x" + "00" * 65,
        "nonce": "0",
    }
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    pend = handler_context.shared_state["pending_tasks"]
    ipfsq = handler_context.shared_state["ipfs_tasks"]
    in_mem = handler_context.shared_state["in_memory_requests"]
    if enqueued:
        # Off-chain path: pending task is queued and the request metadata is
        # buffered in memory. The IPFS task queue stays empty by design — the
        # off-chain flow no longer publishes request metadata to IPFS.
        assert len(pend) == 1 and ipfsq == [] and len(in_mem) == 1
        assert pend[0]["is_offchain"] is True
        # ``requestId`` is stored as ``int`` post the ingress coercion
        # in ``_enqueue_offchain_request``; the ``in_memory_requests``
        # dict is still str-keyed since the local ``request_id`` variable
        # in the handler stays str for the HTTP-state lookups.
        assert pend[0]["requestId"] == int(request_id)
        assert in_mem[request_id] == ipfs_data
    else:
        assert pend == [] and ipfsq == [] and in_mem == {}

    assert handler_context.outbox.sent, "no HTTP response sent"
    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == expected_http_code

    if expected_resp_status is not None:
        payload = json.loads(resp.body.decode("utf-8"))
        assert payload["status"] == expected_resp_status
        assert payload["reason"] == expected_resp_reason


def test_signed_requests_bad_request(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Return HTTP 400 when required POST fields are missing."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    http_msg: Any = make_http_msg({"only": "one"})
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value


@pytest.mark.parametrize(
    "bad_request_id",
    [
        "req-1",
        "",
        "0x123",
        "42abc",
        "42.0",
        " 42",
        # Non-canonical decimals ``str.isdigit()`` would accept but the
        # coercion + writer contract would silently break: Unicode digits
        # (Thai, Arabic-Indic, superscript) that ``int()`` may re-stringify
        # to something else, and leading zeros that would desynchronise
        # the wire ``request_id`` from the writer's ``str(int(...))`` key.
        "๔๒",
        "٤٢",
        "²²",
        "042",
        "01",
        # Python's ``$`` matches immediately before a trailing ``\n``, so
        # ``re.match(r"...$", "42\n")`` would pass while ``int("42\n") == 42``
        # — the same roundtrip divergence that lets ``in_memory_requests``
        # and ``preimage_buffer`` accept records leak on a paid delivery.
        # ``fullmatch`` (or the ``\Z`` end-anchor on the pattern) closes it.
        "42\n",
        "\n42",
        # A magnitude above uint256 must also 400 up front (documented
        # promise: the ingress guard means ``int(request_id)`` cannot raise
        # deep in the enqueue helper). ``2**256`` is one over the bound.
        str(2**256),
        # CPython 3.11+ raises ``ValueError`` on ``int()`` for a decimal
        # string longer than ``sys.get_int_max_str_digits()`` (4300
        # default). The length check on ``MAX_REQUEST_ID`` MUST
        # short-circuit before ``int()`` runs, otherwise a 5000-digit
        # canonical decimal blows up outside the handler's ``try/except``
        # and skips the 400 path entirely. This case pins that.
        "9" * 5000,
    ],
    ids=[
        "alpha",
        "empty",
        "hex",
        "trailing_alpha",
        "dotted",
        "whitespace",
        "thai_digits",
        "arabic_indic_digits",
        "superscript_digits",
        "leading_zero_padded",
        "leading_zero_two_char",
        "trailing_newline",
        "leading_newline",
        "above_uint256",
        "above_cpython_int_str_digits_limit",
    ],
)
def test_signed_requests_rejects_non_numeric_request_id(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, bad_request_id: str
) -> None:
    """Non-canonical ``request_id`` is rejected with 400 before any state mutation.

    The ingress coercion in ``_enqueue_offchain_request`` requires
    ``int(request_id)`` to parse AND ``str(int(request_id)) == request_id``
    to hold — the writer keys ``OFFCHAIN_REQUEST_RESPONSES`` /
    ``in_memory_requests`` / preimage buffer by ``str(int(request_id))``,
    so any input where the round trip diverges silently splits
    ``/fetch_offchain_info`` from the writer and reopens the
    poll-forever-while-charged path.

    ``REQUEST_ID_RE`` (``^(0|[1-9][0-9]*)$``) enforces canonical ASCII
    decimal, which is stricter than both ``int()`` (accepts whitespace,
    ``0x`` prefix, underscores, non-ASCII Unicode digits) and
    ``str.isdigit()`` (accepts Thai / Arabic-Indic / superscript
    digits). This test pins that stricter contract with cases from
    all three failure modes.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param bad_request_id: parametrized non-canonical ``request_id`` string.
    """
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()

    body = _make_signed_request_body(request_id=bad_request_id)
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    # No partial state mutation.
    assert handler_context.shared_state["pending_tasks"] == []
    assert handler_context.shared_state["in_memory_requests"] == {}


def test_signed_requests_offchain_disabled_returns_503(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """use_offchain=False (the Phase 1 default) makes the off-chain endpoint 503."""
    handler_context.params.use_offchain = False
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    http_msg: Any = make_http_msg(
        {
            "ipfs_hash": "0x" + "ab" * 32,
            "sender": "0xSender",
            "delivery_rate": "1",
            "request_id": "req-disabled",
            "ipfs_data": "{}",
        }
    )
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert mh.pending_tasks == []


def test_fetch_offchain_request_info_returns_insufficient_balance_response(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Return stored insufficient balance payload via fetch_offchain_info."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: {
            "status": "ok",
            "required_amount": int(delivery_rate),
            "available_amount": int(delivery_rate) - 1,
            "reason": "balance check completed",
            "balance_tracker_address": "0xBalanceTracker",
            "payment_type": "0xpaymenttype",
            "chain_id": 100,
        },
    )
    mh.setup()
    _install_verify_ok(mh, monkeypatch)

    request_id = "1003"
    ipfs_data: str = _DEFAULT_IPFS_DATA
    ipfs_hash: str = _DEFAULT_IPFS_HASH
    send_msg: Any = make_http_msg(
        {
            "ipfs_hash": ipfs_hash,
            "request_id": request_id,
            "ipfs_data": ipfs_data,
            "delivery_rate": "123",
            "sender": "0x0000000000000000000000000000000000000001",
            "signature": "0x" + "00" * 65,
            "nonce": "0",
        }
    )
    mh._handle_signed_requests(send_msg, http_dialogue)

    fetch_msg: Any = make_http_msg({"request_id": request_id})
    mh._handle_offchain_request_info(fetch_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["status"] == "rejected"
    assert payload["reason"] == "insufficient balance"
    assert payload["request_id"] == request_id


def test_signed_requests_rollback_partial_enqueue(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Rollback queue entries when enqueue fails after partial append."""
    # Simulates a failure mid-enqueue (the buffered metadata write blows up
    # after pending_tasks has already accepted the entry). The handler must
    # roll the pending entry back and surface 400, not leave dangling state.
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: {
            "status": "ok",
            "required_amount": int(delivery_rate),
            "available_amount": int(delivery_rate),
            "reason": "balance check completed",
            "balance_tracker_address": "0xBalanceTracker",
            "payment_type": "0xpaymenttype",
            "chain_id": 100,
        },
    )
    mh.setup()
    _install_verify_ok(mh, monkeypatch)

    class FailingDict(dict):
        """Dict that raises on assignment to simulate partial buffer write."""

        def __setitem__(self, key: Any, value: Any) -> None:
            raise RuntimeError("simulated buffer write failure")

    handler_context.shared_state["in_memory_requests"] = FailingDict()

    ipfs_data: str = _DEFAULT_IPFS_DATA
    ipfs_hash: str = _DEFAULT_IPFS_HASH
    body: Dict[str, str] = {
        "ipfs_hash": ipfs_hash,
        # Numeric — the ingress coercion in ``_enqueue_offchain_request``
        # runs before the buffer-write attempt this test simulates.
        "request_id": "6",
        "ipfs_data": ipfs_data,
        "delivery_rate": "123",
        "sender": "0x0000000000000000000000000000000000000001",
        "signature": "0x" + "00" * 65,
        "nonce": "0",
    }
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    assert handler_context.shared_state["pending_tasks"] == []
    assert dict(handler_context.shared_state["in_memory_requests"]) == {}

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value


def _patched_handler_for_balance(
    handler_context: Any,
    monkeypatch: Any,
    available_offset: int,
    payment_type: str = "0xpaymenttype",
    balance_tracker_address: str = "0xBalanceTracker",
    asset_address: str = "0x0000000000000000000000000000000000000000",
    chain_id: int = 100,
) -> MechHttpHandler:
    """Build a MechHttpHandler with the balance check patched to a fixed result."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: {
            "status": "ok",
            "required_amount": int(delivery_rate),
            "available_amount": int(delivery_rate) + available_offset,
            "reason": "balance check completed",
            "balance_tracker_address": balance_tracker_address,
            "payment_type": payment_type,
            "asset_address": asset_address,
            "chain_id": chain_id,
        },
    )
    mh.setup()
    _install_verify_ok(mh, monkeypatch)
    return mh


def _send_signed_request(
    mh: MechHttpHandler, http_dialogue: Any, request_id: str
) -> SimpleNamespace:
    """Drive a signed offchain request and return the final HTTP response."""
    http_msg: Any = make_http_msg(
        {
            "ipfs_hash": _DEFAULT_IPFS_HASH,
            "request_id": request_id,
            "ipfs_data": _DEFAULT_IPFS_DATA,
            "delivery_rate": "123",
            "sender": "0x0000000000000000000000000000000000000001",
            "signature": "0x" + "00" * 65,
            "nonce": "0",
        }
    )
    mh._handle_signed_requests(http_msg, http_dialogue)
    return mh.context.outbox.sent[-1]


def test_402_body_includes_structured_challenge(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """402 body carries the structured challenge fields alongside the legacy keys."""
    mh = _patched_handler_for_balance(
        handler_context,
        monkeypatch,
        available_offset=-50,
        asset_address="0xUSDCToken",
    )

    resp = _send_signed_request(mh, http_dialogue, request_id="402")
    assert resp.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value

    payload = json.loads(resp.body.decode("utf-8"))
    # Legacy keys still present so clients ignoring the new schema keep working.
    assert payload["status"] == "rejected"
    assert payload["reason"] == "insufficient balance"
    # Structured challenge fields.
    assert payload["scheme"] == "olas-prepay"
    assert payload["payTo"] == "0xBalanceTracker"
    assert payload["asset"] == "0xUSDCToken"
    assert payload["chainId"] == 100
    assert payload["currentBalance"] == "73"  # 123 + (-50) = 73
    assert payload["required"] == "123"
    assert payload["depositInstructions"] == {
        "contract": "0xBalanceTracker",
        "abi": "depositFor(address requester, uint256 amount)",
    }
    assert payload["error"] == "insufficient balance"


def test_402_emits_www_authenticate_header(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """402 response carries the WWW-Authenticate header keyed by mech address."""
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=-1)
    resp = _send_signed_request(mh, http_dialogue, request_id="4021")

    assert resp.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    # The realm is the marketplace-mech address resolved from
    # ``mech_to_config``. ``models.Params`` lowercases every key at load
    # so the resolved address is always the lowercase form; the
    # ``params_stub`` fixture pins the lowercase form too.
    assert (
        'WWW-Authenticate: Payment scheme="olas-prepay" '
        'realm="0xmechaddr"' in resp.headers
    )


def test_402_native_asset_when_balance_tracker_is_native(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Native-payment balance trackers surface the zero address as the asset."""
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=-1)
    resp = _send_signed_request(mh, http_dialogue, request_id="4022")

    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["asset"] == "0x0000000000000000000000000000000000000000"


def test_200_emits_payment_receipt_header(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """200 response carries a Payment-Receipt header with valid base64-encoded JSON."""
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=10)
    resp = _send_signed_request(mh, http_dialogue, request_id="200")

    assert resp.status_code == HttpCode.OK_CODE.value
    receipt_line = next(
        line for line in resp.headers.split("\n") if line.startswith("Payment-Receipt:")
    )
    encoded = receipt_line.split(": ", 1)[1].strip()
    import base64 as _b64

    receipt = json.loads(_b64.b64decode(encoded).decode("utf-8"))
    # ``receipt["request_id"]`` is written from the local ``request_id``
    # variable in the handler, which stays ``str`` (the ingress coercion
    # only touches the value that flows into the pending task).
    assert receipt["request_id"] == "200"
    assert receipt["accepted_amount"] == "123"
    assert receipt["settlement_status"] == "pending"
    # ISO 8601 UTC with trailing Z. Loose check that it parses as a date.
    from datetime import datetime as _dt

    _dt.fromisoformat(receipt["accepted_at"].replace("Z", "+00:00"))


def test_200_body_unchanged_for_legacy_clients(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """200 body shape is unchanged. Receipt only goes in the header."""
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=10)
    resp = _send_signed_request(mh, http_dialogue, request_id="201")

    payload = json.loads(resp.body.decode("utf-8"))
    assert payload == {"request_id": "201"}


def test_offchain_request_buffered_in_memory_not_in_ipfs_tasks(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The offchain handler buffers metadata in-memory and skips ipfs_tasks."""
    # Locks in Piece 1's behavioural contract: the legacy IPFS upload queue is
    # no longer written from the offchain path. A future refactor that flipped
    # the flag back without us noticing would fail this test.
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=10)
    _send_signed_request(mh, http_dialogue, request_id="5")

    assert handler_context.shared_state["ipfs_tasks"] == []
    assert handler_context.shared_state["in_memory_requests"] == {
        # ``in_memory_requests`` stays str-keyed (the ingress coercion
        # only touches the pending-task value, not the local dict keys).
        "5": '{"foo":"bar"}'
    }


def test_fetch_offchain_request_info_found(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Return stored result for an off-chain request when present."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    # patch prometheus server to bypass port in use error and not relevant to these tests
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    handler_context.shared_state["ready_tasks"].append(
        {"request_id": "abc", "value": 7}
    )

    http_msg: Any = make_http_msg({"request_id": "abc"})
    mh._handle_offchain_request_info(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    payload: Dict[str, Any] = json.loads(resp.body.decode("utf-8"))
    assert payload["request_id"] == "abc" and payload["value"] == 7


def test_fetch_offchain_request_info_str_key_matches_wire_id(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The primary lookup path resolves the wire ``str`` against the writer's ``str`` key.

    ``task_execution.behaviours._handle_done_task`` computes the key as
    ``str(req_id)`` where ``req_id`` is the ``int`` from the ingress
    coercion, so a wire-format ``request_id="42"`` posted by the
    requester must resolve to the ``"42"`` key the writer produces.
    Pre-fix (``cast(str, req_id)`` — a runtime no-op), the writer wrote
    an ``int`` key and this lookup returned ``{}``; the requester paid
    on chain via ``deliverWithSignatures`` and polled empty forever.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    stored = {
        "request_id": "42",
        "status": "ok",
        "content_cid": "bafyexamplecid",
        "response": {"result": "computed"},
    }
    # Match what the writer produces: str-keyed under the same value.
    handler_context.shared_state.setdefault(hmod.OFFCHAIN_REQUEST_RESPONSES, {})[
        "42"
    ] = stored

    http_msg: Any = make_http_msg({"request_id": "42"})
    mh._handle_offchain_request_info(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    payload: Dict[str, Any] = json.loads(resp.body.decode("utf-8"))
    assert payload == stored


def test_fetch_offchain_request_info_fallback_scan_normalizes_types(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The fallback ``done_tasks`` scan normalizes ``str`` vs ``int`` types.

    The response cache miss path scans ``shared_state[DONE_TASKS]``.
    Off-chain ``done_tasks`` carry ``request_id`` as ``int`` post the
    ingress coercion; the GET body has the wire-format ``str``. Without
    the ``str()`` normalization added to the equality check the scan
    silently misses on the very same batch that just delivered the
    task, and the requester never gets a definitive answer.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    # ``OFFCHAIN_REQUEST_RESPONSES`` intentionally empty so we go through
    # the fallback path.
    handler_context.shared_state[hmod.OFFCHAIN_REQUEST_RESPONSES] = {}
    done_task = {
        "request_id": 42,  # int, as the ingress coercion produces
        "is_offchain": True,
        "tool": "prediction-offline-v1",
    }
    handler_context.shared_state[hmod.DONE_TASKS] = [done_task]

    http_msg: Any = make_http_msg({"request_id": "42"})
    mh._handle_offchain_request_info(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    # ``_handle_offchain_request_info`` returns the first matching
    # done_task dict verbatim (or ``{}`` when no match).
    assert payload == done_task, payload
    assert payload != {}, "fallback scan missed — str/int mismatch regressed"


def test_fetch_offchain_request_info_not_found(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Return empty JSON when no off-chain result exists for the given request_id."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    # patch prometheus server to bypass port in use error and not relevant to these tests
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    http_msg: Any = make_http_msg({"request_id": "missing"})
    mh._handle_offchain_request_info(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    payload: Dict[str, Any] = json.loads(resp.body.decode("utf-8"))
    assert payload == {}


@pytest.mark.parametrize(
    "chain,rpc_attr,expected_chain_id",
    [
        ("gnosis", "http://gnosis-rpc", 100),
        ("polygon", "http://polygon-rpc", 137),
        ("base", "http://base-rpc", 8453),
        ("optimism", "http://optimism-rpc", 10),
        ("robinhood", "http://robinhood-rpc", 4663),
        ("arbitrum", "http://arbitrum-rpc", 42161),
        ("celo", "http://celo-rpc", 42220),
        ("ethereum", "http://ethereum-rpc", 1),
    ],
)
def test_get_ledger_settings_supported_chains(
    handler_context: Any,
    monkeypatch: Any,
    chain: str,
    rpc_attr: str,
    expected_chain_id: int,
) -> None:
    """Return rpc + chain id for supported default_chain_id values."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    handler_context.params.default_chain_id = chain
    setattr(handler_context.params, f"{chain}_ledger_rpc", rpc_attr)

    settings = mh._get_ledger_settings()
    assert settings["status"] == "ok"
    assert settings["rpc_address"] == rpc_attr
    assert settings["chain_id"] == expected_chain_id


def test_get_ledger_settings_unsupported_chain(
    handler_context: Any, monkeypatch: Any
) -> None:
    """Return unavailable when default_chain_id is not mapped."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    handler_context.params.default_chain_id = "mode"
    handler_context.params.mode_ledger_rpc = "http://mode-rpc"
    settings = mh._get_ledger_settings()

    assert settings["status"] == "unavailable"
    assert "Unsupported chain" in str(settings["reason"])


def test_on_message_handled_triggers_cleanup(
    handler_context: Any, monkeypatch: Any
) -> None:
    """Invoke dialogues cleanup when the cleanup threshold is reached."""
    handler_context.params.cleanup_freq = 1

    class Handlers:
        ipfs_handler: Any

    handler_context.handlers = Handlers()
    handler_context.handlers.ipfs_handler = object()

    cleaned = {"ipfs": 0}
    handler_context.ipfs_dialogues = SimpleNamespace(
        cleanup=lambda: cleaned.__setitem__("ipfs", cleaned["ipfs"] + 1)
    )

    h: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    h.setup()
    h.on_message_handled(SimpleNamespace())

    assert cleaned["ipfs"] == 1


def test_contract_handler_my_mech_delivered_not_enqueued(
    handler_context: SimpleNamespace,
) -> None:
    """A delivered request for my mech (status=3) is ignored (not enqueued)."""
    params: Any = handler_context.params
    params.in_flight_req = True
    params.req_type = "marketplace"
    params.req_params.from_block["marketplace"] = 0

    my_mech: str = params.agent_mech_contract_addresses[0]

    body: Dict[str, List[Dict[str, Any]]] = {
        "data": [
            {
                "tx_hash": "0xdelivered",
                "block_number": 50,
                "priorityMech": my_mech,
                "requester": "0xReq",
                "numRequests": 1,
                "requestIds": [b"\x11" * 32],
                "requestDatas": [b"\x22" * 32],
                "status": hmod.DELIVERED_STATUS,  # == 3
                "request_delivery_rate": 100,
            }
        ]
    }

    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()

    msg: SimpleNamespace = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=body),
    )
    ch.handle(msg)

    # from_block should advance to 51 (50+1)
    assert params.req_params.from_block["marketplace"] == 51

    # Nothing should be enqueued anywhere
    assert len(ch.pending_tasks) == 0
    assert len(ch.wait_for_timeout_tasks) == 0
    assert len(ch.unprocessed_timed_out_tasks) == 0

    # in-flight cleared
    assert params.in_flight_req is False


def test_contract_handler_timed_out_then_delivered_updates_list(
    handler_context: SimpleNamespace,
) -> None:
    """A timed-out request later delivered is removed from the timeout list."""

    params: Any = handler_context.params
    params.in_flight_req = True
    params.req_type = "marketplace"
    params.req_params.from_block["marketplace"] = 0

    # Use a non-matching mech (so it won't go to pending), but status=2 should land in unprocessed_timed_out_tasks.
    other_mech: str = "0xBEEF"
    my_mech: str = params.agent_mech_contract_addresses[0]
    assert other_mech.lower() != my_mech.lower()

    rid = b"\x33" * 32
    data = b"\x44" * 32

    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()

    # Round 1: status=2 -> goes to unprocessed_timed_out_tasks
    body_round1: Dict[str, List[Dict[str, Any]]] = {
        "data": [
            {
                "tx_hash": "0xround1",
                "block_number": 100,
                "priorityMech": other_mech,
                "requester": "0xReq1",
                "numRequests": 1,
                "requestIds": [rid],
                "requestDatas": [data],
                "status": hmod.TIMED_OUT_STATUS,  # == 2
                "request_delivery_rate": 10,
            }
        ]
    }
    msg1: SimpleNamespace = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=body_round1),
    )
    ch.handle(msg1)

    assert params.req_params.from_block["marketplace"] == 101
    assert len(ch.pending_tasks) == 0
    assert len(ch.wait_for_timeout_tasks) == 0
    assert len(ch.unprocessed_timed_out_tasks) == 1
    assert ch.unprocessed_timed_out_tasks[0]["tx_hash"] == "0xround1"
    assert params.in_flight_req is False

    # Round 2: same request turns into delivered (status=3) -> unprocessed_timed_out_tasks should be cleared
    params.in_flight_req = True
    body_round2: Dict[str, List[Dict[str, Any]]] = {
        "data": [
            {
                "tx_hash": "0xround2",
                "block_number": 105,
                "priorityMech": other_mech,
                "requester": "0xReq1",
                "numRequests": 1,
                "requestIds": [rid],
                "requestDatas": [data],
                "status": hmod.DELIVERED_STATUS,  # == 3
                "request_delivery_rate": 10,
            }
        ]
    }
    msg2: SimpleNamespace = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=body_round2),
    )
    ch.handle(msg2)

    # from_block advances to 106; timed_out list is cleared (handler resets and doesn't re-add delivered)
    assert params.req_params.from_block["marketplace"] == 106
    assert len(ch.unprocessed_timed_out_tasks) == 0
    assert len(ch.pending_tasks) == 0
    assert len(ch.wait_for_timeout_tasks) == 0
    assert params.in_flight_req is False


def test_contract_handler_updates_pending_list_based_on_delivered_request_status(
    handler_context: SimpleNamespace,
) -> None:
    """Updates pending list based on request id status based on marketplace contract data"""
    params: Any = handler_context.params
    params.in_flight_req = True
    params.num_agents = 1
    params.agent_index = 0
    params.req_type = "marketplace"
    params.req_params.from_block["marketplace"] = 0

    # Make priorityMech match our mech so it goes to pending_tasks (not wait list)
    my_mech = params.agent_mech_contract_addresses[0]

    # Build marketplace-shaped body: each item has arrays requestIds/requestDatas
    reqs: List[Dict[str, Any]] = [
        {
            "tx_hash": "0xaaa",
            "block_number": 10,
            "priorityMech": my_mech,
            "requester": "0xR1",
            "numRequests": 1,
            "requestId": b"\x01" * 32,
            "requestData": b"\x02" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
        {
            "tx_hash": "0xbbb",
            "block_number": 11,
            "priorityMech": my_mech,
            "requester": "0xR2",
            "numRequests": 1,
            "requestId": b"\x03" * 32,
            "requestData": b"\x04" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
    ]
    pending_reqs_body: Dict[str, Any] = {"data": reqs}

    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()

    msg = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=pending_reqs_body),
    )
    ch.handle(msg)

    assert len(ch.pending_tasks) == 2

    status_check_body: Dict[str, Any] = {"request_ids": (b"\x01" * 32,)}
    msg = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=status_check_body),
    )
    ch.handle(msg)

    assert len(ch.pending_tasks) == 1

    # in_flight flag must be cleared
    assert params.in_flight_req is False


def test_contract_handler_prunes_pending_list_on_empty_undelivered_request_status(
    handler_context: SimpleNamespace,
) -> None:
    """Empty ``request_ids`` list means all pending on-chain tasks were delivered.

    ``fetch_batch_request_id_status`` returns only the undelivered subset
    of the ids it was called with, so an empty response is a legitimate
    "everything was delivered" answer and the queue must be pruned. A
    previous ``body.get(...)`` truthiness check silently skipped the
    prune on this exact input and left delivered tasks in the queue for
    ``_execute_task`` to re-run.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    """
    params: Any = handler_context.params
    params.in_flight_req = True
    params.num_agents = 1
    params.agent_index = 0
    params.req_type = "marketplace"
    params.req_params.from_block["marketplace"] = 0

    my_mech = params.agent_mech_contract_addresses[0]

    reqs: List[Dict[str, Any]] = [
        {
            "tx_hash": "0xaaa",
            "block_number": 10,
            "priorityMech": my_mech,
            "requester": "0xR1",
            "numRequests": 1,
            "requestId": b"\x01" * 32,
            "requestData": b"\x02" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
        {
            "tx_hash": "0xbbb",
            "block_number": 11,
            "priorityMech": my_mech,
            "requester": "0xR2",
            "numRequests": 1,
            "requestId": b"\x03" * 32,
            "requestData": b"\x04" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
    ]
    pending_reqs_body: Dict[str, Any] = {"data": reqs}

    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()

    msg = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=pending_reqs_body),
    )
    ch.handle(msg)

    assert len(ch.pending_tasks) == 2

    status_check_body: Dict[str, Any] = {"request_ids": ()}
    msg = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=status_check_body),
    )
    ch.handle(msg)

    # Empty response = every id was delivered = queue must be pruned.
    assert len(ch.pending_tasks) == 0
    assert params.in_flight_req is False


def test_contract_handler_handles_wait_for_timeout_tasks_properly_from_contract(
    handler_context: SimpleNamespace,
) -> None:
    """Test handler to work fine with data and wait_for_timeout_tasks."""
    params: Any = handler_context.params
    params.in_flight_req = True
    params.num_agents = 1
    params.agent_index = 0
    params.req_type = "marketplace"
    params.req_params.from_block["marketplace"] = 0

    # Make priorityMech match our mech so it goes to pending_tasks (not wait list)
    my_mech = params.agent_mech_contract_addresses[0]

    # Build marketplace-shaped body: each item has arrays requestIds/requestDatas
    reqs: List[Dict[str, Any]] = [
        {
            "tx_hash": "0xaaa",
            "block_number": 10,
            "priorityMech": my_mech,
            "requester": "0xR1",
            "numRequests": 1,
            "requestId": b"\x01" * 32,
            "requestData": b"\x02" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
        {
            "tx_hash": "0xbbb",
            "block_number": 11,
            "priorityMech": my_mech,
            "requester": "0xR2",
            "numRequests": 1,
            "requestId": b"\x03" * 32,
            "requestData": b"\x04" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
    ]

    wait_for_timeout_tasks = [
        {
            "tx_hash": "0xaaac",
            "block_number": 10,
            "priorityMech": my_mech,
            "requester": "0xR12",
            "numRequests": 1,
            "requestId": b"\x01" * 32,
            "requestData": b"\x02" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
        {
            "tx_hash": "0xbbbc2",
            "block_number": 11,
            "priorityMech": my_mech,
            "requester": "0xR2",
            "numRequests": 1,
            "requestId": b"\x03" * 32,
            "requestData": b"\x04" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
        {
            "tx_hash": "0xbbbc5",
            "block_number": 11,
            "priorityMech": my_mech,
            "requester": "0xR2",
            "numRequests": 1,
            "requestId": b"\x03" * 32,
            "requestData": b"\x04" * 32,
            "status": 1,
            "request_delivery_rate": 100,
        },
    ]

    # check data is empty and wait_for_timeout_tasks has to be processed well
    pending_reqs_body: Dict[str, Any] = {
        "data": [],
        "wait_for_timeout_tasks": wait_for_timeout_tasks,
    }

    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()

    msg = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=pending_reqs_body),
    )
    ch.handle(msg)

    assert len(ch.pending_tasks) == 3

    # check data and wait_for_timeout_tasks
    pending_reqs_body2: Dict[str, Any] = {
        "data": reqs,
        "wait_for_timeout_tasks": wait_for_timeout_tasks,
    }

    ch2 = ContractHandler(name="contract", skill_context=handler_context)
    ch2.setup()

    msg2 = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=pending_reqs_body2),
    )
    ch2.handle(msg2)

    assert len(ch2.pending_tasks) == 5


# ---------------------------------------------------------------------------
# Additional coverage tests
# ---------------------------------------------------------------------------


def test_base_handler_teardown(handler_context: Any) -> None:
    """Teardown logs without error."""
    h: IpfsHandler = IpfsHandler(name="ipfs", skill_context=handler_context)
    h.setup()
    h.teardown()  # line 179


def test_acn_handler_handle(handler_context: Any) -> None:
    """AcnHandler.handle logs and calls on_message_handled."""

    h = hmod.AcnHandler(name="acn", skill_context=handler_context)
    h.setup()
    h.handle(SimpleNamespace())  # lines 203-204


def test_contract_handler_step_in_list_size(handler_context: Any) -> None:
    """step_in_list_size property returns params.step_in_list_size."""
    ch: ContractHandler = ContractHandler(
        name="contract", skill_context=handler_context
    )
    ch.setup()
    assert ch.step_in_list_size == handler_context.params.step_in_list_size  # line 317


def test_contract_handler_mech_type_and_mech_types_body_keys(
    handler_context: SimpleNamespace,
) -> None:
    """MECH_TYPE and MECH_TYPES body keys update shared_state."""

    params: Any = handler_context.params
    params.in_flight_req = True
    params.req_type = "legacy"

    body: Dict[str, Any] = {
        "mech_type": "token",
        "mech_types": {"token": "0xBT"},  # nosec B105
    }
    ch: ContractHandler = ContractHandler(
        name="contract", skill_context=handler_context
    )
    ch.setup()

    msg: SimpleNamespace = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=body),
    )
    ch.handle(msg)

    assert handler_context.shared_state[hmod.PAYMENT_MODEL] == "token"  # lines 348-349
    assert handler_context.shared_state[hmod.PAYMENT_INFO] == {
        "token": "0xBT"  # nosec B105
    }  # lines 354-355


def test_contract_handler_handle_get_undelivered_reqs_empty(
    handler_context: SimpleNamespace,
) -> None:
    """_handle_get_undelivered_reqs with empty data returns early (reqs_count==0)."""
    params: Any = handler_context.params
    params.req_type = "legacy"

    ch: ContractHandler = ContractHandler(
        name="contract", skill_context=handler_context
    )
    ch.setup()
    # Call directly to bypass the outer `if body.get("data") or ...` guard
    ch._handle_get_undelivered_reqs(
        {"data": [], "wait_for_timeout_tasks": []}
    )  # lines 390-391

    assert len(ch.pending_tasks) == 0


def test_contract_handler_handle_get_undelivered_reqs_stamps_timed_out(
    handler_context: SimpleNamespace,
) -> None:
    """Timed-out requests loaded from the contract are stamped with the handler's clock."""
    params: Any = handler_context.params
    params.req_type = "marketplace"
    ch: ContractHandler = ContractHandler(
        name="contract", skill_context=handler_context
    )
    ch.setup()
    req: Dict[str, Any] = {
        "requestId": b"\x07" * 32,
        "priorityMech": "0xOther",
        "status": 2,
    }

    before = time.time()
    ch._handle_get_undelivered_reqs(
        {"data": [], "wait_for_timeout_tasks": [], "timed_out_requests": [req]}
    )
    after = time.time()

    assert ch.unprocessed_timed_out_tasks == [req]
    assert before <= req["enqueued_at_local"] <= after


def test_contract_handler_handle_get_undelivered_reqs_keeps_existing_stamp(
    handler_context: SimpleNamespace,
) -> None:
    """A timed-out request echoed back by a later poll keeps its first stamp."""
    params: Any = handler_context.params
    params.req_type = "marketplace"
    ch: ContractHandler = ContractHandler(
        name="contract", skill_context=handler_context
    )
    ch.setup()
    req: Dict[str, Any] = {
        "requestId": b"\x07" * 32,
        "priorityMech": "0xOther",
        "status": 2,
        "enqueued_at_local": 1000.0,
    }

    ch._handle_get_undelivered_reqs(
        {"data": [], "wait_for_timeout_tasks": [], "timed_out_requests": [req]}
    )

    assert ch.unprocessed_timed_out_tasks == [req]
    assert req["enqueued_at_local"] == 1000.0


def test_contract_handler_wait_for_timeout_status(
    handler_context: SimpleNamespace,
) -> None:
    """WAIT_FOR_TIMEOUT_STATUS with high delivery_rate puts request in wait_for_timeout_tasks."""

    params: Any = handler_context.params
    params.req_type = "marketplace"
    params.req_params.from_block["marketplace"] = 0
    my_mech: str = params.agent_mech_contract_addresses[0]
    params.mech_to_max_delivery_rate = {my_mech.lower(): 5}

    ch: ContractHandler = ContractHandler(
        name="contract", skill_context=handler_context
    )
    ch.setup()

    body: Dict[str, Any] = {
        "data": [
            {
                "tx_hash": "0xwait",
                "block_number": 30,
                "priorityMech": "0xOtherMech",  # not my mech
                "requester": "0xR",
                "numRequests": 1,
                "requestIds": [b"\x55" * 32],
                "requestDatas": [b"\x66" * 32],
                "status": hmod.WAIT_FOR_TIMEOUT_STATUS,  # 1
                "request_delivery_rate": 10,  # >= 5
            }
        ]
    }
    msg: SimpleNamespace = SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=body),
    )
    ch.handle(msg)

    assert (
        len(ch.wait_for_timeout_tasks) == 1
    )  # lines 298-302 (property) + 455-460 (branch)


def test_start_prometheus_server_calls_start_http_server(
    handler_context: Any, monkeypatch: Any
) -> None:
    """start_prometheus_server invokes prometheus_client.start_http_server."""

    called: Dict[str, Any] = {}
    monkeypatch.setattr(
        hmod, "start_http_server", lambda port: called.__setitem__("port", port)
    )

    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    mh.start_prometheus_server()  # lines 552-553

    assert "port" in called


def test_fetch_offchain_request_info_bad_request_missing_key(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """_handle_offchain_request_info returns 400 when request_id is absent from body."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    http_msg: Any = make_http_msg({})  # no request_id → KeyError → bad request
    mh._handle_offchain_request_info(http_msg, http_dialogue)  # lines 650-653

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value


def test_make_unavailable_balance_response_static(
    handler_context: Any, monkeypatch: Any
) -> None:
    """_make_unavailable_balance_response returns well-formed unavailable dict."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    result: Dict[str, Any] = mh._make_unavailable_balance_response(
        500, "test reason"
    )  # line 809

    assert result["status"] == "unavailable"
    assert result["required_amount"] == 500
    assert result["available_amount"] == 0
    assert result["reason"] == "test reason"


def test_get_ledger_settings_missing_rpc(
    handler_context: Any, monkeypatch: Any
) -> None:
    """_get_ledger_settings returns unavailable when RPC address is empty."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    handler_context.params.default_chain_id = "gnosis"
    handler_context.params.gnosis_ledger_rpc = ""  # falsy → line 929

    settings: Dict[str, Any] = mh._get_ledger_settings()
    assert settings["status"] == "unavailable"
    assert "Missing RPC config" in settings["reason"]


def test_get_mech_payment_type(handler_context: Any, monkeypatch: Any) -> None:
    """_get_mech_payment_type returns the mech_type from contract response."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    with patch.object(
        hmod.OlasMechContract, "get_mech_type", return_value={"mech_type": "token"}
    ):
        result = mh._get_mech_payment_type(MagicMock(), "0xMECH")  # lines 894-895

    assert result == "token"


def test_get_balance_tracker_address_for_payment_type(
    handler_context: Any, monkeypatch: Any
) -> None:
    """_get_balance_tracker_address_for_payment_type returns address from contract response."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    with patch.object(
        hmod.MechMarketplaceContract,
        "get_balance_tracker_for_mech_type",
        return_value={"data": "0xBT"},
    ):
        result = mh._get_balance_tracker_address_for_payment_type(  # lines 904-909
            ledger_api=MagicMock(),
            marketplace_address="0xMARKET",
            payment_type="token",
        )

    assert result == "0xBT"


def test_get_requester_balance(handler_context: Any, monkeypatch: Any) -> None:
    """_get_requester_balance returns balance from contract response."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    with patch.object(
        hmod.BalanceTrackerContract,
        "get_requester_balance",
        return_value={"requester_balance": 42},
    ):
        result = mh._get_requester_balance(  # lines 915-920
            ledger_api=MagicMock(),
            balance_tracker_address="0xBT",
            requester="0xSENDER",
        )

    assert result == 42


def test_check_offchain_requester_balance_non_ok_ledger(
    handler_context: Any, monkeypatch: Any
) -> None:
    """_check_offchain_requester_balance returns unavailable when ledger settings not OK."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    monkeypatch.setattr(
        mh,
        "_get_ledger_settings",
        lambda: {"status": "unavailable", "reason": "no rpc"},
    )

    result: Dict[str, Any] = mh._check_offchain_requester_balance(
        "0xSENDER", 100
    )  # lines 822-827

    assert result["status"] == "unavailable"
    assert result["required_amount"] == 100
    assert result["available_amount"] == 0


def test_check_offchain_requester_balance_payment_type_none(
    handler_context: Any, monkeypatch: Any
) -> None:
    """_check_offchain_requester_balance returns unavailable when payment type is None."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    monkeypatch.setattr(
        mh,
        "_get_ledger_settings",
        lambda: {"status": "ok", "rpc_address": "http://rpc", "chain_id": 100},
    )
    monkeypatch.setattr(mh, "_get_mech_payment_type", lambda api, addr: None)

    fake_api = MagicMock()
    fake_api.api.to_checksum_address = lambda x: x

    with patch.object(hmod, "EthereumApi", return_value=fake_api):
        result: Dict[str, Any] = mh._check_offchain_requester_balance(
            "0xSENDER", 100
        )  # lines 844-847

    assert result["status"] == "unavailable"
    assert "payment type" in result["reason"]


def test_check_offchain_requester_balance_no_balance_tracker(
    handler_context: Any, monkeypatch: Any
) -> None:
    """_check_offchain_requester_balance returns unavailable when balance tracker is zero."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    monkeypatch.setattr(
        mh,
        "_get_ledger_settings",
        lambda: {"status": "ok", "rpc_address": "http://rpc", "chain_id": 100},
    )
    monkeypatch.setattr(mh, "_get_mech_payment_type", lambda api, addr: "token")
    monkeypatch.setattr(
        mh,
        "_get_balance_tracker_address_for_payment_type",
        lambda **kw: "0x" + "0" * 40,  # int == 0
    )

    fake_api = MagicMock()
    fake_api.api.to_checksum_address = lambda x: x

    with patch.object(hmod, "EthereumApi", return_value=fake_api):
        result: Dict[str, Any] = mh._check_offchain_requester_balance(
            "0xSENDER", 100
        )  # lines 856-860

    assert result["status"] == "unavailable"
    assert "balance tracker" in result["reason"]


def test_check_offchain_requester_balance_success(
    handler_context: Any, monkeypatch: Any
) -> None:
    """_check_offchain_requester_balance returns OK with balance on full success path."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    monkeypatch.setattr(
        mh,
        "_get_ledger_settings",
        lambda: {"status": "ok", "rpc_address": "http://rpc", "chain_id": 100},
    )
    monkeypatch.setattr(mh, "_get_mech_payment_type", lambda api, addr: "token")
    monkeypatch.setattr(
        mh,
        "_get_balance_tracker_address_for_payment_type",
        lambda **kw: "0x" + "1" * 40,  # non-zero
    )
    monkeypatch.setattr(mh, "_get_requester_balance", lambda **kw: 500)
    monkeypatch.setattr(
        mh, "_resolve_balance_tracker_asset", lambda **kw: "0xUSDCToken"
    )

    fake_api = MagicMock()
    fake_api.api.to_checksum_address = lambda x: x

    with patch.object(hmod, "EthereumApi", return_value=fake_api):
        result: Dict[str, Any] = mh._check_offchain_requester_balance(
            "0xSENDER", 100
        )  # lines 830-879

    assert result["status"] == "ok"
    assert result["available_amount"] == 500
    assert result["required_amount"] == 100
    # The 402 challenge builder reads asset from this key; if the wiring
    # regresses, the challenge would fall back to ZERO_ADDRESS and the
    # trader's asset-match guard would reject every deposit.
    assert result[hmod.ResponseKey.ASSET_ADDRESS.value] == "0xUSDCToken"


def test_check_offchain_requester_balance_exception(
    handler_context: Any, monkeypatch: Any
) -> None:
    """_check_offchain_requester_balance returns unavailable when an exception is raised."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    monkeypatch.setattr(
        mh,
        "_get_ledger_settings",
        lambda: {"status": "ok", "rpc_address": "http://rpc", "chain_id": 100},
    )

    with patch.object(hmod, "EthereumApi", side_effect=RuntimeError("rpc down")):
        result: Dict[str, Any] = mh._check_offchain_requester_balance(
            "0xSENDER", 100
        )  # lines 886-889

    assert result["status"] == "unavailable"
    assert result["required_amount"] == 100
    assert "rpc down" in result["reason"]


# ---------------------------------------------------------------------------
# filter_requests edge cases
# ---------------------------------------------------------------------------


def _make_contract_handler(handler_context: SimpleNamespace) -> ContractHandler:
    """Create a fresh ContractHandler with the given context."""
    # Ensure mech_to_max_delivery_rate has our mech so the property doesn't KeyError
    my_mech = handler_context.params.agent_mech_contract_addresses[0].lower()
    handler_context.params.mech_to_max_delivery_rate.setdefault(my_mech, 0)
    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()
    return ch


def _base_req(**overrides: Any) -> Dict[str, Any]:
    """Return a minimal marketplace request dict, merging overrides."""
    d: Dict[str, Any] = {
        "tx_hash": "0xbase",
        "block_number": 1,
        "priorityMech": "0xMechAddr",
        "requester": "0xReq",
        "numRequests": 1,
        "requestIds": [b"\x01" * 32],
        "requestDatas": [b"\x02" * 32],
        "requestId": "rid-1",
        "status": 1,
        "request_delivery_rate": 100,
    }
    d.update(overrides)
    return d


def test_filter_requests_missing_priority_mech_skips(
    handler_context: SimpleNamespace,
) -> None:
    """Request without 'priorityMech' key should be skipped (not crash)."""
    ch = _make_contract_handler(handler_context)
    req = _base_req(status=hmod.DELIVERED_STATUS)
    del req["priorityMech"]

    ch.filter_requests([req])

    # delivered + no matching mech → falls through to else (skipped)
    assert len(ch.pending_tasks) == 0
    assert len(ch.unprocessed_timed_out_tasks) == 0
    assert len(ch.wait_for_timeout_tasks) == 0


def test_filter_requests_missing_delivery_rate_skips(
    handler_context: SimpleNamespace,
) -> None:
    """Request missing 'request_delivery_rate' with WAIT status should be skipped."""
    my_mech: str = handler_context.params.agent_mech_contract_addresses[0].lower()
    handler_context.params.mech_to_max_delivery_rate = {my_mech: 50}
    ch = _make_contract_handler(handler_context)
    req = _base_req(
        priorityMech="0xOther",
        status=hmod.WAIT_FOR_TIMEOUT_STATUS,
    )
    del req["request_delivery_rate"]

    ch.filter_requests([req])

    assert len(ch.pending_tasks) == 0
    assert len(ch.wait_for_timeout_tasks) == 0


def test_filter_requests_none_status_goes_to_else(
    handler_context: SimpleNamespace,
) -> None:
    """Request with missing 'status' key should be skipped (falls to else)."""
    ch = _make_contract_handler(handler_context)
    req = _base_req(priorityMech="0xOther")
    del req["status"]

    ch.filter_requests([req])

    assert len(ch.pending_tasks) == 0
    assert len(ch.unprocessed_timed_out_tasks) == 0
    assert len(ch.wait_for_timeout_tasks) == 0


def test_filter_requests_delivered_for_my_mech_skipped(
    handler_context: SimpleNamespace,
) -> None:
    """Delivered request (status=3) for my mech goes to else branch."""
    ch = _make_contract_handler(handler_context)
    req = _base_req(status=hmod.DELIVERED_STATUS)

    ch.filter_requests([req])

    assert len(ch.pending_tasks) == 0
    assert len(ch.unprocessed_timed_out_tasks) == 0
    assert len(ch.wait_for_timeout_tasks) == 0


def test_filter_requests_wait_below_max_rate_skipped(
    handler_context: SimpleNamespace,
) -> None:
    """WAIT_FOR_TIMEOUT with delivery rate below max is skipped."""
    my_mech: str = handler_context.params.agent_mech_contract_addresses[0].lower()
    handler_context.params.mech_to_max_delivery_rate = {my_mech: 200}
    ch = _make_contract_handler(handler_context)
    req = _base_req(
        priorityMech="0xOther",
        status=hmod.WAIT_FOR_TIMEOUT_STATUS,
        request_delivery_rate=100,
    )

    ch.filter_requests([req])

    assert len(ch.wait_for_timeout_tasks) == 0


def test_filter_requests_wait_at_max_rate_enqueued(
    handler_context: SimpleNamespace,
) -> None:
    """WAIT_FOR_TIMEOUT with delivery rate >= max goes to wait_for_timeout_tasks."""
    my_mech_lower: str = handler_context.params.agent_mech_contract_addresses[0].lower()
    handler_context.params.mech_to_max_delivery_rate = {my_mech_lower: 100}
    ch = _make_contract_handler(handler_context)
    req = _base_req(
        priorityMech="0xOther",
        status=hmod.WAIT_FOR_TIMEOUT_STATUS,
        request_delivery_rate=100,
    )

    ch.filter_requests([req])

    assert len(ch.wait_for_timeout_tasks) == 1


def test_filter_requests_mixed_batch(
    handler_context: SimpleNamespace,
) -> None:
    """Mixed batch: my-mech-pending, timed-out, wait-for-timeout, and delivered."""
    my_mech: str = handler_context.params.agent_mech_contract_addresses[0]
    my_mech_lower: str = my_mech.lower()
    handler_context.params.mech_to_max_delivery_rate = {my_mech_lower: 50}
    ch = _make_contract_handler(handler_context)

    reqs = [
        _base_req(priorityMech=my_mech, status=1),  # → pending
        _base_req(priorityMech="0xOther", status=hmod.TIMED_OUT_STATUS),  # → timed_out
        _base_req(
            priorityMech="0xOther",
            status=hmod.WAIT_FOR_TIMEOUT_STATUS,
            request_delivery_rate=60,
        ),  # → wait (60 >= 50)
        _base_req(priorityMech=my_mech, status=hmod.DELIVERED_STATUS),  # → skipped
    ]

    ch.filter_requests(reqs)

    assert len(ch.pending_tasks) == 1
    assert len(ch.unprocessed_timed_out_tasks) == 1
    assert len(ch.wait_for_timeout_tasks) == 1


def test_filter_requests_stamps_enqueued_at_local(
    handler_context: SimpleNamespace,
) -> None:
    """A pending request for my mech carries the handler's clock as ``enqueued_at_local``."""
    my_mech: str = handler_context.params.agent_mech_contract_addresses[0]
    ch = _make_contract_handler(handler_context)
    req = _base_req(priorityMech=my_mech, status=1)

    before = time.time()
    ch.filter_requests([req])
    after = time.time()

    assert ch.pending_tasks == [req]
    assert before <= req["enqueued_at_local"] <= after


def test_filter_requests_stamps_enqueued_at_local_on_timed_out(
    handler_context: SimpleNamespace,
) -> None:
    """A timed-out request from another mech is stamped when queued for step-in."""
    ch = _make_contract_handler(handler_context)
    req = _base_req(priorityMech="0xOther", status=hmod.TIMED_OUT_STATUS)

    before = time.time()
    ch.filter_requests([req])
    after = time.time()

    assert ch.unprocessed_timed_out_tasks == [req]
    assert before <= req["enqueued_at_local"] <= after


EARLIER_STAMP = 1000.0  # a stamp left by a previous poll


@pytest.mark.parametrize(
    "mine, status",
    [(True, 1), (False, hmod.TIMED_OUT_STATUS)],
    ids=["pending_for_my_mech", "timed_out_step_in"],
)
def test_filter_requests_keeps_existing_enqueued_at_local(
    handler_context: SimpleNamespace, mine: bool, status: int
) -> None:
    """A request seen on an earlier poll keeps its first ``enqueued_at_local``.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param mine: whether the request names this mech as priority mech.
    :param status: the on-chain request status.
    """
    my_mech: str = handler_context.params.agent_mech_contract_addresses[0]
    ch = _make_contract_handler(handler_context)
    req = _base_req(
        priorityMech=my_mech if mine else "0xOther",
        status=status,
        enqueued_at_local=EARLIER_STAMP,
    )

    ch.filter_requests([req])

    assert req["enqueued_at_local"] == EARLIER_STAMP


def test_filter_requests_empty_list(
    handler_context: SimpleNamespace,
) -> None:
    """Empty request list is a no-op."""
    ch = _make_contract_handler(handler_context)
    ch.filter_requests([])

    assert len(ch.pending_tasks) == 0


# ---------------------------------------------------------------------------
# Offchain HTTP body cap and ipfs_hash format validation
# ---------------------------------------------------------------------------


def _make_signed_request_body(
    ipfs_hash: str = _DEFAULT_IPFS_HASH,
    delivery_rate: str = "123",
    request_id: str = "req-hardening",
    ipfs_data: str = _DEFAULT_IPFS_DATA,
    nonce: str = "0",
) -> Dict[str, str]:
    """Build a valid signed-request body used by hardening tests.

    ``signature`` and ``nonce`` are populated with syntactically-valid
    placeholders so the ingress parse succeeds; tests that exercise real
    accept paths install a stub verifier via ``_install_verify_ok`` and
    tests that exercise sig-verify itself override these fields.

    The default ``ipfs_hash`` is the multihash-stripped CID of
    ``_DEFAULT_IPFS_DATA`` so the CID-binding check at the top of the
    accept path passes without the individual test having to derive
    the hash itself. Tests that want to exercise the mismatch branch
    override either ``ipfs_hash`` or ``ipfs_data`` (or both) directly.

    :param ipfs_hash: 0x-prefixed hex ipfs hash value for the body.
    :param delivery_rate: decimal delivery rate string for the body.
    :param request_id: request_id string for the body.
    :param ipfs_data: raw JSON string for the body.
    :param nonce: decimal nonce string for the body.
    :return: a request-body dict with all required fields populated.
    """
    return {
        "ipfs_hash": ipfs_hash,
        "request_id": request_id,
        "ipfs_data": ipfs_data,
        "delivery_rate": delivery_rate,
        "sender": "0x0000000000000000000000000000000000000001",
        "signature": "0x" + "00" * 65,
        "nonce": nonce,
    }


def _install_verify_ok(mh: Any, monkeypatch: Any) -> None:
    """Make _verify_offchain_request_signature accept every request.

    Boundary-level stub for tests that focus on downstream behaviour
    (balance check, 402 flow, receipt header). The sig-verify method
    itself is exercised by dedicated tests that feed real signatures
    through the real code path. Returns a ``SignatureVerdict`` (post
    the ``bool`` → verdict refactor) so callers can branch on
    ``is_infra`` to distinguish 401 vs 503.

    Also stubs the admission-gate call (``_bind_wire_nonce_to_chain``)
    and the checksum resolver (``_resolve_sender_checksum``) so
    downstream tests that only care about the balance / 402 / receipt
    branches don't need to also stand up a ``MechMarketplaceContract``
    stub — the admission gate is exercised by its own dedicated tests.

    :param mh: the ``MechHttpHandler`` instance to patch.
    :param monkeypatch: the pytest ``monkeypatch`` fixture.
    """
    monkeypatch.setattr(
        mh,
        "_verify_offchain_request_signature",
        lambda **_kwargs: hmod.SignatureVerdict(ok=True, reason="", is_infra=False),
    )
    monkeypatch.setattr(
        mh,
        "_bind_wire_nonce_to_chain",
        lambda **_kwargs: hmod.SignatureVerdict(ok=True, reason="", is_infra=False),
    )
    monkeypatch.setattr(
        mh,
        "_resolve_sender_checksum",
        lambda sender: str(sender),
    )


def _install_balance_ok(mh: Any, monkeypatch: Any) -> None:
    """Make _check_offchain_requester_balance return an OK, sufficient response.

    Also installs the passing sig-verify stub so downstream tests that
    only care about the balance path don't 401 at the new accept-time
    signature gate.

    :param mh: the ``MechHttpHandler`` instance to patch.
    :param monkeypatch: the pytest ``monkeypatch`` fixture.
    """
    _install_verify_ok(mh, monkeypatch)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: {
            "status": "ok",
            "required_amount": int(delivery_rate),
            "available_amount": int(delivery_rate) + 1,
            "reason": "ok",
        },
    )


def test_signed_requests_rejects_oversized_http_body(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """HTTP body larger than MAX_HTTP_BODY_BYTES is rejected with 400 before decode."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()

    padding_bytes = hmod.MAX_HTTP_BODY_BYTES + 1
    base = _make_signed_request_body(request_id="req-oversized")
    base["ipfs_data"] = '{"foo":"' + "x" * padding_bytes + '"}'
    http_msg: Any = make_http_msg(base)
    assert len(http_msg.body) > hmod.MAX_HTTP_BODY_BYTES

    parse_calls: List[Any] = []
    original_parse_qs = hmod.urllib.parse.parse_qs

    def spy_parse_qs(*args: Any, **kwargs: Any) -> Any:
        parse_calls.append(args)
        return original_parse_qs(*args, **kwargs)

    monkeypatch.setattr(hmod.urllib.parse, "parse_qs", spy_parse_qs)

    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []
    assert parse_calls == [], "parse_qs was called despite oversized body"


@pytest.mark.parametrize(
    "bad_hash",
    [
        "0xabc",
        "0x" + "ab" * 33,
        "0x" + "ab" * 64,
        "ab" * 32,
        "0x" + "z" * 64,
    ],
    ids=[
        "too_short",
        "wrong_length_66_byte_hex",
        "far_too_long",
        "missing_0x_prefix",
        "non_hex_chars",
    ],
)
def test_signed_requests_rejects_invalid_ipfs_hash(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    bad_hash: str,
) -> None:
    """Malformed ipfs_hash strings are rejected with 400, nothing enqueued."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()

    # Numeric request_id keeps this test aimed at the ipfs_hash validator.
    # A non-numeric one would short-circuit on the new upfront REQUEST_ID_RE
    # guard at :meth:`_handle_signed_requests` and the ipfs_hash branch
    # would never run — 400 for the wrong reason.
    body = _make_signed_request_body(ipfs_hash=bad_hash, request_id="1")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


@pytest.mark.parametrize(
    "delivery_rate_str",
    [
        "-1",
        "0",
        str(hmod.MAX_DELIVERY_RATE + 1),
    ],
    ids=["negative", "zero", "above_uint256"],
)
def test_signed_requests_rejects_out_of_range_delivery_rate(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    delivery_rate_str: str,
) -> None:
    """Delivery rate outside [MIN_DELIVERY_RATE, MAX_DELIVERY_RATE] is rejected."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()

    # Numeric request_id keeps this aimed at the delivery-rate range check;
    # a non-numeric one would short-circuit at the REQUEST_ID_RE guard.
    body = _make_signed_request_body(delivery_rate=delivery_rate_str, request_id="1")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


def test_signed_requests_accepts_the_minimum_delivery_rate(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """delivery_rate=1, the lowest rate that can settle, is accepted."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()

    body = _make_signed_request_body(delivery_rate="1", request_id="7")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


# A mech price above the shared fixture's, so a request can sign below it.
PRICED_MECH_DELIVERY_RATE = 100


def _post_signed_request(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    delivery_rate: str,
    mech_to_max_delivery_rate: Dict[str, int],
) -> Any:
    """Post one signed request under the given mech rate config and return the reply.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param delivery_rate: the decimal rate the request signs.
    :param mech_to_max_delivery_rate: the mech rate config for this request.
    :return: the HTTP response the handler sent.
    """
    handler_context.params.mech_to_max_delivery_rate = mech_to_max_delivery_rate
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()
    body = _make_signed_request_body(delivery_rate=delivery_rate, request_id="8")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)
    return handler_context.outbox.sent[-1]


def _marketplace_mech(handler_context: Any) -> str:
    """Return the marketplace mech key configured in ``params_stub``.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :return: the marketplace mech address as stored in ``mech_to_config``.
    """
    return next(iter(handler_context.params.mech_to_config))


@pytest.mark.parametrize(
    "delivery_rate",
    ["1", str(PRICED_MECH_DELIVERY_RATE - 1)],
    ids=["one_base_unit", "one_below_the_mech_rate"],
)
def test_signed_requests_rejects_a_rate_below_the_mech_delivery_rate(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, delivery_rate: str
) -> None:
    """A signed rate below the mech's configured rate is refused with 400 and not queued.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param delivery_rate: the decimal rate the request signs.
    """
    mech = _marketplace_mech(handler_context)
    resp = _post_signed_request(
        handler_context,
        http_dialogue,
        monkeypatch,
        delivery_rate,
        {mech: PRICED_MECH_DELIVERY_RATE},
    )

    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    payload = json.loads(resp.body)
    assert payload["mech_delivery_rate"] == PRICED_MECH_DELIVERY_RATE
    assert handler_context.shared_state["pending_tasks"] == []


@pytest.mark.parametrize(
    ("delivery_rate", "key_case"),
    [
        (str(PRICED_MECH_DELIVERY_RATE), str.lower),
        (str(PRICED_MECH_DELIVERY_RATE + 1), str.lower),
        (str(PRICED_MECH_DELIVERY_RATE), str.upper),
    ],
    ids=["at_the_mech_rate", "above_the_mech_rate", "upper_case_config_key"],
)
def test_signed_requests_accepts_a_rate_covering_the_mech_delivery_rate(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    delivery_rate: str,
    key_case: Any,
) -> None:
    """A signed rate at or above the mech's rate is queued, whatever the config key's case.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param delivery_rate: the decimal rate the request signs.
    :param key_case: how the mech address is cased in the rate config.
    """
    mech = key_case(_marketplace_mech(handler_context))
    resp = _post_signed_request(
        handler_context,
        http_dialogue,
        monkeypatch,
        delivery_rate,
        {mech: PRICED_MECH_DELIVERY_RATE},
    )

    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


def test_signed_requests_between_the_tool_minimum_and_the_mech_rate_are_queued_when_priced(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """With pricing on, a tool's listed minimum below the mech's rate is the bound.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    params = handler_context.params
    handler_context.shared_state[hmod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    params.mech_to_max_delivery_rate = {
        _marketplace_mech(handler_context): PRICED_MECH_DELIVERY_RATE
    }
    params.tools_to_minimum_cap = {_PRICED_TOOL: PRICED_MECH_DELIVERY_RATE // 2}
    mh = _patched_handler_for_balance(handler_context, monkeypatch, 10**9)

    resp = _post_cap(
        mh,
        http_dialogue,
        PRICED_MECH_DELIVERY_RATE * 3 // 4,
        request_id="9152",
        ipfs_data=_tool_ipfs_data(_PRICED_TOOL),
    )

    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


@pytest.mark.parametrize(
    "delivery_rate",
    [1, PRICED_MECH_DELIVERY_RATE - 1],
    ids=["one_base_unit", "one_below_the_mech_rate"],
)
def test_priced_tool_without_a_listed_minimum_keeps_the_mech_rate(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, delivery_rate: int
) -> None:
    """With pricing on, a tool with no listed minimum is bounded by the mech's rate.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param delivery_rate: the rate the request signs.
    """
    params = handler_context.params
    handler_context.shared_state[hmod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    params.mech_to_max_delivery_rate = {
        _marketplace_mech(handler_context): PRICED_MECH_DELIVERY_RATE
    }
    params.tools_to_minimum_cap = {}
    mh = _patched_handler_for_balance(handler_context, monkeypatch, 10**9)

    resp = _post_cap(
        mh,
        http_dialogue,
        delivery_rate,
        request_id="9153",
        ipfs_data=_tool_ipfs_data(_PRICED_TOOL),
    )

    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["minimum_cap"] == PRICED_MECH_DELIVERY_RATE
    assert handler_context.shared_state["pending_tasks"] == []


def test_signed_requests_below_the_tool_minimum_are_refused_when_priced(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """With pricing on and the mech's rate skipped, the tool's minimum cap still refuses.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    params = handler_context.params
    handler_context.shared_state[hmod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    params.mech_to_max_delivery_rate = {
        _marketplace_mech(handler_context): PRICED_MECH_DELIVERY_RATE
    }
    params.tools_to_minimum_cap = {_PRICED_TOOL: PRICED_MECH_DELIVERY_RATE * 2}
    mh = _patched_handler_for_balance(handler_context, monkeypatch, 10**9)

    resp = _post_cap(
        mh,
        http_dialogue,
        PRICED_MECH_DELIVERY_RATE * 2 - 1,
        request_id="9151",
        ipfs_data=_tool_ipfs_data(_PRICED_TOOL),
    )

    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["minimum_cap"] == PRICED_MECH_DELIVERY_RATE * 2
    assert handler_context.shared_state["pending_tasks"] == []


def test_signed_requests_refused_when_no_mech_delivery_rate_is_configured(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Without a configured rate for the marketplace mech, intake answers 503 and queues nothing.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    resp = _post_signed_request(handler_context, http_dialogue, monkeypatch, "123", {})

    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


def test_signed_requests_stamps_receipt_time_on_enqueued_task(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """An accepted off-chain task carries the handler's clock as ``enqueued_at_local``; a body value is dropped and logged.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()
    info_lines: List[str] = []
    monkeypatch.setattr(
        handler_context.logger,
        "info",
        lambda msg, *args, **_: info_lines.append(msg % args if args else msg),
    )

    body = _make_signed_request_body(request_id="8")
    body["enqueued_at_local"] = "1"
    before = time.time()
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)
    after = time.time()

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    task = handler_context.shared_state["pending_tasks"][0]
    assert isinstance(task["enqueued_at_local"], float)
    assert before <= task["enqueued_at_local"] <= after
    dropped = [ln for ln in info_lines if "Dropping body keys" in ln]
    assert dropped == [
        "Dropping body keys outside the offchain request format from request '8': "
        "['enqueued_at_local']"
    ]


def test_signed_requests_store_the_sender_in_checksum_form(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The queued task carries the EIP-55 form of ``sender``, not the wire spelling.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    wire_sender = "0x3e45c17f8bd7f07f1e0e25c95389956e93ed663f"
    checksum_sender = "0x3e45c17F8bd7F07f1e0e25C95389956e93eD663f"
    monkeypatch.setattr(mh, "_resolve_sender_checksum", lambda sender: checksum_sender)
    mh.setup()

    body = _make_signed_request_body(request_id="9")
    body["sender"] = wire_sender
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    task = handler_context.shared_state["pending_tasks"][0]
    assert task["sender"] == checksum_sender


def test_enqueue_offchain_request_reserved_keys_filter_blocks_body_overrides(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Client-supplied body keys can not override trusted enqueue-time fields.

    ``_enqueue_offchain_request`` merges the parsed HTTP body via ``**data``
    into the pending task dict. Without the request-format filter, a
    request carrying an extra ``requestId`` / ``request_id`` /
    ``is_offchain`` / ``data`` / ``request_delivery_rate`` key would
    silently overwrite the trusted values the handler just set. That
    would (a) re-plant the wire-format ``str`` ``request_id`` and defeat
    the ``int(request_id)`` coercion at ingress, (b) let the client route
    an off-chain task down the on-chain IPFS-GET branch by flipping
    ``is_offchain`` to False, (c) replace the trusted content-hash bytes
    with attacker-controlled payload bytes, and (d) plant a
    ``request_delivery_rate`` that bypasses the tool-minimum-price gate
    while the on-chain-signed rate the requester is actually charged
    stays untouched.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()

    body = _make_signed_request_body(delivery_rate="123", request_id="42")
    # ``body["request_id"]`` (snake) IS the source of truth read by
    # ``_handle_signed_requests`` — the request-format filter's job is to
    # stop it from ALSO surviving as a snake-case dupe on the pending
    # task alongside the trusted ``requestId`` (camel) int. So the
    # source-of-truth ``"42"`` stays; camel + everything else is poisoned.
    body["requestId"] = "999999"
    body["is_offchain"] = "false"
    body["data"] = "0x" + "de" * 32
    body["request_delivery_rate"] = "0"
    # The filter also keeps out the four keys
    # ``_handle_done_task`` re-spreads via ``**executing_task`` and the
    # ``tool`` used for pricing / metrics. A body value here would
    # otherwise ride through executing_task → done_task → consensus and
    # reroute delivery, misattribute the executor, desync the on-chain
    # signature, or point the tool-price gate at the wrong tool.
    body["mech_address"] = "0xATTACKERMECH"
    body["task_executor_address"] = "0xATTACKEREXECUTOR"
    body["request_id_nonce"] = "999"
    body["requestIdWithNonce"] = "999"
    body["tool"] = "attacker-tool"
    # ``signature`` is a full-length placeholder so the ingress
    # format guard (``SIGNATURE_RE``) accepts it; the test still
    # pins that it survives the request-format filter untouched.
    valid_signature = "0x" + "aa" * 65
    body["signature"] = valid_signature

    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    pending = handler_context.shared_state["pending_tasks"]
    assert len(pending) == 1
    task = pending[0]
    # Trusted values won on every reserved key.
    assert task[hmod.RequestKey.REQUEST_ID_CAMEL.value] == 42
    assert task[hmod.RequestKey.IS_OFFCHAIN.value] is True
    # ``BodyKey.DATA`` is derived from the wire ``ipfs_hash`` — which
    # ``_make_signed_request_body`` sets to the CID of
    # ``_DEFAULT_IPFS_DATA`` so the accept-time CID-binding check
    # passes. Assert against the same derivation.
    assert task[hmod.BodyKey.DATA.value] == bytes.fromhex(_DEFAULT_IPFS_HASH[2:])
    assert task[hmod.RequestKey.REQUEST_DELIVERY_RATE.value] == 123
    # Snake-case ``request_id`` must never appear on the pending task:
    # ``_handle_done_task`` spreads ``**executing_task`` into ``done_task``
    # and this key would silently overwrite the canonical int, resurrecting
    # the mixed-type ``sorted()`` crash + str/int keying divergence the
    # PR chain closes.
    assert hmod.RequestKey.REQUEST_ID.value not in task
    # Round-3 keys must not leak into the pending task either.
    for reserved in (
        "mech_address",
        "task_executor_address",
        "request_id_nonce",
        "requestIdWithNonce",
        "tool",
    ):
        assert reserved not in task, f"reserved key {reserved!r} leaked from body"
    # Non-reserved key still flows through.
    assert task["signature"] == valid_signature


@pytest.mark.parametrize(
    "extra_key, extra_value",
    [
        ("dynamic_tool_cost", "1"),
        ("cost_dict", {"total_cost": 0.000001, "total_tokens": 5}),
        ("pricing", {"computed_price": 1}),
        ("actual_delivery_rate", "1"),
        ("priorityMech", "0x" + "11" * 20),
        ("timeout_deadline", "0"),
        ("some_unknown_field", "x"),
        ("", "x"),
    ],
)
def test_enqueue_offchain_request_carries_only_the_request_format_fields(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    extra_key: str,
    extra_value: Any,
) -> None:
    """A body field outside the off-chain request format is not put on the task.

    The request is still accepted, and the format's own fields are carried.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param extra_key: a body key outside the request format.
    :param extra_value: the value sent under that key.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    _install_balance_ok(mh, monkeypatch)
    mh.setup()

    body = _make_signed_request_body(delivery_rate="123", request_id="42")
    body[extra_key] = extra_value

    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    assert handler_context.outbox.sent[-1].status_code == HttpCode.OK_CODE.value
    task = handler_context.shared_state["pending_tasks"][0]
    assert extra_key not in task
    carried = set(task) & set(hmod.OFFCHAIN_BODY_TASK_KEYS)
    assert carried == set(body) & set(hmod.OFFCHAIN_BODY_TASK_KEYS)
    assert task[hmod.RequestKey.SIGNATURE.value] == body["signature"]
    assert task[hmod.RequestKey.REQUEST_DELIVERY_RATE.value] == 123


# --- guard tests for the defensive paths added in the remediation -----------


def _http_handler(handler_context: Any, monkeypatch: Any) -> MechHttpHandler:
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    return mh


def test_build_402_challenge_raises_without_balance_tracker_address(
    handler_context: Any, monkeypatch: Any
) -> None:
    """The 402 builder refuses to emit zero-address deposit instructions."""
    mh = _http_handler(handler_context, monkeypatch)
    with pytest.raises(ValueError, match="balance_tracker_address"):
        mh._build_402_challenge(
            {hmod.ResponseKey.PAYMENT_TYPE.value: "0x01"},
            error_msg="insufficient balance",
        )


def test_build_402_challenge_forwards_asset_address_from_balance_check(
    handler_context: Any, monkeypatch: Any
) -> None:
    """The 402 challenge's ``asset`` field comes from ``balance_check.asset_address``."""
    mh = _http_handler(handler_context, monkeypatch)
    challenge = mh._build_402_challenge(
        {
            hmod.ResponseKey.BALANCE_TRACKER_ADDRESS.value: "0xBalanceTracker",
            hmod.ResponseKey.ASSET_ADDRESS.value: "0xUSDCToken",
        },
        error_msg="insufficient balance",
    )
    assert challenge["asset"] == "0xUSDCToken"


def test_build_402_challenge_missing_asset_address_falls_back_to_native(
    handler_context: Any, monkeypatch: Any
) -> None:
    """A missing or None ``asset_address`` falls back to ``ZERO_ADDRESS`` (native)."""
    mh = _http_handler(handler_context, monkeypatch)
    challenge = mh._build_402_challenge(
        {
            hmod.ResponseKey.BALANCE_TRACKER_ADDRESS.value: "0xBalanceTracker",
            hmod.ResponseKey.ASSET_ADDRESS.value: None,
        },
        error_msg="insufficient balance",
    )
    assert challenge["asset"] == hmod.ZERO_ADDRESS


def test_resolve_balance_tracker_asset_caches_per_address(
    handler_context: Any, monkeypatch: Any
) -> None:
    """The token() lookup runs once per tracker address and is cached."""
    mh = _http_handler(handler_context, monkeypatch)
    calls: List[str] = []

    def _stub(**kwargs: Any) -> Dict[str, str]:
        calls.append(kwargs["contract_address"])
        return {"token_address": "0xUSDCToken"}

    monkeypatch.setattr(hmod.BalanceTrackerContract, "get_token_address", _stub)
    ledger_api = MagicMock()

    a1 = mh._resolve_balance_tracker_asset(ledger_api, "0xTracker1")
    a2 = mh._resolve_balance_tracker_asset(ledger_api, "0xTracker1")
    a3 = mh._resolve_balance_tracker_asset(ledger_api, "0xTracker2")

    assert a1 == "0xUSDCToken"
    assert a2 == "0xUSDCToken"
    assert a3 == "0xUSDCToken"
    assert calls == ["0xTracker1", "0xTracker2"]


@pytest.mark.parametrize(
    "raised",
    [
        pytest.param(
            hmod.ContractLogicError("execution reverted"), id="contract_logic_error"
        ),
        pytest.param(
            hmod.BadFunctionCallOutput("bare 0x return"),
            id="bad_function_call_output",
        ),
    ],
)
def test_resolve_balance_tracker_asset_native_tracker_returns_zero_address(
    handler_context: Any, monkeypatch: Any, raised: BaseException
) -> None:
    """A native tracker surfaces as ``ContractLogicError`` or ``BadFunctionCallOutput``.

    Both are deterministic identities of a native tracker (the
    provider chooses between them based on whether it returns an
    error object or a bare ``0x`` for the missing selector). Both
    resolve to ``ZERO_ADDRESS`` and cache so the next 402 for the
    same tracker does not re-RPC.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param raised: the deterministic native-tracker exception under test.
    """
    mh = _http_handler(handler_context, monkeypatch)

    def _revert(**_kwargs: Any) -> None:
        raise raised

    monkeypatch.setattr(hmod.BalanceTrackerContract, "get_token_address", _revert)
    asset = mh._resolve_balance_tracker_asset(MagicMock(), "0xNativeTracker")
    assert asset == hmod.ZERO_ADDRESS
    # Same address a second time — no re-attempt of the deterministic call.
    calls: List[Any] = []

    def _would_replace(**kwargs: Any) -> Dict[str, str]:
        calls.append(kwargs)
        return {"token_address": "0xShouldNotSee"}

    monkeypatch.setattr(
        hmod.BalanceTrackerContract, "get_token_address", _would_replace
    )
    asset2 = mh._resolve_balance_tracker_asset(MagicMock(), "0xNativeTracker")
    assert asset2 == hmod.ZERO_ADDRESS
    assert calls == []


def test_resolve_balance_tracker_asset_transient_failure_is_not_cached(
    handler_context: Any, monkeypatch: Any
) -> None:
    """Timeout / queue-saturation returns ZERO_ADDRESS but does not poison the cache.

    ``_run_with_wall_clock_deadline`` raises
    ``concurrent.futures.TimeoutError`` on deadline expiry and
    ``RuntimeError(RPC_QUEUE_SATURATED)`` under executor queue
    pressure. Caching the ZERO_ADDRESS fallback on those paths would
    latch a wrong-asset verdict for the process lifetime — exactly
    the config-drift class this PR replaces with an on-chain read.
    The transient branch must NOT write the cache so the next
    request retries and eventually reads the real token address.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    import concurrent.futures as _cf

    mh = _http_handler(handler_context, monkeypatch)
    calls: List[Any] = []

    def _timeout_once_then_ok(**kwargs: Any) -> Dict[str, str]:
        calls.append(kwargs)
        if len(calls) == 1:
            raise _cf.TimeoutError("balance_tracker_token deadline")
        return {"token_address": "0xUSDCToken"}

    monkeypatch.setattr(
        hmod.BalanceTrackerContract, "get_token_address", _timeout_once_then_ok
    )
    ledger_api = MagicMock()

    first = mh._resolve_balance_tracker_asset(ledger_api, "0xUSDCTracker")
    assert first == hmod.ZERO_ADDRESS
    assert "0xUSDCTracker" not in mh._balance_tracker_asset_cache

    second = mh._resolve_balance_tracker_asset(ledger_api, "0xUSDCTracker")
    assert second == "0xUSDCToken"
    assert mh._balance_tracker_asset_cache["0xUSDCTracker"] == "0xUSDCToken"
    assert len(calls) == 2


def test_send_ok_response_rejects_non_newline_extra_headers(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A non-newline-terminated header block is rejected (can't merge body)."""
    mh = _http_handler(handler_context, monkeypatch)
    http_msg: Any = make_http_msg({"request_id": "req-x"})
    with pytest.raises(ValueError, match="newline-terminated"):
        mh._send_ok_response(
            http_msg=http_msg,
            http_dialogue=http_dialogue,
            data={"request_id": "req-x"},
            extra_headers="X-No-Newline: y",
        )


def test_send_rejection_response_rejects_non_newline_extra_headers(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Same newline guard on the rejection sender."""
    mh = _http_handler(handler_context, monkeypatch)
    http_msg: Any = make_http_msg({"request_id": "req-x"})
    with pytest.raises(ValueError, match="newline-terminated"):
        mh._send_rejection_response(
            http_msg,
            http_dialogue,
            "req-x",
            reason="r",
            status_code=HttpCode.PAYMENT_REQUIRED_CODE.value,
            status_text="t",
            extra_headers="X-No-Newline: y",
        )


def test_handler_replies_500_when_402_build_fails(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """If the 402 builder raises, the handler replies 500 instead of hanging."""
    monkeypatch.setattr(
        MechHttpHandler,
        "_check_offchain_requester_balance",
        lambda self, sender, delivery_rate: {
            hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value,
            hmod.ResponseKey.AVAILABLE_AMOUNT.value: 0,
            hmod.ResponseKey.REQUIRED_AMOUNT.value: int(delivery_rate),
        },
    )
    mh = _http_handler(handler_context, monkeypatch)
    _install_verify_ok(mh, monkeypatch)
    http_msg: Any = make_http_msg(
        _make_signed_request_body(delivery_rate="1", request_id="500")
    )
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.INTERNAL_SERVER_ERROR_CODE.value


# ---------------------------------------------------------------------------
# Offchain signature verification
# ---------------------------------------------------------------------------


import requests as _requests_for_sigverify  # noqa: E402
from eth_account import Account as _Account  # noqa: E402
from eth_utils import to_checksum_address as _to_checksum  # noqa: E402

from packages.valory.skills.task_execution.utils.request_id import (  # noqa: E402
    compute_request_id as _compute_request_id,
)
from packages.valory.skills.task_execution.utils.request_id import (  # noqa: E402
    compute_request_id_with_nonce as _compute_request_id_with_nonce,
)

_SIGVERIFY_MARKETPLACE = "0xdEaDbeefdEaDbeefdEadbEefdeADBeEfDeAdBeEf"
_SIGVERIFY_MECH = "0xCAFECAFECAFECAFECAFECAFECAFECAFECAFECAFE"
_SIGVERIFY_MECH_DELIVERY_RATE = 1
_SIGVERIFY_DOMAIN_SEPARATOR = b"\xab" * 32
_SIGVERIFY_EXPLICIT_DOMAIN_SEPARATOR = b"\xba" * 32
# Far enough away that every test's floor check passes.
_EXPLICIT_DEADLINE = 2**32
_SIGVERIFY_PAYMENT_TYPE = b"\xcd" * 32
_SIGVERIFY_PRIVATE_KEY = "0x" + "42" * 32
# Runtime code of a deployed contract and the EIP-7702 delegation designator
# (``0xef0100`` + delegate address) an EOA carries once it delegates.
_CONTRACT_CODE = bytes.fromhex("6080604052")
_DELEGATED_EOA_CODE = bytes.fromhex("ef0100") + b"\x11" * 20


def _install_sender_code(monkeypatch: Any, code: bytes) -> List[str]:
    """Make every sender's code read return ``code``; return the addresses read.

    :param monkeypatch: the pytest ``monkeypatch`` fixture.
    :param code: the code bytes every read returns.
    :return: a list that records each address the handler reads code for.
    """
    reads: List[str] = []

    def _get_code(ledger_api: Any, address: str) -> bytes:
        reads.append(address)
        return code

    monkeypatch.setattr(hmod, "get_account_code", _get_code)
    return reads


def _seed_verification_constants(
    mh: MechHttpHandler, params: SimpleNamespace, monkeypatch: Any
) -> None:
    """Seed the marketplace / mech addresses and boot-time constants used by verify.

    The constants would normally be fetched from chain in ``setup()``; this
    helper stamps them directly so the sig-verify path can run end-to-end
    without an RPC. ``_get_ledger_settings`` is also patched to return a
    non-error value so the ``EthereumApi`` construction path succeeds; the
    ``ledger_api`` returned is discarded because the verify path only uses
    its checksum helper.

    :param mh: the ``MechHttpHandler`` instance to patch.
    :param params: the params ``SimpleNamespace`` used by the handler.
    :param monkeypatch: the pytest ``monkeypatch`` fixture.
    """
    params.mech_marketplace_address = _SIGVERIFY_MARKETPLACE
    params.agent_mech_contract_addresses = [_SIGVERIFY_MECH]
    # Post the round-6 refactor, the handler resolves the mech address
    # via ``mech_to_config`` scanning for ``is_marketplace_mech``; stamp
    # a matching entry so ``_resolve_marketplace_mech_address`` returns
    # ``_SIGVERIFY_MECH`` and the sig-verify path uses the same address
    # the test's ``_compute_request_id`` was called with.
    params.mech_to_config = {
        _SIGVERIFY_MECH.lower(): SimpleNamespace(
            is_marketplace_mech=True,
            use_dynamic_pricing=False,
        )
    }
    params.mech_to_max_delivery_rate = {
        _SIGVERIFY_MECH.lower(): _SIGVERIFY_MECH_DELIVERY_RATE
    }
    mh._domain_separator = _SIGVERIFY_DOMAIN_SEPARATOR
    mh._payment_type = _SIGVERIFY_PAYMENT_TYPE
    mh._marketplace_mech_address = _SIGVERIFY_MECH
    # Bypass the RPC that _verify_offchain_request_signature would otherwise
    # try to open. Both the balance and verify paths would call this — the
    # verify path only needs the address prep to succeed. Returning ``ok``
    # with an unroutable RPC is fine because the tests never let the code
    # actually make a network call.
    monkeypatch.setattr(
        mh,
        "_get_ledger_settings",
        lambda: {
            hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value,
            hmod.ResponseKey.RPC_ADDRESS.value: "http://127.0.0.1:1",
            hmod.ResponseKey.CHAIN_ID.value: 100,
        },
    )
    # Stub the on-chain ``mapNonces`` read on ``MechMarketplaceContract``
    # so the sig-verify nonce-binding step does not attempt a real RPC
    # against the placeholder endpoint stamped above. Returning 0 keeps
    # the default scenario nonces (``0..16``) inside the accept window
    # so happy-path tests still exercise the accept branch; tests that
    # want a different on-chain value re-monkeypatch this attribute.
    monkeypatch.setattr(
        hmod.MechMarketplaceContract,
        "get_nonce",
        classmethod(
            lambda cls, ledger_api, contract_address, sender_address: {"data": 0}
        ),
    )
    # Senders have no code unless a test installs some, so the default
    # scenarios take the ``ecrecover`` branch without an RPC.
    _install_sender_code(monkeypatch, b"")


def _sig_body(
    request_id: str,
    delivery_rate: int,
    nonce: int,
    sender: str,
    signature_hex: str,
    ipfs_hash: str = _DEFAULT_IPFS_HASH,
    ipfs_data: str = _DEFAULT_IPFS_DATA,
) -> Dict[str, str]:
    """Build a signed-request body populated for a sig-verify scenario.

    The default ``ipfs_hash`` matches the CID of ``ipfs_data`` so the
    accept path's binding check passes; tests that exercise a mismatch
    override either field directly.

    :param request_id: decimal request_id string for the body.
    :param delivery_rate: requester-signed delivery rate.
    :param nonce: requester nonce.
    :param sender: requester address.
    :param signature_hex: hex-encoded signature bytes.
    :param ipfs_hash: 0x-prefixed hex ipfs hash value for the body.
    :param ipfs_data: raw JSON string carried inline in the body.
    :return: a signed-request body dict.
    """
    return {
        "ipfs_hash": ipfs_hash,
        "request_id": request_id,
        "ipfs_data": ipfs_data,
        "delivery_rate": str(delivery_rate),
        "sender": sender,
        "signature": signature_hex,
        "nonce": str(nonce),
    }


def _make_eoa_scenario(delivery_rate: int = 123, nonce: int = 0) -> Dict[str, Any]:
    """Sign a request_id derived from the marketplace formula with a fixed EOA key.

    ``nonce=0`` matches the default ``get_nonce`` stub installed by
    ``_seed_verification_constants`` combined with an empty
    outstanding-nonces set on a fresh handler, so happy-path callers
    hit the admission gate's ``wire == expected`` accept branch
    without an extra monkeypatch.

    :param delivery_rate: the requester-signed delivery rate embedded
        in the derived request id.
    :param nonce: the wire nonce embedded in the derived request id.
    :return: dict with the fields the ``_sig_body`` helper needs
        (sender / request_id / ipfs_hash / delivery_rate / nonce /
        signature_hex).
    """
    account = _Account.from_key(_SIGVERIFY_PRIVATE_KEY)
    sender = _to_checksum(account.address)
    # The signature commits to ``keccak(ipfs_hash)``; the CID-binding
    # check in the accept path then requires ``ipfs_hash`` to be the CID
    # of the ``ipfs_data`` bytes the mech will run. ``_sig_body`` uses
    # ``_DEFAULT_IPFS_DATA`` for the body; the ``ipfs_hash`` computed
    # from that same payload is what the returned scenario carries so
    # the accept path sees a matched pair.
    ipfs_hash = _DEFAULT_IPFS_HASH
    request_data = bytes.fromhex(ipfs_hash[2:])
    request_id_bytes = _compute_request_id(
        marketplace=_SIGVERIFY_MARKETPLACE,
        mech=_SIGVERIFY_MECH,
        requester=sender,
        request_data=request_data,
        delivery_rate=delivery_rate,
        payment_type=_SIGVERIFY_PAYMENT_TYPE,
        nonce=nonce,
        domain_separator=_SIGVERIFY_DOMAIN_SEPARATOR,
    )
    signature = account.unsafe_sign_hash(request_id_bytes).signature
    return {
        "sender": sender,
        "request_id": str(int.from_bytes(request_id_bytes, "big")),
        "ipfs_hash": ipfs_hash,
        "delivery_rate": delivery_rate,
        "nonce": nonce,
        "signature_hex": "0x" + signature.hex(),
    }


def test_verify_offchain_signature_eoa_valid_accepts_and_enqueues(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A well-formed EOA-signed request is accepted (200) and enqueued."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    balance_calls: List[Dict[str, Any]] = []

    def fake_balance(sender: str, delivery_rate: int) -> Dict[str, Any]:
        balance_calls.append({"sender": sender, "delivery_rate": delivery_rate})
        return {
            hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value,
            hmod.ResponseKey.REQUIRED_AMOUNT.value: int(delivery_rate),
            hmod.ResponseKey.AVAILABLE_AMOUNT.value: int(delivery_rate) + 1,
            hmod.ResponseKey.REASON.value: "ok",
            hmod.ResponseKey.BALANCE_TRACKER_ADDRESS.value: "0xBalanceTracker",
            hmod.ResponseKey.PAYMENT_TYPE.value: "0xpaymenttype",
            hmod.ResponseKey.CHAIN_ID.value: 100,
        }

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", fake_balance)

    scenario = _make_eoa_scenario()
    http_msg: Any = make_http_msg(
        _sig_body(
            request_id=scenario["request_id"],
            delivery_rate=scenario["delivery_rate"],
            nonce=scenario["nonce"],
            sender=scenario["sender"],
            signature_hex=scenario["signature_hex"],
            ipfs_hash=scenario["ipfs_hash"],
        )
    )
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(balance_calls) == 1, "balance check must run after a valid signature"
    assert len(handler_context.shared_state["pending_tasks"]) == 1


def test_verify_offchain_signature_eoa_invalid_rejects_401_before_balance_check(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A bad EOA signature is rejected 401 before the balance-check RPC runs."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    balance_calls: List[Dict[str, Any]] = []

    def fake_balance(sender: str, delivery_rate: int) -> Dict[str, Any]:
        balance_calls.append({"sender": sender, "delivery_rate": delivery_rate})
        return {hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value}

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", fake_balance)

    scenario = _make_eoa_scenario()
    # Zero the r component: recovery fails or yields another address than
    # the declared sender, which has no code, so ecrecover alone decides.
    bad_sig = "0x" + "00" * 32 + scenario["signature_hex"][2 + 64 :]
    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=bad_sig,
        ipfs_hash=scenario["ipfs_hash"],
    )

    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.UNAUTHORIZED_CODE.value
    assert balance_calls == [], "balance check must not run when signature fails"
    assert handler_context.shared_state["pending_tasks"] == []


def test_verify_offchain_signature_safe_eip1271_true_accepts(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A Safe sender whose isValidSignature returns the magic value is accepted."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    _install_sender_code(monkeypatch, _CONTRACT_CODE)

    balance_calls: List[Any] = []

    def _spy_balance_check(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return {
            hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value,
            hmod.ResponseKey.REQUIRED_AMOUNT.value: int(delivery_rate),
            hmod.ResponseKey.AVAILABLE_AMOUNT.value: int(delivery_rate) + 1,
            hmod.ResponseKey.REASON.value: "ok",
            hmod.ResponseKey.BALANCE_TRACKER_ADDRESS.value: "0xBalanceTracker",
            hmod.ResponseKey.PAYMENT_TYPE.value: "0xpaymenttype",
            hmod.ResponseKey.CHAIN_ID.value: 100,
        }

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance_check)

    # Sender is a Safe (contract with code), so EIP-1271 decides; the
    # signature is from an arbitrary key that does not recover to it.
    safe_sender = _to_checksum("0x" + "99" * 20)
    ipfs_hash = _DEFAULT_IPFS_HASH
    request_data = bytes.fromhex(ipfs_hash[2:])
    delivery_rate = 42
    nonce = 3
    _install_nonce_stub(monkeypatch, on_chain_nonce=nonce)
    request_id_bytes = _compute_request_id(
        marketplace=_SIGVERIFY_MARKETPLACE,
        mech=_SIGVERIFY_MECH,
        requester=safe_sender,
        request_data=request_data,
        delivery_rate=delivery_rate,
        payment_type=_SIGVERIFY_PAYMENT_TYPE,
        nonce=nonce,
        domain_separator=_SIGVERIFY_DOMAIN_SEPARATOR,
    )
    # An arbitrary EOA signs the hash; it is not ``safe_sender``.
    arbitrary_sig = (
        _Account.from_key("0x" + "77" * 32).unsafe_sign_hash(request_id_bytes).signature
    )

    monkeypatch.setattr(
        hmod,
        "check_eip1271_signature",
        lambda **_kw: _Eip1271Verdict.VALID,
    )

    body = _sig_body(
        request_id=str(int.from_bytes(request_id_bytes, "big")),
        delivery_rate=delivery_rate,
        nonce=nonce,
        sender=safe_sender,
        signature_hex="0x" + arbitrary_sig.hex(),
        ipfs_hash=ipfs_hash,
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert balance_calls == [safe_sender]
    assert len(handler_context.shared_state["pending_tasks"]) == 1


def test_verify_offchain_signature_safe_eip1271_false_rejects_before_balance_check(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A Safe whose isValidSignature returns False is rejected 401 before balance check."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    _install_sender_code(monkeypatch, _CONTRACT_CODE)

    balance_calls: List[Any] = []

    def _spy_balance_check(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return {hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value}

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance_check)

    safe_sender = _to_checksum("0x" + "aa" * 20)
    ipfs_hash = "0x" + "ab" * 32
    request_data = bytes.fromhex(ipfs_hash[2:])
    delivery_rate = 42
    nonce = 3
    request_id_bytes = _compute_request_id(
        marketplace=_SIGVERIFY_MARKETPLACE,
        mech=_SIGVERIFY_MECH,
        requester=safe_sender,
        request_data=request_data,
        delivery_rate=delivery_rate,
        payment_type=_SIGVERIFY_PAYMENT_TYPE,
        nonce=nonce,
        domain_separator=_SIGVERIFY_DOMAIN_SEPARATOR,
    )
    arbitrary_sig = (
        _Account.from_key("0x" + "77" * 32).unsafe_sign_hash(request_id_bytes).signature
    )

    monkeypatch.setattr(
        hmod,
        "check_eip1271_signature",
        lambda **_kw: _Eip1271Verdict.DECLINED,
    )

    body = _sig_body(
        request_id=str(int.from_bytes(request_id_bytes, "big")),
        delivery_rate=delivery_rate,
        nonce=nonce,
        sender=safe_sender,
        signature_hex="0x" + arbitrary_sig.hex(),
        ipfs_hash=ipfs_hash,
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.UNAUTHORIZED_CODE.value
    assert balance_calls == [], "balance check must not run when signature fails"
    assert handler_context.shared_state["pending_tasks"] == []


@pytest.mark.parametrize(
    "missing_field",
    ["signature", "nonce"],
)
def test_verify_offchain_signature_missing_field_returns_400(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    missing_field: str,
) -> None:
    """Missing signature or nonce field is rejected 400 at ingress parsing."""
    mh = _http_handler(handler_context, monkeypatch)
    _install_verify_ok(mh, monkeypatch)
    balance_calls: List[Any] = []

    def _spy_balance_check(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return {hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value}

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance_check)

    body = _make_signed_request_body(request_id="1")
    body.pop(missing_field)
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert balance_calls == []
    assert handler_context.shared_state["pending_tasks"] == []


def test_verify_offchain_signature_rejects_when_wire_request_id_mismatches_derivation(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A wire request_id that does not match the local derivation fails verification."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    _install_sender_code(monkeypatch, _CONTRACT_CODE)

    balance_calls: List[Any] = []

    def _spy_balance_check(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return {hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value}

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance_check)
    monkeypatch.setattr(
        hmod,
        "check_eip1271_signature",
        lambda **_kw: _Eip1271Verdict.DECLINED,
    )

    scenario = _make_eoa_scenario()
    # Substitute a numerically-valid but wrong request_id; the signature was
    # produced over the correct one, so the derivation-mismatch branch fires.
    wrong_request_id = str((int(scenario["request_id"]) + 1) % (2**256))
    body = _sig_body(
        request_id=wrong_request_id,
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.UNAUTHORIZED_CODE.value
    assert balance_calls == []


def test_verify_offchain_signature_rejects_503_when_constants_unloaded(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Unloaded boot constants surface as 503 (infra), not 401 (bad-sig).

    The sig-verifier returns a ``SignatureVerdict`` with
    ``is_infra=True`` when the marketplace domain-separator or mech
    ``paymentType`` is unset (setup failed or a self-check mismatch
    flipped them off). The handler routes those verdicts to 503 so a
    well-behaved client treats the failure as retryable instead of
    concluding its credentials are wrong.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    # Force the unloaded state that a failed setup would leave behind.
    mh._domain_separator = None
    mh._payment_type = None

    balance_calls: List[Any] = []

    def _spy_balance_check(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return {hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value}

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance_check)

    body = _make_signed_request_body(request_id="1")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert balance_calls == []
    # Pre-auth 503: the caller-supplied request_id must not have
    # landed in the shared response cache — a 503 does not persist
    # a rejection payload any more than a 401 does.
    assert "1" not in handler_context.shared_state["offchain_request_responses"]


# ---------------------------------------------------------------------------
# Nonce binding to on-chain ``MechMarketplace.mapNonces[sender]`` and
# EIP-1271 call safety limits (short timeout + gas cap + cached
# ``EthereumApi``).
# ---------------------------------------------------------------------------


def _install_nonce_stub(monkeypatch: Any, on_chain_nonce: int) -> List[Dict[str, Any]]:
    """Stub ``MechMarketplaceContract.get_nonce`` to return a fixed value.

    Records the call args on a list so tests can assert on which sender
    address the on-chain read was made against. Overrides the default
    permissive stub installed by ``_seed_verification_constants``.

    :param monkeypatch: the pytest ``monkeypatch`` fixture.
    :param on_chain_nonce: the value returned as the on-chain
        ``mapNonces[sender]`` counter.
    :return: the shared list that captures per-call kwargs.
    """
    calls: List[Dict[str, Any]] = []

    def _stub(
        cls: Any, ledger_api: Any, contract_address: Any, sender_address: Any
    ) -> Dict[str, int]:
        calls.append(
            {
                "contract_address": contract_address,
                "sender_address": sender_address,
            }
        )
        return {"data": on_chain_nonce}

    monkeypatch.setattr(hmod.MechMarketplaceContract, "get_nonce", classmethod(_stub))
    return calls


def _make_safe_eip1271_scenario(nonce: int) -> Dict[str, Any]:
    """Build a Safe-shaped sig-verify scenario at a caller-chosen nonce.

    The signature is signed with an arbitrary key that does NOT recover
    to the Safe address. Tests that install sender code send it through
    EIP-1271 and control whether ``check_eip1271_signature`` returns True
    and whether the on-chain ``mapNonces`` read matches.

    :param nonce: the wire nonce embedded in the request body.
    :return: dict with the fields the ``_sig_body`` helper needs.
    """
    safe_sender = _to_checksum("0x" + "77" * 20)
    ipfs_hash = _DEFAULT_IPFS_HASH
    request_data = bytes.fromhex(ipfs_hash[2:])
    delivery_rate = 42
    request_id_bytes = _compute_request_id(
        marketplace=_SIGVERIFY_MARKETPLACE,
        mech=_SIGVERIFY_MECH,
        requester=safe_sender,
        request_data=request_data,
        delivery_rate=delivery_rate,
        payment_type=_SIGVERIFY_PAYMENT_TYPE,
        nonce=nonce,
        domain_separator=_SIGVERIFY_DOMAIN_SEPARATOR,
    )
    arbitrary_sig = (
        _Account.from_key("0x" + "33" * 32).unsafe_sign_hash(request_id_bytes).signature
    )
    return {
        "sender": safe_sender,
        "request_id": str(int.from_bytes(request_id_bytes, "big")),
        "ipfs_hash": ipfs_hash,
        "delivery_rate": delivery_rate,
        "nonce": nonce,
        "signature_hex": "0x" + arbitrary_sig.hex(),
    }


def _ok_balance_check(
    delivery_rate: int = 42,
    requests_covered: int = 1,
) -> Dict[str, Any]:
    """Return a balance-check ``ok`` response covering ``requests_covered`` caps plus one.

    :param delivery_rate: the signed cap of each request.
    :param requests_covered: how many requests at that cap the balance covers.
    :return: the balance-check result.
    """
    return {
        hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value,
        hmod.ResponseKey.REQUIRED_AMOUNT.value: int(delivery_rate),
        hmod.ResponseKey.AVAILABLE_AMOUNT.value: int(delivery_rate) * requests_covered
        + 1,
        hmod.ResponseKey.REASON.value: "ok",
        hmod.ResponseKey.BALANCE_TRACKER_ADDRESS.value: "0xBalanceTracker",
        hmod.ResponseKey.PAYMENT_TYPE.value: "0xpaymenttype",
        hmod.ResponseKey.CHAIN_ID.value: 100,
    }


def test_verify_offchain_signature_accepts_when_wire_nonce_matches_on_chain(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Wire nonce equal to ``mapNonces[sender]`` accepts and enqueues.

    Pins the exact-match lower boundary of the accepted nonce window.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    scenario = _make_eoa_scenario(nonce=5)
    nonce_calls = _install_nonce_stub(monkeypatch, on_chain_nonce=5)
    monkeypatch.setattr(
        mh, "_check_offchain_requester_balance", lambda **_kw: _ok_balance_check()
    )
    # Avoid the balance-check kwargs mismatch — the handler passes
    # ``sender=`` and ``delivery_rate=`` positionally on some callers.
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate),
    )

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(nonce_calls) == 1
    assert nonce_calls[0]["sender_address"] == scenario["sender"]
    assert len(handler_context.shared_state["pending_tasks"]) == 1


def test_verify_offchain_signature_rejects_first_request_when_wire_nonce_above_chain(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """First request from a sender: wire=on_chain+1 rejects 503, not accept.

    With no outstanding requests from the sender, the admission gate's
    expected slot is exactly the on-chain ``mapNonces`` value. A wire
    value one above that skips a slot — settlement would derive a
    different ``request_id`` for it and revert the whole per-sender
    batch. Reject 503 so the client can retry once its earlier
    requests drain (empty in this scenario, so the retry sees the
    same expected slot and lands on the accept branch).

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    scenario = _make_eoa_scenario(nonce=1)
    _install_nonce_stub(monkeypatch, on_chain_nonce=0)

    balance_calls: List[Any] = []

    def _spy_balance(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return _ok_balance_check(delivery_rate)

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance)

    stored: Dict[str, Any] = {}
    _real_send_rejection = mh._send_rejection_response

    def _capture_rejection(
        _http_msg: Any,
        _http_dialogue: Any,
        request_id: str,
        reason: str,
        status_code: int,
        status_text: str,
        **_kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        _real_send_rejection(
            _http_msg,
            _http_dialogue,
            request_id,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **_kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _capture_rejection)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.NONCE_ABOVE_EXPECTED
    assert balance_calls == []
    assert handler_context.shared_state["pending_tasks"] == []


def test_verify_offchain_signature_admission_gate_after_two_outstanding_accepts(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Two outstanding at ``k, k+1``: next accept requires ``k+2``.

    Seeds the sender's outstanding-nonce set at ``{0, 1}`` (as if two
    earlier requests were already accepted) and asserts that a third
    accept with wire ``nonce=2`` is admitted, while wire ``nonce=3``
    is rejected 503 (skips a slot) and wire ``nonce=1`` is rejected
    401 (duplicate of an outstanding slot).

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    _install_nonce_stub(monkeypatch, on_chain_nonce=0)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate),
    )

    # Preload the sender's outstanding-nonce set with the two nonces
    # a pair of prior accepts would have recorded. The scenario helper
    # deterministically returns the same sender across calls, so the
    # key here matches what ``_bind_wire_nonce_to_chain`` will look up.
    sender_checksum = _make_eoa_scenario(nonce=0)["sender"]
    handler_context.shared_state[hmod.OUTSTANDING_NONCES_BY_SENDER] = {
        sender_checksum: {0, 1},
    }

    # Third accept at the expected next slot (k+2): admitted.
    scenario_accept = _make_eoa_scenario(nonce=2)
    body = _sig_body(
        request_id=scenario_accept["request_id"],
        delivery_rate=scenario_accept["delivery_rate"],
        nonce=scenario_accept["nonce"],
        sender=scenario_accept["sender"],
        signature_hex=scenario_accept["signature_hex"],
        ipfs_hash=scenario_accept["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)
    accept_resp = handler_context.outbox.sent[-1]
    assert accept_resp.status_code == HttpCode.OK_CODE.value
    assert (
        2
        in handler_context.shared_state[hmod.OUTSTANDING_NONCES_BY_SENDER][
            sender_checksum
        ]
    )

    # Fourth accept skipping a slot (k+3 when k+2 is now expected): 503.
    scenario_ahead = _make_eoa_scenario(nonce=4)
    body_ahead = _sig_body(
        request_id=scenario_ahead["request_id"],
        delivery_rate=scenario_ahead["delivery_rate"],
        nonce=scenario_ahead["nonce"],
        sender=scenario_ahead["sender"],
        signature_hex=scenario_ahead["signature_hex"],
        ipfs_hash=scenario_ahead["ipfs_hash"],
    )
    http_msg_ahead: Any = make_http_msg(body_ahead)
    mh._handle_signed_requests(http_msg_ahead, http_dialogue)
    ahead_resp = handler_context.outbox.sent[-1]
    assert ahead_resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value

    # Fifth accept duplicating an outstanding slot (k+1): 401.
    scenario_dup = _make_eoa_scenario(nonce=1)
    body_dup = _sig_body(
        request_id=scenario_dup["request_id"],
        delivery_rate=scenario_dup["delivery_rate"],
        nonce=scenario_dup["nonce"],
        sender=scenario_dup["sender"],
        signature_hex=scenario_dup["signature_hex"],
        ipfs_hash=scenario_dup["ipfs_hash"],
    )
    http_msg_dup: Any = make_http_msg(body_dup)
    mh._handle_signed_requests(http_msg_dup, http_dialogue)
    dup_resp = handler_context.outbox.sent[-1]
    assert dup_resp.status_code == HttpCode.UNAUTHORIZED_CODE.value


def test_accept_records_sender_nonce_in_outstanding_set(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A successful accept records the wire nonce under the sender's checksum.

    Pins the accept-side half of the outstanding-nonces lifecycle so a
    regression that stops populating the set would still admit the
    first accept but silently regress the ``next expected == on_chain
    + len(outstanding)`` semantics on the second.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    scenario = _make_eoa_scenario(nonce=0)
    _install_nonce_stub(monkeypatch, on_chain_nonce=0)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate),
    )

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    outstanding = handler_context.shared_state[hmod.OUTSTANDING_NONCES_BY_SENDER]
    assert outstanding == {scenario["sender"]: {0}}


def test_verify_offchain_signature_rejects_401_when_wire_nonce_below_on_chain(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Wire nonce below ``mapNonces[sender]`` rejects 401 before balance check."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    scenario = _make_eoa_scenario(nonce=2)
    _install_nonce_stub(monkeypatch, on_chain_nonce=5)

    balance_calls: List[Any] = []

    def _spy_balance(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return _ok_balance_check(delivery_rate)

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance)

    stored: Dict[str, Any] = {}

    def _capture_rejection(
        _http_msg: Any,
        _http_dialogue: Any,
        request_id: str,
        reason: str,
        status_code: int,
        status_text: str,
        **_kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        # Delegate to the real path so the response is emitted normally.
        _real_send_rejection(
            _http_msg,
            _http_dialogue,
            request_id,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **_kwargs,
        )

    _real_send_rejection = mh._send_rejection_response
    monkeypatch.setattr(mh, "_send_rejection_response", _capture_rejection)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.UNAUTHORIZED_CODE.value
    assert stored["reason"] == hmod.NONCE_BELOW_EXPECTED
    assert balance_calls == [], "balance check must not run when nonce is stale"
    assert handler_context.shared_state["pending_tasks"] == []


def test_verify_offchain_signature_rejects_503_when_wire_nonce_above_expected(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Wire nonce above the sender's next expected slot rejects 503.

    The sender is racing ahead of its own in-flight queue; mech-client
    retries 503 in the next round so the earlier requests get a chance
    to drain and the same body settles when the slot opens. 401 would
    be wrong — the client would treat the credential as permanently
    invalid and stop retrying.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    on_chain = 4
    # No outstanding, so expected next slot equals ``on_chain``. Any
    # wire above that skips a slot.
    wire = on_chain + 5

    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    scenario = _make_eoa_scenario(nonce=wire)
    _install_nonce_stub(monkeypatch, on_chain_nonce=on_chain)

    balance_calls: List[Any] = []

    def _spy_balance(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return _ok_balance_check(delivery_rate)

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance)

    stored: Dict[str, Any] = {}
    _real_send_rejection = mh._send_rejection_response

    def _capture_rejection(
        _http_msg: Any,
        _http_dialogue: Any,
        request_id: str,
        reason: str,
        status_code: int,
        status_text: str,
        **_kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        _real_send_rejection(
            _http_msg,
            _http_dialogue,
            request_id,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **_kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _capture_rejection)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.NONCE_ABOVE_EXPECTED
    assert balance_calls == []


def test_verify_offchain_signature_returns_503_when_mapnonces_read_fails(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A transport failure on the ``mapNonces`` read returns 503, not 401.

    Failing closed at the nonce read (rather than accepting) keeps a
    request that settlement would later reject from enqueuing work the
    operator pays to execute. A ``requests`` transport error is used
    here because that is what a real RPC endpoint failure surfaces as.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    scenario = _make_eoa_scenario(nonce=3)

    def _boom(
        cls: Any, ledger_api: Any, contract_address: Any, sender_address: Any
    ) -> Dict[str, int]:
        raise _requests_for_sigverify.exceptions.ConnectionError("rpc down")

    monkeypatch.setattr(hmod.MechMarketplaceContract, "get_nonce", classmethod(_boom))

    balance_calls: List[Any] = []

    def _spy_balance(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return _ok_balance_check(delivery_rate)

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance)

    stored: Dict[str, Any] = {}
    _real_send_rejection = mh._send_rejection_response

    def _capture_rejection(
        _http_msg: Any,
        _http_dialogue: Any,
        request_id: str,
        reason: str,
        status_code: int,
        status_text: str,
        **_kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        _real_send_rejection(
            _http_msg,
            _http_dialogue,
            request_id,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **_kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _capture_rejection)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.NONCE_READ_FAILED
    assert balance_calls == []
    assert handler_context.shared_state["pending_tasks"] == []


def test_verify_offchain_signature_rejects_503_on_eip1271_timeout(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A transport timeout on the EIP-1271 call surfaces as 503 with the timeout reason.

    Provider-side slowness is an infrastructure signal, not a
    credential rejection: the ``gas`` cap bounds a hostile
    ``isValidSignature`` view to sub-millisecond CPU on the RPC side
    (that path surfaces as ``ContractLogicError`` and flattens to
    ``False`` on the other branch), so a timeout at this depth
    mirrors ``NONCE_READ_FAILED`` — an ``is_infra=True`` verdict that
    routes to 503 so a well-behaved client backs off and retries. The
    nonce read after the sig branch must NOT run when sig-verify
    rejects, so no on-chain ``mapNonces`` call is issued.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    _install_sender_code(monkeypatch, _CONTRACT_CODE)

    scenario = _make_safe_eip1271_scenario(nonce=3)
    nonce_calls = _install_nonce_stub(monkeypatch, on_chain_nonce=3)

    def _timeout(**_kw: Any) -> bool:
        raise TimeoutError("isValidSignature slow")

    monkeypatch.setattr(hmod, "check_eip1271_signature", _timeout)

    balance_calls: List[Any] = []

    def _spy_balance(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return _ok_balance_check(delivery_rate)

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance)

    stored: Dict[str, Any] = {}
    _real_send_rejection = mh._send_rejection_response

    def _capture_rejection(
        _http_msg: Any,
        _http_dialogue: Any,
        request_id: str,
        reason: str,
        status_code: int,
        status_text: str,
        **_kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        _real_send_rejection(
            _http_msg,
            _http_dialogue,
            request_id,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **_kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _capture_rejection)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.EIP1271_CALL_TIMEOUT
    assert balance_calls == []
    assert nonce_calls == [], "nonce read must not run when sig verify rejects"
    assert handler_context.shared_state["pending_tasks"] == []


def test_verify_offchain_signature_wall_clock_deadline_bounds_eip1271_call(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The wall-clock deadline caps the EIP-1271 call independently of provider timeout.

    Replaces ``check_eip1271_signature`` with a stub that sleeps well
    past the wall-clock deadline. The stub would otherwise pin the
    handler thread for its full sleep — long enough for the
    http_server to time out the client at its own 5s reply budget,
    and long enough to stall ABCI processing on the AEA main loop.
    Assert the handler returns a 503 within a small epsilon of the
    deadline (not after the sleep), with the ``EIP1271_CALL_TIMEOUT``
    reason so operators can attribute the outcome.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    import time as _time

    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    _install_sender_code(monkeypatch, _CONTRACT_CODE)

    scenario = _make_safe_eip1271_scenario(nonce=3)
    _install_nonce_stub(monkeypatch, on_chain_nonce=3)

    # Reduce the deadline to keep the test fast while still exercising
    # the deadline branch. The sleep length is 50x the deadline so a
    # regression that waited out the callable would visibly hang the
    # test instead of being masked by a wide epsilon.
    test_deadline = 0.2
    monkeypatch.setattr(hmod, "_RPC_WALL_CLOCK_DEADLINE_SECONDS", test_deadline)

    def _slow_eip1271(**_kw: Any) -> _Eip1271Verdict:
        _time.sleep(test_deadline * 50)
        return _Eip1271Verdict.VALID

    monkeypatch.setattr(hmod, "check_eip1271_signature", _slow_eip1271)

    balance_calls: List[Any] = []

    def _spy_balance(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return _ok_balance_check(delivery_rate)

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance)

    stored: Dict[str, Any] = {}
    _real_send_rejection = mh._send_rejection_response

    def _capture_rejection(
        _http_msg: Any,
        _http_dialogue: Any,
        request_id: str,
        reason: str,
        status_code: int,
        status_text: str,
        **_kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        _real_send_rejection(
            _http_msg,
            _http_dialogue,
            request_id,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **_kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _capture_rejection)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    started_at = _time.monotonic()
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)
    elapsed = _time.monotonic() - started_at

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.EIP1271_CALL_TIMEOUT
    # Deadline enforcement — the handler must return within deadline
    # plus a small epsilon for handler overhead (EthereumApi
    # construction, sig-verify prep, response encoding), NOT after
    # the 50x-deadline sleep the stub would otherwise impose. 2s of
    # slack absorbs handler overhead (EthereumApi construction,
    # sig-verify prep, response encoding) under CI parallel load
    # while keeping the assertion well below the 10s the stub would
    # sleep if the deadline did nothing — so a regression that waited
    # out the full sleep is still caught immediately.
    assert elapsed < test_deadline + 2.0, (
        f"handler returned in {elapsed:.3f}s but wall-clock deadline is "
        f"{test_deadline}s; regression would let a slow isValidSignature "
        f"pin the AEA main loop past the http_server reply budget"
    )
    assert balance_calls == []


def test_bind_wire_nonce_to_chain_wall_clock_deadline_bounds_mapnonces_read(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The wall-clock deadline caps the ``mapNonces`` read the same way.

    Same shape as the EIP-1271 test above but on the nonce-bind path.
    Asserts the admission gate returns 503 with ``NONCE_READ_FAILED``
    within the deadline when the underlying read hangs.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    import time as _time

    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    scenario = _make_eoa_scenario(nonce=0)
    test_deadline = 0.2
    monkeypatch.setattr(hmod, "_RPC_WALL_CLOCK_DEADLINE_SECONDS", test_deadline)

    def _slow_get_nonce(
        cls: Any, ledger_api: Any, contract_address: Any, sender_address: Any
    ) -> Dict[str, int]:
        _time.sleep(test_deadline * 50)
        return {"data": 0}

    monkeypatch.setattr(
        hmod.MechMarketplaceContract, "get_nonce", classmethod(_slow_get_nonce)
    )

    balance_calls: List[Any] = []

    def _spy_balance(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return _ok_balance_check(delivery_rate)

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance)

    stored: Dict[str, Any] = {}
    _real_send_rejection = mh._send_rejection_response

    def _capture_rejection(
        _http_msg: Any,
        _http_dialogue: Any,
        request_id: str,
        reason: str,
        status_code: int,
        status_text: str,
        **_kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        _real_send_rejection(
            _http_msg,
            _http_dialogue,
            request_id,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **_kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _capture_rejection)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    started_at = _time.monotonic()
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)
    elapsed = _time.monotonic() - started_at

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.NONCE_READ_FAILED
    # Tight epsilon so a regression that waited out the 50x sleep
    # (10s vs 0.2s deadline) visibly fails instead of masking. 2s of
    # slack absorbs handler overhead (EthereumApi construction,
    # sig-verify prep, response encoding) under CI parallel load
    # while keeping the assertion well below the 10s the stub would
    # sleep if the deadline did nothing — so a regression is caught
    # immediately.
    assert elapsed < test_deadline + 2.0, (
        f"handler returned in {elapsed:.3f}s but wall-clock deadline is "
        f"{test_deadline}s; regression would let a slow mapNonces read "
        f"pin the AEA main loop past the http_server reply budget"
    )
    assert balance_calls == []


def test_get_ledger_api_caches_instance_per_rpc_and_chain_and_timeout(
    handler_context: Any, monkeypatch: Any
) -> None:
    """Repeated ``_get_ledger_api`` calls with the same key return the same instance.

    The cache eliminates per-request ``RotatingHTTPProvider`` and
    connection pool construction on the accept path. Different timeout
    values are separately keyed so the short-timeout instance used for
    the EIP-1271 view does not overwrite the ledger-default instance
    used for balance checks.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    construction_count = {"n": 0}
    real_ctor = hmod.EthereumApi

    def _counting_ctor(**kwargs: Any) -> Any:
        construction_count["n"] += 1
        return real_ctor(**kwargs)

    monkeypatch.setattr(hmod, "EthereumApi", _counting_ctor)

    # Same key, 100 accesses — one construction.
    first = mh._get_ledger_api("http://127.0.0.1:1", 100)
    for _ in range(99):
        assert mh._get_ledger_api("http://127.0.0.1:1", 100) is first
    assert construction_count["n"] == 1

    # Different chain_id — new construction.
    second = mh._get_ledger_api("http://127.0.0.1:1", 137)
    assert second is not first
    assert construction_count["n"] == 2

    # Same rpc + chain but a short timeout — separate cache slot.
    short = mh._get_ledger_api("http://127.0.0.1:1", 100, timeout_seconds=3.0)
    assert short is not first
    assert construction_count["n"] == 3
    # Repeated short-timeout access — no extra construction.
    assert mh._get_ledger_api("http://127.0.0.1:1", 100, timeout_seconds=3.0) is short
    assert construction_count["n"] == 3


# ---------------------------------------------------------------------------
# CID-binding check on the accept path (ipfs_hash must equal CID of ipfs_data)
# ---------------------------------------------------------------------------


def test_signed_requests_accepts_body_whose_cid_matches_posted_ipfs_hash(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A body whose CID matches the wire ``ipfs_hash`` is accepted and enqueued.

    The 34-byte multihash form (``0x1220 || sha256``) is accepted as
    equivalent to the 32-byte bare-digest form; both reduce to the same
    32-byte digest for the compare.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    # Build the wire ipfs_hash in the 34-byte multihash form: strip the
    # ``0x`` prefix, prepend the SHA-256 multihash prefix ``1220``, add
    # ``0x`` back. The handler's binding check must accept both encodings.
    multihash_form_ipfs_hash = "0x1220" + _DEFAULT_IPFS_HASH[2:]
    body = _make_signed_request_body(
        request_id="7001",
        ipfs_data=_DEFAULT_IPFS_DATA,
        ipfs_hash=multihash_form_ipfs_hash,
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


def test_signed_requests_rejects_when_ipfs_hash_does_not_match_body(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A body whose CID does NOT match the wire ipfs_hash is rejected 400.

    The signature authorises work described by ``keccak(ipfs_hash)``; a
    body that hashes to a different content commitment would enqueue
    arbitrary work under a signature that authorised different content.
    The handler must reject before enqueue, and the balance check must
    not fire.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    balance_calls: List[Any] = []

    def _spy_balance_check(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return {hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value}

    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance_check)
    mh.setup()
    _install_verify_ok(mh, monkeypatch)

    # Post a body whose ipfs_data is NOT what the ipfs_hash commits to.
    mismatched_data = '{"other":"payload"}'
    body = _make_signed_request_body(
        request_id="7002",
        ipfs_data=mismatched_data,
        ipfs_hash=_DEFAULT_IPFS_HASH,  # commits to _DEFAULT_IPFS_DATA
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == hmod.IPFS_HASH_BODY_MISMATCH
    # Nothing enqueued, no balance RPC.
    assert handler_context.shared_state["pending_tasks"] == []
    assert handler_context.shared_state["in_memory_requests"] == {}
    assert balance_calls == []


def test_signed_requests_rejects_when_ipfs_data_is_empty(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Empty ``ipfs_data`` fails the CID-binding check (no bytes to hash)."""
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    body = _make_signed_request_body(
        request_id="7003",
        ipfs_data="",
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


# ---------------------------------------------------------------------------
# Nonce coercion + numeric sort discipline
# ---------------------------------------------------------------------------


def test_signed_requests_stores_nonce_as_int_on_pending_task(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The coerced ``int`` nonce lands on the pending task.

    Downstream (see
    ``task_submission_abci.behaviours._get_offchain_tasks_deliver_data``)
    sorts the offchain done-task list by ``nonce`` and the sort key must
    be an ``int`` — a wire ``str`` would sort lexicographically and
    mis-order the batch against the on-chain ``mapNonces`` array consume.
    Pin the ``int`` coercion at the enqueue boundary here so any future
    regression fails locally instead of surfacing as a bad on-chain
    delivery.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    body = _make_signed_request_body(request_id="7010", nonce="10")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    pending = handler_context.shared_state["pending_tasks"]
    assert len(pending) == 1
    stored_nonce = pending[0]["nonce"]
    assert isinstance(
        stored_nonce, int
    ), f"nonce must be int post ingress coercion, got {type(stored_nonce).__name__}"
    assert stored_nonce == 10


def test_signed_requests_two_task_batch_sorts_nonce_numerically(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Nonces ``9`` and ``10`` sort numerically (9 before 10), not as strings.

    This is the exact scenario the task_submission_abci sort key
    consumes. A str-typed nonce would sort lexicographically —
    ``["10", "9"]`` — and the on-chain ``mapNonces`` array consume
    would fail the whole batch.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=123
    )

    # Send nonce="10" first, then nonce="9". A lexicographic sort would
    # keep the wire order; a numeric sort would swap them.
    first_msg: Any = make_http_msg(
        _make_signed_request_body(request_id="7020", nonce="10")
    )
    mh._handle_signed_requests(
        first_msg,
        http_dialogue,
    )
    second_msg: Any = make_http_msg(
        _make_signed_request_body(
            request_id="7021",
            nonce="9",
            # Vary the ipfs_data so the CID-bind + dedup checks let
            # the second request through as a distinct one.
            ipfs_data='{"foo":"baz"}',
            ipfs_hash=_ipfs_hash_for('{"foo":"baz"}'),
        )
    )
    mh._handle_signed_requests(
        second_msg,
        http_dialogue,
    )

    pending = handler_context.shared_state["pending_tasks"]
    assert len(pending) == 2
    ordered = sorted(pending, key=lambda t: t["nonce"])
    assert [t["nonce"] for t in ordered] == [
        9,
        10,
    ], "sort by 'nonce' key must be numeric (int), not lexicographic (str)"


@pytest.mark.parametrize(
    "bad_nonce",
    ["9abc", "-1", str(2**256), "", "042", " 42", "42\n", "๙", "9" * 5000],
    ids=[
        "trailing_alpha",
        "negative",
        "above_uint256",
        "empty",
        "leading_zero_padded",
        "leading_space",
        "trailing_newline",
        "thai_digit",
        "above_cpython_int_str_digits_limit",
    ],
)
def test_signed_requests_rejects_invalid_nonce(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    bad_nonce: str,
) -> None:
    """Non-canonical, out-of-range, or empty nonce is rejected 400 at ingress."""
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    body = _make_signed_request_body(request_id="7030", nonce=bad_nonce)
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


# ---------------------------------------------------------------------------
# Pre-auth vs post-auth writes into offchain_request_responses
# ---------------------------------------------------------------------------


def test_401_bad_sig_does_not_write_offchain_response(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A pre-auth 401 must NOT persist a rejection payload keyed by request_id.

    Otherwise a caller could poison an arbitrary id they do not own, and
    the legitimate owner would later read that payload via the polling
    endpoint. Only rejections after signature ownership is proven may
    write into the shared response cache.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    # Force sig-verify to fail so the accept path 401s.
    monkeypatch.setattr(
        mh,
        "_verify_offchain_request_signature",
        lambda **_kw: hmod.SignatureVerdict(
            ok=False,
            reason="signature verification failed",
            is_infra=False,
        ),
    )

    body = _make_signed_request_body(request_id="7040")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.UNAUTHORIZED_CODE.value
    # The caller-supplied request_id must NOT have landed in the shared
    # response cache — that dict is the source the polling endpoint
    # reads.
    assert "7040" not in handler_context.shared_state["offchain_request_responses"]


def test_402_insufficient_balance_writes_offchain_response(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A post-auth 402 DOES persist the challenge under request_id.

    The caller has already proven signature ownership; the deposit
    challenge must be readable via the polling endpoint so mech-client
    can present it to the requester.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=-1
    )
    _send_signed_request(mh, http_dialogue, request_id="7050")

    stored = handler_context.shared_state["offchain_request_responses"].get("7050")
    assert stored is not None, "402 challenge must be persisted for polling"
    assert stored["status"] == "rejected"
    assert stored["reason"] == "insufficient balance"


# ---------------------------------------------------------------------------
# Replay protection (dedup on request_id)
# ---------------------------------------------------------------------------


def test_signed_requests_deduplicates_repeated_body(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The same body posted twice returns 200 without a second enqueue.

    Every signed field is bound into the ``request_id``; the same body
    therefore always hashes to the same id and dedup is exact. Returning
    a 200 (with an ``already accepted`` note) preserves mech-client's
    idempotent-retry semantics — a 409 would change the client contract.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )

    first = _send_signed_request(mh, http_dialogue, request_id="7060")
    assert first.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1

    second = _send_signed_request(mh, http_dialogue, request_id="7060")
    assert second.status_code == HttpCode.OK_CODE.value
    payload = json.loads(second.body.decode("utf-8"))
    assert payload["reason"] == hmod.REQUEST_ALREADY_ACCEPTED
    # No second enqueue: the pending list is still length 1.
    assert len(handler_context.shared_state["pending_tasks"]) == 1


def test_signed_requests_distinct_ids_both_enqueue(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Different request_ids both enqueue; dedup does not over-block."""
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=123
    )

    first = _send_signed_request(mh, http_dialogue, request_id="7070")
    second = _send_signed_request(mh, http_dialogue, request_id="7071")

    assert first.status_code == HttpCode.OK_CODE.value
    assert second.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 2


def test_signed_requests_retry_after_delivery_returns_200_even_when_nonce_stale(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Dedup runs BEFORE the nonce-bind admission gate.

    A client re-posting an already-delivered request has by then
    watched the on-chain ``mapNonces`` counter advance past the value
    it originally signed. If the admission gate ran before dedup, the
    retry would 401 (``NONCE_BELOW_EXPECTED``) instead of the
    idempotent 200 (``REQUEST_ALREADY_ACCEPTED``) mech-client's own
    retry loop depends on. Seed the response cache as if a delivery
    settled, install a nonce stub that would refuse the request as
    stale, and assert the retry still returns 200 with the
    ``REQUEST_ALREADY_ACCEPTED`` reason.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )

    # Force the admission gate to reject if it runs: on_chain far past
    # the wire nonce (``0`` from ``_send_signed_request``) would land
    # the request on ``NONCE_BELOW_EXPECTED`` (401). Dedup running
    # first is the only way the response is a 200.
    #
    # ``_install_verify_ok`` inside ``_patched_handler_for_balance``
    # has already installed a passing admission stub; override it here
    # so the gate would 401 IF the ordering regressed.
    def _reject_nonce(**_kw: Any) -> hmod.SignatureVerdict:
        return hmod.SignatureVerdict(
            ok=False,
            reason=hmod.NONCE_BELOW_EXPECTED,
            is_infra=False,
        )

    monkeypatch.setattr(mh, "_bind_wire_nonce_to_chain", _reject_nonce)
    handler_context.shared_state["offchain_request_responses"]["7085"] = {
        "status": "ok",
        "request_id": "7085",
    }

    resp = _send_signed_request(mh, http_dialogue, request_id="7085")

    assert resp.status_code == HttpCode.OK_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == hmod.REQUEST_ALREADY_ACCEPTED
    assert handler_context.shared_state["pending_tasks"] == []


def test_signed_requests_dedup_covers_delivered_state(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A request_id already in offchain_request_responses is treated as dedup.

    Once a task has been delivered or post-auth-rejected, the writer
    populates ``offchain_request_responses[str(req_id)]``. A retry against
    that same id must not re-enqueue: the mech would otherwise execute
    (and settle) work that has already been paid for and delivered.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    # Pre-seed the response cache as if a previous delivery had settled.
    handler_context.shared_state["offchain_request_responses"]["7080"] = {
        "status": "ok",
        "request_id": "7080",
    }

    resp = _send_signed_request(mh, http_dialogue, request_id="7080")

    assert resp.status_code == HttpCode.OK_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == hmod.REQUEST_ALREADY_ACCEPTED
    assert handler_context.shared_state["pending_tasks"] == []


# ---------------------------------------------------------------------------
# Marketplace-mech resolution via mech_to_config, not by index
# ---------------------------------------------------------------------------


def test_setup_resolves_marketplace_mech_from_config_not_by_index(
    handler_context: Any, monkeypatch: Any
) -> None:
    """The offchain handler resolves the mech by ``is_marketplace_mech``.

    A deployment whose ``mech_to_config`` lists a non-marketplace mech
    first would 401 every offchain request if the handler used
    ``agent_mech_contract_addresses[0]``. Cache the address resolved
    from the config flag so the derivation uses the marketplace mech
    regardless of ordering.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    non_marketplace = "0xnonmarket0000000000000000000000000000000000000"[:42]
    marketplace = "0xmarket00000000000000000000000000000000000000000"[:42]
    handler_context.params.mech_to_config = {
        non_marketplace.lower(): SimpleNamespace(
            is_marketplace_mech=False,
            use_dynamic_pricing=False,
        ),
        marketplace.lower(): SimpleNamespace(
            is_marketplace_mech=True,
            use_dynamic_pricing=False,
        ),
    }
    handler_context.params.agent_mech_contract_addresses = [
        non_marketplace,
        marketplace,
    ]

    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    # Skip _initialise_offchain_verification_constants by keeping
    # use_offchain=False for this test; only the resolver itself is
    # being pinned here.
    handler_context.params.use_offchain = False
    mh.setup()

    assert mh._marketplace_mech_address == marketplace.lower()


def test_setup_returns_none_when_no_marketplace_mech_configured(
    handler_context: Any, monkeypatch: Any
) -> None:
    """No ``is_marketplace_mech`` flag anywhere → cache stays None → accepts 401."""
    handler_context.params.mech_to_config = {
        "0xnonmarket": SimpleNamespace(
            is_marketplace_mech=False,
            use_dynamic_pricing=False,
        )
    }
    handler_context.params.use_offchain = False
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    assert mh._marketplace_mech_address is None


# ---------------------------------------------------------------------------
# Boot-time self-check: marketplace getRequestId vs local compute_request_id
# ---------------------------------------------------------------------------


def test_selfcheck_mismatch_flips_constants_off_and_subsequent_accepts_503(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A mismatched marketplace getRequestId disables offchain accepts.

    Simulates a marketplace upgrade that changed the ``getRequestId``
    layout without a corresponding handler bump. The self-check must
    flip the boot-cached constants off (rather than crash the process)
    and every subsequent accept must 503 (infra-side signal, distinct
    from a 401 bad-signature) so operators can correlate and clients
    back off rather than treating the failure as a credential issue.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    # Constants land loaded from the seed helper; the mismatched view
    # is what would flip them off in production. Feed a bogus view
    # return that disagrees with the local ``compute_request_id`` and
    # drive the self-check manually.
    monkeypatch.setattr(
        hmod,
        "get_marketplace_request_id_view",
        lambda **_kw: b"\xff" * 32,
    )

    # Any ``ledger_api`` object works — the ``get_request_id_view`` stub
    # ignores it. The verify path uses ``EthereumApi`` for its checksum
    # helper only; a ``MagicMock`` with a chained ``to_checksum_address``
    # is enough for the failure branch we care about.
    fake_ledger = MagicMock()
    fake_ledger.api.to_checksum_address = lambda addr: addr
    mh._selfcheck_marketplace_request_id_derivation(fake_ledger)

    assert mh._domain_separator is None
    assert mh._payment_type is None

    balance_calls: List[Any] = []

    def _record_call(**kw: Any) -> None:
        balance_calls.append(kw)
        return None

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _record_call)

    # Subsequent accept must 503 (sig-verify short-circuits on the
    # unset constants and routes to infra-side status) and the
    # balance check must not run.
    scenario = _make_eoa_scenario()
    http_msg: Any = make_http_msg(
        _sig_body(
            request_id=scenario["request_id"],
            delivery_rate=scenario["delivery_rate"],
            nonce=scenario["nonce"],
            sender=scenario["sender"],
            signature_hex=scenario["signature_hex"],
            ipfs_hash=scenario["ipfs_hash"],
        )
    )
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert balance_calls == []


def test_selfcheck_match_leaves_constants_loaded(
    handler_context: Any, monkeypatch: Any
) -> None:
    """A matching self-check keeps constants loaded; accepts continue as normal."""
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    # Return whatever ``compute_request_id`` produced locally so the
    # comparison inside the self-check succeeds.
    from packages.valory.skills.task_execution.utils.request_id import (
        compute_request_id as _local_compute,
    )

    expected = _local_compute(
        marketplace=_SIGVERIFY_MARKETPLACE,
        mech=_SIGVERIFY_MECH,
        requester=hmod._SELFCHECK_REQUESTER,
        request_data=hmod._SELFCHECK_REQUEST_DATA,
        delivery_rate=hmod._SELFCHECK_DELIVERY_RATE,
        payment_type=_SIGVERIFY_PAYMENT_TYPE,
        nonce=hmod._SELFCHECK_NONCE,
        domain_separator=_SIGVERIFY_DOMAIN_SEPARATOR,
    )
    monkeypatch.setattr(
        hmod,
        "get_marketplace_request_id_view",
        lambda **_kw: expected,
    )

    fake_ledger = MagicMock()
    fake_ledger.api.to_checksum_address = lambda addr: addr
    mh._selfcheck_marketplace_request_id_derivation(fake_ledger)

    assert mh._domain_separator == _SIGVERIFY_DOMAIN_SEPARATOR
    assert mh._payment_type == _SIGVERIFY_PAYMENT_TYPE


# ---------------------------------------------------------------------------
# Self-check: transport failures leave constants loaded (don't disable perm)
# ---------------------------------------------------------------------------


import requests  # noqa: E402
from web3.exceptions import (  # noqa: E402
    BadFunctionCallOutput as _Web3BadFunctionCallOutput,
)
from web3.exceptions import ContractLogicError as _Web3ContractLogicError  # noqa: E402
from web3.exceptions import Web3RPCError as _Web3RPCError  # noqa: E402


@pytest.mark.parametrize(
    "transport_exc",
    [
        pytest.param(
            requests.exceptions.ConnectionError("boom"), id="connection_error"
        ),
        pytest.param(requests.exceptions.ReadTimeout("slow"), id="read_timeout"),
        pytest.param(TimeoutError("deadline"), id="timeout_error"),
        pytest.param(_Web3RPCError("rpc"), id="web3_rpc_error"),
    ],
)
def test_selfcheck_transport_error_keeps_constants_loaded(
    handler_context: Any,
    monkeypatch: Any,
    transport_exc: BaseException,
) -> None:
    """A transient RPC blip during the self-check does not permanently 503 the endpoint.

    The self-check must distinguish a genuine contract incompat (revert,
    undecodable return, local derivation raising ValueError) from a
    transport-side failure. Only the incompat branch flips the boot
    constants off; transport failures log a warning and leave the
    constants loaded so per-request sig verification can re-try on the
    next call.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param transport_exc: the transport-level exception injected by the parametrise.
    """
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    def _raise(**_kw: Any) -> bytes:
        raise transport_exc

    monkeypatch.setattr(hmod, "get_marketplace_request_id_view", _raise)

    fake_ledger = MagicMock()
    fake_ledger.api.to_checksum_address = lambda addr: addr
    mh._selfcheck_marketplace_request_id_derivation(fake_ledger)

    # Transport failure must leave the constants loaded so a well-behaved
    # client is not permanently locked out by a boot-time RPC blip.
    assert mh._domain_separator == _SIGVERIFY_DOMAIN_SEPARATOR
    assert mh._payment_type == _SIGVERIFY_PAYMENT_TYPE


@pytest.mark.parametrize(
    "contract_exc",
    [
        pytest.param(
            _Web3ContractLogicError("execution reverted"),
            id="contract_logic_error",
        ),
        pytest.param(
            _Web3BadFunctionCallOutput("decode failure"),
            id="bad_function_call_output",
        ),
        pytest.param(ValueError("derivation raised"), id="value_error"),
    ],
)
def test_selfcheck_contract_error_flips_constants_off(
    handler_context: Any,
    monkeypatch: Any,
    contract_exc: BaseException,
) -> None:
    """Contract-level failures during the self-check flip the constants off.

    A revert (``ContractLogicError``), an undecodable return
    (``BadFunctionCallOutput``), or the local derivation raising
    ``ValueError`` all mean the marketplace ``getRequestId`` layout does
    not match the local ``compute_request_id`` reimplementation. The
    boot-cached constants must be nulled so subsequent accepts refuse
    with an infra-side signal (503) instead of trusting a derivation the
    boot handler could not confirm.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param contract_exc: the contract-level exception injected by the parametrise.
    """
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    def _raise(**_kw: Any) -> bytes:
        raise contract_exc

    monkeypatch.setattr(hmod, "get_marketplace_request_id_view", _raise)

    fake_ledger = MagicMock()
    fake_ledger.api.to_checksum_address = lambda addr: addr
    mh._selfcheck_marketplace_request_id_derivation(fake_ledger)

    assert mh._domain_separator is None
    assert mh._payment_type is None


# ---------------------------------------------------------------------------
# CID-binding prefix strip: only fire on the 68-char multihash form
# ---------------------------------------------------------------------------


def test_cid_binding_bare_digest_starting_with_1220_accepted() -> None:
    """A 64-char bare digest whose bytes happen to start with ``1220`` still matches.

    The multihash-prefix strip in ``_verify_ipfs_hash_binding`` fires
    only on the 68-char form (``0x1220 || sha256``). A 64-char bare
    digest whose first two bytes happen to be ``0x12 0x20`` is content,
    not a wrapper, and stripping four chars there would leave 60 hex
    chars — no valid 32-byte digest could match, so any payload whose
    computed digest starts with those two bytes would deterministically
    400 with a spurious CID-mismatch reason. Ojus reproduced this on
    ``{"nonce":33423}``; this test drives an equivalent scenario using
    a stubbed derivation to make the assertion deterministic without
    relying on a brute-forced payload.

    The scenario constructs a body whose posted 64-char digest starts
    with ``1220`` (bytes-wise), stubs ``to_multihash`` to return the
    same digest for the ``compute_cidv1`` output on that body, and
    asserts the accept-time check returns ``(True, "")``.
    """
    from packages.valory.skills.task_execution import handlers as _h

    # A bare 64-char digest whose bytes start with 12 20.
    bare_digest = "1220" + "ab" * 30  # 4 + 60 = 64 hex chars
    assert len(bare_digest) == 64

    class _FakeContext:
        class logger:
            @staticmethod
            def error(*_a: Any, **_kw: Any) -> None:
                pass

    class _MinimalHandler:
        context = _FakeContext()

    dummy = _MinimalHandler()
    ipfs_data = '{"payload":"whatever"}'
    # Force ``to_multihash(compute_cidv1(...))`` to return the same
    # bare-digest hex the caller posted. The prefix-strip must NOT
    # touch the 64-char form; if it does, only 60 hex chars survive
    # for the compare and this test fails.
    # Call the unbound method with an explicit ``cast`` to satisfy the
    # ``self`` type; the method only touches ``self.context.logger`` and
    # arithmetic on the arguments, so a duck-typed stub passes at runtime.
    with patch.object(_h, "to_multihash", return_value=bare_digest):
        ok, reason = MechHttpHandler._verify_ipfs_hash_binding(
            cast(MechHttpHandler, dummy),
            request_id="rid",
            ipfs_hash="0x" + bare_digest,
            ipfs_data=ipfs_data,
        )
    assert ok is True, reason
    assert reason == ""


def test_cid_binding_multihash_prefix_stripped_only_from_68_char_form() -> None:
    """The 68-char multihash form has its ``1220`` prefix stripped for compare."""
    from packages.valory.skills.task_execution import handlers as _h

    bare_digest = "ab" * 32  # 64 hex chars, does NOT start with 1220
    multihash_form = "1220" + bare_digest  # 68 hex chars

    class _FakeContext:
        class logger:
            @staticmethod
            def error(*_a: Any, **_kw: Any) -> None:
                pass

    class _MinimalHandler:
        context = _FakeContext()

    dummy = _MinimalHandler()
    # Call the unbound method with an explicit ``cast`` to satisfy the
    # ``self`` type; see the sibling ``_bare_digest`` test above for the
    # duck-typed-stub rationale.
    with patch.object(_h, "to_multihash", return_value=bare_digest):
        ok, reason = MechHttpHandler._verify_ipfs_hash_binding(
            cast(MechHttpHandler, dummy),
            request_id="rid",
            ipfs_hash="0x" + multihash_form,
            ipfs_data='{"any":"data"}',
        )
    assert ok is True, reason


# ---------------------------------------------------------------------------
# Oversize ipfs_data surfaces as a distinct rejection reason, not CID mismatch
# ---------------------------------------------------------------------------


def test_signed_requests_rejects_oversize_ipfs_data_with_distinct_reason(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A body in the 256 KiB - 1 MB window 400s with ``IPFS_DATA_OVERSIZE``.

    ``MAX_HTTP_BODY_BYTES`` is 1 MB but ``compute_cidv1`` raises above
    the 256 KiB single-block bound. Bodies in that window are outside
    the CID-mismatch domain — the caller's ``ipfs_hash`` could not
    match any 32-byte digest for a body that cannot itself produce a
    single-block CID — so the handler surfaces them as
    ``IPFS_DATA_OVERSIZE`` distinct from ``IPFS_HASH_BODY_MISMATCH``
    so the caller can attribute the 400 to size rather than a
    hash-vs-content disagreement.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    # 512 KiB body — inside the HTTP body cap (1 MB) but well past the
    # single-block CID bound (256 KiB).
    oversize_padding = 512 * 1024
    body = _make_signed_request_body(
        request_id="8001",
        ipfs_data='{"x":"' + "y" * oversize_padding + '"}',
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert (
        payload["reason"] == hmod.IPFS_DATA_OVERSIZE
    ), f"oversize body must report a distinct reason; got {payload['reason']!r}"
    assert payload["reason"] != hmod.IPFS_HASH_BODY_MISMATCH
    assert handler_context.shared_state["pending_tasks"] == []


# ---------------------------------------------------------------------------
# The decoded prompt is bounded by ``max_prompt_bytes`` at accept time
# ---------------------------------------------------------------------------

# The highest ``max_prompt_bytes`` the params accept (one under the block).
HIGHEST_PROMPT_BOUND = hmod.MAX_IPFS_DATA_BYTES - 1


def _prompt_metadata(prompt: str, ensure_ascii: bool = False) -> str:
    """Serialise request metadata carrying ``prompt`` as the client would.

    :param prompt: the decoded prompt.
    :param ensure_ascii: passed to ``json.dumps``; True escapes non-ASCII.
    :return: the ``ipfs_data`` JSON string.
    """
    return json.dumps(
        {"prompt": prompt, "tool": "some-tool"}, ensure_ascii=ensure_ascii
    )


def _post_prompt(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    ipfs_data: str,
    request_id: str,
    ipfs_hash: Optional[str] = None,
) -> "tuple[SimpleNamespace, MagicMock]":
    """Post a signed request and return the reply and balance stub.

    Only the signature, nonce and balance boundaries are stubbed; the CID
    binding and the prompt bound run for real.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param ipfs_data: the request metadata JSON.
    :param request_id: the wire request id.
    :param ipfs_hash: the posted hash; defaults to the CID of ``ipfs_data``.
    :return: the HTTP reply and the balance-check mock.
    """
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=10)
    balance_check = MagicMock(wraps=mh._check_offchain_requester_balance)
    monkeypatch.setattr(mh, "_check_offchain_requester_balance", balance_check)
    body = _make_signed_request_body(
        request_id=request_id,
        ipfs_data=ipfs_data,
        ipfs_hash=ipfs_hash or _ipfs_hash_for(ipfs_data),
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)
    return handler_context.outbox.sent[-1], balance_check


def _assert_refused_unqueued_and_uncharged(
    handler_context: Any, resp: SimpleNamespace, balance_check: MagicMock, reason: str
) -> Dict[str, Any]:
    """Assert a 400 with ``reason`` that queued, reserved and recorded nothing.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param resp: the HTTP reply.
    :param balance_check: the balance-check mock.
    :param reason: the expected rejection reason.
    :return: the decoded reply body.
    """
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == reason
    shared = handler_context.shared_state
    assert shared["pending_tasks"] == []
    assert not shared.get("in_memory_requests")
    assert not shared.get(hmod.RESERVED_CAPS_BY_SENDER)
    balance_check.assert_not_called()
    return payload


@pytest.mark.parametrize(
    "prompt",
    [
        pytest.param("a" * (models.DEFAULT_MAX_PROMPT_BYTES + 1), id="ascii_one_over"),
        pytest.param(
            "é" * (models.DEFAULT_MAX_PROMPT_BYTES // 2 + 1),
            id="multibyte_under_in_chars_over_in_bytes",
        ),
    ],
)
def test_offchain_prompt_over_bound_is_refused_at_accept_uncharged(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, prompt: str
) -> None:
    """A prompt over ``max_prompt_bytes`` is refused before queueing or charging.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param prompt: a prompt one bound-unit over in UTF-8 bytes.
    """
    resp, balance_check = _post_prompt(
        handler_context, http_dialogue, monkeypatch, _prompt_metadata(prompt), "9101"
    )
    payload = _assert_refused_unqueued_and_uncharged(
        handler_context, resp, balance_check, hmod.PROMPT_OVER_LIMIT
    )
    assert payload["max_prompt_bytes"] == models.DEFAULT_MAX_PROMPT_BYTES


@pytest.mark.parametrize(
    ("bound", "prompt"),
    [
        pytest.param(
            models.DEFAULT_MAX_PROMPT_BYTES,
            "a" * models.DEFAULT_MAX_PROMPT_BYTES,
            id="ascii_at_default_bound",
        ),
        pytest.param(
            models.DEFAULT_MAX_PROMPT_BYTES,
            "é" * (models.DEFAULT_MAX_PROMPT_BYTES // 2),
            id="multibyte_at_default_bound",
        ),
        pytest.param(
            2 * models.DEFAULT_MAX_PROMPT_BYTES,
            "a" * (2 * models.DEFAULT_MAX_PROMPT_BYTES),
            id="ascii_at_raised_bound",
        ),
        pytest.param(models.DEFAULT_MAX_PROMPT_BYTES, "", id="empty_prompt"),
    ],
)
def test_offchain_prompt_within_bound_is_accepted_and_queued(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    bound: int,
    prompt: str,
) -> None:
    """A prompt at or under the configured bound is accepted and queued.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param bound: the ``max_prompt_bytes`` the mech is configured with.
    :param prompt: a prompt whose UTF-8 length is at most ``bound``.
    """
    monkeypatch.setattr(handler_context.params, "max_prompt_bytes", bound)
    resp, _ = _post_prompt(
        handler_context, http_dialogue, monkeypatch, _prompt_metadata(prompt), "9102"
    )
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


@pytest.mark.parametrize(
    "prompt",
    [
        pytest.param("\n" * 150_000, id="newlines_double_when_escaped"),
        pytest.param("é" * 50_000, id="non_ascii_becomes_unicode_escapes"),
    ],
)
def test_offchain_metadata_over_block_after_json_escaping_is_refused(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, prompt: str
) -> None:
    """The encoded metadata must fit one block even when the decoded prompt is within bound.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param prompt: a prompt within the bound whose JSON escaping overflows a block.
    """
    monkeypatch.setattr(
        handler_context.params, "max_prompt_bytes", HIGHEST_PROMPT_BOUND
    )
    ipfs_data = _prompt_metadata(prompt, ensure_ascii=True)
    assert models.prompt_byte_length(prompt) <= HIGHEST_PROMPT_BOUND
    assert len(ipfs_data.encode("utf-8")) > hmod.MAX_IPFS_DATA_BYTES
    # No single-block CID exists for this body, so any posted hash will do.
    resp, balance_check = _post_prompt(
        handler_context,
        http_dialogue,
        monkeypatch,
        ipfs_data,
        "9103",
        ipfs_hash=_DEFAULT_IPFS_HASH,
    )
    _assert_refused_unqueued_and_uncharged(
        handler_context, resp, balance_check, hmod.IPFS_DATA_OVERSIZE
    )


def _nested_metadata(levels: int) -> str:
    """Serialise runnable metadata whose deepest value sits ``levels`` deep.

    :param levels: total nesting, counting the metadata object itself.
    :return: the ``ipfs_data`` JSON string.
    """
    inner = levels - 1
    return (
        '{"prompt": "hi", "tool": "some-tool", "extra": '
        + "[" * inner
        + "]" * inner
        + "}"
    )


def test_offchain_metadata_nested_over_bound_is_refused_at_accept_uncharged(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Metadata nested past the bound is refused before queueing or charging.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    resp, balance_check = _post_prompt(
        handler_context,
        http_dialogue,
        monkeypatch,
        _nested_metadata(hmod.MAX_METADATA_NESTING + 1),
        "9104",
    )
    _assert_refused_unqueued_and_uncharged(
        handler_context, resp, balance_check, hmod.METADATA_NESTING_OVER_LIMIT
    )


@pytest.mark.parametrize(
    "ipfs_data",
    [
        pytest.param(_nested_metadata(hmod.MAX_METADATA_NESTING), id="at_bound"),
        pytest.param(_prompt_metadata("[{" * 1_000), id="brackets_in_prompt"),
    ],
)
def test_offchain_metadata_within_nesting_bound_is_accepted_and_queued(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, ipfs_data: str
) -> None:
    """Metadata within the nesting bound is accepted, whatever its prompt holds.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param ipfs_data: the request metadata.
    """
    resp, _ = _post_prompt(
        handler_context, http_dialogue, monkeypatch, ipfs_data, "9105"
    )
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


@pytest.mark.parametrize("reader", [hmod.requested_tool, hmod.requested_prompt])
def test_metadata_readers_treat_parser_recursion_as_unnamed(
    monkeypatch: Any, reader: Any
) -> None:
    """A field is unnamed when the parser runs out of recursion.

    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param reader: the metadata field reader.
    """
    ipfs_data = _prompt_metadata("hi")
    assert reader(ipfs_data) is not None
    monkeypatch.setattr(json, "loads", MagicMock(side_effect=RecursionError))
    assert reader(ipfs_data) is None


@pytest.mark.parametrize("field", ["prompt", "tool", "model"])
def test_offchain_metadata_without_utf8_encoding_is_refused_at_accept_uncharged(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, field: str
) -> None:
    """Metadata UTF-8 cannot encode is refused before queueing or charging.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param field: the metadata field holding the text.
    """
    metadata = {"prompt": "hi", "tool": "some-tool", field: "\ud800"}
    resp, balance_check = _post_prompt(
        handler_context, http_dialogue, monkeypatch, json.dumps(metadata), "9106"
    )
    _assert_refused_unqueued_and_uncharged(
        handler_context, resp, balance_check, hmod.METADATA_NOT_UTF8
    )


def test_requested_prompt_returns_none_without_a_string_prompt() -> None:
    """Metadata without a string prompt yields None, leaving it to the execution check."""
    assert hmod.requested_prompt('{"prompt": "hi"}') == "hi"
    assert hmod.requested_prompt('{"prompt": 5}') is None
    assert hmod.requested_prompt('["prompt"]') is None
    assert hmod.requested_prompt("not json") is None
    assert hmod.requested_prompt("") is None


# ---------------------------------------------------------------------------
# Signature ingress format guard (0x-prefixed even-length hex, bounded length)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_signature",
    [
        pytest.param("aa" * 65, id="missing_0x_prefix"),
        pytest.param("0x" + "aa" * 64, id="short_by_one_byte"),
        pytest.param("0x" + "z" * 130, id="non_hex_chars"),
        pytest.param("0x" + "a" * 129, id="odd_hex_length"),
        pytest.param("0x", id="empty_after_prefix"),
        pytest.param("0x" + "aa" * 2049, id="above_upper_bound"),
    ],
)
def test_signed_requests_rejects_bad_signature_format(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    bad_signature: str,
) -> None:
    """A malformed / missing-prefix / oversized signature is rejected 400 at ingress.

    The settlement path does an unconditional ``bytes.fromhex(sig[2:])``
    when it packs the on-chain payload; a body sent without the
    mandatory ``0x`` would have its first hex byte silently truncated
    there, the marketplace would revert with
    ``IncorrectSignatureLength``, and the whole per-sender batch would
    be dropped. Validating the format at ingress catches every bad
    variant before enqueue.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param bad_signature: the malformed signature under test.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    body = _make_signed_request_body(request_id="8100")
    body["signature"] = bad_signature
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


def test_signed_requests_accepts_prefixed_signature(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A canonical ``0x`` + 65-byte hex signature clears the ingress format guard.

    Regression guard so the ``SIGNATURE_RE`` bounds don't over-reject
    real client payloads. The stubbed verifier is enough — this test
    is aimed at the ingress format check, not the sig verifier itself.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    body = _make_signed_request_body(request_id="8101")
    body["signature"] = "0x" + "ab" * 65
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


# ---------------------------------------------------------------------------
# Sender ingress format guard (0x-prefixed 20-byte hex address)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sender",
    [
        pytest.param("not-an-address", id="not_hex_at_all"),
        pytest.param("0x", id="empty_after_prefix"),
        pytest.param("0x" + "a" * 39, id="short_by_one_nibble"),
        pytest.param("0x" + "a" * 41, id="long_by_one_nibble"),
        pytest.param("0x" + "z" * 40, id="non_hex_chars"),
        pytest.param("0000000000000000000000000000000000000001", id="missing_prefix"),
        pytest.param("", id="empty_string"),
    ],
)
def test_signed_requests_rejects_bad_sender_format(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    bad_sender: str,
) -> None:
    """A malformed sender address is rejected 400 at ingress, not 503.

    Without the ingress guard, a bad address travels into
    ``_verify_offchain_request_signature``, ``to_checksum_address(sender)``
    raises inside the address-preparation block, and the verdict
    returns ``is_infra=True`` — routed to 503 by the caller because
    the same block also converts the deployment-scoped marketplace
    and mech addresses whose conversion failure IS genuine infra. A
    503 tells a well-behaved auto-retry client "try again later" for
    a request that will never succeed; the classification has to be
    a 400 client error instead.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param bad_sender: the malformed sender address under test.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    body = _make_signed_request_body(request_id="8110")
    body["sender"] = bad_sender
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


def test_signed_requests_accepts_lowercase_sender_address(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A lowercase 0x-prefixed 20-byte hex address clears the ingress guard.

    Regression guard so the ``ADDRESS_RE`` bounds don't over-reject
    real client payloads that ship non-checksum casing. The checksum
    conversion is done downstream by ``_resolve_sender_checksum``.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    body = _make_signed_request_body(request_id="8111")
    body["sender"] = "0x" + "ab" * 20
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


# ---------------------------------------------------------------------------
# Dedup vs 402 / 500 retry: only accepted state blocks a re-post
# ---------------------------------------------------------------------------


def test_402_then_deposit_then_identical_retry_enqueues(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """After a 402, an identical retry re-runs the balance check and enqueues.

    The 402 branch persists the challenge in
    ``offchain_request_responses`` so the polling endpoint can surface
    it. Dedup must not treat a stored rejection as "already accepted":
    the caller's mech-client ``auto_deposit`` path deposits the
    shortfall and re-posts the identical body, and this second POST
    must re-run the balance check (now sufficient) and enqueue the
    task. A dedup that blocked the retry would produce
    ``deposit-but-no-work`` — the requester's balance would be debited
    on chain later without the mech ever executing.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _install_verify_ok(mh, monkeypatch)

    # The balance check returns "insufficient" on the first call and
    # "sufficient" on every subsequent call — simulating a deposit
    # landing between the two POSTs.
    balance_calls: List[int] = []

    def _flip_after_first_call(sender: str, delivery_rate: int) -> Dict[str, Any]:
        balance_calls.append(delivery_rate)
        if len(balance_calls) == 1:
            available = int(delivery_rate) - 1
        else:
            available = int(delivery_rate) + 1
        return {
            hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value,
            hmod.ResponseKey.REQUIRED_AMOUNT.value: int(delivery_rate),
            hmod.ResponseKey.AVAILABLE_AMOUNT.value: available,
            hmod.ResponseKey.REASON.value: "ok",
            hmod.ResponseKey.BALANCE_TRACKER_ADDRESS.value: "0xBalanceTracker",
            hmod.ResponseKey.PAYMENT_TYPE.value: "0xpaymenttype",
            hmod.ResponseKey.CHAIN_ID.value: 100,
        }

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _flip_after_first_call)

    request_id = "8200"
    first = _send_signed_request(mh, http_dialogue, request_id=request_id)
    assert first.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    assert (
        handler_context.shared_state["offchain_request_responses"]
        .get(request_id, {})
        .get("status")
        == hmod.ResponseStatus.REJECTED.value
    )
    assert handler_context.shared_state["pending_tasks"] == []

    # Identical retry (mech-client's ``auto_deposit`` path re-posts the
    # same body). Must not short-circuit into "already accepted".
    second = _send_signed_request(mh, http_dialogue, request_id=request_id)
    assert second.status_code == HttpCode.OK_CODE.value
    payload = json.loads(second.body.decode("utf-8"))
    assert payload.get("reason") != hmod.REQUEST_ALREADY_ACCEPTED, payload
    assert len(balance_calls) == 2, "balance check must run again on retry"
    assert len(handler_context.shared_state["pending_tasks"]) == 1


def test_500_then_identical_retry_enqueues(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A prior 500 internal error does not block an identical retry.

    ``_send_internal_error`` persists a REJECTED payload keyed by
    ``request_id`` so the polling endpoint can surface the outcome.
    The dedup helper must not treat that stored rejection as accepted;
    the caller retries the identical body and the accept path must
    run through balance-check and enqueue on the second POST.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _install_verify_ok(mh, monkeypatch)

    # Pre-seed a REJECTED payload as if a prior 500 (or record-response
    # rejection) had landed. The dedup helper must NOT treat this as
    # accepted state.
    request_id = "8210"
    handler_context.shared_state["offchain_request_responses"][request_id] = {
        "request_id": request_id,
        "status": hmod.ResponseStatus.REJECTED.value,
        "reason": "internal error",
    }

    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: {
            hmod.ResponseKey.STATUS.value: hmod.ResponseStatus.OK.value,
            hmod.ResponseKey.REQUIRED_AMOUNT.value: int(delivery_rate),
            hmod.ResponseKey.AVAILABLE_AMOUNT.value: int(delivery_rate) + 10,
            hmod.ResponseKey.REASON.value: "ok",
            hmod.ResponseKey.BALANCE_TRACKER_ADDRESS.value: "0xBalanceTracker",
            hmod.ResponseKey.PAYMENT_TYPE.value: "0xpaymenttype",
            hmod.ResponseKey.CHAIN_ID.value: 100,
        },
    )

    resp = _send_signed_request(mh, http_dialogue, request_id=request_id)
    assert resp.status_code == HttpCode.OK_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload.get("reason") != hmod.REQUEST_ALREADY_ACCEPTED, payload
    assert len(handler_context.shared_state["pending_tasks"]) == 1
    # Post-enqueue, the stale REJECTED payload was cleared.
    assert request_id not in handler_context.shared_state["offchain_request_responses"]


def test_dedup_still_blocks_delivered_state(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A non-REJECTED entry in the response cache still blocks re-enqueue.

    Pins the other side of the dedup contract: an OK/delivered payload
    from a prior successful settlement must still short-circuit into
    the ``already accepted`` reply so the mech does not re-execute
    (and settle) work that has already been paid for and delivered.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    request_id = "8220"
    handler_context.shared_state["offchain_request_responses"][request_id] = {
        "status": hmod.ResponseStatus.OK.value,
        "request_id": request_id,
    }
    resp = _send_signed_request(mh, http_dialogue, request_id=request_id)
    assert resp.status_code == HttpCode.OK_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == hmod.REQUEST_ALREADY_ACCEPTED
    assert handler_context.shared_state["pending_tasks"] == []


# ---------------------------------------------------------------------------
# Sig verifier verdict routing: infra failures 503, bad-caller failures 401
# ---------------------------------------------------------------------------


def test_infra_verdict_from_verify_routes_to_503(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A ``SignatureVerdict(is_infra=True)`` from the verifier surfaces as 503.

    Server-side prerequisites (boot constants unset, ledger settings
    missing, address preparation failure) sit outside the caller's
    control, so the handler routes them to 503 ("try again later")
    instead of 401 so a well-behaved client backs off instead of
    treating the failure as a credential issue. Bad-caller outcomes
    (recovery mismatch, malformed hex) stay 401.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    monkeypatch.setattr(
        mh,
        "_verify_offchain_request_signature",
        lambda **_kw: hmod.SignatureVerdict(
            ok=False,
            reason="marketplace verification constants unavailable",
            is_infra=True,
        ),
    )

    body = _make_signed_request_body(request_id="8300")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == "marketplace verification constants unavailable"
    # No pre-auth persistence on 503 either.
    assert "8300" not in handler_context.shared_state["offchain_request_responses"]


def test_bad_sig_verdict_from_verify_stays_401(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A bad-caller verdict (``is_infra=False``) keeps the 401 status."""
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    monkeypatch.setattr(
        mh,
        "_verify_offchain_request_signature",
        lambda **_kw: hmod.SignatureVerdict(
            ok=False,
            reason="signature verification failed",
            is_infra=False,
        ),
    )
    body = _make_signed_request_body(request_id="8301")
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.UNAUTHORIZED_CODE.value


# ---------------------------------------------------------------------------
# Golden CID pair — end-to-end pin so the derivation stays in sync with
# ipfs's real output as encoded by ``local_cid.compute_cidv1``.
# ---------------------------------------------------------------------------


def test_signed_requests_accepts_body_at_golden_cid_pair(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A hardcoded golden (data, digest) pair from the CID fixtures accepts.

    The default ``_ipfs_hash_for`` helper derives the expected digest
    from the same two functions the handler uses (``_to_multihash`` and
    ``_compute_cidv1``), so it can only prove the two are internally
    consistent. This test drives the accept path with a pair generated
    from the real ``ipfs add --cid-version=1 --raw-leaves=false`` output
    (see ``tests/utils/test_local_cid.py::_FIXTURES``) so a derivation
    change that breaks parity with go-ipfs fails here loudly instead of
    silently producing CIDs the on-chain commitment side no longer
    accepts.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    # Content + expected CIDv1 — the ``small_json`` fixture from
    # ``tests/utils/test_local_cid.py::_FIXTURES``. The go-ipfs
    # output is a multibase base32 CID string; the wire ``ipfs_hash``
    # is the 32-byte SHA-256 digest of the DAG-PB block, which is
    # what ``to_multihash(compute_cidv1(...))`` produces.
    golden_data = '{"requestId":"42","result":"ok"}'
    golden_digest = "0x" + _to_multihash(_compute_cidv1(golden_data.encode("utf-8")))
    # Confirm the golden derivation matches the corresponding go-ipfs
    # CIDv1 fixture; this catches any drift between the pair used
    # here and the real-ipfs fixture in ``test_local_cid.py``.
    from packages.valory.skills.task_execution.utils.local_cid import (
        compute_cidv1 as _lc_compute,
    )

    assert (
        _lc_compute(golden_data.encode("utf-8"))
        == "bafybeihjg4w34tu2zmlriemthl24wdynhfx2rpsiflv7wxmb4lsk34etlu"
    ), "golden pair drifted vs the real-ipfs fixture; update in lock-step"

    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    body = _make_signed_request_body(
        request_id="8400",
        ipfs_data=golden_data,
        ipfs_hash=golden_digest,
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


# ---------------------------------------------------------------------------
# Round-5 review follow-ups: accepted / settling split, per-sender cap,
# tri-state EIP-1271, executor saturation + late-outcome, defensive
# handler-wide except, balance-check wall-clock deadline.
# ---------------------------------------------------------------------------

import concurrent.futures as _cf  # noqa: E402


def test_accepted_settling_split_pins_ojus_simulation(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Reproduce the release/settlement-gap simulation from round-5 review.

    Three accepts land on nonces 0/1/2 with on_chain_nonce=0. The
    mech-side done path moves nonce 0 to the settling set (on_chain
    still 0). A re-post of nonce 1 is rejected (duplicate in
    accepted). A fresh accept at nonce 3 succeeds because
    expected = on_chain + accepted + settling = 0 + 2 + 1 = 3.

    Under the pre-split code, that last accept would 503 because the
    formula was ``on_chain + len(outstanding)`` and the release path
    dropped the settled entry from ``outstanding`` before the on-chain
    counter caught up.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    _install_nonce_stub(monkeypatch, on_chain_nonce=0)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(
            delivery_rate, requests_covered=4
        ),
    )

    def _accept(nonce: int) -> SimpleNamespace:
        scenario = _make_eoa_scenario(nonce=nonce)
        body = _sig_body(
            request_id=scenario["request_id"],
            delivery_rate=scenario["delivery_rate"],
            nonce=scenario["nonce"],
            sender=scenario["sender"],
            signature_hex=scenario["signature_hex"],
            ipfs_hash=scenario["ipfs_hash"],
        )
        mh._handle_signed_requests(
            cast(HttpMessage, make_http_msg(body)), http_dialogue
        )
        return handler_context.outbox.sent[-1]

    assert _accept(0).status_code == HttpCode.OK_CODE.value
    assert _accept(1).status_code == HttpCode.OK_CODE.value
    assert _accept(2).status_code == HttpCode.OK_CODE.value
    sender = _make_eoa_scenario(nonce=0)["sender"]
    assert handler_context.shared_state[hmod.ACCEPTED_NONCES_BY_SENDER] == {
        sender: {0, 1, 2}
    }

    # Simulate the mech-side done path for nonce 0: move to settling.
    from packages.valory.skills.task_execution.behaviours import (
        _release_outstanding_nonce as _release,
    )

    _release(
        handler_context.shared_state,
        {"sender": sender, "nonce": 0, "is_offchain": True},
    )
    assert handler_context.shared_state[hmod.ACCEPTED_NONCES_BY_SENDER] == {
        sender: {1, 2}
    }
    assert handler_context.shared_state[hmod.SETTLING_NONCES_BY_SENDER] == {sender: {0}}

    # The key regression the split protects against: honest sequential
    # accept at nonce 3 with expected = on_chain(0) + accepted(2) +
    # settling(1) = 3. Pre-split code: expected = 0 + outstanding(2) = 2
    # and the accept would 503 with NONCE_ABOVE_EXPECTED until the
    # batch settlement lands and mapNonces catches up.
    fresh = _accept(3)
    assert fresh.status_code == HttpCode.OK_CODE.value

    # Duplicate detection still fires on a wire nonce that collides
    # with the settling set even after the accepted set has moved on.
    # Bypass the dedup gate by calling ``_bind_wire_nonce_to_chain``
    # directly (a full forged-signature scenario for a different
    # request_id under the same sender+nonce would over-engineer the
    # test). Pre-split code would either accept-as-duplicate here or
    # never reach this branch depending on the ordering of accepted /
    # settlement, both of which let a duplicate under a colliding
    # request_id enqueue.
    verdict = mh._bind_wire_nonce_to_chain(
        sender_checksum=sender,
        wire_nonce=0,
        wire_request_id="unused-in-log-only",
    )
    assert verdict.ok is False
    assert verdict.reason == hmod.NONCE_BELOW_EXPECTED


def test_enqueue_writes_checksum_key_release_matches_lowercase_wire(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Real accept path writes checksum key; release matches lowercase wire dict.

    The accept path resolves the wire sender via
    ``_resolve_sender_checksum`` (which returns the EIP-55 checksum
    form) before writing to ``ACCEPTED_NONCES_BY_SENDER``. The
    release helper on the behaviour side reads the sender off the
    raw ``executing_task`` dict, whose value is the wire casing from
    the client — not the checksum. The two sides only agree because
    the release helper's ``_find_sender_key`` scan compares
    case-insensitively.

    A later "simplification" that swaps the scan for
    ``outstanding_all.get(sender)`` would silently turn every
    release into a no-op for any non-checksum wire casing and
    reintroduce the permanent-lockout mode (the accepted set grows,
    the admission gate's slot count grows with it, the sender's
    next legitimate request 503s at the per-sender cap forever). This
    test crosses the seam through the real handler enqueue path so
    the case-insensitivity contract is pinned as intentional rather
    than incidental.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    from packages.valory.skills.task_execution.behaviours import (
        _release_outstanding_nonce as _release,
    )

    mh: MechHttpHandler = _patched_handler_for_balance(
        handler_context, monkeypatch, available_offset=10
    )
    # ``_install_verify_ok`` stubs ``_resolve_sender_checksum`` to
    # ``str(sender)`` (raw wire) — override to the EIP-55 checksum
    # form so the write side of the seam matches production.
    checksum = "0xABCDEFabcdef0123456789ABCDEFabcdef012345"
    monkeypatch.setattr(mh, "_resolve_sender_checksum", lambda _s: checksum)

    body = _make_signed_request_body(request_id="8300", nonce="0")
    # Client posts the address in lowercase (a common wire casing).
    body["sender"] = checksum.lower()
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)

    resp: SimpleNamespace = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    # Write side of the seam: the accepted map is keyed by checksum,
    # not by the raw wire (lowercase) sender.
    assert handler_context.shared_state[hmod.ACCEPTED_NONCES_BY_SENDER] == {
        checksum: {0}
    }

    # Read side of the seam: the release helper reads the raw wire
    # sender off ``executing_task`` (lowercase) but must still find
    # the checksum-keyed entry.
    _release(
        handler_context.shared_state,
        {"sender": checksum.lower(), "nonce": 0, "is_offchain": True},
    )
    assert handler_context.shared_state[hmod.ACCEPTED_NONCES_BY_SENDER] == {}
    assert handler_context.shared_state[hmod.SETTLING_NONCES_BY_SENDER] == {
        checksum: {0}
    }


def test_orphaned_accepted_entry_evicts_pending_task_and_writes_rejection(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Accepted entry below on-chain nonce is evicted with a rejection payload.

    When the same sender fires an on-chain ``request()`` while an
    off-chain task is still in ``pending_tasks``, ``mapNonces`` jumps
    past the off-chain slot. The next off-chain accept from any
    sender reconciles the accepted map: the orphaned entry is
    dropped, its pending task is removed from ``pending_tasks`` and
    ``in_memory_requests``, and a definitive rejection lands in
    ``offchain_request_responses`` so the polling client sees a
    terminal result instead of polling forever.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    sender = _make_eoa_scenario(nonce=0)["sender"]
    orphaned_request_id = "9001"
    orphaned_task = {
        hmod.RequestKey.REQUEST_ID_CAMEL.value: int(orphaned_request_id),
        hmod.RequestKey.IS_OFFCHAIN.value: True,
        "sender": sender,
        "nonce": 0,
    }
    handler_context.shared_state[hmod.PENDING_TASKS] = [orphaned_task]
    handler_context.shared_state.setdefault(hmod.IN_MEMORY_REQUESTS, {})[
        orphaned_request_id
    ] = "orphaned-payload"
    handler_context.shared_state[hmod.ACCEPTED_NONCES_BY_SENDER] = {sender: {0}}

    # On-chain mapNonces has advanced past slot 0 (concurrent
    # on-chain request from the same sender consumed the slot).
    _install_nonce_stub(monkeypatch, on_chain_nonce=1)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate),
    )
    scenario = _make_eoa_scenario(nonce=1)
    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    mh._handle_signed_requests(cast(HttpMessage, make_http_msg(body)), http_dialogue)

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value

    # Orphaned nonce 0 evicted; the freshly-accepted nonce 1 remains.
    assert handler_context.shared_state[hmod.ACCEPTED_NONCES_BY_SENDER] == {sender: {1}}

    # Orphaned pending task removed; only the freshly-accepted one
    # remains (the new nonce=1 request).
    pending_ids = [
        t[hmod.RequestKey.REQUEST_ID_CAMEL.value]
        for t in handler_context.shared_state[hmod.PENDING_TASKS]
    ]
    assert int(orphaned_request_id) not in pending_ids

    # In-memory payload dropped for the orphaned request.
    assert (
        orphaned_request_id not in handler_context.shared_state[hmod.IN_MEMORY_REQUESTS]
    )

    # Rejection payload written so the polling client sees a
    # definitive result.
    rejections = handler_context.shared_state[hmod.OFFCHAIN_REQUEST_RESPONSES]
    assert orphaned_request_id in rejections
    assert (
        rejections[orphaned_request_id][hmod.ResponseKey.STATUS.value]
        == hmod.ResponseStatus.REJECTED.value
    )


def test_settling_pruned_when_on_chain_advances(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A settlement that moves ``mapNonces`` past a settling nonce prunes it.

    Pins the drain-on-read semantics: without pruning, the settling
    set would grow forever and inflate the admission gate's slot
    count.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    sender = _make_eoa_scenario(nonce=0)["sender"]
    handler_context.shared_state[hmod.SETTLING_NONCES_BY_SENDER] = {sender: {0}}

    _install_nonce_stub(monkeypatch, on_chain_nonce=1)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate),
    )
    scenario = _make_eoa_scenario(nonce=1)
    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    mh._handle_signed_requests(cast(HttpMessage, make_http_msg(body)), http_dialogue)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.OK_CODE.value
    assert sender not in handler_context.shared_state[hmod.SETTLING_NONCES_BY_SENDER]


def test_max_accepted_per_sender_cap_rejects_503(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Reaching ``MAX_ACCEPTED_PER_SENDER`` rejects the next accept 503.

    Guards the DoS-bound that replaced the deleted
    ``MAX_OUTSTANDING_NONCE_WINDOW`` protocol constraint. The reason
    string ``SENDER_INFLIGHT_LIMIT`` distinguishes the outcome from
    a credential rejection so mech-client's 503 retry loop backs off
    rather than concluding its signature is wrong.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    monkeypatch.setattr(hmod, "MAX_ACCEPTED_PER_SENDER", 4)

    sender = _make_eoa_scenario(nonce=0)["sender"]
    handler_context.shared_state[hmod.ACCEPTED_NONCES_BY_SENDER] = {
        sender: {0, 1, 2, 3},
    }
    _install_nonce_stub(monkeypatch, on_chain_nonce=0)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate),
    )
    stored: Dict[str, Any] = {}
    _real = mh._send_rejection_response

    def _cap(
        _msg: Any,
        _dlg: Any,
        rid: str,
        reason: str,
        status_code: int,
        status_text: str,
        **kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        _real(
            _msg,
            _dlg,
            rid,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _cap)

    scenario = _make_eoa_scenario(nonce=4)
    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    mh._handle_signed_requests(cast(HttpMessage, make_http_msg(body)), http_dialogue)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.SENDER_INFLIGHT_LIMIT


def test_eip1271_call_failed_verdict_routes_to_503(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A ``CALL_FAILED`` verdict from the EIP-1271 helper routes to 503.

    Distinguishing CALL_FAILED from DECLINED is the whole point of
    the tri-state refactor: a legitimate Safe requester saw 401
    "unauthorized" during an RPC outage under the old boolean
    return. Tri-state routes to 503 (``EIP1271_CALL_FAILED``) so the
    client backs off during an RPC outage rather than treating
    its credentials as permanently invalid.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    _install_sender_code(monkeypatch, _CONTRACT_CODE)

    scenario = _make_safe_eip1271_scenario(nonce=3)
    _install_nonce_stub(monkeypatch, on_chain_nonce=3)
    monkeypatch.setattr(
        hmod,
        "check_eip1271_signature",
        lambda **_kw: _Eip1271Verdict.CALL_FAILED,
    )
    balance_calls: List[Any] = []

    def _spy_balance(sender: Any, delivery_rate: Any) -> Dict[str, Any]:
        balance_calls.append(sender)
        return _ok_balance_check(delivery_rate)

    monkeypatch.setattr(mh, "_check_offchain_requester_balance", _spy_balance)
    stored: Dict[str, Any] = {}
    _real = mh._send_rejection_response

    def _cap(
        _msg: Any,
        _dlg: Any,
        rid: str,
        reason: str,
        status_code: int,
        status_text: str,
        **kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        _real(
            _msg,
            _dlg,
            rid,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _cap)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    mh._handle_signed_requests(cast(HttpMessage, make_http_msg(body)), http_dialogue)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.EIP1271_CALL_FAILED
    assert balance_calls == []


def test_handler_wide_except_absorbs_random_exception(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A random exception (``ConnectionResetError``) inside the handler still 503s.

    ``ConnectionResetError`` is an ``OSError``, NOT covered by the
    inner ``(Web3Exception, RequestException, ValueError)`` tuple,
    so a mid-flight RPC reset would otherwise propagate out and
    stop the agent under the default ``propagate`` skill exception
    policy. The defensive top-level ``try/except Exception`` makes
    the handler structurally undyable.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    _install_sender_code(monkeypatch, _CONTRACT_CODE)

    scenario = _make_safe_eip1271_scenario(nonce=3)

    def _boom(**_kw: Any) -> _Eip1271Verdict:
        raise ConnectionResetError("mid-flight reset")

    monkeypatch.setattr(hmod, "check_eip1271_signature", _boom)
    _install_nonce_stub(monkeypatch, on_chain_nonce=3)

    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    mh._handle_signed_requests(cast(HttpMessage, make_http_msg(body)), http_dialogue)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == "internal error"


def test_rpc_executor_queue_saturation_returns_fast(
    handler_context: Any, monkeypatch: Any
) -> None:
    """Saturating the executor's queue raises ``RPC_QUEUE_SATURATED`` fast.

    Pins the queue-guard: when the worker pool is drained by hung
    callables and the queue is at ``_RPC_EXECUTOR_MAX_QUEUE``, the
    submit-time guard fires with ``RuntimeError(RPC_QUEUE_SATURATED)``
    instead of piling more work onto the queue for the caller to
    timeout on.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    executor = mh._get_rpc_executor()

    class _FakeQueue:
        def qsize(self) -> int:
            return 999

    monkeypatch.setattr(executor, "_work_queue", _FakeQueue())

    started = time.monotonic()
    with pytest.raises(RuntimeError, match=hmod.RPC_QUEUE_SATURATED):
        mh._run_with_wall_clock_deadline(
            lambda: "unreachable",
            deadline_seconds=5.0,
            label="test_saturation",
        )
    elapsed = time.monotonic() - started
    assert elapsed < 0.5, f"queue-saturation branch waited {elapsed:.3f}s"


def test_rpc_executor_late_outcome_callback_logs_exception(
    handler_context: Any, monkeypatch: Any
) -> None:
    """A callable that raises after the deadline gets its exception logged.

    Pins the ``add_done_callback`` glue: ``concurrent.futures.Future``
    does NOT log unretrieved exceptions (unlike ``asyncio.Future``),
    so an abandoned callable's failure would otherwise be silently
    discarded — exactly the path where root-cause visibility matters
    most for operator triage.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    import threading as _t

    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    late_events: List[str] = []

    def _capture(msg: str, *args: Any, **_kwargs: Any) -> None:
        try:
            late_events.append(msg % args)
        except TypeError:
            late_events.append(msg)

    handler_context.logger.warning = _capture

    finished = _t.Event()

    def _delayed_boom() -> None:
        time.sleep(0.15)
        try:
            raise RuntimeError("late failure the caller no longer wants")
        finally:
            finished.set()

    with pytest.raises(_cf.TimeoutError):
        mh._run_with_wall_clock_deadline(
            _delayed_boom, deadline_seconds=0.02, label="test_late_outcome"
        )
    finished.wait(timeout=2.0)
    time.sleep(0.05)
    assert any(
        "completed after deadline" in ev and "test_late_outcome" in ev
        for ev in late_events
    ), late_events


def test_teardown_shuts_down_rpc_executor_without_waiting(
    handler_context: Any, monkeypatch: Any
) -> None:
    """``teardown()`` closes the executor with ``wait=False, cancel_futures=True``.

    Without this, non-daemon worker threads holding abandoned reads
    would keep the process alive past the SIGTERM → SIGKILL grace
    window. Test spies on ``shutdown`` to pin the kwargs.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()

    _ = mh._get_rpc_executor()
    shutdown_calls: List[Dict[str, Any]] = []
    original_shutdown = mh._rpc_executor.shutdown  # type: ignore[union-attr]

    def _spy(*args: Any, **kwargs: Any) -> None:
        shutdown_calls.append(kwargs)
        original_shutdown(*args, **kwargs)

    monkeypatch.setattr(mh._rpc_executor, "shutdown", _spy)
    mh.teardown()
    assert shutdown_calls == [{"wait": False, "cancel_futures": True}]


def test_balance_check_wall_clock_deadline_short_circuits(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A slow balance RPC returns 503 within the deadline, task not enqueued.

    Pins the executor wrap around the three balance-path RPCs
    (``paymentType``, ``getBalanceTrackerForMechType``,
    ``getRequesterBalance``). Under the pre-fix behaviour all three
    were unbounded at the ledger-default 30s per HTTP request times
    the retry loop, letting a slow node stall the AEA main thread
    past the ``http_server`` reply budget on the balance-check path.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    import time as _time

    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    _install_verify_ok(mh, monkeypatch)

    test_deadline = 0.2
    monkeypatch.setattr(hmod, "_BALANCE_RPC_DEADLINE_SECONDS", test_deadline)

    def _slow_payment_type(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        _time.sleep(test_deadline * 50)
        return {"mech_type": "0xpt"}

    monkeypatch.setattr(
        hmod.OlasMechContract, "get_mech_type", staticmethod(_slow_payment_type)
    )

    body = _make_signed_request_body(request_id="9999")
    http_msg: Any = make_http_msg(body)
    started = _time.monotonic()
    mh._handle_signed_requests(http_msg, http_dialogue)
    elapsed = _time.monotonic() - started

    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert elapsed < test_deadline + 2.0, (
        f"handler returned in {elapsed:.3f}s but balance-RPC deadline is "
        f"{test_deadline}s; regression would let a slow paymentType read "
        f"pin the AEA main loop past the http_server reply budget"
    )
    assert handler_context.shared_state["pending_tasks"] == []


def test_update_pending_list_preserves_offchain_tasks(
    handler_context: Any, monkeypatch: Any
) -> None:
    """Off-chain tasks stay in ``pending_tasks`` across on-chain status checks.

    ``_update_pending_list`` rewrites ``pending_tasks`` from the
    on-chain status response; off-chain task ids are never visible on
    chain until settlement, so filtering strictly by that response
    would silently drop every off-chain task on every polling cycle
    (and leak the corresponding outstanding-nonce entry). The guard
    keeps ``is_offchain=True`` tasks by construction.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()
    onchain_rid = (200).to_bytes(32, "big")
    handler_context.shared_state[hmod.PENDING_TASKS] = [
        {"requestId": 100, "is_offchain": True},
        {"requestId": onchain_rid, "is_offchain": False},
        {"requestId": 300},
    ]
    body = {hmod.BodyKey.REQUEST_IDS.value: [onchain_rid]}
    ch._update_pending_list(body)
    survivors = [
        t["requestId"] for t in handler_context.shared_state[hmod.PENDING_TASKS]
    ]
    assert survivors == [100, onchain_rid]


def test_update_pending_list_retains_retried_int_task_matched_by_bytes_response(
    handler_context: Any,
) -> None:
    """A retried ``int`` requestId is retained against a ``bytes32`` response.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    """
    ch = ContractHandler(name="contract", skill_context=handler_context)
    ch.setup()
    rid_int = 200
    rid_bytes = rid_int.to_bytes(32, "big")
    handler_context.shared_state[hmod.PENDING_TASKS] = [
        {"requestId": rid_int, "is_offchain": False},
    ]
    body = {hmod.BodyKey.REQUEST_IDS.value: [rid_bytes]}
    ch._update_pending_list(body)
    survivors = [
        t["requestId"] for t in handler_context.shared_state[hmod.PENDING_TASKS]
    ]
    assert survivors == [rid_int], "retried int-shaped id must not be pruned"


def test_sender_resolution_failure_returns_distinct_reason(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Failed checksum resolution surfaces ``SENDER_RESOLUTION_FAILED``.

    Distinguishes a config-side failure (missing / malformed RPC
    settings) from an RPC round-trip failure. Both surface as 503
    but the reason string routes operator paging to the right
    subsystem.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    monkeypatch.setattr(
        mh,
        "_verify_offchain_request_signature",
        lambda **_kw: hmod.SignatureVerdict(ok=True, reason="", is_infra=False),
    )
    monkeypatch.setattr(mh, "_resolve_sender_checksum", lambda sender: None)

    stored: Dict[str, Any] = {}
    _real = mh._send_rejection_response

    def _cap(
        _msg: Any,
        _dlg: Any,
        rid: str,
        reason: str,
        status_code: int,
        status_text: str,
        **kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        _real(
            _msg,
            _dlg,
            rid,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _cap)
    body = _make_signed_request_body(request_id="1234")
    mh._handle_signed_requests(cast(HttpMessage, make_http_msg(body)), http_dialogue)
    assert stored["reason"] == hmod.SENDER_RESOLUTION_FAILED


def test_mapnonces_deterministic_failure_returns_unrecoverable_reason(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A deterministic ABI failure on ``mapNonces`` surfaces the unrecoverable reason.

    Distinct from ``NONCE_READ_FAILED`` (transient RPC / transport)
    so operator paging can differentiate "check the logs and re-config"
    from "check the RPC endpoint." Same 503 status code either way.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    from web3.exceptions import BadFunctionCallOutput as _BadFn

    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)

    scenario = _make_eoa_scenario(nonce=3)

    def _boom(
        cls: Any, ledger_api: Any, contract_address: Any, sender_address: Any
    ) -> Dict[str, int]:
        raise _BadFn("wrong ABI at marketplace address")

    monkeypatch.setattr(hmod.MechMarketplaceContract, "get_nonce", classmethod(_boom))
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate),
    )
    stored: Dict[str, Any] = {}
    _real = mh._send_rejection_response

    def _cap(
        _msg: Any,
        _dlg: Any,
        rid: str,
        reason: str,
        status_code: int,
        status_text: str,
        **kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        _real(
            _msg,
            _dlg,
            rid,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _cap)
    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    mh._handle_signed_requests(cast(HttpMessage, make_http_msg(body)), http_dialogue)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.NONCE_READ_UNRECOVERABLE


# ---------------------------------------------------------------------------
# Off-chain ingress / poll outcome counters
# ---------------------------------------------------------------------------

_EXPECTED_METRIC_LABELS = {"chain": "gnosis", "mech_address": "0xmechaddr"}


def _msg(body: Dict[str, str]) -> Any:
    """Build a request message typed as ``Any`` for the handler's ``HttpMessage`` slots."""
    return make_http_msg(body)


def _rejecting_verdict(reason: str, is_infra: bool = False) -> Any:
    """Return a callable producing a failing ``SignatureVerdict``."""
    return lambda **_kwargs: hmod.SignatureVerdict(
        ok=False, reason=reason, is_infra=is_infra
    )


def _balance_stub(status: str, available_offset: int) -> Any:
    """Return a ``_check_offchain_requester_balance`` stub."""
    return lambda sender, delivery_rate: {
        "status": status,
        "required_amount": int(delivery_rate),
        "available_amount": int(delivery_rate) + available_offset,
        "reason": "stub",
        "balance_tracker_address": "0xBalanceTracker",
        "payment_type": "0xpaymenttype",
        "chain_id": 100,
    }


def _setup_accepted(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_balance_ok(mh, monkeypatch)
    return _make_signed_request_body(request_id="1")


def _setup_bad_request(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_balance_ok(mh, monkeypatch)
    return _make_signed_request_body(request_id="not-a-number")


def _setup_disabled(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    mh.context.params.use_offchain = False
    return _make_signed_request_body(request_id="1")


def _setup_signature_rejected(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_balance_ok(mh, monkeypatch)
    monkeypatch.setattr(
        mh, "_verify_offchain_request_signature", _rejecting_verdict("bad sig")
    )
    return _make_signed_request_body(request_id="1")


def _setup_payload_rejected(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_balance_ok(mh, monkeypatch)
    # ``ipfs_hash`` no longer commits to ``ipfs_data`` -> CID binding fails.
    return _make_signed_request_body(request_id="1", ipfs_data='{"tool": "tampered"}')


def _setup_sender_unresolved(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_balance_ok(mh, monkeypatch)
    monkeypatch.setattr(mh, "_resolve_sender_checksum", lambda sender: None)
    return _make_signed_request_body(request_id="1")


def _setup_nonce_rejected(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_balance_ok(mh, monkeypatch)
    monkeypatch.setattr(
        mh, "_bind_wire_nonce_to_chain", _rejecting_verdict(hmod.NONCE_BELOW_EXPECTED)
    )
    return _make_signed_request_body(request_id="1")


def _setup_balance_unavailable(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_verify_ok(mh, monkeypatch)
    monkeypatch.setattr(
        mh, "_check_offchain_requester_balance", _balance_stub("unavailable", 0)
    )
    return _make_signed_request_body(request_id="1")


def _setup_insufficient_balance(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_verify_ok(mh, monkeypatch)
    monkeypatch.setattr(
        mh, "_check_offchain_requester_balance", _balance_stub("ok", -1)
    )
    return _make_signed_request_body(request_id="1")


def _setup_internal_error(mh: Any, monkeypatch: Any) -> Dict[str, str]:
    _install_balance_ok(mh, monkeypatch)
    monkeypatch.setattr(
        mh,
        "_build_payment_receipt_header",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("header boom")),
    )
    return _make_signed_request_body(request_id="1")


@pytest.mark.parametrize(
    "setup, expected_outcome",
    [
        (_setup_accepted, hmod.REQUEST_OUTCOME_ACCEPTED),
        (_setup_bad_request, hmod.REQUEST_OUTCOME_BAD_REQUEST),
        (_setup_disabled, hmod.REQUEST_OUTCOME_DISABLED),
        (_setup_signature_rejected, hmod.REQUEST_OUTCOME_SIGNATURE_REJECTED),
        (_setup_payload_rejected, hmod.REQUEST_OUTCOME_PAYLOAD_REJECTED),
        (_setup_sender_unresolved, hmod.REQUEST_OUTCOME_SENDER_UNRESOLVED),
        (_setup_nonce_rejected, hmod.REQUEST_OUTCOME_NONCE_REJECTED),
        (_setup_balance_unavailable, hmod.REQUEST_OUTCOME_BALANCE_UNAVAILABLE),
        (_setup_insufficient_balance, hmod.REQUEST_OUTCOME_INSUFFICIENT_BALANCE),
        (_setup_internal_error, hmod.REQUEST_OUTCOME_INTERNAL_ERROR),
    ],
    ids=[
        "accepted",
        "bad_request",
        "disabled",
        "signature_rejected",
        "payload_rejected",
        "sender_unresolved",
        "nonce_rejected",
        "balance_unavailable",
        "insufficient_balance",
        "internal_error",
    ],
)
def test_signed_requests_counts_exactly_one_bounded_outcome(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    setup: Any,
    expected_outcome: str,
) -> None:
    """Every terminal branch of the accept path counts one bounded outcome.

    A branch that counts nothing goes dark on the dashboard; a branch
    that counts twice (e.g. accepted AND internal_error when the OK
    sender raises after enqueue) double-books the request.

    :param handler_context: the handler context fixture.
    :param http_dialogue: the HTTP dialogue fixture.
    :param monkeypatch: the pytest monkeypatch fixture.
    :param setup: installs the scenario on the handler; returns the body.
    :param expected_outcome: the ``REQUEST_OUTCOME_*`` value the branch must emit.
    """
    mh = _http_handler(handler_context, monkeypatch)
    body = setup(mh, monkeypatch)
    with patch.object(hmod.mech_offchain_requests_total, "labels") as mock_labels:
        mh._handle_signed_requests(_msg(body), http_dialogue)
    mock_labels.assert_called_once_with(
        outcome=expected_outcome, **_EXPECTED_METRIC_LABELS
    )
    mock_labels.return_value.inc.assert_called_once_with()


def test_signed_requests_second_post_counts_duplicate(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Re-posting an accepted request counts ``duplicate``, not a second ``accepted``."""
    mh = _http_handler(handler_context, monkeypatch)
    body = _setup_accepted(mh, monkeypatch)
    with patch.object(hmod.mech_offchain_requests_total, "labels") as mock_labels:
        mh._handle_signed_requests(_msg(body), http_dialogue)
        mh._handle_signed_requests(_msg(body), http_dialogue)
    outcomes = [c.kwargs["outcome"] for c in mock_labels.call_args_list]
    assert outcomes == [
        hmod.REQUEST_OUTCOME_ACCEPTED,
        hmod.REQUEST_OUTCOME_DUPLICATE,
    ]


def test_unhandled_accept_path_error_counts_internal_error(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The defensive 503 backstop is counted like any other rejection."""
    mh = _http_handler(handler_context, monkeypatch)
    monkeypatch.setattr(
        mh,
        "_handle_signed_requests_impl",
        lambda *a, **k: (_ for _ in ()).throw(OSError("reset")),
    )
    with patch.object(hmod.mech_offchain_requests_total, "labels") as mock_labels:
        mh._handle_signed_requests(
            _msg(_make_signed_request_body(request_id="1")), http_dialogue
        )
    mock_labels.assert_called_once_with(
        outcome=hmod.REQUEST_OUTCOME_INTERNAL_ERROR, **_EXPECTED_METRIC_LABELS
    )


def test_rejection_sender_without_tag_counts_rejected_other(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A future rejection site that forgets ``outcome`` still lands in a bounded bucket."""
    mh = _http_handler(handler_context, monkeypatch)
    with patch.object(hmod.mech_offchain_requests_total, "labels") as mock_labels:
        mh._send_rejection_response(
            _msg({"request_id": "r"}),
            http_dialogue,
            "r",
            reason="free text with id 12345",
            status_code=hmod.HttpCode.UNAUTHORIZED_CODE.value,
            status_text="Unauthorized",
        )
    mock_labels.assert_called_once_with(
        outcome=hmod.REQUEST_OUTCOME_REJECTED_OTHER, **_EXPECTED_METRIC_LABELS
    )


def test_bad_request_without_route_counts_nothing(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """``_handle_bad_request`` is shared; only route-tagged calls are counted."""
    mh = _http_handler(handler_context, monkeypatch)
    with (
        patch.object(hmod.mech_offchain_requests_total, "labels") as req_labels,
        patch.object(hmod.mech_offchain_fetches_total, "labels") as fetch_labels,
    ):
        mh._handle_bad_request(_msg({}), http_dialogue)
    req_labels.assert_not_called()
    fetch_labels.assert_not_called()


def _fetch_setup_delivered(handler_context: Any) -> Dict[str, str]:
    handler_context.shared_state["offchain_request_responses"] = {
        "7": {"request_id": "7", "status": "ok", "response": {}}
    }
    return {"request_id": "7"}


def _fetch_setup_failed(handler_context: Any) -> Dict[str, str]:
    handler_context.shared_state["offchain_request_responses"] = {
        "7": {
            "request_id": "7",
            "status": "failed",
            "error": "RuntimeError: down",
            "fault": "mech",
            "delivery_rate": 1,
            "response": {},
        }
    }
    return {"request_id": "7"}


def _fetch_setup_rejected(handler_context: Any) -> Dict[str, str]:
    handler_context.shared_state["offchain_request_responses"] = {
        "7": {"request_id": "7", "status": "rejected", "reason": "x"}
    }
    return {"request_id": "7"}


def _fetch_setup_done_task_fallback(handler_context: Any) -> Dict[str, str]:
    handler_context.shared_state["offchain_request_responses"] = {}
    handler_context.shared_state[hmod.DONE_TASKS] = [{"request_id": 7}]
    return {"request_id": "7"}


def _fetch_setup_not_found(handler_context: Any) -> Dict[str, str]:
    handler_context.shared_state["offchain_request_responses"] = {}
    handler_context.shared_state[hmod.DONE_TASKS] = []
    return {"request_id": "7"}


def _fetch_setup_bad_request(handler_context: Any) -> Dict[str, str]:
    return {"not_request_id": "7"}


@pytest.mark.parametrize(
    "setup, expected_outcome",
    [
        (_fetch_setup_delivered, hmod.FETCH_OUTCOME_DELIVERED),
        (_fetch_setup_failed, hmod.FETCH_OUTCOME_DELIVERED),
        (_fetch_setup_rejected, hmod.FETCH_OUTCOME_REJECTED),
        (_fetch_setup_done_task_fallback, hmod.FETCH_OUTCOME_DONE_TASK_FALLBACK),
        (_fetch_setup_not_found, hmod.FETCH_OUTCOME_NOT_FOUND),
        (_fetch_setup_bad_request, hmod.FETCH_OUTCOME_BAD_REQUEST),
    ],
    ids=[
        "delivered",
        "settled_failure",
        "rejected",
        "done_task_fallback",
        "not_found",
        "bad_request",
    ],
)
def test_fetch_offchain_info_counts_exactly_one_bounded_outcome(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    setup: Any,
    expected_outcome: str,
) -> None:
    """Every branch of the poll endpoint counts one bounded outcome."""
    mh = _http_handler(handler_context, monkeypatch)
    body = setup(handler_context)
    with (
        patch.object(hmod.mech_offchain_fetches_total, "labels") as fetch_labels,
        patch.object(hmod.mech_offchain_requests_total, "labels") as req_labels,
    ):
        mh._handle_offchain_request_info(_msg(body), http_dialogue)
    fetch_labels.assert_called_once_with(
        outcome=expected_outcome, **_EXPECTED_METRIC_LABELS
    )
    fetch_labels.return_value.inc.assert_called_once_with()
    # A poll must never be booked on the ingress counter.
    req_labels.assert_not_called()


# ---------------------------------------------------------------------------
# Terms link on off-chain responses
# ---------------------------------------------------------------------------


_TERMS_LINK_LINE = 'Link: <https://www.valory.xyz/terms/mechs>; rel="terms-of-service"'


def test_402_carries_the_terms_link_in_header_and_body(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A requester deciding whether to deposit sees the operator's terms."""
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=-1)
    resp = _send_signed_request(mh, http_dialogue, request_id="4023")

    assert resp.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    assert _TERMS_LINK_LINE in resp.headers.split("\n")
    # The existing challenge header is untouched by the extra line.
    assert 'WWW-Authenticate: Payment scheme="olas-prepay"' in resp.headers
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["termsUrl"] == "https://www.valory.xyz/terms/mechs"
    assert payload["payTo"] == "0xBalanceTracker"


def test_200_carries_the_terms_link_header(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The accept response advertises the terms next to the payment receipt."""
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=10)
    resp = _send_signed_request(mh, http_dialogue, request_id="2001")

    assert resp.status_code == HttpCode.OK_CODE.value
    header_lines = resp.headers.split("\n")
    assert _TERMS_LINK_LINE in header_lines
    assert any(line.startswith("Payment-Receipt:") for line in header_lines)


@pytest.mark.parametrize("unset", ["", "   "], ids=["empty", "whitespace"])
def test_402_and_200_omit_the_terms_link_when_none_is_configured(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, unset: str
) -> None:
    """An operator without terms advertises nothing: no header, no body field."""
    # Guards the off-path: a future refactor that always emits the header
    # (with an empty URL) or always writes ``termsUrl`` would fail here.
    monkeypatch.setattr(handler_context.params, "mech_terms_url", unset.strip())
    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=-1)
    rejected = _send_signed_request(mh, http_dialogue, request_id="4024")
    assert rejected.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    assert "Link:" not in rejected.headers
    assert "termsUrl" not in json.loads(rejected.body.decode("utf-8"))

    mh = _patched_handler_for_balance(handler_context, monkeypatch, available_offset=10)
    accepted = _send_signed_request(mh, http_dialogue, request_id="2002")
    assert accepted.status_code == HttpCode.OK_CODE.value
    assert "Link:" not in accepted.headers
    assert "Payment-Receipt:" in accepted.headers


def test_build_terms_link_header_is_newline_terminated_or_empty(
    handler_context: Any, monkeypatch: Any
) -> None:
    """The header builder honours the extra_headers contract of the senders."""
    mh = _http_handler(handler_context, monkeypatch)
    assert mh._build_terms_link_header() == _TERMS_LINK_LINE + "\n"
    monkeypatch.setattr(mh.params, "mech_terms_url", "")
    assert mh._build_terms_link_header() == ""


def test_fetch_offchain_request_info_stamps_fetched_at_on_delivered_response(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The first successful poll stamps ``fetched_at`` on the durable record."""
    from packages.valory.skills.task_execution.utils import preimage

    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    ss = handler_context.shared_state
    preimage.init_shared_state(ss, retention_enabled=True)
    preimage.record_settlement(
        ss, "7", '{"result": 1}', "cid", preimage.STATUS_DELIVERED, 1.0
    )
    ss[preimage.PREIMAGE_WRITE_QUEUE].clear()
    ss["offchain_request_responses"]["7"] = {"request_id": "7", "status": "ok"}

    fetch_msg: Any = make_http_msg({"request_id": "7"})
    mh._handle_offchain_request_info(fetch_msg, http_dialogue)

    record = ss[preimage.PREIMAGE_RECORDS]["7"]
    assert isinstance(record[preimage.FIELD_FETCHED_AT], int)
    assert ss[preimage.PREIMAGE_WRITE_QUEUE] == ["7"]


def test_fetch_offchain_request_info_does_not_stamp_a_rejection(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A rejected response is served but never counted as fetched."""
    from packages.valory.skills.task_execution.utils import preimage

    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    ss = handler_context.shared_state
    preimage.init_shared_state(ss, retention_enabled=True)
    preimage.record_settlement(ss, "7", "reason", None, preimage.STATUS_REJECTED, 1.0)
    ss[preimage.PREIMAGE_WRITE_QUEUE].clear()
    ss["offchain_request_responses"]["7"] = {"request_id": "7", "status": "rejected"}

    fetch_msg: Any = make_http_msg({"request_id": "7"})
    mh._handle_offchain_request_info(fetch_msg, http_dialogue)

    assert ss[preimage.PREIMAGE_RECORDS]["7"][preimage.FIELD_FETCHED_AT] is None
    assert ss[preimage.PREIMAGE_WRITE_QUEUE] == []


# ---------------------------------------------------------------------------
# Explicit-nonce path: the requester picks the nonce, signs the
# getRequestIdWithNonce layout, and the only replay guard is the per-request
# record on chain. These pin the gate, the hash selection, the chain check
# and that the sequential nonce sets are never touched.
# ---------------------------------------------------------------------------

_ZERO_MECH = "0x" + "00" * 20


def _make_explicit_eoa_scenario(
    delivery_rate: int = 123, nonce: int = 4242, deadline: int = _EXPLICIT_DEADLINE
) -> Dict[str, Any]:
    """Sign an explicit-nonce request id (``getRequestIdWithNonce`` typed data).

    :param delivery_rate: the signed cap embedded in the request id.
    :param nonce: the requester-chosen nonce embedded in the request id.
    :param deadline: the signed settlement deadline embedded in the request id.
    :return: dict with the fields ``_sig_body`` needs.
    """
    account = _Account.from_key(_SIGVERIFY_PRIVATE_KEY)
    sender = _to_checksum(account.address)
    request_data = bytes.fromhex(_DEFAULT_IPFS_HASH[2:])
    request_id_bytes = _compute_request_id_with_nonce(
        mech=_SIGVERIFY_MECH,
        requester=sender,
        request_data=request_data,
        delivery_rate=delivery_rate,
        payment_type=_SIGVERIFY_PAYMENT_TYPE,
        nonce=nonce,
        deadline=deadline,
        domain_separator=_SIGVERIFY_EXPLICIT_DOMAIN_SEPARATOR,
    )
    signature = account.unsafe_sign_hash(request_id_bytes).signature
    return {
        "sender": sender,
        "request_id": str(int.from_bytes(request_id_bytes, "big")),
        "ipfs_hash": _DEFAULT_IPFS_HASH,
        "delivery_rate": delivery_rate,
        "nonce": nonce,
        "deadline": deadline,
        "signature_hex": "0x" + signature.hex(),
    }


def _explicit_path_handler(
    handler_context: Any,
    monkeypatch: Any,
    flag: bool = True,
    ready: bool = True,
    recorded_mech: str = _ZERO_MECH,
) -> MechHttpHandler:
    """A handler with the explicit-nonce path configured and the chain reads stubbed.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param flag: value of the shared-state cap-and-actual flag.
    :param ready: value of the explicit-nonce self-check outcome.
    :param recorded_mech: ``priorityMech`` the ``mapRequestIdInfos`` stub returns.
    :return: the configured handler.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    handler_context.shared_state[hmod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = flag
    handler_context.params.explicit_nonce_min_deadline_seconds = 600
    mh._explicit_nonce_ready = ready
    mh._explicit_domain_separator = _SIGVERIFY_EXPLICIT_DOMAIN_SEPARATOR
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate),
    )
    monkeypatch.setattr(
        hmod.MechMarketplaceContract,
        "get_request_id_info",
        classmethod(
            lambda cls, ledger_api, contract_address, request_id: {
                "data": (recorded_mech, _ZERO_MECH, _ZERO_MECH, 0, b"", 0)
            }
        ),
    )
    return mh


def _post_with_mode(
    mh: MechHttpHandler, http_dialogue: Any, scenario: Dict[str, Any], nonce_mode: Any
) -> None:
    """Post a signed-request body carrying ``nonce_mode``.

    :param mh: the handler under test.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param scenario: a scenario dict from one of the ``_make_*_scenario`` helpers.
    :param nonce_mode: the wire value for ``nonce_mode``.
    """
    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    body[hmod.RequestKey.NONCE_MODE.value] = nonce_mode
    if "deadline" in scenario:
        body[hmod.RequestKey.DEADLINE.value] = str(scenario["deadline"])
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)


def _capture_rejections(mh: MechHttpHandler, monkeypatch: Any) -> Dict[str, Any]:
    """Record the reason and status of the next rejection the handler sends.

    :param mh: the handler under test.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :return: a dict filled with ``reason`` and ``status_code`` on rejection.
    """
    stored: Dict[str, Any] = {}
    real = mh._send_rejection_response

    def _capture(
        _http_msg: Any,
        _http_dialogue: Any,
        request_id: str,
        reason: str,
        status_code: int,
        status_text: str,
        **_kwargs: Any,
    ) -> None:
        stored["reason"] = reason
        stored["status_code"] = status_code
        real(
            _http_msg,
            _http_dialogue,
            request_id,
            reason=reason,
            status_code=status_code,
            status_text=status_text,
            **_kwargs,
        )

    monkeypatch.setattr(mh, "_send_rejection_response", _capture)
    return stored


def test_explicit_nonce_request_accepts_without_touching_sequential_sets(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """An explicit-nonce request is accepted and leaves the sequential nonce sets alone.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    scenario = _make_explicit_eoa_scenario(nonce=4242)
    _post_with_mode(mh, http_dialogue, scenario, hmod.NONCE_MODE_EXPLICIT)

    assert handler_context.outbox.sent[-1].status_code == HttpCode.OK_CODE.value
    (task,) = handler_context.shared_state["pending_tasks"]
    assert task[hmod.RequestKey.NONCE_MODE.value] == hmod.NONCE_MODE_EXPLICIT
    assert task[hmod.RequestKey.NONCE.value] == 4242
    accepted = handler_context.shared_state.get(hmod.ACCEPTED_NONCES_BY_SENDER, {})
    assert scenario["sender"] not in accepted


@pytest.mark.parametrize("flag, ready", [(False, True), (True, False)])
def test_explicit_nonce_request_refused_when_path_not_enabled(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, flag: bool, ready: bool
) -> None:
    """Flag off or self-check not passed: 503 with a reason that names the path.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param flag: the shared-state cap-and-actual flag.
    :param ready: the explicit-nonce self-check outcome.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch, flag=flag, ready=ready)
    stored = _capture_rejections(mh, monkeypatch)
    _post_with_mode(
        mh, http_dialogue, _make_explicit_eoa_scenario(), hmod.NONCE_MODE_EXPLICIT
    )
    assert stored["status_code"] == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.EXPLICIT_NONCE_DISABLED
    assert handler_context.shared_state["pending_tasks"] == []


def test_explicit_nonce_request_refused_when_request_id_recorded_on_chain(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A request id the marketplace already recorded is a replay: 401.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(
        handler_context, monkeypatch, recorded_mech=_SIGVERIFY_MECH
    )
    stored = _capture_rejections(mh, monkeypatch)
    _post_with_mode(
        mh, http_dialogue, _make_explicit_eoa_scenario(), hmod.NONCE_MODE_EXPLICIT
    )
    assert stored["status_code"] == HttpCode.UNAUTHORIZED_CODE.value
    assert stored["reason"] == hmod.REQUEST_ID_ALREADY_RECORDED
    assert handler_context.shared_state["pending_tasks"] == []


def test_explicit_nonce_request_rejects_a_sequential_layout_signature(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Domain separation: a signature over ``getRequestId`` fails on the explicit path.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    stored = _capture_rejections(mh, monkeypatch)
    scenario = {**_make_eoa_scenario(nonce=4242), "deadline": _EXPLICIT_DEADLINE}
    _post_with_mode(mh, http_dialogue, scenario, "explicit")
    assert stored["status_code"] == HttpCode.UNAUTHORIZED_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


def test_sequential_request_defaults_nonce_mode(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A body without ``nonce_mode`` is the sequential path, tagged as such.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch, flag=False, ready=False)
    scenario = _make_eoa_scenario(nonce=0)
    body = _sig_body(
        request_id=scenario["request_id"],
        delivery_rate=scenario["delivery_rate"],
        nonce=scenario["nonce"],
        sender=scenario["sender"],
        signature_hex=scenario["signature_hex"],
        ipfs_hash=scenario["ipfs_hash"],
    )
    http_msg: Any = make_http_msg(body)
    mh._handle_signed_requests(http_msg, http_dialogue)
    assert handler_context.outbox.sent[-1].status_code == HttpCode.OK_CODE.value
    (task,) = handler_context.shared_state["pending_tasks"]
    assert task[hmod.RequestKey.NONCE_MODE.value] == hmod.NONCE_MODE_SEQUENTIAL
    assert handler_context.shared_state[hmod.ACCEPTED_NONCES_BY_SENDER] == {
        scenario["sender"]: {0}
    }


def test_unknown_nonce_mode_is_a_bad_request(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """An unsupported ``nonce_mode`` value is a 400 like any other malformed body.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    _post_with_mode(mh, http_dialogue, _make_explicit_eoa_scenario(), "random")
    assert (
        handler_context.outbox.sent[-1].status_code == HttpCode.BAD_REQUEST_CODE.value
    )
    assert handler_context.shared_state["pending_tasks"] == []


def test_explicit_nonce_request_refused_at_the_per_sender_in_flight_cap(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Explicit tasks in flight for the sender count against the same cap as sequential ones.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    scenario = _make_explicit_eoa_scenario()
    handler_context.shared_state["pending_tasks"] = [
        {
            hmod.RequestKey.IS_OFFCHAIN.value: True,
            hmod.RequestKey.NONCE_MODE.value: hmod.NONCE_MODE_EXPLICIT,
            hmod.RequestKey.SENDER.value: scenario["sender"].lower(),
            hmod.RequestKey.REQUEST_ID_CAMEL.value: i,
        }
        for i in range(hmod.MAX_ACCEPTED_PER_SENDER)
    ]
    stored = _capture_rejections(mh, monkeypatch)
    _post_with_mode(mh, http_dialogue, scenario, hmod.NONCE_MODE_EXPLICIT)
    assert stored["status_code"] == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert stored["reason"] == hmod.SENDER_INFLIGHT_LIMIT


def _local_explicit_selfcheck_id(mh: MechHttpHandler) -> bytes:
    """The explicit-nonce request id the self-check computes locally.

    :param mh: a handler with the verification constants seeded.
    :return: the 32-byte request id.
    """
    return _compute_request_id_with_nonce(
        mech=_SIGVERIFY_MECH,
        requester=hmod._SELFCHECK_REQUESTER,
        request_data=hmod._SELFCHECK_REQUEST_DATA,
        delivery_rate=hmod._SELFCHECK_DELIVERY_RATE,
        payment_type=_SIGVERIFY_PAYMENT_TYPE,
        nonce=hmod._SELFCHECK_NONCE,
        deadline=hmod._SELFCHECK_DEADLINE,
        domain_separator=_SIGVERIFY_EXPLICIT_DOMAIN_SEPARATOR,
    )


def test_explicit_nonce_selfcheck_opens_the_path_only_on_a_match(
    handler_context: Any, monkeypatch: Any
) -> None:
    """A matching ``getRequestIdWithNonce`` view enables explicit accepts; a mismatch does not.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch, ready=False)
    expected = _local_explicit_selfcheck_id(mh)
    monkeypatch.setattr(
        hmod,
        "get_marketplace_explicit_domain_separator",
        lambda **_kw: _SIGVERIFY_EXPLICIT_DOMAIN_SEPARATOR,
    )
    monkeypatch.setattr(
        hmod, "get_marketplace_request_id_with_nonce_view", lambda **_kw: expected
    )
    mh._selfcheck_explicit_nonce_derivation(MagicMock())
    assert mh._explicit_nonce_ready is True
    assert mh._explicit_domain_separator == _SIGVERIFY_EXPLICIT_DOMAIN_SEPARATOR

    monkeypatch.setattr(
        hmod, "get_marketplace_request_id_with_nonce_view", lambda **_kw: b"\x00" * 32
    )
    mh._selfcheck_explicit_nonce_derivation(MagicMock())
    assert mh._explicit_nonce_ready is False
    assert mh._explicit_domain_separator is None


def test_explicit_nonce_selfcheck_keeps_sequential_path_when_view_reverts(
    handler_context: Any, monkeypatch: Any
) -> None:
    """A marketplace without the view leaves explicit accepts off and the constants loaded.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch, ready=False)

    def _revert(**_kw: Any) -> bytes:
        raise hmod.ContractLogicError("execution reverted")

    monkeypatch.setattr(hmod, "get_marketplace_explicit_domain_separator", _revert)
    mh._selfcheck_explicit_nonce_derivation(MagicMock())
    assert mh._explicit_nonce_ready is False
    assert mh._explicit_domain_separator is None
    assert mh._domain_separator == _SIGVERIFY_DOMAIN_SEPARATOR
    assert mh._payment_type == _SIGVERIFY_PAYMENT_TYPE


def test_explicit_nonce_request_carries_its_deadline_into_the_queue(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The signed deadline is stored on the pending task for settlement.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    scenario = _make_explicit_eoa_scenario(deadline=_EXPLICIT_DEADLINE)
    _post_with_mode(mh, http_dialogue, scenario, hmod.NONCE_MODE_EXPLICIT)
    assert handler_context.outbox.sent[-1].status_code == HttpCode.OK_CODE.value
    (task,) = handler_context.shared_state["pending_tasks"]
    assert task[hmod.RequestKey.DEADLINE.value] == _EXPLICIT_DEADLINE


def test_explicit_nonce_request_refused_when_its_deadline_is_too_close(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A deadline under the configured floor is refused before any chain read.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    stored = _capture_rejections(mh, monkeypatch)
    monkeypatch.setattr(hmod.time, "time", lambda: 1_700_000_000.0)
    too_soon = 1_700_000_000 + 600 - 1
    scenario = _make_explicit_eoa_scenario(deadline=too_soon)
    _post_with_mode(mh, http_dialogue, scenario, hmod.NONCE_MODE_EXPLICIT)
    assert stored["status_code"] == HttpCode.UNAUTHORIZED_CODE.value
    assert stored["reason"] == hmod.EXPLICIT_NONCE_DEADLINE_TOO_SOON
    assert handler_context.shared_state["pending_tasks"] == []


def test_explicit_nonce_request_with_exactly_the_floor_left_is_accepted(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The floor is inclusive: a deadline exactly the floor away is enough.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    monkeypatch.setattr(hmod.time, "time", lambda: 1_700_000_000.0)
    scenario = _make_explicit_eoa_scenario(deadline=1_700_000_000 + 600)
    _post_with_mode(mh, http_dialogue, scenario, hmod.NONCE_MODE_EXPLICIT)
    assert handler_context.outbox.sent[-1].status_code == HttpCode.OK_CODE.value
    (task,) = handler_context.shared_state["pending_tasks"]
    assert task[hmod.RequestKey.DEADLINE.value] == 1_700_000_000 + 600


def test_explicit_nonce_request_without_a_deadline_is_a_bad_request(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """An explicit-nonce body must carry the deadline that is part of its signature.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    scenario = _make_explicit_eoa_scenario()
    scenario.pop("deadline")
    _post_with_mode(mh, http_dialogue, scenario, hmod.NONCE_MODE_EXPLICIT)
    assert (
        handler_context.outbox.sent[-1].status_code == HttpCode.BAD_REQUEST_CODE.value
    )
    assert handler_context.shared_state["pending_tasks"] == []


def test_explicit_nonce_signature_over_another_deadline_is_rejected(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The deadline on the wire must be the one that was signed.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    stored = _capture_rejections(mh, monkeypatch)
    scenario = _make_explicit_eoa_scenario(deadline=_EXPLICIT_DEADLINE)
    scenario["deadline"] = _EXPLICIT_DEADLINE + 1
    _post_with_mode(mh, http_dialogue, scenario, hmod.NONCE_MODE_EXPLICIT)
    assert stored["status_code"] == HttpCode.UNAUTHORIZED_CODE.value
    assert handler_context.shared_state["pending_tasks"] == []


# --- acceptance: signed cap, sender code, unsettled caps ------------------------

_PRICED_TOOL = "priced-tool"
_UNPRICED_TOOL = "unpriced-tool"
_TOOL_FLOOR = 50
# 85 base units of fixed share at 6 decimals, grossed up for a 15% fee: 100.
_FIXED_COST_6_DECIMALS = 85
_GROSSED_UP_FIXED_SHARE = 100


def _tool_ipfs_data(tool: str) -> str:
    """Return request metadata naming ``tool``.

    :param tool: the tool name.
    :return: the metadata JSON.
    """
    return json.dumps({"prompt": "q", "tool": tool})


def _post_cap(
    mh: MechHttpHandler,
    http_dialogue: Any,
    cap: int,
    request_id: str,
    ipfs_data: str = _DEFAULT_IPFS_DATA,
    sender: str = "0x0000000000000000000000000000000000000001",
) -> SimpleNamespace:
    """Post a request signed (stubbed) for ``cap`` and return the response.

    :param mh: the handler under test.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param cap: the signed cap.
    :param request_id: the wire request id.
    :param ipfs_data: the request metadata.
    :param sender: the requester address.
    :return: the HTTP response sent.
    """
    body = _make_signed_request_body(
        delivery_rate=str(cap),
        request_id=request_id,
        ipfs_data=ipfs_data,
        ipfs_hash=_ipfs_hash_for(ipfs_data),
    )
    body["sender"] = sender
    mh._handle_signed_requests(cast(HttpMessage, make_http_msg(body)), http_dialogue)
    return mh.context.outbox.sent[-1]


@pytest.mark.parametrize(
    "tools_to_pricing, fixed_cost, tool, cap, minimum",
    [
        pytest.param({}, 0, None, 1, None, id="one_unit_no_floor"),
        pytest.param(
            {_PRICED_TOOL: _TOOL_FLOOR},
            0,
            _PRICED_TOOL,
            1,
            50,
            id="one_unit_below_floor",
        ),
        pytest.param(
            {_PRICED_TOOL: _TOOL_FLOOR}, 0, _PRICED_TOOL, 49, 50, id="floor_minus_1"
        ),
        pytest.param(
            {_PRICED_TOOL: _TOOL_FLOOR}, 0, _PRICED_TOOL, 50, None, id="exact_floor"
        ),
        pytest.param(
            {_PRICED_TOOL: _TOOL_FLOOR}, 0, _UNPRICED_TOOL, 1, None, id="no_floor"
        ),
        pytest.param({}, _FIXED_COST_6_DECIMALS, None, 99, 100, id="fixed_minus_1"),
        pytest.param({}, _FIXED_COST_6_DECIMALS, None, 100, None, id="exact_fixed"),
        pytest.param(
            {_PRICED_TOOL: 150},
            _FIXED_COST_6_DECIMALS,
            _PRICED_TOOL,
            149,
            150,
            id="floor_above_fixed",
        ),
        pytest.param(
            {_PRICED_TOOL: _TOOL_FLOOR},
            _FIXED_COST_6_DECIMALS,
            _PRICED_TOOL,
            99,
            100,
            id="fixed_above_floor",
        ),
    ],
)
def test_signed_cap_covers_the_minimum_charge(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    tools_to_pricing: Dict[str, int],
    fixed_cost: int,
    tool: Any,
    cap: int,
    minimum: Any,
) -> None:
    """A cap below max(1, tool floor, grossed-up fixed share) is refused with 400.

    The reply names the minimum cap and carries no deposit challenge, since
    no deposit raises a signed cap.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param tools_to_pricing: the mech's tool floors.
    :param fixed_cost: ``fixed_cost_per_request`` in USD micro-units.
    :param tool: the tool the request names, or None for none.
    :param cap: the signed cap.
    :param minimum: the minimum cap the 400 names, or None when accepted.
    """
    params = handler_context.params
    params.tools_to_pricing = tools_to_pricing
    params.fixed_cost_per_request = fixed_cost
    params.payment_token_decimals = 6
    mh = _patched_handler_for_balance(handler_context, monkeypatch, 10**9)
    ipfs_data = _DEFAULT_IPFS_DATA if tool is None else _tool_ipfs_data(tool)

    resp = _post_cap(mh, http_dialogue, cap, request_id="9100", ipfs_data=ipfs_data)

    pending = handler_context.shared_state["pending_tasks"]
    if minimum is None:
        assert resp.status_code == HttpCode.OK_CODE.value
        assert len(pending) == 1
        return
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == "signed cap below the mech's minimum charge"
    assert payload["minimum_cap"] == minimum
    assert "depositInstructions" not in payload
    assert "required" not in payload
    assert "WWW-Authenticate" not in resp.headers
    assert pending == []
    assert handler_context.shared_state["in_memory_requests"] == {}


@pytest.mark.parametrize(
    "minimum_caps, tool, cap, minimum",
    [
        pytest.param({_PRICED_TOOL: 200}, _PRICED_TOOL, 199, 200, id="cap_minus_1"),
        pytest.param({_PRICED_TOOL: 200}, _PRICED_TOOL, 200, None, id="exact_cap"),
        pytest.param({_PRICED_TOOL: 200}, _UNPRICED_TOOL, 100, None, id="other_tool"),
        pytest.param({_PRICED_TOOL: 200}, None, 100, None, id="no_tool_named"),
        pytest.param({_PRICED_TOOL: 20}, _PRICED_TOOL, 99, 100, id="below_charge"),
        pytest.param({}, _PRICED_TOOL, 100, None, id="nothing_listed"),
    ],
)
def test_signed_cap_covers_the_tools_minimum_cap(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    minimum_caps: Dict[str, int],
    tool: Any,
    cap: int,
    minimum: Any,
) -> None:
    """A cap below the requested tool's listed minimum is refused with 400 and not queued.

    The minimum charge here is 100 (the grossed-up fixed share), above the
    tool floor, so each case isolates the listed minimum cap.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param minimum_caps: the mech's ``tools_to_minimum_cap``.
    :param tool: the tool the request names, or None for none.
    :param cap: the signed cap.
    :param minimum: the minimum cap the 400 names, or None when accepted.
    """
    params = handler_context.params
    params.tools_to_pricing = {_PRICED_TOOL: _TOOL_FLOOR}
    params.tools_to_minimum_cap = minimum_caps
    params.fixed_cost_per_request = _FIXED_COST_6_DECIMALS
    params.payment_token_decimals = 6
    mh = _patched_handler_for_balance(handler_context, monkeypatch, 10**9)
    ipfs_data = _DEFAULT_IPFS_DATA if tool is None else _tool_ipfs_data(tool)

    resp = _post_cap(mh, http_dialogue, cap, request_id="9150", ipfs_data=ipfs_data)

    pending = handler_context.shared_state["pending_tasks"]
    if minimum is None:
        assert resp.status_code == HttpCode.OK_CODE.value
        assert len(pending) == 1
        return
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    payload = json.loads(resp.body.decode("utf-8"))
    assert payload["reason"] == "signed cap below the mech's minimum charge"
    assert payload["minimum_cap"] == minimum
    assert "WWW-Authenticate" not in resp.headers
    assert pending == []


def test_zero_cap_is_refused_even_with_a_zero_balance(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A zero cap is refused with 400 and not queued, whatever the balance.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _patched_handler_for_balance(handler_context, monkeypatch, 0)
    resp = _post_cap(mh, http_dialogue, 0, request_id="9101")
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert "WWW-Authenticate" not in resp.headers
    assert handler_context.shared_state["pending_tasks"] == []


def test_explicit_nonce_signed_cap_covers_the_minimum_charge(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """The explicit-nonce path applies the same minimum to its signed cap.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    handler_context.params.fixed_cost_per_request = _FIXED_COST_6_DECIMALS
    handler_context.params.payment_token_decimals = 6
    mh = _explicit_path_handler(handler_context, monkeypatch)

    below = _make_explicit_eoa_scenario(delivery_rate=99, nonce=1)
    _post_with_mode(mh, http_dialogue, below, hmod.NONCE_MODE_EXPLICIT)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.BAD_REQUEST_CODE.value
    assert json.loads(resp.body.decode("utf-8"))["minimum_cap"] == 100

    exact = _make_explicit_eoa_scenario(delivery_rate=100, nonce=2)
    _post_with_mode(mh, http_dialogue, exact, hmod.NONCE_MODE_EXPLICIT)
    assert handler_context.outbox.sent[-1].status_code == HttpCode.OK_CODE.value
    assert len(handler_context.shared_state["pending_tasks"]) == 1


_RESERVATION_CAP = 100
_RESERVATION_SENDER = "0x00000000000000000000000000000000000000aa"


def _handler_with_balance(
    handler_context: Any, monkeypatch: Any, available: int, ledger: Any = None
) -> MechHttpHandler:
    """A stubbed-signature handler whose balance read returns ``available``.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param available: the balance every read returns.
    :param ledger: optional dict whose ``"balance"`` entry, when set, is read
        on every call instead of ``available``, so a test can deposit.
    :return: the configured handler.
    """
    mh = _patched_handler_for_balance(handler_context, monkeypatch, 0)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: {
            **_ok_balance_check(delivery_rate),
            hmod.ResponseKey.AVAILABLE_AMOUNT.value: (
                available if ledger is None else ledger["balance"]
            ),
        },
    )
    return mh


def test_balance_covers_the_caps_of_unsettled_requests(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """With balance for two caps, only two of several requests are accepted.

    The 402 names this request's cap as ``required`` and the balance left
    after the unsettled caps as ``currentBalance``.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    left_over = 30
    mh = _handler_with_balance(
        handler_context, monkeypatch, 2 * _RESERVATION_CAP + left_over
    )
    codes = [
        _post_cap(
            mh,
            http_dialogue,
            _RESERVATION_CAP,
            str(9200 + i),
            sender=_RESERVATION_SENDER,
        ).status_code
        for i in range(4)
    ]
    assert codes == [200, 200, 402, 402]
    payload = json.loads(handler_context.outbox.sent[-1].body.decode("utf-8"))
    assert payload["reason"] == hmod.INSUFFICIENT_BALANCE
    assert payload["required"] == str(_RESERVATION_CAP)
    assert payload["currentBalance"] == str(left_over)
    assert len(handler_context.shared_state["pending_tasks"]) == 2


def test_depositing_the_402_shortfall_gets_the_request_accepted(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """``required - currentBalance`` is exactly the deposit that clears the 402.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    ledger = {"balance": _RESERVATION_CAP + 30}
    mh = _handler_with_balance(handler_context, monkeypatch, 0, ledger=ledger)
    sender = _RESERVATION_SENDER
    assert (
        _post_cap(
            mh, http_dialogue, _RESERVATION_CAP, "9240", sender=sender
        ).status_code
        == 200
    )
    refused = _post_cap(mh, http_dialogue, _RESERVATION_CAP, "9241", sender=sender)
    assert refused.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    challenge = json.loads(refused.body.decode("utf-8"))
    shortfall = int(challenge["required"]) - int(challenge["currentBalance"])
    assert int(challenge["required"]) <= _RESERVATION_CAP

    ledger["balance"] += shortfall - 1
    short = _post_cap(mh, http_dialogue, _RESERVATION_CAP, "9241", sender=sender)
    assert short.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    ledger["balance"] += 1
    retried = _post_cap(mh, http_dialogue, _RESERVATION_CAP, "9241", sender=sender)
    assert retried.status_code == HttpCode.OK_CODE.value


_BALANCE_SPENT_ELSEWHERE = 60


def test_shortfall_stays_exact_when_the_balance_is_below_the_reserved_caps(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """``currentBalance`` goes negative rather than hiding part of the shortfall.

    The balance drops below the unsettled caps after acceptance (spent on
    another mech or on-chain). Depositing ``required - currentBalance`` clears
    the 402, and one unit less does not.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    ledger = {"balance": _RESERVATION_CAP}
    mh = _handler_with_balance(handler_context, monkeypatch, 0, ledger=ledger)
    sender = _RESERVATION_SENDER
    accepted = _post_cap(mh, http_dialogue, _RESERVATION_CAP, "9250", sender=sender)
    assert accepted.status_code == HttpCode.OK_CODE.value
    ledger["balance"] -= _BALANCE_SPENT_ELSEWHERE

    refused = _post_cap(mh, http_dialogue, _RESERVATION_CAP, "9251", sender=sender)
    assert refused.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    challenge = json.loads(refused.body.decode("utf-8"))
    assert int(challenge["currentBalance"]) == -_BALANCE_SPENT_ELSEWHERE
    shortfall = int(challenge["required"]) - int(challenge["currentBalance"])
    assert shortfall == _RESERVATION_CAP + _BALANCE_SPENT_ELSEWHERE

    ledger["balance"] += shortfall - 1
    short = _post_cap(mh, http_dialogue, _RESERVATION_CAP, "9251", sender=sender)
    assert short.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    ledger["balance"] += 1
    retried = _post_cap(mh, http_dialogue, _RESERVATION_CAP, "9251", sender=sender)
    assert retried.status_code == HttpCode.OK_CODE.value


def test_unsettled_caps_are_counted_per_sender(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """One sender's unsettled requests do not reduce another sender's balance.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _handler_with_balance(handler_context, monkeypatch, _RESERVATION_CAP)
    first = _post_cap(
        mh, http_dialogue, _RESERVATION_CAP, "9210", sender=_RESERVATION_SENDER
    )
    other = _post_cap(mh, http_dialogue, _RESERVATION_CAP, "9211")
    assert [first.status_code, other.status_code] == [200, 200]


def test_reservation_lasts_until_settlement(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A done but unsettled request still holds its cap; settling it frees the cap.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    ss = handler_context.shared_state
    mh = _handler_with_balance(handler_context, monkeypatch, _RESERVATION_CAP)
    assert (
        _post_cap(
            mh, http_dialogue, _RESERVATION_CAP, "9220", sender=_RESERVATION_SENDER
        )
    ).status_code == 200

    # The executor finishes it: out of the in-memory buffer, into done tasks.
    ss["pending_tasks"].clear()
    ss["in_memory_requests"].pop("9220")
    ss[hmod.DONE_TASKS].append({"request_id": 9220, "is_offchain": True})
    held = _post_cap(
        mh, http_dialogue, _RESERVATION_CAP, "9221", sender=_RESERVATION_SENDER
    )
    assert held.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value

    # Settlement prunes it from done tasks.
    ss[hmod.DONE_TASKS] = []
    freed = _post_cap(
        mh, http_dialogue, _RESERVATION_CAP, "9222", sender=_RESERVATION_SENDER
    )
    assert freed.status_code == HttpCode.OK_CODE.value
    assert ss[hmod.RESERVED_CAPS_BY_SENDER] == {
        _RESERVATION_SENDER: {"9222": _RESERVATION_CAP}
    }


def test_confirmed_settlement_frees_the_cap_before_done_task_cleanup(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Once settlement is confirmed, the next request covered by the balance is accepted.

    The settled request is still in done tasks (it is pruned next period), but
    it no longer holds its cap. Releasing an unrelated id frees nothing.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    ss = handler_context.shared_state
    mh = _handler_with_balance(handler_context, monkeypatch, _RESERVATION_CAP)
    assert (
        _post_cap(
            mh, http_dialogue, _RESERVATION_CAP, "9230", sender=_RESERVATION_SENDER
        )
    ).status_code == 200
    ss["pending_tasks"].clear()
    ss["in_memory_requests"].pop("9230")
    ss[hmod.DONE_TASKS].append({"request_id": 9230, "is_offchain": True})

    release_signed_caps(ss, ["9999"])
    held = _post_cap(
        mh, http_dialogue, _RESERVATION_CAP, "9231", sender=_RESERVATION_SENDER
    )
    assert held.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value

    release_signed_caps(ss, ["9230"])
    accepted = _post_cap(
        mh, http_dialogue, _RESERVATION_CAP, "9232", sender=_RESERVATION_SENDER
    )
    assert accepted.status_code == HttpCode.OK_CODE.value
    assert ss[hmod.DONE_TASKS] == [{"request_id": 9230, "is_offchain": True}]
    assert ss[hmod.RESERVED_CAPS_BY_SENDER] == {
        _RESERVATION_SENDER: {"9232": _RESERVATION_CAP}
    }


@pytest.mark.parametrize(
    "request_ids, expected",
    [
        pytest.param(["1", "3"], {"0xa": {"2": 20}}, id="drops_settled_across_senders"),
        pytest.param(["1", "2"], {"0xb": {"3": 30}}, id="drops_emptied_sender"),
        pytest.param(
            ["7"],
            {"0xa": {"1": 10, "2": 20}, "0xb": {"3": 30}},
            id="unknown_id_is_a_no_op",
        ),
        pytest.param(
            [],
            {"0xa": {"1": 10, "2": 20}, "0xb": {"3": 30}},
            id="empty_list",
        ),
    ],
)
def test_release_signed_caps(request_ids: List[str], expected: Dict[str, Any]) -> None:
    """Only the given ids leave the reservation; a sender with none left is removed.

    :param request_ids: the ids whose settlement is confirmed.
    :param expected: the reservation left afterwards.
    """
    shared_state: Dict[str, Any] = {}
    for sender, request_id, cap in (
        ("0xA", "1", 10),
        ("0xA", "2", 20),
        ("0xB", "3", 30),
    ):
        hmod.reserve_signed_cap(shared_state, sender, request_id, cap)

    release_signed_caps(shared_state, request_ids)

    assert shared_state[hmod.RESERVED_CAPS_BY_SENDER] == expected


def test_release_signed_caps_without_a_reservation_is_a_no_op() -> None:
    """A shared state that never reserved anything is left untouched."""
    shared_state: Dict[str, Any] = {}
    release_signed_caps(shared_state, ["1"])
    assert shared_state == {}


def test_reservation_counts_sequential_and_explicit_requests(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Sequential and explicit-nonce requests from one sender share the reservation.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _explicit_path_handler(handler_context, monkeypatch)
    cap = 123
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: {
            **_ok_balance_check(delivery_rate),
            hmod.ResponseKey.AVAILABLE_AMOUNT.value: 2 * cap,
        },
    )
    _post_with_mode(
        mh,
        http_dialogue,
        _make_eoa_scenario(delivery_rate=cap, nonce=0),
        hmod.NONCE_MODE_SEQUENTIAL,
    )
    _post_with_mode(
        mh,
        http_dialogue,
        _make_explicit_eoa_scenario(delivery_rate=cap, nonce=7),
        hmod.NONCE_MODE_EXPLICIT,
    )
    accepted = [r.status_code for r in handler_context.outbox.sent]
    assert accepted == [200, 200]

    _post_with_mode(
        mh,
        http_dialogue,
        _make_explicit_eoa_scenario(delivery_rate=cap, nonce=8),
        hmod.NONCE_MODE_EXPLICIT,
    )
    refused = handler_context.outbox.sent[-1]
    assert refused.status_code == HttpCode.PAYMENT_REQUIRED_CODE.value
    challenge = json.loads(refused.body.decode("utf-8"))
    assert challenge["required"] == str(cap)
    assert challenge["currentBalance"] == "0"


def test_unsettled_signed_caps_drops_requests_no_longer_held() -> None:
    """Entries whose request is neither in memory nor done are dropped on read."""
    shared_state: Dict[str, Any] = {
        hmod.IN_MEMORY_REQUESTS: {"1": "{}"},
        hmod.DONE_TASKS: [{"request_id": 2}],
    }
    for request_id, cap in (("1", 10), ("2", 20), ("3", 40)):
        hmod.reserve_signed_cap(shared_state, "0xAbC", request_id, cap)

    assert hmod.unsettled_signed_caps(shared_state, "0xabc") == 30
    assert shared_state[hmod.RESERVED_CAPS_BY_SENDER] == {"0xabc": {"1": 10, "2": 20}}
    shared_state[hmod.IN_MEMORY_REQUESTS] = {}
    shared_state[hmod.DONE_TASKS] = []
    assert hmod.unsettled_signed_caps(shared_state, "0xABC") == 0
    assert shared_state[hmod.RESERVED_CAPS_BY_SENDER] == {}


@pytest.mark.parametrize(
    "ipfs_data, expected",
    [
        pytest.param('{"tool": "t"}', "t", id="named"),
        pytest.param('{"prompt": "q"}', None, id="absent"),
        pytest.param('{"tool": 5}', None, id="not_a_string"),
        pytest.param("[1, 2]", None, id="not_an_object"),
        pytest.param("not json", None, id="malformed"),
        pytest.param("", None, id="empty"),
    ],
)
def test_requested_tool(ipfs_data: str, expected: Any) -> None:
    """The tool is read from the metadata only when it is a string field.

    :param ipfs_data: the request metadata.
    :param expected: the tool name expected back.
    """
    assert hmod.requested_tool(ipfs_data) == expected


def _post_eoa_signed(mh: MechHttpHandler, http_dialogue: Any, nonce: int = 0) -> None:
    """Post a sequential request signed by the test EOA key.

    :param mh: the handler under test.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param nonce: the wire nonce.
    """
    _post_with_mode(
        mh, http_dialogue, _make_eoa_scenario(nonce=nonce), hmod.NONCE_MODE_SEQUENTIAL
    )


def _sig_handler(handler_context: Any, monkeypatch: Any) -> MechHttpHandler:
    """A handler running the real signature check with chain reads stubbed.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :return: the configured handler.
    """
    mh = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    monkeypatch.setattr(
        mh,
        "_check_offchain_requester_balance",
        lambda sender, delivery_rate: _ok_balance_check(delivery_rate, 10),
    )
    return mh


def _record_eip1271(monkeypatch: Any, verdict: Any) -> List[str]:
    """Make ``isValidSignature`` return ``verdict``; return the contracts asked.

    :param monkeypatch: the pytest ``monkeypatch`` fixture.
    :param verdict: the verdict every call returns.
    :return: a list that records each contract address queried.
    """
    calls: List[str] = []

    def _check(**kwargs: Any) -> Any:
        calls.append(kwargs["contract_address"])
        return verdict

    monkeypatch.setattr(hmod, "check_eip1271_signature", _check)
    return calls


def test_sender_without_code_is_verified_by_ecrecover(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """An account with no code is accepted on ecrecover and never asked for EIP-1271.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _sig_handler(handler_context, monkeypatch)
    reads = _install_sender_code(monkeypatch, b"")
    calls = _record_eip1271(monkeypatch, _Eip1271Verdict.VALID)
    _post_eoa_signed(mh, http_dialogue)
    assert handler_context.outbox.sent[-1].status_code == HttpCode.OK_CODE.value
    assert reads == [_make_eoa_scenario()["sender"]]
    assert calls == []


def test_sender_without_code_and_wrong_signer_is_refused_without_eip1271(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """A codeless sender whose signature recovers to someone else gets 401.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _sig_handler(handler_context, monkeypatch)
    calls = _record_eip1271(monkeypatch, _Eip1271Verdict.VALID)
    scenario = _make_safe_eip1271_scenario(nonce=0)
    _post_with_mode(mh, http_dialogue, scenario, hmod.NONCE_MODE_SEQUENTIAL)
    assert (
        handler_context.outbox.sent[-1].status_code == HttpCode.UNAUTHORIZED_CODE.value
    )
    assert calls == []


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(_CONTRACT_CODE, id="contract"),
        pytest.param(_DELEGATED_EOA_CODE, id="eip7702_delegated"),
    ],
)
def test_sender_with_code_is_verified_by_eip1271_only(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, code: bytes
) -> None:
    """A sender with code is judged by isValidSignature, even when ecrecover matches.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param code: the code the sender carries.
    """
    mh = _sig_handler(handler_context, monkeypatch)
    _install_sender_code(monkeypatch, code)
    calls = _record_eip1271(monkeypatch, _Eip1271Verdict.DECLINED)
    _post_eoa_signed(mh, http_dialogue)
    assert (
        handler_context.outbox.sent[-1].status_code == HttpCode.UNAUTHORIZED_CODE.value
    )
    assert calls == [_make_eoa_scenario()["sender"]]
    assert handler_context.shared_state["pending_tasks"] == []

    _record_eip1271(monkeypatch, _Eip1271Verdict.VALID)
    _post_eoa_signed(mh, http_dialogue)
    assert handler_context.outbox.sent[-1].status_code == HttpCode.OK_CODE.value


def _eip1271_call_outcome(monkeypatch: Any, outcome: Any) -> None:
    """Run the real ``isValidSignature`` check against a call that returns or raises ``outcome``.

    Only the ledger boundary is replaced, so the verdict comes from the real
    classification in ``check_eip1271_signature``.

    :param monkeypatch: the pytest ``monkeypatch`` fixture.
    :param outcome: the value the contract call returns, or the exception it raises.
    """
    real_check = hmod.check_eip1271_signature
    fake_ledger = _make_eip1271_ledger_api("isValidSignature", outcome)

    def _check(**kwargs: Any) -> Any:
        return real_check(**{**kwargs, "ledger_api": fake_ledger})

    monkeypatch.setattr(hmod, "check_eip1271_signature", _check)


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(_CONTRACT_CODE, id="contract"),
        pytest.param(_DELEGATED_EOA_CODE, id="eip7702_delegated"),
    ],
)
def test_sender_whose_code_has_no_isvalidsignature_is_declined_with_401(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, code: bytes
) -> None:
    """Empty return data from a sender with code is a final 401, not a retryable 503.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param code: the code the sender carries.
    """
    mh = _sig_handler(handler_context, monkeypatch)
    _install_sender_code(monkeypatch, code)
    _eip1271_call_outcome(
        monkeypatch,
        _Web3BadFunctionCallOutput(
            "Could not decode contract function call to isValidSignature "
            "with return data: b'', output_types: ['bytes4']"
        ),
    )
    _post_eoa_signed(mh, http_dialogue)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.UNAUTHORIZED_CODE.value
    assert json.loads(resp.body.decode("utf-8"))["reason"] == (
        "signature verification failed"
    )
    assert handler_context.shared_state["pending_tasks"] == []


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(_Web3RPCError("rpc"), id="rpc_error"),
        pytest.param(_requests_for_sigverify.ConnectionError("reset"), id="transport"),
    ],
)
def test_isvalidsignature_rpc_failure_for_sender_with_code_replies_503(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any, error: Exception
) -> None:
    """An RPC or transport failure on ``isValidSignature`` stays a retryable 503.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param error: the exception the contract call raises.
    """
    mh = _sig_handler(handler_context, monkeypatch)
    _install_sender_code(monkeypatch, _CONTRACT_CODE)
    _eip1271_call_outcome(monkeypatch, error)
    _post_eoa_signed(mh, http_dialogue)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert json.loads(resp.body.decode("utf-8"))["reason"] == hmod.EIP1271_CALL_FAILED
    assert handler_context.shared_state["pending_tasks"] == []


def test_sender_code_read_is_cached_until_the_ttl(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """Repeat requests within the TTL reuse the code read; after it, the code is read again.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _sig_handler(handler_context, monkeypatch)
    reads = _install_sender_code(monkeypatch, b"")
    clock = [1000.0]
    monkeypatch.setattr(hmod.time, "monotonic", lambda: clock[0])

    _post_eoa_signed(mh, http_dialogue, nonce=0)
    clock[0] += hmod._SENDER_CODE_CACHE_TTL_SECONDS - 1
    _post_eoa_signed(mh, http_dialogue, nonce=1)
    assert len(reads) == 1
    clock[0] += 2
    _post_eoa_signed(mh, http_dialogue, nonce=2)
    assert len(reads) == 2
    assert [r.status_code for r in handler_context.outbox.sent] == [200, 200, 200]


def test_sender_code_cache_evicts_the_oldest_entry_at_capacity(
    handler_context: Any, monkeypatch: Any
) -> None:
    """The code cache never grows past its cap.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _sig_handler(handler_context, monkeypatch)
    _install_sender_code(monkeypatch, b"")
    monkeypatch.setattr(hmod, "_SENDER_CODE_CACHE_MAX_ENTRIES", 2)
    for sender in ("0xA", "0xB", "0xC"):
        assert mh._sender_has_code(MagicMock(), sender, "1") == (False, None)
    assert list(mh._sender_code_cache) == ["0xB", "0xC"]


@pytest.mark.parametrize(
    "error, reason",
    [
        pytest.param(_cf.TimeoutError(), hmod.CODE_READ_FAILED, id="timeout"),
        pytest.param(
            RuntimeError(hmod.RPC_QUEUE_SATURATED),
            hmod.RPC_QUEUE_SATURATED,
            id="saturated",
        ),
        pytest.param(
            _requests_for_sigverify.ConnectionError("reset"),
            hmod.CODE_READ_FAILED,
            id="transport",
        ),
        pytest.param(_Web3RPCError("rpc"), hmod.CODE_READ_FAILED, id="rpc_error"),
        pytest.param(ValueError("decode"), hmod.CODE_READ_UNRECOVERABLE, id="other"),
    ],
)
def test_sender_code_read_failure_replies_503_and_is_not_cached(
    handler_context: Any,
    http_dialogue: Any,
    monkeypatch: Any,
    error: Exception,
    reason: str,
) -> None:
    """A failed code read is an infra 503, like a failed nonce read, and is retried next time.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param error: the exception the read raises.
    :param reason: the rejection reason expected.
    """
    mh = _sig_handler(handler_context, monkeypatch)
    calls = _record_eip1271(monkeypatch, _Eip1271Verdict.VALID)

    def _fail(*_args: Any, **_kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(mh, "_run_with_wall_clock_deadline", _fail)
    _post_eoa_signed(mh, http_dialogue)
    resp = handler_context.outbox.sent[-1]
    assert resp.status_code == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    assert json.loads(resp.body.decode("utf-8"))["reason"] == reason
    assert calls == []
    assert mh._sender_code_cache == {}
    assert handler_context.shared_state["pending_tasks"] == []


# ---------------------------------------------------------------------------
# Boot-time check: every marketplace mech is bound to the configured marketplace
# ---------------------------------------------------------------------------

_OTHER_MARKETPLACE = "0x1111111111111111111111111111111111111111"
_SECOND_MECH = "0xbEEFbEEFbEEFbEEFbEEFbEEFbEEFbEEFbEEFbEEF"


def _checksum_ledger() -> MagicMock:
    """A ledger API stub whose only used member is the real checksum helper."""
    from web3 import Web3  # pylint: disable=import-outside-toplevel

    ledger = MagicMock()
    ledger.api.to_checksum_address = Web3.to_checksum_address
    return ledger


def _bound_handler(
    handler_context: Any, monkeypatch: Any, bound: Dict[str, Any]
) -> MechHttpHandler:
    """A handler with loaded constants whose mechs report the given marketplaces.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param bound: mech address (lowercase) -> its ``mechMarketplace()``, or
        an exception instance the read raises.
    :return: the handler.
    """
    mh: MechHttpHandler = MechHttpHandler(name="http", skill_context=handler_context)
    monkeypatch.setattr(mh, "start_prometheus_server", MagicMock())
    mh.setup()
    _seed_verification_constants(mh, handler_context.params, monkeypatch)
    for mech in bound:
        handler_context.params.mech_to_config[mech] = SimpleNamespace(
            is_marketplace_mech=True, use_dynamic_pricing=False
        )

    def _read(_ledger: Any, mech: str) -> Dict[str, str]:
        value = bound[mech]
        if isinstance(value, Exception):
            raise value
        return {"mech_marketplace": value}

    monkeypatch.setattr(hmod.OlasMechContract, "get_mech_marketplace", _read)
    return mh


@pytest.mark.parametrize(
    "configured",
    [_SIGVERIFY_MARKETPLACE, _SIGVERIFY_MARKETPLACE.lower()],
)
def test_mech_binding_check_passes_when_every_mech_uses_the_configured_marketplace(
    handler_context: Any, monkeypatch: Any, configured: str
) -> None:
    """Matching marketplaces keep the constants; the comparison ignores address case.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param configured: the configured marketplace address spelling.
    """
    mh = _bound_handler(
        handler_context,
        monkeypatch,
        {
            _SIGVERIFY_MECH.lower(): _SIGVERIFY_MARKETPLACE,
            _SECOND_MECH.lower(): _SIGVERIFY_MARKETPLACE,
        },
    )
    handler_context.params.mech_marketplace_address = configured
    assert mh._selfcheck_mechs_bound_to_marketplace(_checksum_ledger()) is True
    assert mh._domain_separator == _SIGVERIFY_DOMAIN_SEPARATOR
    assert mh._payment_type == _SIGVERIFY_PAYMENT_TYPE


@pytest.mark.parametrize(
    "second_mech_reads",
    [
        _OTHER_MARKETPLACE,
        _Web3BadFunctionCallOutput("empty return"),
        _Web3ContractLogicError("execution reverted"),
        "0xnot-an-address",
    ],
)
def test_mech_binding_check_disables_offchain_accepts_on_a_mismatch_or_incompatible_mech(
    handler_context: Any, monkeypatch: Any, second_mech_reads: Any
) -> None:
    """One mech bound elsewhere, reverting or with an undecodable return clears the constants.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param second_mech_reads: what the second mech's ``mechMarketplace()`` read returns or raises.
    """
    mh = _bound_handler(
        handler_context,
        monkeypatch,
        {
            _SIGVERIFY_MECH.lower(): _SIGVERIFY_MARKETPLACE,
            _SECOND_MECH.lower(): second_mech_reads,
        },
    )
    assert mh._selfcheck_mechs_bound_to_marketplace(_checksum_ledger()) is False
    assert mh._domain_separator is None
    assert mh._payment_type is None


@pytest.mark.parametrize(
    "transport_error",
    [TimeoutError(), _Web3RPCError("rpc down"), requests.ConnectionError("refused")],
)
def test_mech_binding_check_keeps_offchain_accepts_on_a_transport_error(
    handler_context: Any, monkeypatch: Any, transport_error: Exception
) -> None:
    """A transport failure warns and keeps the constants; the other mechs are still checked.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param transport_error: the error the first mech's read raises.
    """
    mh = _bound_handler(
        handler_context,
        monkeypatch,
        {
            _SIGVERIFY_MECH.lower(): transport_error,
            _SECOND_MECH.lower(): _SIGVERIFY_MARKETPLACE,
        },
    )
    warnings: List[Any] = []
    handler_context.logger.warning = lambda *args, **_kw: warnings.append(args)
    assert mh._selfcheck_mechs_bound_to_marketplace(_checksum_ledger()) is True
    assert [w[1] for w in warnings] == [_SIGVERIFY_MECH.lower()]
    assert mh._domain_separator == _SIGVERIFY_DOMAIN_SEPARATOR
    assert mh._payment_type == _SIGVERIFY_PAYMENT_TYPE


def test_mech_binding_check_still_disables_a_later_mismatch_after_a_transport_error(
    handler_context: Any, monkeypatch: Any
) -> None:
    """A transport failure on one mech does not hide a mismatch on the next.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _bound_handler(
        handler_context,
        monkeypatch,
        {
            _SIGVERIFY_MECH.lower(): TimeoutError(),
            _SECOND_MECH.lower(): _OTHER_MARKETPLACE,
        },
    )
    assert mh._selfcheck_mechs_bound_to_marketplace(_checksum_ledger()) is False
    assert mh._domain_separator is None


def test_mech_bound_elsewhere_refuses_offchain_requests_and_skips_later_checks(
    handler_context: Any, http_dialogue: Any, monkeypatch: Any
) -> None:
    """At boot a mismatch stops the derivation checks and later accepts get 503.

    :param handler_context: pytest fixture, mech HTTP handler test context.
    :param http_dialogue: pytest fixture, HTTP dialogue stub.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    """
    mh = _bound_handler(
        handler_context, monkeypatch, {_SIGVERIFY_MECH.lower(): _OTHER_MARKETPLACE}
    )
    views: List[str] = []

    def _view(name: str) -> Any:
        def _record(**_kw: Any) -> bytes:
            views.append(name)
            return b"\x00" * 32

        return _record

    monkeypatch.setattr(
        mh,
        "_get_ledger_settings",
        lambda: {"status": "ok", "rpc_address": "http://rpc", "chain_id": 137},
    )
    monkeypatch.setattr(mh, "_get_ledger_api", lambda *_a: _checksum_ledger())
    monkeypatch.setattr(
        hmod,
        "get_marketplace_domain_separator",
        lambda **_kw: _SIGVERIFY_DOMAIN_SEPARATOR,
    )
    monkeypatch.setattr(
        hmod.OlasMechContract,
        "get_mech_type",
        lambda *_a: {"mech_type": _SIGVERIFY_PAYMENT_TYPE},
    )
    monkeypatch.setattr(
        hmod,
        "get_marketplace_request_id_view",
        _view("sequential"),
    )
    monkeypatch.setattr(
        hmod,
        "get_marketplace_explicit_domain_separator",
        _view("explicit"),
    )
    mh._initialise_offchain_verification_constants()

    assert views == []
    assert mh._domain_separator is None
    assert mh._explicit_nonce_ready is False
    scenario = _make_eoa_scenario()
    http_msg: Any = make_http_msg(
        _sig_body(
            request_id=scenario["request_id"],
            delivery_rate=scenario["delivery_rate"],
            nonce=scenario["nonce"],
            sender=scenario["sender"],
            signature_hex=scenario["signature_hex"],
            ipfs_hash=scenario["ipfs_hash"],
        )
    )
    mh._handle_signed_requests(http_msg, http_dialogue)
    assert (
        handler_context.outbox.sent[-1].status_code
        == HttpCode.SERVICE_UNAVAILABLE_CODE.value
    )


# ---------------------------------------------------------------------------
# Marketplace read: scan bookmark and in-flight flag ownership
# ---------------------------------------------------------------------------

MARKETPLACE = "marketplace"
BOOKMARK_BLOCK = 1_000_000
SCANNED_HEAD = 1_500_000


def _read_body(
    reqs: Any = None,
    last_scanned_block: Any = None,
    timed_out: Any = None,
    wait_for_timeout: Any = None,
) -> Dict[str, Any]:
    """Build a ``get_marketplace_undelivered_reqs`` response body.

    :param reqs: the requests the scan found, if any.
    :param last_scanned_block: the head the scan reached; omitted from the
        body entirely when ``None``, which is the shape an older contract
        returns.
    :param timed_out: the timed-out requests echoed back by the scan.
    :param wait_for_timeout: the wait-for-timeout entries the contract
        echoes back, carrying the block they were first seen at.
    :return: the body dict.
    """
    body: Dict[str, Any] = {
        "data": list(reqs or []),
        "wait_for_timeout_tasks": list(wait_for_timeout or []),
        "timed_out_requests": list(timed_out or []),
    }
    if last_scanned_block is not None:
        body["last_scanned_block"] = last_scanned_block
    return body


def _state_msg(body: Dict[str, Any]) -> SimpleNamespace:
    """Wrap a body in a contract-API STATE reply.

    :param body: the contract response body.
    :return: the reply message stub.
    """
    return SimpleNamespace(
        performative=ContractApiMessage.Performative.STATE,
        state=SimpleNamespace(body=body),
    )


def _marketplace_req(block_number: int) -> Dict[str, Any]:
    """Build a single marketplace request entry at a given block.

    :param block_number: the block the request was emitted in.
    :return: the request dict.
    """
    return {
        "tx_hash": "0xfeed",
        "block_number": block_number,
        "priorityMech": "0xSomeOtherMech",
        "requester": "0xR",
        "numRequests": 1,
        "requestIds": [b"\x09" * 32],
        "requestDatas": [b"\x0a" * 32],
        "status": 0,
        "request_delivery_rate": 1,
    }


def _contract_handler(ctx: SimpleNamespace) -> ContractHandler:
    """Build a set-up ContractHandler on a stub context.

    :param ctx: the stub skill context.
    :return: the handler.
    """
    ch = ContractHandler(name="contract", skill_context=ctx)
    ch.setup()
    return ch


def test_read_without_requests_advances_bookmark_to_the_scanned_head_less_margin(
    handler_context: SimpleNamespace,
) -> None:
    """A scan that found nothing moves the bookmark up to the margin below its head."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body(last_scanned_block=SCANNED_HEAD)))

    assert (
        params.req_params.from_block[MARKETPLACE]
        == SCANNED_HEAD - hmod.SCAN_HEAD_LAG_BLOCKS
    )


def test_read_with_requests_advances_bookmark_past_the_highest_request_block(
    handler_context: SimpleNamespace,
) -> None:
    """A request mined past the scanned head carries the bookmark past itself."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True

    ch = _contract_handler(handler_context)
    reqs = [
        _marketplace_req(SCANNED_HEAD + 10),
        _marketplace_req(SCANNED_HEAD + 12),
    ]
    ch.handle(_state_msg(_read_body(reqs=reqs, last_scanned_block=SCANNED_HEAD)))

    assert params.req_params.from_block[MARKETPLACE] == SCANNED_HEAD + 13


def test_read_without_a_scanned_head_leaves_the_bookmark_untouched(
    handler_context: SimpleNamespace,
) -> None:
    """An older contract body carries no head, so an empty scan cannot advance."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK

    ch = _contract_handler(handler_context)
    ch._handle_get_undelivered_reqs(_read_body())

    assert params.req_params.from_block[MARKETPLACE] == BOOKMARK_BLOCK


@pytest.mark.parametrize(
    "last_scanned_block, reqs_at, paired_head",
    [
        (BOOKMARK_BLOCK - 2, None, None),
        (BOOKMARK_BLOCK - 2, BOOKMARK_BLOCK - 500, None),
        (None, BOOKMARK_BLOCK - 500, None),
        (None, None, BOOKMARK_BLOCK - 2),
        (None, None, 0),
        (BOOKMARK_BLOCK - 2, BOOKMARK_BLOCK - 500, BOOKMARK_BLOCK - 3),
    ],
)
def test_bookmark_never_moves_backwards(
    handler_context: SimpleNamespace,
    last_scanned_block: Any,
    reqs_at: Any,
    paired_head: Any,
) -> None:
    """Neither a stale head nor an echoed older request pulls the bookmark back.

    :param handler_context: the stub skill context.
    :param last_scanned_block: the head reported by the reply, if any.
    :param reqs_at: the block of the single request in the reply, if any.
    :param paired_head: the head read before the scan went out, if any.
    """
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = paired_head

    ch = _contract_handler(handler_context)
    reqs = [_marketplace_req(reqs_at)] if reqs_at is not None else None
    ch._handle_get_undelivered_reqs(
        _read_body(reqs=reqs, last_scanned_block=last_scanned_block)
    )

    assert params.req_params.from_block[MARKETPLACE] == BOOKMARK_BLOCK


def test_last_successful_read_reports_the_advanced_bookmark(
    handler_context: SimpleNamespace,
) -> None:
    """The readiness probe sees the bookmark the read left behind, not the one it started from."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body(last_scanned_block=SCANNED_HEAD)))

    block_number, _ = handler_context.shared_state[hmod.LAST_SUCCESSFUL_READ]
    assert block_number == SCANNED_HEAD - hmod.SCAN_HEAD_LAG_BLOCKS


def test_read_reply_releases_only_the_read_flag_while_a_task_executes(
    handler_context: SimpleNamespace,
) -> None:
    """A read reply leaves the executor's flag alone."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True
    params.in_flight_req = True

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body(last_scanned_block=SCANNED_HEAD)))

    assert params.in_flight_read_req is False
    assert params.in_flight_req is True
    assert handler_context.shared_state[hmod.INFLIGHT_READ_TS] is None


def test_read_error_reply_releases_only_the_read_flag_while_a_task_executes(
    handler_context: SimpleNamespace,
) -> None:
    """A failed read releases its own flag and leaves the executor's alone."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.in_flight_read_req = True
    params.in_flight_req = True
    handler_context.shared_state[hmod.INFLIGHT_READ_TS] = 1000.0

    ch = _contract_handler(handler_context)
    ch.handle(SimpleNamespace(performative=ContractApiMessage.Performative.GET_STATE))

    assert params.in_flight_read_req is False
    assert params.in_flight_req is True
    assert handler_context.shared_state[hmod.INFLIGHT_READ_TS] is None
    assert handler_context.shared_state[hmod.WAS_LAST_READ_SUCCESSFUL] is False


@pytest.mark.parametrize(
    "msg_factory",
    [
        lambda: _state_msg({"request_ids": []}),
        lambda: SimpleNamespace(performative=ContractApiMessage.Performative.GET_STATE),
    ],
)
def test_non_read_reply_releases_the_executor_flag(
    handler_context: SimpleNamespace,
    msg_factory: Any,
) -> None:
    """With no read outstanding, a contract reply still releases ``in_flight_req``.

    :param handler_context: the stub skill context.
    :param msg_factory: builds the reply under test (a status check and a
        failed call).
    """
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.in_flight_read_req = False
    params.in_flight_req = True

    ch = _contract_handler(handler_context)
    ch.handle(msg_factory())

    assert params.in_flight_req is False


# ---------------------------------------------------------------------------
# Marketplace read: the head paired with each scan
# ---------------------------------------------------------------------------


def test_empty_read_advances_bookmark_to_the_paired_head_less_margin(
    handler_context: SimpleNamespace,
) -> None:
    """A scan that found nothing advances to the margin below the head it was paired with."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = SCANNED_HEAD

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body()))

    assert (
        params.req_params.from_block[MARKETPLACE]
        == SCANNED_HEAD - hmod.SCAN_HEAD_LAG_BLOCKS
    )


def test_empty_read_without_a_paired_head_leaves_the_bookmark_untouched(
    handler_context: SimpleNamespace,
) -> None:
    """With no head to advance to, an empty scan leaves the bookmark where it was."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body()))

    assert params.req_params.from_block[MARKETPLACE] == BOOKMARK_BLOCK


def test_scanned_head_in_the_body_wins_over_the_paired_head(
    handler_context: SimpleNamespace,
) -> None:
    """A contract that reports its own scanned head is believed over the paired one."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = SCANNED_HEAD

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body(last_scanned_block=SCANNED_HEAD + 5_000)))

    assert (
        params.req_params.from_block[MARKETPLACE]
        == SCANNED_HEAD + 5_000 - hmod.SCAN_HEAD_LAG_BLOCKS
    )


def test_request_beyond_the_paired_head_wins_over_it(
    handler_context: SimpleNamespace,
) -> None:
    """A request mined while the scan ran carries the bookmark past the paired head."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = SCANNED_HEAD

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body(reqs=[_marketplace_req(SCANNED_HEAD + 12)])))

    assert params.req_params.from_block[MARKETPLACE] == SCANNED_HEAD + 13


def test_echoed_wait_for_timeout_task_does_not_hold_the_bookmark_back(
    handler_context: SimpleNamespace,
) -> None:
    """An entry echoed back from an old block cannot stop the bookmark reaching the head."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = SCANNED_HEAD

    ch = _contract_handler(handler_context)
    ch.handle(
        _state_msg(_read_body(wait_for_timeout=[_marketplace_req(BOOKMARK_BLOCK - 10)]))
    )

    assert (
        params.req_params.from_block[MARKETPLACE]
        == SCANNED_HEAD - hmod.SCAN_HEAD_LAG_BLOCKS
    )


@pytest.mark.parametrize(
    "msg_factory",
    [
        lambda: _state_msg(_read_body()),
        lambda: SimpleNamespace(performative=ContractApiMessage.Performative.GET_STATE),
    ],
)
def test_read_reply_drops_the_paired_head(
    handler_context: SimpleNamespace,
    msg_factory: Any,
) -> None:
    """The head is consumed by the scan it was paired with, so the next scan reads its own.

    :param handler_context: the stub skill context.
    :param msg_factory: builds the reply under test (a scan that found
        nothing and a failed scan).
    """
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = SCANNED_HEAD

    ch = _contract_handler(handler_context)
    ch.handle(msg_factory())

    assert handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] is None


def test_scan_head_reply_records_the_head_and_leaves_the_bookmark_alone(
    handler_context: SimpleNamespace,
) -> None:
    """The scan-head read records a head; only the scan's own reply moves the bookmark."""
    params: Any = handler_context.params
    params.req_type = hmod.RequestType.SCAN_HEAD.value
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.from_block_range = 36_000
    params.in_flight_read_req = True
    params.in_flight_req = True

    lh = LedgerHandler(name="ledger", skill_context=handler_context)
    lh.setup()
    lh.handle(
        SimpleNamespace(
            performative=LedgerApiMessage.Performative.STATE,
            state=SimpleNamespace(body={"number": SCANNED_HEAD}),
        )
    )

    assert handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] == SCANNED_HEAD
    assert params.req_params.from_block[MARKETPLACE] == BOOKMARK_BLOCK
    assert params.req_params.from_block.get(hmod.RequestType.SCAN_HEAD.value) is None
    assert params.in_flight_read_req is False
    assert params.in_flight_req is True


def test_scan_head_error_reply_releases_only_the_read_flag(
    handler_context: SimpleNamespace,
) -> None:
    """A failed scan-head read frees its own leg and records no head."""
    params: Any = handler_context.params
    params.req_type = hmod.RequestType.SCAN_HEAD.value
    params.in_flight_read_req = True
    params.in_flight_req = True

    lh = LedgerHandler(name="ledger", skill_context=handler_context)
    lh.setup()
    lh.handle(SimpleNamespace(performative=LedgerApiMessage.Performative.GET_STATE))

    assert handler_context.shared_state.get(hmod.MARKETPLACE_SCAN_HEAD) is None
    assert params.in_flight_read_req is False
    assert params.in_flight_req is True
    # the scan never went out, so the cadence has to be stamped here or the
    # next tick re-requests the head straight away
    assert params.req_params.last_polling[MARKETPLACE] == pytest.approx(
        time.time(), abs=5
    )
    assert handler_context.shared_state[hmod.WAS_LAST_READ_SUCCESSFUL] is False


# ---------------------------------------------------------------------------
# The head block the contract's batch loop never queries
# ---------------------------------------------------------------------------

SCAN_WINDOW = 10_000


@pytest.mark.parametrize(
    "start, head",
    [
        # nothing mined between polls: the batch loop produces no batch at all
        (SCANNED_HEAD, SCANNED_HEAD),
        # the span is an exact multiple of the window, so the last batch stops
        # one block below the head instead of running to "latest"
        (SCANNED_HEAD - SCAN_WINDOW, SCANNED_HEAD),
        (SCANNED_HEAD - 2 * SCAN_WINDOW, SCANNED_HEAD),
        # the head came from a node one block ahead of the one the scan ran on
        (SCANNED_HEAD - 1, SCANNED_HEAD),
    ],
)
def test_empty_read_leaves_the_head_block_for_the_next_scan(
    handler_context: SimpleNamespace,
    start: int,
    head: int,
) -> None:
    """The bookmark never passes a head block the scan may not have queried.

    :param handler_context: the stub skill context.
    :param start: the block the scan started from.
    :param head: the head the scan was paired with.
    """
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = start
    params.in_flight_read_req = True
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = head

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body()))

    new_start = params.req_params.from_block[MARKETPLACE]
    # the head block is still inside the next scan's range
    assert new_start <= head
    assert new_start == max(start, head - hmod.SCAN_HEAD_LAG_BLOCKS)


def test_request_in_the_margin_lifts_the_bookmark_past_itself(
    handler_context: SimpleNamespace,
) -> None:
    """A request inside the re-scanned margin is queued once, not on every scan."""
    params: Any = handler_context.params
    params.req_type = MARKETPLACE
    params.req_params.from_block[MARKETPLACE] = BOOKMARK_BLOCK
    params.in_flight_read_req = True
    params.mech_to_max_delivery_rate = {params.agent_mech_contract_addresses[0]: 1}
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = SCANNED_HEAD

    in_margin = SCANNED_HEAD - (hmod.SCAN_HEAD_LAG_BLOCKS - 2)
    req = _marketplace_req(in_margin)
    req["priorityMech"] = params.agent_mech_contract_addresses[0]

    ch = _contract_handler(handler_context)
    ch.handle(_state_msg(_read_body(reqs=[req])))

    # the request rule wins over the margin, which would have put the
    # bookmark below this block and re-scanned it
    assert params.req_params.from_block[MARKETPLACE] == in_margin + 1
    assert params.req_params.from_block[MARKETPLACE] > in_margin
    assert len(ch.pending_tasks) == 1

    # the next scan starts above the block, so the reply no longer carries it
    params.in_flight_read_req = True
    handler_context.shared_state[hmod.MARKETPLACE_SCAN_HEAD] = SCANNED_HEAD
    ch.handle(_state_msg(_read_body()))

    assert len(ch.pending_tasks) == 1
