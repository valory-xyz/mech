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

"""This package contains the tests for the behaviours."""

import functools
import json
import os
import re
import time
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from prometheus_client import REGISTRY

import packages.valory.skills.task_execution.behaviours as beh_mod
from packages.valory.skills.task_execution.behaviours import TaskExecutionBehaviour
from packages.valory.skills.task_execution.handlers import MechHttpHandler
from packages.valory.skills.task_execution.models import (
    DEFAULT_MAX_PROMPT_BYTES,
    MINIMUM_CHARGE_BASE_UNITS,
)
from packages.valory.skills.task_execution.tests.test_handlers import (
    _install_verify_ok,
    _ipfs_hash_for,
    make_http_msg,
)
from packages.valory.skills.task_execution.utils.request_id import (
    to_request_id_bytes32,
)
from packages.valory.skills.task_execution.utils.request_metadata import (
    MAX_METADATA_NESTING,
)
from packages.valory.skills.task_execution.utils.task import ToolError


def _dispatch_target(cb: Any) -> Any:
    """Return the underlying ``__func__`` a send_message callback (bare or partial) targets.

    :param cb: a bound method or a ``functools.partial`` wrapping one.
    :return: the callback's ``__func__`` for identity comparison in stubs.
    """
    if isinstance(cb, functools.partial):
        cb = cb.func
    return getattr(cb, "__func__", cb)


def clear_registry() -> None:
    """Clears the Prometheus registry"""
    collectors = list(REGISTRY._names_to_collectors.values())
    for collector in collectors:
        try:
            REGISTRY.unregister(collector)
        except KeyError:
            pass


@pytest.fixture(autouse=True)
def cleanup() -> Generator[None, None, None]:
    """Clears the Prometheus registry after each tests"""
    yield
    clear_registry()


HAPPY_PATH_SIGNED_RATE = 100
OTHER_TOOL = "mul"


@pytest.mark.parametrize(
    "floors, expected_floor",
    [
        # the tool has a floor at or below the signed rate
        ({"sum": 0}, 0),
        ({"sum": HAPPY_PATH_SIGNED_RATE}, HAPPY_PATH_SIGNED_RATE),
        # no tool has a floor
        ({}, None),
        # only another tool has one, above the signed rate: it does not apply
        ({OTHER_TOOL: HAPPY_PATH_SIGNED_RATE + 1}, None),
    ],
)
def test_happy_path_executes_and_stores(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    done_future: Callable[[Tuple[Any, ...]], Any],
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
    floors: Dict[str, int],
    expected_floor: Optional[int],
) -> None:
    """Execute a valid task and store the result, with or without a floor for its tool."""
    patch_ipfs_multihash()
    disable_polling()
    behaviour._tools_to_pricing = dict(floors)

    valid_cid: str = "bafybeigdyrzt5u36sq3x7xvaf2h2k6g2r5fpmy7bcxfbcdx7djzn2k2f3u"

    behaviour._all_tools["sum"] = (
        "tool_py_src",
        "run",
        {"params": {"default_model": "gpt-4o-mini"}},
    )
    behaviour._tools_to_package_hash["sum"] = "hashsum"
    params_stub.tools_to_pricing = dict(floors)

    req_id: int = 42
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": HAPPY_PATH_SIGNED_RATE,
            "data": b"fake-ipfs-pointer",
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0
    shared_state[beh_mod.REQUEST_ID_TO_DELIVERY_RATE_INFO][
        req_id
    ] = HAPPY_PATH_SIGNED_RATE

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda files, **k: (object(), fake_dialogue),
    )

    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    task_body: Dict[str, Any] = {"prompt": "add 2+2", "tool": "sum"}
    get_response = SimpleNamespace(files={"task.json": json.dumps(task_body)})
    store_response = SimpleNamespace(ipfs_hash=valid_cid)
    responses = iter([store_response])

    def send_message_stub(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Any = None,
    ) -> None:
        """Stub send_message with the STORE response."""
        callback(next(responses), dlg)
        params_stub.in_flight_req = True

    monkeypatch.setattr(behaviour, "send_message", send_message_stub)

    token_cb = SimpleNamespace(cost_dict={"input": 10, "output": 5}, actual_model=None)
    keychain: object = object()
    result_tuple = ("4", "add 2+2", {"tx": "0xabc"}, token_cb, keychain)
    monkeypatch.setattr(
        behaviour, "_submit_task", lambda *a, **k: done_future(result_tuple)
    )

    params_stub.in_flight_req = False
    behaviour.act()
    _answer_download(
        params_stub,
        lambda msg, dlg, callback, error_callback: callback(get_response, dlg),
    )
    params_stub.in_flight_req = False
    behaviour.act()
    params_stub.in_flight_req = False
    behaviour.act()

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    done: Dict[str, Any] = shared_state[beh_mod.DONE_TASKS][0]
    assert done["request_id"] == req_id
    assert done["tool"] == "sum"
    assert done["mech_address"] == "0xmech"
    assert done["task_result"] == f"mh:{valid_cid}"
    assert done.get("dynamic_tool_cost") == expected_floor

    assert behaviour._executing_task is None
    assert behaviour._async_result is None
    assert behaviour._request_handling_deadline is None


def test_pricing_too_low_marks_invalid_and_stores_stub(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    done_future: Callable[[Tuple[Any, ...]], Any],
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """Reject underpriced task and store invalid response."""
    patch_ipfs_multihash()
    disable_polling()
    behaviour._tools_to_package_hash = {"sum": "fakehash"}
    behaviour._tools_to_pricing["sum"] = 200
    behaviour._all_tools["sum"] = ("tool_py_src", "run", {"params": {}})

    req_id: int = 99
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": b"whatever",
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0
    shared_state[beh_mod.REQUEST_ID_TO_DELIVERY_RATE_INFO][req_id] = 100

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda files, **k: (object(), fake_dialogue),
    )
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)
    monkeypatch.setattr(
        behaviour,
        "_submit_task",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("_submit_task must not be called for invalid pricing")
        ),
    )

    valid_cid: str = "bafybeigdyrzt5u36sq3x7xvaf2h2k6g2r5fpmy7bcxfbcdx7djzn2k2f3u"
    task_body: Dict[str, Any] = {"prompt": "add 2+2", "tool": "sum"}
    get_response = SimpleNamespace(files={"task.json": json.dumps(task_body)})
    store_response = SimpleNamespace(ipfs_hash=valid_cid)
    send_calls: list = []
    responses = iter([store_response])

    def send_message_stub(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Any = None,
    ) -> None:
        """Stub send_message with the STORE response."""
        send_calls.append(1)
        callback(next(responses), dlg)
        params_stub.in_flight_req = True

    monkeypatch.setattr(behaviour, "send_message", send_message_stub)

    params_stub.in_flight_req = False
    behaviour.act()
    _answer_download(
        params_stub,
        lambda msg, dlg, callback, error_callback: callback(get_response, dlg),
    )
    params_stub.in_flight_req = False
    behaviour.act()
    params_stub.in_flight_req = False
    behaviour.act()

    assert len(send_calls) == 1
    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    done: Dict[str, Any] = shared_state[beh_mod.DONE_TASKS][0]
    assert done["request_id"] == req_id
    assert done.get("tool") is None
    assert "dynamic_tool_cost" not in done
    assert done["task_result"] == f"mh:{valid_cid}"
    assert behaviour._executing_task is None


def test_broken_process_pool_restart(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    done_future: Callable[[Tuple[Any, ...]], Future],
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """Restart Pebble pool and retry when schedule() raises once."""

    patch_ipfs_multihash()
    disable_polling()

    # Arrange: minimal tool wiring
    behaviour._all_tools["sum"] = ("py", "run", {"params": {}})
    behaviour._tools_to_package_hash["sum"] = "fake-package-hash"

    # Queue a single pending task
    req_id: int = 1
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": b"x",
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0
    shared_state[beh_mod.REQUEST_ID_TO_DELIVERY_RATE_INFO][req_id] = 100

    # Stub IPFS get/store
    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda files, **k: (object(), fake_dialogue),
    )

    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    schedule_results = iter(
        [
            RuntimeError("boom"),  # first call raises
            done_future(
                (
                    "ok",
                    "p",
                    {"tx": 1},
                    SimpleNamespace(cost_dict={}, actual_model=None),
                    object(),
                )
            ),  # second call succeeds
        ]
    )

    class BrokenOncePool:
        """Pebble-like pool stub that raises once, then returns a done future."""

        def schedule(self, *a: Any, **k: Any) -> Future:  # type: ignore[return-value]
            result = next(schedule_results)
            if isinstance(result, Exception):
                raise result
            return result  # type: ignore[return-value]

    monkeypatch.setattr(behaviour, "_executor", BrokenOncePool())

    restarted: list = []
    monkeypatch.setattr(behaviour, "_restart_executor", lambda: restarted.append(True))

    # send_message stub: route to the right handler based on callback identity
    def send_message_stub(
        msg: Any, dlg: Any, cb: Callable[[Any, Any], None], error_cb: Any = None
    ) -> None:
        func = _dispatch_target(cb)
        if func is beh_mod.TaskExecutionBehaviour._handle_store_response:
            cb(SimpleNamespace(ipfs_hash="bafyok"), dlg)
        else:
            raise AssertionError(f"Unexpected callback: {cb}")
        params_stub.in_flight_req = True

    monkeypatch.setattr(behaviour, "send_message", send_message_stub)

    # Tick the behaviour twice: first time triggers schedule failure + restart,
    # second time schedules successfully and completes the flow.
    params_stub.in_flight_req = False
    behaviour.act()
    _answer_download(
        params_stub,
        lambda msg, dlg, callback, error_callback: callback(
            SimpleNamespace(
                files={"task.json": json.dumps({"prompt": "p", "tool": "sum"})}
            ),
            dlg,
        ),
    )
    params_stub.in_flight_req = False
    behaviour.act()
    params_stub.in_flight_req = False
    behaviour.act()

    # Assertions
    assert restarted, "executor should have been restarted after schedule() failure"
    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    done: Dict[str, Any] = shared_state[beh_mod.DONE_TASKS][0]
    assert done["request_id"] == req_id
    assert done["task_result"] == "mh:bafyok"


def test_invalid_tool_is_recorded_and_no_execution(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """Record invalid tool and store without executing."""
    patch_ipfs_multihash()
    disable_polling()

    req_id: int = 5
    my_mech = params_stub.agent_mech_contract_addresses[0]
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": b"x",
            "contract_address": my_mech,
            "priorityMech": my_mech,
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0
    shared_state[beh_mod.REQUEST_ID_TO_DELIVERY_RATE_INFO][req_id] = 100

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda *a, **k: (object(), fake_dialogue),
    )

    monkeypatch.setattr(
        behaviour,
        "_submit_task",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not execute")),
    )
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    def send_message_stub(
        msg: Any, dlg: Any, cb: Callable[[Any, Any], None], error_cb: Any = None
    ) -> None:
        """
        Stub send_message to answer the STORE call.

        :param msg: Message-like object passed by the behaviour.
        :type msg: Any
        :param dlg: Dialogue-like object passed to the callback.
        :type dlg: Any
        :param cb: Callback to invoke with a fake IPFS response.
        :type cb: Callable[[Any, Any], None]
        :param error_cb: Optional error callback for IPFS failures.
        :type error_cb: Any
        """
        func = _dispatch_target(cb)
        if func is beh_mod.TaskExecutionBehaviour._handle_store_response:
            cb(SimpleNamespace(ipfs_hash="bafyinval"), dlg)
        else:
            raise AssertionError(f"Unexpected callback: {cb}")
        params_stub.in_flight_req = True

    monkeypatch.setattr(behaviour, "send_message", send_message_stub)

    params_stub.in_flight_req = False
    behaviour.act()
    _answer_download(
        params_stub,
        lambda msg, dlg, callback, error_callback: callback(
            SimpleNamespace(
                files={"task.json": json.dumps({"prompt": "p", "tool": "unknown"})}
            ),
            dlg,
        ),
    )
    params_stub.in_flight_req = False
    behaviour.act()
    params_stub.in_flight_req = False
    behaviour.act()

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    done: Dict[str, Any] = shared_state[beh_mod.DONE_TASKS][0]
    assert done["request_id"] == req_id
    assert done["tool"] == "unknown"
    assert done["task_result"] == "mh:bafyinval"


def test_ipfs_aux_task_removed_from_queue(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    disable_polling: Callable[[], None],
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """Remove aux IPFS task from queue after successful store."""
    disable_polling()
    patch_ipfs_multihash()
    shared_state[beh_mod.IPFS_TASKS].append(
        {"request_id": "aux-1", "ipfs_data": '{"foo":"bar"}'}
    )
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda *a, **k: (object(), fake_dialogue),
    )
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    def send_message_stub(
        msg: Any, dlg: Any, cb: Callable[[Any, Any], None], error_cb: Any = None
    ) -> None:
        """
        Stub send_message and mark request as in-flight.

        :param msg: Message-like object passed by the behaviour.
        :type msg: Any
        :param dlg: Dialogue-like object passed to the callback.
        :type dlg: Any
        :param cb: Callback to invoke with a fake STORE_FILES response.
        :type cb: Callable[[Any, Any], None]
        :param error_cb: Optional error callback for IPFS failures.
        :type error_cb: Any
        """
        cb(SimpleNamespace(ipfs_hash="bafyaux"), dlg)
        params_stub.in_flight_req = True

    monkeypatch.setattr(behaviour, "send_message", send_message_stub)
    params_stub.in_flight_req = False
    behaviour.act()
    assert shared_state[beh_mod.IPFS_TASKS] == []


def test_behaviour_status_check_and_proper_updates(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    done_future: Callable[[Tuple[Any, ...]], Any],
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """Execute a valid task and store the result."""
    patch_ipfs_multihash()
    disable_polling()

    behaviour._all_tools["sum"] = (
        "tool_py_src",
        "run",
        {"params": {"default_model": "gpt-4o-mini"}},
    )
    behaviour._tools_to_package_hash["sum"] = "hashsum"
    params_stub.tools_to_pricing = {"sum": 0}

    req_id: int = 42
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": b"fake-ipfs-pointer",
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0
    shared_state[beh_mod.REQUEST_ID_TO_DELIVERY_RATE_INFO][req_id] = 100

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda files, **k: (object(), fake_dialogue),
    )
    # patch _execute_task to not work on the pending task
    # to simulate busy/unresponsive mech
    monkeypatch.setattr(
        behaviour,
        "_execute_task",
        MagicMock(),
    )
    monkeypatch.setattr(time, "time", lambda: 1.0)
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    behaviour.act()

    assert behaviour._executing_task is None
    assert behaviour._async_result is None
    assert behaviour._request_handling_deadline is None

    # patch variable after patching time
    behaviour.last_status_check_time = time.time()

    assert len(shared_state[beh_mod.PENDING_TASKS]) == 1
    assert behaviour.last_status_check_time == 1.0

    # update time to less than status check interval
    monkeypatch.setattr(time, "time", lambda: beh_mod.STATUS_CHECK_INTERVAL - 1)

    behaviour.act()
    # should not update the time
    assert behaviour.last_status_check_time == 1

    # update time to more than status check interval
    monkeypatch.setattr(time, "time", lambda: beh_mod.STATUS_CHECK_INTERVAL + 1)

    behaviour.act()
    # should update the time
    assert behaviour.last_status_check_time == beh_mod.STATUS_CHECK_INTERVAL + 1


# ---------------------------------------------------------------------------
# IPFS error handling: comprehensive scenario tests
# ---------------------------------------------------------------------------


def _enqueue_task(
    shared_state: Dict[str, Any],
    params_stub: Any,
    req_id: int,
    contract_address: str = "0xmech",
    priority_mech: str | None = None,
) -> None:
    """Queue a pending task and seed supporting maps.

    :param shared_state: Shared state dict.
    :param params_stub: Params-like namespace.
    :param req_id: Request ID for the task.
    :param contract_address: Mech contract address.
    :param priority_mech: Optional priorityMech override.
    """
    task: Dict[str, Any] = {
        "requestId": req_id,
        "request_delivery_rate": 100,
        "data": b"ipfs-pointer",
        "contract_address": contract_address,
    }
    if priority_mech is not None:
        task["priorityMech"] = priority_mech
    shared_state[beh_mod.PENDING_TASKS].append(task)
    params_stub.request_id_to_num_timeouts[req_id] = 0
    shared_state[beh_mod.REQUEST_ID_TO_DELIVERY_RATE_INFO][req_id] = 100


def _make_send_stub(
    behaviour: Any,
    params_stub: Any,
    get_action: Callable[..., None],
    store_cid: str = "bafybeigdyrzt5u36sq3x7xvaf2h2k6g2r5fpmy7bcxfbcdx7djzn2k2f3u",
) -> Callable:
    """Build a send_message stub for the STORE call, carrying the GET action.

    The request data download is sent outside ``send_message``;
    ``_run_act_cycles`` answers it with ``get_action``.

    :param behaviour: The behaviour under test.
    :param params_stub: Params-like namespace.
    :param get_action: Callable answering the request data download.
    :param store_cid: CID returned by the STORE callback.
    :returns: The stub function.
    """
    store_response = SimpleNamespace(ipfs_hash=store_cid)

    def stub(
        msg: Any, dlg: Any, callback: Callable[[Any, Any], None], error_cb: Any = None
    ) -> None:
        """Answer the STORE call."""
        callback(store_response, dlg)
        params_stub.in_flight_req = True

    stub.get_action = get_action  # type: ignore[attr-defined]
    return stub


def _answer_download(params_stub: Any, get_action: Callable[..., None]) -> None:
    """Answer the pending request data download as ``IpfsHandler`` would.

    :param params_stub: Params-like namespace holding the download's callbacks.
    :param get_action: called with ``(msg, dlg, callback, error_callback)``.
    """
    nonce = next(iter(params_stub.background_ipfs_nonces))
    params_stub.background_ipfs_nonces.discard(nonce)
    params_stub.req_to_deadline.pop(nonce, None)
    callback = params_stub.req_to_callback.pop(nonce)
    error_callback = params_stub.req_to_error_callback.pop(nonce)
    get_action(None, None, callback, error_callback)


def _mark_download_finished(behaviour: Any, task: Dict[str, Any]) -> Dict[str, Any]:
    """Mark a queued on-chain task's request data download as finished.

    The download ended in an IPFS error, so the task takes the slot and fails
    through ``_handle_ipfs_error`` without running a tool.

    :param behaviour: Behaviour under test.
    :param task: the queued task.
    :returns: the same task.
    """
    behaviour._request_data[task["requestId"]] = {"error": "content unpinned"}
    return task


def _run_act_cycles(behaviour: Any, params_stub: Any) -> None:
    """Run one on-chain task through download, execution and delivery.

    :param behaviour: Behaviour under test.
    :param params_stub: Params-like namespace.
    """
    params_stub.in_flight_req = False
    behaviour.act()
    _answer_download(params_stub, behaviour.send_message.get_action)
    params_stub.in_flight_req = False
    behaviour.act()
    params_stub.in_flight_req = False
    behaviour.act()


def _assert_clean_state(behaviour: Any) -> None:
    """Assert all per-task state is fully reset (no cascading failure).

    :param behaviour: Behaviour under test.
    """
    assert behaviour._executing_task is None
    assert behaviour._async_result is None
    assert behaviour._request_handling_deadline is None
    assert behaviour._invalid_request is False
    assert behaviour._ipfs_error_reason is None


# Scenario A: IPFS download fails (codec mismatch) → descriptive error on-chain
def test_ipfs_error_codec_mismatch_delivers_descriptive_rejection(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """IPFS codec mismatch error delivers descriptive error response on-chain."""
    patch_ipfs_multihash()
    disable_polling()

    req_id: int = 77
    _enqueue_task(shared_state, params_stub, req_id)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    stored_payloads: list = []

    def capture_store(files: Dict[str, str], **k: Any) -> Tuple[object, Any]:
        """Capture payload stored to IPFS."""
        stored_payloads.append(files)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_store_file_req", capture_store)
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    error_reason = "protobuf: (PBNode) invalid wireType, expected 2, got 3"

    def simulate_ipfs_error(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        """Report an IPFS ERROR reply for the download."""
        error_callback(error_reason)

    monkeypatch.setattr(
        behaviour,
        "send_message",
        _make_send_stub(behaviour, params_stub, simulate_ipfs_error),
    )

    _run_act_cycles(behaviour, params_stub)

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    done: Dict[str, Any] = shared_state[beh_mod.DONE_TASKS][0]
    assert done["request_id"] == req_id

    # Verify stored payload contains the exact descriptive error
    assert len(stored_payloads) == 1
    payload = json.loads(stored_payloads[0][str(req_id)])
    assert "Request data could not be retrieved from IPFS" in payload["result"]
    assert "protobuf" in payload["result"]
    assert payload["result"] != "Invalid response"

    _assert_clean_state(behaviour)


# Scenario B: IPFS download fails (generic network error) → error on-chain
def test_ipfs_error_network_failure_delivers_rejection(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """Generic IPFS network failure delivers error response on-chain."""
    patch_ipfs_multihash()
    disable_polling()

    req_id: int = 78
    _enqueue_task(shared_state, params_stub, req_id)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    stored_payloads: list = []

    def capture_store(files: Dict[str, str], **k: Any) -> Tuple[object, Any]:
        """Capture payload."""
        stored_payloads.append(files)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_store_file_req", capture_store)
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    def simulate_network_error(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        """Report a network-level IPFS failure for the download."""
        error_callback("Failed to download: bafybeiabc123")

    monkeypatch.setattr(
        behaviour,
        "send_message",
        _make_send_stub(behaviour, params_stub, simulate_network_error),
    )

    _run_act_cycles(behaviour, params_stub)

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    payload = json.loads(stored_payloads[0][str(req_id)])
    assert "Failed to download" in payload["result"]

    _assert_clean_state(behaviour)


# Scenario C: IPFS download succeeds, but task data is invalid (missing fields)
def test_ipfs_success_invalid_task_data_delivers_invalid_response(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """IPFS download succeeds but task data missing required fields → 'Invalid response'."""
    patch_ipfs_multihash()
    disable_polling()

    req_id: int = 79
    _enqueue_task(shared_state, params_stub, req_id)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    stored_payloads: list = []

    def capture_store(files: Dict[str, str], **k: Any) -> Tuple[object, Any]:
        """Capture payload."""
        stored_payloads.append(files)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_store_file_req", capture_store)
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    def deliver_bad_task_data(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        """Deliver IPFS response with missing 'tool' field."""
        bad_body: Dict[str, Any] = {"prompt": "some prompt"}  # no 'tool' key
        fake_response: Any = type(
            "Msg", (), {"files": {"task.json": json.dumps(bad_body)}}
        )()
        callback(fake_response, dlg)

    monkeypatch.setattr(
        behaviour,
        "send_message",
        _make_send_stub(behaviour, params_stub, deliver_bad_task_data),
    )

    _run_act_cycles(behaviour, params_stub)

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    payload = json.loads(stored_payloads[0][str(req_id)])
    assert payload["result"] == "Invalid response"

    _assert_clean_state(behaviour)


# Scenario D: IPFS download succeeds, valid data, happy path → successful delivery
def test_ipfs_success_valid_task_delivers_result(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    done_future: Callable[[Tuple[Any, ...]], Any],
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """IPFS download succeeds with valid task → tool executes and result delivered."""
    patch_ipfs_multihash()
    disable_polling()

    behaviour._all_tools["sum"] = (
        "tool_py_src",
        "run",
        {"params": {"default_model": "gpt-4o-mini"}},
    )
    behaviour._tools_to_package_hash["sum"] = "hashsum"
    params_stub.tools_to_pricing = {"sum": 0}

    req_id: int = 80
    _enqueue_task(shared_state, params_stub, req_id)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    stored_payloads: list = []

    def capture_store(files: Dict[str, str], **k: Any) -> Tuple[object, Any]:
        """Capture payload."""
        stored_payloads.append(files)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_store_file_req", capture_store)
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    token_cb: Any = SimpleNamespace(cost_dict={"input": 10}, actual_model=None)
    result_tuple = ("42", "add 2+2", {"tx": "0xabc"}, token_cb, object())
    monkeypatch.setattr(
        behaviour, "_submit_task", lambda *a, **k: done_future(result_tuple)
    )

    valid_cid: str = "bafybeigdyrzt5u36sq3x7xvaf2h2k6g2r5fpmy7bcxfbcdx7djzn2k2f3u"

    def deliver_valid_task(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        """Deliver valid task data via IPFS callback."""
        body: Dict[str, Any] = {"prompt": "add 2+2", "tool": "sum"}
        callback(SimpleNamespace(files={"task.json": json.dumps(body)}), dlg)

    monkeypatch.setattr(
        behaviour,
        "send_message",
        _make_send_stub(
            behaviour, params_stub, deliver_valid_task, store_cid=valid_cid
        ),
    )

    _run_act_cycles(behaviour, params_stub)

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    done: Dict[str, Any] = shared_state[beh_mod.DONE_TASKS][0]
    assert done["request_id"] == req_id
    assert done["task_result"] == f"mh:{valid_cid}"

    # Verify the result is the tool's output, not an error
    payload = json.loads(stored_payloads[0][str(req_id)])
    assert payload["result"] == "42"
    assert payload["prompt"] == "add 2+2"

    _assert_clean_state(behaviour)


# Scenario E: After IPFS error, the next task processes normally (no cascading failure)
def test_ipfs_error_does_not_cascade_to_next_task(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    done_future: Callable[[Tuple[Any, ...]], Any],
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """After an IPFS error, the next task executes normally (no stale deadline)."""
    patch_ipfs_multihash()
    disable_polling()

    behaviour._all_tools["sum"] = (
        "tool_py_src",
        "run",
        {"params": {"default_model": "gpt-4o-mini"}},
    )
    behaviour._tools_to_package_hash["sum"] = "hashsum"
    params_stub.tools_to_pricing = {"sum": 0}

    # Queue TWO tasks
    _enqueue_task(shared_state, params_stub, req_id=100)
    _enqueue_task(shared_state, params_stub, req_id=101)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda files, **k: (object(), fake_dialogue),
    )
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    token_cb: Any = SimpleNamespace(cost_dict={}, actual_model=None)
    result_tuple = ("ok", "prompt", {"tx": "0x1"}, token_cb, object())
    monkeypatch.setattr(
        behaviour, "_submit_task", lambda *a, **k: done_future(result_tuple)
    )

    def send_message_stub(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Any = None,
    ) -> None:
        """STORE always succeeds."""
        callback(SimpleNamespace(ipfs_hash="bafyok"), dlg)
        params_stub.in_flight_req = True

    def report_unpinned(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        """Task 100: IPFS download fails."""
        error_callback("content unpinned")

    def deliver_task(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        """Task 101: IPFS download succeeds."""
        body: Dict[str, Any] = {"prompt": "prompt", "tool": "sum"}
        callback(SimpleNamespace(files={"t.json": json.dumps(body)}), dlg)

    monkeypatch.setattr(behaviour, "send_message", send_message_stub)

    # Task 100: IPFS error → rejection pipeline
    params_stub.in_flight_req = False
    behaviour.act()
    _answer_download(params_stub, report_unpinned)
    params_stub.in_flight_req = False
    behaviour.act()
    params_stub.in_flight_req = False
    behaviour.act()

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    first_done = shared_state[beh_mod.DONE_TASKS][0]
    assert first_done["request_id"] == 100
    _assert_clean_state(behaviour)

    # Task 101: should execute normally — no cascading failure
    _answer_download(params_stub, deliver_task)
    params_stub.in_flight_req = False
    behaviour.act()
    params_stub.in_flight_req = False
    behaviour.act()

    assert len(shared_state[beh_mod.DONE_TASKS]) == 2
    second_done = shared_state[beh_mod.DONE_TASKS][1]
    assert second_done["request_id"] == 101
    assert second_done["task_result"] == "mh:bafyok"
    _assert_clean_state(behaviour)


def _queue_offchain(shared_state: Dict[str, Any], req_id: int) -> Dict[str, Any]:
    """Queue an off-chain task, whose request travels inline.

    :param shared_state: Shared state dict.
    :param req_id: Request ID for the task.
    :returns: the queued task.
    """
    task: Dict[str, Any] = {
        "requestId": req_id,
        "request_delivery_rate": 100,
        "data": b"raw-bytes",
        "is_offchain": True,
        "ipfs_data": json.dumps({"prompt": "p", "tool": "sum"}),
        "contract_address": "0xmech",
    }
    shared_state[beh_mod.PENDING_TASKS].append(task)
    return task


def test_offchain_task_runs_while_an_onchain_download_is_pending(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """An on-chain task still downloading its data does not hold the slot."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    _enqueue_task(shared_state, params_stub, req_id=500)
    _queue_offchain(shared_state, req_id=501)
    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    monkeypatch.setattr(behaviour, "_handle_get_task", lambda *a, **k: None)

    behaviour._prefetch_request_data()
    behaviour._execute_task()

    assert behaviour._executing_task["requestId"] == 501
    assert params_stub.in_flight_req is False
    assert len(params_stub.background_ipfs_nonces) == 1
    assert [t["requestId"] for t in shared_state[beh_mod.PENDING_TASKS]] == [500]


def test_downloaded_onchain_task_runs_from_its_stored_data(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """The slot runs a downloaded task from the stored files, without a second download."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    _enqueue_task(shared_state, params_stub, req_id=502)
    files = {"metadata.json": json.dumps({"prompt": "p", "tool": "sum"})}
    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    sent: List[Any] = []
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: sent.append(a))
    handled: List[Any] = []
    monkeypatch.setattr(
        behaviour, "_handle_get_task", lambda msg, _dlg: handled.append(msg.files)
    )

    behaviour._prefetch_request_data()
    _answer_download(
        params_stub,
        lambda msg, dlg, callback, error_callback: callback(
            SimpleNamespace(files=files), dlg
        ),
    )
    behaviour._execute_task()

    assert handled == [files]
    assert sent == []
    assert behaviour._request_data == {}


def test_download_without_reply_by_its_deadline_is_retried_as_a_timeout(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """A download that never answers ends as a timeout and the task downloads again."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    params_stub.timeout_limit = 3
    _enqueue_task(shared_state, params_stub, req_id=503)
    params_stub.request_id_to_num_timeouts[503] = 0
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    now = [1000.0]
    monkeypatch.setattr(beh_mod.time, "time", lambda: now[0])

    behaviour._prefetch_request_data()
    nonce = next(iter(params_stub.background_ipfs_nonces))
    now[0] += beh_mod.REQUEST_DATA_FETCH_DEADLINE + 1
    behaviour._prefetch_request_data()

    assert nonce not in params_stub.req_to_callback
    assert nonce not in params_stub.background_ipfs_nonces
    behaviour._execute_task()
    assert behaviour._executing_task is None
    assert params_stub.request_id_to_num_timeouts[503] == 1
    requeued = [t for t in shared_state[beh_mod.PENDING_TASKS] if t["requestId"] == 503]
    assert len(requeued) == 1
    assert behaviour._request_data == {}


def _step_in_setup(params_stub: Any, shared_state: Dict[str, Any]) -> None:
    """Configure a marketplace mech that may step in for ``0xmech1``.

    :param params_stub: Params-like namespace.
    :param shared_state: Shared state dictionary.
    """
    params_stub.use_mech_marketplace = True
    params_stub.agent_mech_contract_address = "0xother"
    params_stub.step_in_list_size = 20
    shared_state[beh_mod.PAYMENT_MODEL] = "fixed"
    shared_state[beh_mod.PAYMENT_INFO] = {"0xmech1": "fixed"}


def test_only_one_downloaded_task_waits_for_the_slot(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """No second download starts while a downloaded task still waits for the slot."""
    patch_ipfs_multihash()
    _enqueue_task(shared_state, params_stub, req_id=510)
    _enqueue_task(shared_state, params_stub, req_id=511)
    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    behaviour._prefetch_request_data()
    _answer_download(
        params_stub,
        lambda msg, dlg, callback, error_callback: callback(
            SimpleNamespace(files={"m.json": "{}"}), dlg
        ),
    )
    behaviour._prefetch_request_data()

    assert list(behaviour._request_data) == [510]
    assert params_stub.background_ipfs_nonces == set()


def test_request_data_download_is_bounded_by_its_deadline(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """The IPFS request carries the download deadline as its own timeout."""
    patch_ipfs_multihash()
    _enqueue_task(shared_state, params_stub, req_id=540)
    timeouts: List[Any] = []

    def build(_ipfs_hash: str, timeout: Any = None) -> Tuple[Any, Any]:
        timeouts.append(timeout)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_get_file_req", build)

    behaviour._prefetch_request_data()

    assert timeouts == [beh_mod.REQUEST_DATA_FETCH_DEADLINE]


STEP_IN_TASK = {
    "priorityMech": "0xmech1",
    "requestId": 560,
    "request_delivery_rate": 100,
    "data": b"ipfs-pointer",
    "contract_address": "0xmech1",
}


def _stub_downloads(behaviour: Any, monkeypatch: Any, fake_dialogue: Any) -> List[Any]:
    """Stub the IPFS request builder and the in-slot sender.

    :param behaviour: Behaviour under test.
    :param monkeypatch: pytest monkeypatch fixture.
    :param fake_dialogue: Dialogue-like object returned by the builder.
    :return: the list that collects in-slot sends.
    """
    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    sent: List[Any] = []
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: sent.append(a))
    return sent


def test_timed_out_task_downloads_in_the_slot_when_nothing_is_pending(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """Another mech's timed-out task is not downloaded ahead; the slot fetches it."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    shared_state[beh_mod.TIMED_OUT_TASKS] = [dict(STEP_IN_TASK)]
    sent = _stub_downloads(behaviour, monkeypatch, fake_dialogue)

    behaviour._prefetch_request_data()
    assert params_stub.background_ipfs_nonces == set()
    behaviour._execute_task()

    assert behaviour._executing_task["requestId"] == STEP_IN_TASK["requestId"]
    assert len(sent) == 1
    assert shared_state[beh_mod.TIMED_OUT_TASKS] == []


def test_timed_out_task_waits_while_a_pending_task_is_downloading(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """A listed timed-out task neither takes the slot nor the download from a pending task."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    shared_state[beh_mod.TIMED_OUT_TASKS] = [dict(STEP_IN_TASK)]
    _enqueue_task(shared_state, params_stub, req_id=561)
    sent = _stub_downloads(behaviour, monkeypatch, fake_dialogue)

    behaviour._prefetch_request_data()
    behaviour._execute_task()

    assert behaviour._prefetch_request_id == 561
    assert len(params_stub.background_ipfs_nonces) == 1
    assert behaviour._executing_task is None
    assert sent == []
    assert len(shared_state[beh_mod.TIMED_OUT_TASKS]) == 1


def test_downloaded_pending_task_runs_before_a_timed_out_task(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """With a ready task in each queue, the pending one takes the slot."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    shared_state[beh_mod.TIMED_OUT_TASKS] = [dict(STEP_IN_TASK)]
    _enqueue_task(shared_state, params_stub, req_id=562)
    behaviour._request_data[562] = {"files": {"metadata.json": "{}"}}
    _stub_downloads(behaviour, monkeypatch, fake_dialogue)
    monkeypatch.setattr(behaviour, "_handle_get_task", lambda *a, **k: None)

    behaviour._execute_task()

    assert behaviour._executing_task["requestId"] == 562
    assert len(shared_state[beh_mod.TIMED_OUT_TASKS]) == 1


def test_malformed_request_pointer_is_reported_by_the_slot(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
) -> None:
    """A task whose pointer cannot be read starts no download and fails in the slot."""
    params_stub.in_flight_req = False
    _enqueue_task(shared_state, params_stub, req_id=563)
    sent = _stub_downloads(behaviour, monkeypatch, fake_dialogue)
    monkeypatch.setattr(
        beh_mod,
        "get_ipfs_file_hash",
        lambda _data: (_ for _ in ()).throw(ValueError("bad pointer")),
    )

    behaviour._prefetch_request_data()
    assert behaviour._request_data == {563: {}}
    assert params_stub.background_ipfs_nonces == set()
    behaviour._execute_task()

    assert behaviour._executing_task["requestId"] == 563
    assert behaviour._invalid_request is True
    assert sent == []


@pytest.mark.parametrize(
    "reason, timeouts, invalid",
    [("socket timed out", 1, False), ("content unpinned", 0, True)],
    ids=["timeout_is_retried", "other_error_is_terminal"],
)
def test_error_reply_of_a_download_reaches_the_task_in_the_slot(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    reason: str,
    timeouts: int,
    invalid: bool,
) -> None:
    """An error reply is stored by the registered callback and handled when the task runs."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    params_stub.timeout_limit = 3
    _enqueue_task(shared_state, params_stub, req_id=564)
    params_stub.request_id_to_num_timeouts[564] = 0
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    _stub_downloads(behaviour, monkeypatch, fake_dialogue)

    behaviour._prefetch_request_data()
    _answer_download(
        params_stub, lambda msg, dlg, callback, error_callback: error_callback(reason)
    )
    assert behaviour._request_data == {564: {"error": reason}}
    behaviour._execute_task()

    assert params_stub.request_id_to_num_timeouts[564] == timeouts
    assert behaviour._invalid_request is invalid


def test_download_of_a_task_that_left_the_queue_is_dropped(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """A download in flight for a task no longer pending frees the download for the next one."""
    patch_ipfs_multihash()
    _enqueue_task(shared_state, params_stub, req_id=565)
    _stub_downloads(behaviour, monkeypatch, fake_dialogue)
    behaviour._prefetch_request_data()
    nonce = next(iter(params_stub.background_ipfs_nonces))

    shared_state[beh_mod.PENDING_TASKS].clear()
    behaviour._prefetch_request_data()

    assert behaviour._prefetch_nonce is None
    assert behaviour._request_data == {}
    assert nonce not in params_stub.req_to_callback
    assert nonce not in params_stub.background_ipfs_nonces


def test_request_data_of_a_task_no_longer_queued_is_dropped(
    behaviour: Any, shared_state: Dict[str, Any]
) -> None:
    """Downloaded data is released once its task has left the queues."""
    behaviour._request_data[520] = {"files": {"m.json": "{}"}}
    shared_state[beh_mod.PENDING_TASKS].clear()

    behaviour._prefetch_request_data()

    assert behaviour._request_data == {}


def test_reply_of_an_abandoned_download_is_not_stored(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
) -> None:
    """Only the current download's outcome is recorded."""
    patch_ipfs_multihash()
    _enqueue_task(shared_state, params_stub, req_id=530)
    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    behaviour._prefetch_request_data()

    behaviour._store_request_data("another-nonce", {"files": {"m.json": "{}"}})

    assert behaviour._request_data == {}
    assert behaviour._prefetch_request_id == 530


# Scenario F: IPFS download succeeds but empty task data → invalid response
def test_ipfs_success_empty_task_data_delivers_invalid_response(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """IPFS download succeeds but task data is empty dict → 'Invalid response'."""
    patch_ipfs_multihash()
    disable_polling()

    req_id: int = 81
    _enqueue_task(shared_state, params_stub, req_id)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    stored_payloads: list = []

    def capture_store(files: Dict[str, str], **k: Any) -> Tuple[object, Any]:
        """Capture payload."""
        stored_payloads.append(files)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_store_file_req", capture_store)
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    def deliver_empty_data(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        """Deliver empty task data."""
        callback(SimpleNamespace(files={"task.json": json.dumps({})}), dlg)

    monkeypatch.setattr(
        behaviour,
        "send_message",
        _make_send_stub(behaviour, params_stub, deliver_empty_data),
    )

    _run_act_cycles(behaviour, params_stub)

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    payload = json.loads(stored_payloads[0][str(req_id)])
    assert payload["result"] == "Invalid response"
    _assert_clean_state(behaviour)


# Scenario G: _ipfs_error_reason is None for non-IPFS failures (backward compat)
def test_non_ipfs_failure_uses_generic_invalid_response(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """When _ipfs_error_reason is None, result falls back to 'Invalid response'."""
    patch_ipfs_multihash()
    disable_polling()

    # Use pricing rejection to trigger _invalid_request without _ipfs_error_reason
    behaviour._tools_to_package_hash = {"sum": "fakehash"}
    behaviour._tools_to_pricing["sum"] = 200  # price > delivery_rate of 100
    behaviour._all_tools["sum"] = ("tool_py_src", "run", {"params": {}})

    req_id: int = 82
    _enqueue_task(shared_state, params_stub, req_id)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    stored_payloads: list = []

    def capture_store(files: Dict[str, str], **k: Any) -> Tuple[object, Any]:
        """Capture payload."""
        stored_payloads.append(files)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_store_file_req", capture_store)
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    def deliver_valid_task(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        """Deliver valid task data — pricing rejection happens in callback."""
        body: Dict[str, Any] = {"prompt": "add 2+2", "tool": "sum"}
        callback(SimpleNamespace(files={"t.json": json.dumps(body)}), dlg)

    monkeypatch.setattr(
        behaviour,
        "send_message",
        _make_send_stub(behaviour, params_stub, deliver_valid_task),
    )

    _run_act_cycles(behaviour, params_stub)

    assert len(shared_state[beh_mod.DONE_TASKS]) == 1
    payload = json.loads(stored_payloads[0][str(req_id)])
    # Without _ipfs_error_reason set, falls back to "Invalid response"
    assert payload["result"] == "Invalid response"
    _assert_clean_state(behaviour)


def test_restart_executor_calls_join_with_timeout(
    behaviour: Any,
    monkeypatch: Any,
) -> None:
    """Verify _restart_executor passes timeout=10.0 to join() (H-2 fix)."""
    mock_pool = MagicMock()
    monkeypatch.setattr(behaviour, "_executor", mock_pool)

    # Patch ProcessPool so the new executor creation succeeds
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())

    behaviour._restart_executor()

    mock_pool.stop.assert_called_once()
    mock_pool.join.assert_called_once_with(timeout=10.0)


# ===========================================================================
# Coverage sweep — unit-testable uncovered lines
# ===========================================================================


# ---------------------------------------------------------------------------
# MechMetrics
# ---------------------------------------------------------------------------


def test_mech_metrics_set_gauge_with_labels(behaviour: Any) -> None:
    """set_gauge with keyword labels should call metric.labels(**labels).set(value)."""
    from prometheus_client import Gauge

    g = Gauge("test_sg_labels_cov", "test", labelnames=["tool"])
    behaviour.mech_metrics.set_gauge(g, 5, tool="sum")
    assert g.labels(tool="sum")._value.get() == 5.0


def test_mech_metrics_observe_histogram_without_labels(behaviour: Any) -> None:
    """observe_histogram without labels should call metric.observe(value)."""
    from prometheus_client import Histogram

    h = Histogram("test_oh_nolabels_cov", "test")
    behaviour.mech_metrics.observe_histogram(h, 2.5)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


def test_payment_model_property(behaviour: Any, shared_state: Dict[str, Any]) -> None:
    """payment_model returns the value stored in shared_state."""
    shared_state[beh_mod.PAYMENT_MODEL] = "fixed"
    assert behaviour.payment_model == "fixed"


def test_payment_info_property_with_value(
    behaviour: Any, shared_state: Dict[str, Any]
) -> None:
    """payment_info returns the dict stored in shared_state."""
    shared_state[beh_mod.PAYMENT_INFO] = {"0xmech": "fixed"}
    assert behaviour.payment_info == {"0xmech": "fixed"}


def test_payment_info_property_default(behaviour: Any) -> None:
    """payment_info returns {} when not set in shared_state."""
    assert behaviour.payment_info == {}


def test_request_id_to_num_timeouts_property(behaviour: Any, params_stub: Any) -> None:
    """request_id_to_num_timeouts returns params.request_id_to_num_timeouts."""
    params_stub.request_id_to_num_timeouts[99] = 3
    assert behaviour.request_id_to_num_timeouts[99] == 3


def test_count_timeout(behaviour: Any, params_stub: Any) -> None:
    """count_timeout increments the timeout count for a request."""
    params_stub.request_id_to_num_timeouts[7] = 0
    behaviour.count_timeout(7)
    assert params_stub.request_id_to_num_timeouts[7] == 1


def test_timeout_limit_reached_true(behaviour: Any, params_stub: Any) -> None:
    """timeout_limit_reached returns True when limit is met."""
    params_stub.timeout_limit = 2
    params_stub.request_id_to_num_timeouts[8] = 2
    assert behaviour.timeout_limit_reached(8) is True


def test_timeout_limit_reached_false(behaviour: Any, params_stub: Any) -> None:
    """timeout_limit_reached returns False when limit is not yet met."""
    params_stub.timeout_limit = 2
    params_stub.request_id_to_num_timeouts[8] = 1
    assert behaviour.timeout_limit_reached(8) is False


def test_unprocessed_timed_out_tasks_setter(
    behaviour: Any, shared_state: Dict[str, Any]
) -> None:
    """Setting unprocessed_timed_out_tasks updates shared_state."""
    behaviour.unprocessed_timed_out_tasks = [{"requestId": 1}]
    assert shared_state[beh_mod.UNPROCESSED_TIMED_OUT_TASKS] == [{"requestId": 1}]


# ---------------------------------------------------------------------------
# _ensure_payment_model
# ---------------------------------------------------------------------------


def test_ensure_payment_model_non_marketplace(behaviour: Any, params_stub: Any) -> None:
    """_ensure_payment_model returns True immediately when not a marketplace."""
    params_stub.use_mech_marketplace = False
    assert behaviour._ensure_payment_model() is True


def test_ensure_payment_model_inflight(behaviour: Any, params_stub: Any) -> None:
    """_ensure_payment_model returns False when there is an inflight request."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = True
    assert behaviour._ensure_payment_model() is False


def test_ensure_payment_model_payment_model_already_set(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any]
) -> None:
    """_ensure_payment_model returns True when payment_model is already cached."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    shared_state[beh_mod.PAYMENT_MODEL] = "some_model"
    assert behaviour._ensure_payment_model() is True


NVM_PAYMENT_MODEL = bytes.fromhex(beh_mod.PAYMENT_TYPE_NATIVE_NVM)
TOKEN_NVM_PAYMENT_MODEL = bytes.fromhex(beh_mod.PAYMENT_TYPE_TOKEN_NVM)
NON_NVM_PAYMENT_MODEL = bytes.fromhex("cd" * 32)
SERVED_TOOLS = {"sum": "h1", "mul": "h2"}


@pytest.mark.parametrize(
    "payment_model, floors, refused",
    [
        # an NVM mech floors every served tool, or none
        (NVM_PAYMENT_MODEL, {"sum": 10}, True),
        (TOKEN_NVM_PAYMENT_MODEL, {"mul": 10}, True),
        (NVM_PAYMENT_MODEL, {"sum": 10, "mul": 20}, False),
        (NVM_PAYMENT_MODEL, {}, False),
        # any other mech may floor some of its tools
        (NON_NVM_PAYMENT_MODEL, {"sum": 10}, False),
        (NON_NVM_PAYMENT_MODEL, {}, False),
        ("fixed", {"sum": 10}, False),
    ],
)
def test_partial_floor_map_is_refused_on_an_nvm_mech_only(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    payment_model: Any,
    floors: Dict[str, int],
    refused: bool,
) -> None:
    """Once the payment type is known, an NVM mech with a partial floor map does not run."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    params_stub.tools_to_package_hash = dict(SERVED_TOOLS)
    params_stub.tools_to_pricing = dict(floors)
    shared_state[beh_mod.PAYMENT_MODEL] = payment_model

    if refused:
        with pytest.raises(ValueError, match="every served tool, or none"):
            behaviour._ensure_payment_model()
    else:
        assert behaviour._ensure_payment_model() is True


def test_ensure_payment_model_requests_model_when_missing(
    behaviour: Any, params_stub: Any
) -> None:
    """_ensure_payment_model calls _request_payment_model when no model is set."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    # payment_model not in shared_state → None
    result = behaviour._ensure_payment_model()
    assert result is False
    assert params_stub.in_flight_req is True  # _request_payment_model sets this


def test_act_returns_when_payment_model_not_ready(
    behaviour: Any, params_stub: Any, disable_polling: Callable
) -> None:
    """act() returns early when _ensure_payment_model returns False."""
    disable_polling()
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = True  # triggers _ensure_payment_model → False
    execute_called: list = []
    behaviour._execute_task = lambda: execute_called.append(True)
    behaviour.act()
    assert execute_called == []


# ---------------------------------------------------------------------------
# _should_poll
# ---------------------------------------------------------------------------


def test_should_poll_no_previous_poll(behaviour: Any, params_stub: Any) -> None:
    """_should_poll returns True when last_polling is None."""
    params_stub.req_params.last_polling = {}
    assert behaviour._should_poll("legacy") is True


def test_should_poll_stale(behaviour: Any, params_stub: Any, monkeypatch: Any) -> None:
    """_should_poll returns True when polling interval has elapsed."""
    params_stub.req_params.last_polling = {"legacy": 1000.0}
    params_stub.polling_interval = 30.0
    monkeypatch.setattr(time, "time", lambda: 1031.0)
    assert behaviour._should_poll("legacy") is True


def test_should_poll_fresh(behaviour: Any, params_stub: Any, monkeypatch: Any) -> None:
    """_should_poll returns False when polling interval has not elapsed."""
    params_stub.req_params.last_polling = {"legacy": 1000.0}
    params_stub.polling_interval = 30.0
    monkeypatch.setattr(time, "time", lambda: 1020.0)
    assert behaviour._should_poll("legacy") is False


# ---------------------------------------------------------------------------
# _fetch_deadline
# ---------------------------------------------------------------------------


def test_fetch_deadline_not_cold_start(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_fetch_deadline uses SUBSEQUENT_DEADLINE when not cold start."""
    params_stub.is_cold_start = False
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    assert behaviour._fetch_deadline() == 1000.0 + beh_mod.SUBSEQUENT_DEADLINE


# ---------------------------------------------------------------------------
# _has_executing_task_timed_out
# ---------------------------------------------------------------------------


def test_has_executing_task_timed_out_past_deadline(
    behaviour: Any, monkeypatch: Any
) -> None:
    """_has_executing_task_timed_out returns True when deadline is in the past."""
    behaviour._executing_task = {"requestId": 1, "timeout_deadline": 500.0}
    monkeypatch.setattr(time, "time", lambda: 600.0)
    assert behaviour._has_executing_task_timed_out() is True


def test_has_executing_task_timed_out_future_deadline(
    behaviour: Any, monkeypatch: Any
) -> None:
    """_has_executing_task_timed_out returns False when deadline is in the future."""
    behaviour._executing_task = {"requestId": 1, "timeout_deadline": 700.0}
    monkeypatch.setattr(time, "time", lambda: 600.0)
    assert behaviour._has_executing_task_timed_out() is False


def test_has_executing_task_no_timeout_deadline(behaviour: Any) -> None:
    """_has_executing_task_timed_out returns False when no timeout_deadline set."""
    behaviour._executing_task = {"requestId": 1}
    assert behaviour._has_executing_task_timed_out() is False


# ---------------------------------------------------------------------------
# _download_tools
# ---------------------------------------------------------------------------


def test_download_tools_inflight_returns_early(behaviour: Any) -> None:
    """_download_tools returns immediately when inflight_tool_req is set."""
    behaviour._inflight_tool_req = "mytool"
    behaviour._tools_to_package_hash = {"mytool": "h1", "othertool": "h2"}
    behaviour._all_tools = {}
    behaviour._download_tools()
    assert behaviour._inflight_tool_req == "mytool"  # unchanged


def test_download_tools_fetches_missing_tool(
    behaviour: Any, fake_dialogue: Any, monkeypatch: Any
) -> None:
    """_download_tools fetches the first missing tool and sets inflight_tool_req."""
    behaviour._tools_to_package_hash = {"mytool": "hashABC"}
    behaviour._all_tools = {}
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_get_file_req",
        lambda h, timeout=None: (object(), fake_dialogue),
    )
    sent: list = []
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda msg, dlg, cb: sent.append(True),
    )
    behaviour._download_tools()
    assert behaviour._inflight_tool_req == "mytool"
    assert len(sent) == 1


# ---------------------------------------------------------------------------
# _filter_out_incompatible_reqs
# ---------------------------------------------------------------------------


def test_filter_out_incompatible_reqs_non_marketplace(
    behaviour: Any, params_stub: Any
) -> None:
    """_filter_out_incompatible_reqs returns early when not a marketplace."""
    params_stub.use_mech_marketplace = False
    behaviour._filter_out_incompatible_reqs()  # should not raise


# ---------------------------------------------------------------------------
# _ensure_deadline / _execute_task branches
# ---------------------------------------------------------------------------


def test_ensure_deadline_sets_deadline_when_none(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_ensure_deadline sets the deadline when it is None."""
    behaviour._executing_task = {"requestId": 1}
    behaviour._request_handling_deadline = None
    params_stub.is_cold_start = True
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    behaviour._ensure_deadline()
    assert behaviour._request_handling_deadline is not None


def test_ensure_deadline_does_not_reset_when_set(behaviour: Any) -> None:
    """_ensure_deadline does not change an already-set deadline."""
    behaviour._request_handling_deadline = 9999.0
    behaviour._ensure_deadline()
    assert behaviour._request_handling_deadline == 9999.0


def test_execute_task_inflight_with_executing_calls_ensure_deadline(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_execute_task calls _ensure_deadline when inflight and executing_task is set."""
    params_stub.in_flight_req = True
    behaviour._executing_task = {"requestId": 1}
    behaviour._request_handling_deadline = None
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    params_stub.is_cold_start = True
    behaviour._execute_task()
    assert behaviour._request_handling_deadline is not None


def test_execute_task_deadline_reached_calls_handle_timeout(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_execute_task calls _handle_timeout_task when request deadline is reached."""
    params_stub.in_flight_req = True
    behaviour._executing_task = {"requestId": 1}
    behaviour._request_handling_deadline = 500.0
    monkeypatch.setattr(time, "time", lambda: 600.0)
    timeout_called: list = []
    monkeypatch.setattr(
        behaviour, "_handle_timeout_task", lambda: timeout_called.append(True)
    )
    behaviour._execute_task()
    assert timeout_called


def test_execute_task_not_inflight_timeout_calls_handle_timeout(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_execute_task calls _handle_timeout_task on per-task execution timeout."""
    params_stub.in_flight_req = False
    behaviour._executing_task = {"requestId": 1, "timeout_deadline": 500.0}
    behaviour._async_result = None
    behaviour._invalid_request = False
    monkeypatch.setattr(time, "time", lambda: 600.0)
    timeout_called: list = []
    monkeypatch.setattr(
        behaviour, "_handle_timeout_task", lambda: timeout_called.append(True)
    )
    behaviour._execute_task()
    assert timeout_called


def test_execute_task_pops_from_timed_out_when_pending_empty(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable,
) -> None:
    """_execute_task picks from timed_out_tasks when pending_tasks is empty."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    timed_task: Dict[str, Any] = {
        "requestId": 200,
        "request_delivery_rate": 100,
        "data": b"ptr",
        "contract_address": "0xmech",
    }
    shared_state[beh_mod.TIMED_OUT_TASKS].append(
        _mark_download_finished(behaviour, timed_task)
    )
    assert shared_state[beh_mod.PENDING_TASKS] == []
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_get_file_req",
        lambda h, timeout=None: (object(), fake_dialogue),
    )
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: None)
    behaviour._execute_task()
    assert behaviour._executing_task is not None
    assert behaviour._executing_task["requestId"] == 200
    assert shared_state[beh_mod.TIMED_OUT_TASKS] == []


def test_execute_task_bytes_request_id_converted(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable,
) -> None:
    """_execute_task converts bytes requestId to int before processing."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    req_id_int = 42
    req_id_bytes = req_id_int.to_bytes(32, byteorder="big")
    task: Dict[str, Any] = {
        "requestId": req_id_bytes,
        "request_delivery_rate": 100,
        "data": b"ptr",
        "contract_address": "0xmech",
    }
    shared_state[beh_mod.PENDING_TASKS].append(_mark_download_finished(behaviour, task))
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_get_file_req",
        lambda h, timeout=None: (object(), fake_dialogue),
    )
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: None)
    behaviour._execute_task()
    assert behaviour._executing_task["requestId"] == req_id_int


def test_execute_task_onchain_stamps_request_cid_on_executing_task(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable,
) -> None:
    """On-chain ``_execute_task`` stamps the derived request CID on the executing task.

    The value must be the CID the mech uses to fetch the request payload from
    IPFS. ``_build_predict_api_event`` reads it back as the request-side
    ``content_cid`` on the predict-api event.

    :param behaviour: task_execution behaviour under test.
    :param params_stub: params fixture — sets ``in_flight_req`` and the mech
        contract address.
    :param shared_state: shared_state fixture used to enqueue the pending task.
    :param fake_dialogue: dialogue fixture consumed by the stubbed
        ``_build_ipfs_get_file_req``.
    :param monkeypatch: pytest monkeypatch fixture.
    :param patch_ipfs_multihash: fixture-provided callable that stubs
        ``get_ipfs_file_hash`` / ``to_v1`` / ``to_multihash`` to deterministic
        values.
    """
    patch_ipfs_multihash(file_hash="bafyREQUESTcid")
    params_stub.in_flight_req = False
    task: Dict[str, Any] = {
        "requestId": 314,
        "request_delivery_rate": 100,
        "data": b"raw-bytes",
        "contract_address": "0xmech",
    }
    shared_state[beh_mod.PENDING_TASKS].append(_mark_download_finished(behaviour, task))
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_get_file_req",
        lambda h, timeout=None: (object(), fake_dialogue),
    )
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: None)
    behaviour._execute_task()
    assert behaviour._executing_task["request_cid"] == "bafyREQUESTcid"


def test_execute_task_offchain_stamps_request_cid_on_executing_task(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    patch_ipfs_multihash: Callable,
) -> None:
    """Off-chain ``_execute_task`` stamps the derived request CID on the executing task.

    The off-chain branch skips the IPFS round-trip and hands
    ``_handle_get_task`` a synthetic message directly. The request CID must
    still be derived from ``task_data["data"]`` (the bytes-decoded
    requester-supplied ipfs_hash) before the handler runs so the downstream
    predict-api event carries the correct value.

    :param behaviour: task_execution behaviour under test.
    :param params_stub: params fixture — sets ``in_flight_req`` and the mech
        contract address.
    :param shared_state: shared_state fixture used to enqueue the pending task.
    :param monkeypatch: pytest monkeypatch fixture — stubs ``_handle_get_task``
        so the assertion runs against the plumbing, not the handler's side
        effects.
    :param patch_ipfs_multihash: fixture-provided callable that stubs
        ``get_ipfs_file_hash`` / ``to_v1`` / ``to_multihash`` to deterministic
        values.
    """
    patch_ipfs_multihash(file_hash="bafyREQUESTcidOFF")
    params_stub.in_flight_req = False
    task: Dict[str, Any] = {
        "requestId": 315,
        "request_delivery_rate": 100,
        "data": b"raw-hex-bytes",
        "is_offchain": True,
        "ipfs_data": json.dumps({"prompt": "p", "tool": "prediction-offline"}),
        "contract_address": "0xmech",
    }
    shared_state[beh_mod.PENDING_TASKS].append(task)
    monkeypatch.setattr(behaviour, "_handle_get_task", lambda *a, **k: None)
    behaviour._execute_task()
    assert behaviour._executing_task["request_cid"] == "bafyREQUESTcidOFF"


RAW_REQUEST_DIGEST = bytes.fromhex(
    "5f0e7c0b1f9a8e4d3c2b1a09f8e7d6c5b4a39281706f5e4d3c2b1a0918273645"
)
RAW_REQUEST_DIGEST_CID = "bafybeic7bz6awh42rzgtyky2bh4opvwfwsrzfalqn5pe2pbldierqjzwiu"


def test_execute_task_offchain_request_cid_with_real_cid_helpers(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Off-chain request CID is derived with the real CID helpers, not stubs.

    ``get_ipfs_file_hash`` already returns a v1 CID, so a plain ``to_v1`` call
    raised and left ``request_cid`` as None. The predict-api event then fell
    back to the response CID for ``content_cid``.

    :param behaviour: task_execution behaviour under test.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture used to enqueue the pending task.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    params_stub.in_flight_req = False
    task: Dict[str, Any] = {
        "requestId": 316,
        "request_delivery_rate": 100,
        "data": RAW_REQUEST_DIGEST,
        "is_offchain": True,
        "ipfs_data": json.dumps({"prompt": "p", "tool": "prediction-offline"}),
        "contract_address": "0xmech",
    }
    shared_state[beh_mod.PENDING_TASKS].append(task)
    monkeypatch.setattr(behaviour, "_handle_get_task", lambda *a, **k: None)
    behaviour._execute_task()
    assert behaviour._executing_task["request_cid"] == RAW_REQUEST_DIGEST_CID


def test_execute_task_onchain_request_cid_with_real_cid_helpers(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    fake_dialogue: Any,
    monkeypatch: Any,
) -> None:
    """On-chain request CID is derived without hitting the warning fallback.

    :param behaviour: task_execution behaviour under test.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture used to enqueue the pending task.
    :param fake_dialogue: dialogue fixture consumed by the stubbed
        ``_build_ipfs_get_file_req``.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    warnings: List[str] = []
    monkeypatch.setattr(
        behaviour.context.logger, "warning", lambda msg, *a, **k: warnings.append(msg)
    )
    params_stub.in_flight_req = False
    task: Dict[str, Any] = {
        "requestId": 317,
        "request_delivery_rate": 100,
        "data": RAW_REQUEST_DIGEST,
        "contract_address": "0xmech",
    }
    shared_state[beh_mod.PENDING_TASKS].append(_mark_download_finished(behaviour, task))
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_get_file_req",
        lambda h, timeout=None: (object(), fake_dialogue),
    )
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: None)
    behaviour._execute_task()
    assert behaviour._executing_task["request_cid"] == RAW_REQUEST_DIGEST_CID
    assert warnings == []


# ---------------------------------------------------------------------------
# _update_pending_tasks
# ---------------------------------------------------------------------------


def test_update_pending_tasks_non_marketplace(behaviour: Any, params_stub: Any) -> None:
    """_update_pending_tasks returns early when not marketplace."""
    params_stub.use_mech_marketplace = False
    behaviour._update_pending_tasks()  # should not raise


def test_update_pending_tasks_no_pending_tasks(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_update_pending_tasks returns early when pending_tasks is empty."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    behaviour.last_status_check_time = 0.0
    monkeypatch.setattr(time, "time", lambda: beh_mod.STATUS_CHECK_INTERVAL + 1.0)
    behaviour._update_pending_tasks()  # should not raise


_HUGE_UINT256 = (
    100705699761465541306241857262966577157937941808748966974775453031896335917267
)
_BYTES32_HIGH_BIT = b"\xaa" * 32


@pytest.mark.parametrize(
    "seeded, expected_ints",
    [
        pytest.param([_HUGE_UINT256], [_HUGE_UINT256], id="int-hash-derived-uint256"),
        pytest.param([42], [42], id="int-small-legacy"),
        pytest.param(
            [_BYTES32_HIGH_BIT],
            [int.from_bytes(_BYTES32_HIGH_BIT, "big")],
            id="bytes32-fresh-marketplace-ingest",
        ),
        pytest.param([b"\x00" * 32], [0], id="bytes32-zero"),
        pytest.param(
            [_HUGE_UINT256, _BYTES32_HIGH_BIT, 42],
            [_HUGE_UINT256, int.from_bytes(_BYTES32_HIGH_BIT, "big"), 42],
            id="mixed-int-and-bytes",
        ),
    ],
)
def test_update_pending_tasks_coerces_request_ids_to_bytes32(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    seeded: List[Any],
    expected_ints: List[int],
) -> None:
    """``request_ids`` reach ``fetch_batch_request_id_status`` as 32-byte bytes.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture used to seed ``PENDING_TASKS``.
    :param monkeypatch: pytest monkeypatch used to freeze ``time.time`` and
        replace ``contract_dialogues.create`` with a capturing stub.
    :param seeded: list of values to stash on ``t["requestId"]``.
    :param expected_ints: uint256s each ``seeded`` element must round-trip to.
    """
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    behaviour.last_status_check_time = 0.0
    monkeypatch.setattr(time, "time", lambda: beh_mod.STATUS_CHECK_INTERVAL + 1.0)
    shared_state[beh_mod.PENDING_TASKS] = [{"requestId": s} for s in seeded]
    captured: Dict[str, Any] = {}

    def _capture_create(*a: Any, **k: Any) -> Any:
        """Capture the kwargs passed to ``contract_dialogues.create``."""
        captured.update(k)
        return SimpleNamespace(), SimpleNamespace(
            dialogue_label=SimpleNamespace(dialogue_reference=("nonce-x", ""))
        )

    monkeypatch.setattr(behaviour.context.contract_dialogues, "create", _capture_create)
    behaviour._update_pending_tasks()
    kwargs = captured.get("kwargs")
    assert kwargs is not None, "contract_dialogues.create was not called"
    request_ids = kwargs.body["request_ids"]
    assert len(request_ids) == len(expected_ints)
    for rid, expected in zip(request_ids, expected_ints):
        assert isinstance(rid, bytes), f"expected bytes, got {type(rid).__name__}"
        assert len(rid) == 32, f"expected 32 bytes, got {len(rid)}"
        assert int.from_bytes(rid, "big") == expected


def test_update_pending_tasks_carves_out_offchain_tasks(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Off-chain tasks are filtered out of the on-chain batch status check.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture used to seed ``PENDING_TASKS``.
    :param monkeypatch: pytest monkeypatch used to freeze ``time.time`` and
        replace ``contract_dialogues.create`` with a capturing stub.
    """
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    behaviour.last_status_check_time = 0.0
    monkeypatch.setattr(time, "time", lambda: beh_mod.STATUS_CHECK_INTERVAL + 1.0)
    onchain_id = _HUGE_UINT256
    offchain_id = 42
    shared_state[beh_mod.PENDING_TASKS] = [
        {"requestId": offchain_id, "is_offchain": True},
        {"requestId": onchain_id},
    ]
    captured: Dict[str, Any] = {}

    def _capture_create(*a: Any, **k: Any) -> Any:
        """Capture the kwargs passed to ``contract_dialogues.create``."""
        captured.update(k)
        return SimpleNamespace(), SimpleNamespace(
            dialogue_label=SimpleNamespace(dialogue_reference=("nonce-x", ""))
        )

    monkeypatch.setattr(behaviour.context.contract_dialogues, "create", _capture_create)
    behaviour._update_pending_tasks()
    request_ids = captured["kwargs"].body["request_ids"]
    assert len(request_ids) == 1
    assert int.from_bytes(request_ids[0], "big") == onchain_id

    # An all-offchain queue must not create a dialogue AND must stamp
    # the throttle so the next tick doesn't re-enter and log-flood.
    # Reset ``in_flight_req`` first — the previous call set it True on
    # dialogue create, and without this reset the ``in_flight_req``
    # guard short-circuits before the carve-out branch is reached.
    captured.clear()
    params_stub.in_flight_req = False
    behaviour.last_status_check_time = 0.0
    shared_state[beh_mod.PENDING_TASKS] = [
        {"requestId": 1, "is_offchain": True},
        {"requestId": 2, "is_offchain": True},
    ]
    behaviour._update_pending_tasks()
    assert (
        captured == {}
    ), "contract_dialogues.create must not fire for all-offchain queue"
    assert (
        behaviour.last_status_check_time == beh_mod.STATUS_CHECK_INTERVAL + 1.0
    ), "throttle must be stamped so the next tick does not re-enter"


def test_to_request_id_bytes32_raises_on_wrong_length_bytes() -> None:
    """A ``bytes`` value of length != 32 raises rather than silently padding or truncating."""
    with pytest.raises(ValueError, match="expected 32"):
        to_request_id_bytes32(b"\xff" * 33)
    with pytest.raises(ValueError, match="expected 32"):
        to_request_id_bytes32(b"\xff" * 20)


def test_to_request_id_bytes32_raises_on_out_of_range_int() -> None:
    """An int outside the uint256 range raises via ``_encode_uint256``."""
    with pytest.raises(ValueError, match="uint256 range"):
        to_request_id_bytes32(-1)
    with pytest.raises(ValueError, match="uint256 range"):
        to_request_id_bytes32(2**256)


# ---------------------------------------------------------------------------
# send_message
# ---------------------------------------------------------------------------


def test_send_message_registers_callback_and_deadline(
    behaviour: Any,
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
) -> None:
    """send_message registers callback, error_callback, deadline, and sets in_flight_req."""
    behaviour._executing_task = {"requestId": 1}
    behaviour._request_handling_deadline = None
    params_stub.is_cold_start = True
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    mock_msg = MagicMock()

    def cb(msg: object, dlg: object) -> None:
        """No-op callback."""

    def err_cb(reason: object) -> None:
        """No-op error callback."""

    behaviour.send_message(mock_msg, fake_dialogue, cb, err_cb)
    nonce = "nonce-1"
    assert params_stub.req_to_callback[nonce] is cb
    assert params_stub.req_to_error_callback[nonce] is err_cb
    assert params_stub.in_flight_req is True
    assert nonce in params_stub.req_to_deadline


# ---------------------------------------------------------------------------
# _handle_ipfs_error
# ---------------------------------------------------------------------------


def test_handle_ipfs_error_non_timeout_sets_invalid(behaviour: Any) -> None:
    """Non-timeout IPFS errors mark the request invalid on the first attempt."""
    behaviour._handle_ipfs_error("IPFS API returned status 404")
    assert "IPFS API returned status 404" in (behaviour._ipfs_error_reason or "")
    assert behaviour._invalid_request is True


@pytest.mark.parametrize(
    "reason",
    [
        "timed out",
        "The read operation timed out",
        "<urlopen error timed out>",
        "TIMED OUT",
        "Read operation Timed Out",
    ],
)
def test_handle_ipfs_error_timeout_routes_to_retry(
    behaviour: Any, monkeypatch: Any, reason: str
) -> None:
    """Timeout-class IPFS errors route through the retry machinery."""
    behaviour._executing_task = {"requestId": 1, "request_delivery_rate": 100}
    captured: Dict[str, Any] = {}

    def fake_handle_timeout_task(error_reason: Any = None) -> None:
        captured["called"] = True
        captured["error_reason"] = error_reason

    monkeypatch.setattr(behaviour, "_handle_timeout_task", fake_handle_timeout_task)
    behaviour._handle_ipfs_error(reason)
    assert captured.get("called") is True
    assert reason in (captured.get("error_reason") or "")
    assert behaviour._invalid_request is False


def test_handle_ipfs_error_empty_reason_is_not_timeout(behaviour: Any) -> None:
    """Empty reason is not treated as a timeout; falls through to invalid path."""
    behaviour._handle_ipfs_error("")
    assert behaviour._invalid_request is True


# ---------------------------------------------------------------------------
# _get_designated_marketplace_mech_address
# ---------------------------------------------------------------------------


def test_get_designated_mech_no_marketplace_raises(
    behaviour: Any, params_stub: Any
) -> None:
    """_get_designated_marketplace_mech_address raises ValueError when none found."""
    from types import SimpleNamespace as NS

    params_stub.mech_to_config = {
        "0xmech1": NS(is_marketplace_mech=False),
        "0xmech2": NS(is_marketplace_mech=False),
    }
    with pytest.raises(ValueError, match="No marketplace mech address found"):
        behaviour._get_designated_marketplace_mech_address()


# ---------------------------------------------------------------------------
# _handle_get_task — stepping-in with unknown tool
# ---------------------------------------------------------------------------


def test_handle_get_task_stepping_in_unknown_tool_ignored(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_handle_get_task ignores task when stepping in with an unknown tool."""
    from types import SimpleNamespace as NS

    my_mech = "0xmymech"
    params_stub.mech_to_config = {
        my_mech: NS(is_marketplace_mech=True, use_dynamic_pricing=False)
    }
    other_mech = "0xothermech"
    behaviour._executing_task = {
        "requestId": 55,
        "priorityMech": other_mech,
        "request_delivery_rate": 100,
        "contract_address": "0xmech",
    }
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    msg = SimpleNamespace(
        files={"task.json": json.dumps({"prompt": "hi", "tool": "unknown_tool"})}
    )
    behaviour._handle_get_task(msg, MagicMock())
    assert 55 in behaviour._ignored_request_ids
    assert behaviour._executing_task is None


# ---------------------------------------------------------------------------
# _get_executing_task_result branches
# ---------------------------------------------------------------------------


def test_get_executing_task_result_no_task(behaviour: Any) -> None:
    """_get_executing_task_result returns None when no executing task."""
    behaviour._executing_task = None
    assert behaviour._get_executing_task_result() is None


def test_get_executing_task_result_no_async_result(behaviour: Any) -> None:
    """_get_executing_task_result returns None when async_result is None."""
    behaviour._executing_task = {"requestId": 1}
    behaviour._invalid_request = False
    behaviour._async_result = None
    assert behaviour._get_executing_task_result() is None


def test_get_executing_task_result_timeout_error(behaviour: Any) -> None:
    """_get_executing_task_result returns None on TimeoutError."""
    behaviour._executing_task = {"requestId": 1}
    behaviour._invalid_request = False
    mock_fut = MagicMock()
    mock_fut.result.side_effect = TimeoutError("expired")
    behaviour._async_result = mock_fut
    assert behaviour._get_executing_task_result() is None


def test_get_executing_task_result_exception(behaviour: Any) -> None:
    """_get_executing_task_result returns None on generic Exception."""
    behaviour._executing_task = {"requestId": 1}
    behaviour._invalid_request = False
    mock_fut = MagicMock()
    mock_fut.result.side_effect = Exception("boom")
    behaviour._async_result = mock_fut
    assert behaviour._get_executing_task_result() is None


# ---------------------------------------------------------------------------
# _handle_done_task: offchain skips IPFS and finalizes via local CID;
# onchain path keeps uploading to IPFS.
# ---------------------------------------------------------------------------


REQUEST_TEXT = "will the request text reach consensus"
LONG_FIELD = 100_000


def _seed_executing_task(
    behaviour: Any,
    params_stub: Any,
    is_offchain: bool,
    req_id: Any = 7,
) -> None:
    """Wire enough state on the behaviour for _handle_done_task to run end-to-end."""
    my_mech = params_stub.agent_mech_contract_address.lower()
    params_stub.mech_to_config = {
        my_mech: SimpleNamespace(is_marketplace_mech=True, use_dynamic_pricing=False)
    }
    behaviour._executing_task = {
        "requestId": req_id,
        "tool": "mytool",
        "is_offchain": is_offchain,
        "contract_address": params_stub.agent_mech_contract_address,
    }
    behaviour._done_task = None  # _handle_done_task assigns it
    behaviour._invalid_request = False  # default to the success shape
    behaviour._ipfs_error_reason = None
    behaviour._tools_to_package_hash = {"mytool": "bafymytool"}


def test_handle_done_task_offchain_skips_ipfs_and_finalizes_locally(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Off-chain path skips the IPFS store call and writes a locally-computed CID."""
    # Catches a mutation that flipped the gating predicate: any future change
    # that fires the IPFS upload on the off-chain branch makes this test fail
    # because send_message would then be invoked.
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=11)

    send_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda *a, **k: send_calls.append((a, k)),
    )
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", MagicMock())

    behaviour._handle_done_task(task_result=_make_success_result())

    # The IPFS store request must not have been sent.
    assert send_calls == []

    # The done_task is published with the locally-derived multihash.
    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    done = done_tasks[0]
    assert done["request_id"] == 11
    assert isinstance(done["task_result"], str) and len(done["task_result"]) > 0
    # Result string is hex (no 0x), matching the existing to_multihash output shape.
    int(done["task_result"], 16)
    assert behaviour._executing_task is None

    # Off-chain return channel: the result is persisted under
    # offchain_request_responses so /fetch_offchain_info can serve it. The
    # response never hit public IPFS, and the done_task fallback carries the
    # CID but not the result/prompt/cost_dict.
    # Post-fix, the writer stores under ``str(req_id)`` so the /fetch_offchain_info
    # str-typed wire ``request_id`` resolves against the same key type.
    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["11"]
    assert stored["status"] == "ok"
    assert stored["request_id"] == "11"
    assert isinstance(stored["content_cid"], str) and stored["content_cid"]
    # The committed object is served verbatim under "response" (envelope fields
    # hang outside it), and it carries the real tool result.
    assert stored["response"]["result"] == "prediction: yes"
    # content_cid must be reproducible by re-hashing exactly the served
    # "response" object — this is the verification contract every offchain
    # consumer (mech-client, mech-interact, historical ETL) relies on.
    recomputed = beh_mod.compute_cidv1(json.dumps(stored["response"]).encode("utf-8"))
    assert recomputed == stored["content_cid"]

    # The predict-api analytics event must be tagged ``complete`` and carry
    # the real tool result. Pre-fix, ``_build_predict_api_event`` looked
    # up ``OFFCHAIN_REQUEST_RESPONSES`` with the coerced ``int`` req_id but
    # the writer stores under ``str(req_id)``, so every successful off-chain
    # delivery landed in the lake as ``status="failed"``, ``result=None``.
    # Silent failure: the poller still saw the right answer.
    events = shared_state.get(beh_mod.PREDICT_API_EVENTS, {})
    entry = events.get(str(done["request_id"]))
    assert isinstance(entry, dict) and "written_at" in entry, events
    done_event = entry["event"]
    assert isinstance(done_event, dict), entry
    inner = done_event.get("response", {})
    assert inner.get("status") == "complete", done_event
    assert inner.get("result") == "prediction: yes", done_event
    assert "predict_api_event" not in done


def test_handle_done_task_offchain_invalid_request_settles_as_failed(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A failed off-chain task settles with status 'failed', never 'ok'."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id="req-15")
    behaviour._invalid_request = True
    behaviour._ipfs_error_reason = "tool boom"
    sent, _ = _stub_offchain_io(behaviour, monkeypatch)

    behaviour._handle_done_task(task_result=None)

    # No IPFS upload; the failure goes to settlement like an answer would.
    assert sent == []
    assert [t["request_id"] for t in shared_state[beh_mod.DONE_TASKS]] == ["req-15"]
    assert behaviour._executing_task is None
    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-15"]
    assert (stored["status"], stored["error"], stored["fault"]) == (
        "failed",
        "tool boom",
        beh_mod.FAULT_MECH,
    )


def test_handle_done_task_onchain_still_uploads_to_ipfs(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
) -> None:
    """On-chain path keeps the IPFS upload, locking in the off-chain gate."""
    # If a future refactor accidentally pulled the on-chain path through the
    # new local-CID branch, the IPFS upload would not fire and this test would
    # notice.
    _seed_executing_task(behaviour, params_stub, is_offchain=False, req_id=12)

    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda files, **k: (object(), fake_dialogue),
    )
    send_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda msg, dlg, cb, **k: send_calls.append((msg, dlg, cb)),
    )
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", MagicMock())

    behaviour._handle_done_task(task_result=None)

    assert len(send_calls) == 1
    # IPFS callback is the existing store-response handler, wrapped in a
    # functools.partial so the response dict can be threaded through.
    assert (
        _dispatch_target(send_calls[0][2]) is behaviour._handle_store_response.__func__
    )
    # The IPFS path defers finalization to the callback; done_tasks empty for now.
    assert shared_state[beh_mod.DONE_TASKS] == []


def _onchain_e2e_setup(
    behaviour: Any,
    monkeypatch: Any,
    fake_dialogue: Any,
) -> list:
    """Common send_message / metrics / to_v1 monkeypatches for the on-chain E2E tests.

    :param behaviour: the TaskExecutionBehaviour instance under test.
    :param monkeypatch: pytest monkeypatch fixture.
    :param fake_dialogue: fake IPFS dialogue for the store request.
    :return: a list the send_message stub appends captured callbacks into.
    """
    captured_callback: list = []
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_store_file_req",
        lambda files, **k: (object(), fake_dialogue),
    )
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda msg, dlg, cb, **k: captured_callback.append(cb),
    )
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", MagicMock())
    monkeypatch.setattr(beh_mod, "to_v1", lambda x: x)
    return captured_callback


@pytest.mark.parametrize(
    (
        "invalid",
        "task_result_factory",
        "ipfs_error_reason",
        "expected_event_result",
        "expected_event_status",
        "expected_event_error",
    ),
    [
        (
            False,
            lambda: _make_success_result(),
            None,
            "prediction: yes",
            "complete",
            None,
        ),
        (True, lambda: None, "tool boom", None, "failed", "tool boom"),
    ],
    ids=["success", "invalid_request_failure"],
)
def test_handle_done_task_onchain_end_to_end_predict_api_event(  # noqa: PLR0913
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
    invalid: bool,
    task_result_factory: Any,
    ipfs_error_reason: Any,
    expected_event_result: Any,
    expected_event_status: str,
    expected_event_error: Any,
) -> None:
    """On-chain finalize threads the tool response into the predict-api event without touching shared-state."""
    req_id = 12
    _seed_executing_task(behaviour, params_stub, is_offchain=False, req_id=req_id)
    behaviour._invalid_request = invalid
    behaviour._ipfs_error_reason = ipfs_error_reason

    captured_callback = _onchain_e2e_setup(behaviour, monkeypatch, fake_dialogue)

    behaviour._handle_done_task(task_result=task_result_factory())

    assert len(captured_callback) == 1
    captured_callback[0](SimpleNamespace(ipfs_hash="bafyfakecid"), MagicMock())

    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert "predict_api_event" not in done_tasks[0]
    events = shared_state.get(beh_mod.PREDICT_API_EVENTS, {})
    entry = events[str(done_tasks[0]["request_id"])]
    assert "written_at" in entry
    event = entry["event"]
    assert event["response"]["result"] == expected_event_result
    assert event["response"]["status"] == expected_event_status
    assert event["response"]["error"] == expected_event_error

    # Nothing about the on-chain path may leave state in the off-chain envelope
    # slot; that slot belongs to the polling endpoint and admission ledger.
    assert str(req_id) not in shared_state.get(beh_mod.OFFCHAIN_REQUEST_RESPONSES, {})


def test_handle_store_response_stale_callback_is_dropped(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
) -> None:
    """A store callback captured for one request but landing after the task slot was reassigned must no-op."""
    # Seed task A, run through _handle_done_task so the callback is bound to req_id=A.
    _seed_executing_task(behaviour, params_stub, is_offchain=False, req_id=100)
    captured_callback = _onchain_e2e_setup(behaviour, monkeypatch, fake_dialogue)
    behaviour._handle_done_task(task_result=_make_success_result())
    assert len(captured_callback) == 1

    # Simulate a timeout + task swap: the slot now holds task B (req_id=200).
    _seed_executing_task(behaviour, params_stub, is_offchain=False, req_id=200)
    behaviour._invalid_request = False
    behaviour._ipfs_error_reason = None

    # Task A's late store callback fires; it must not attribute A's response to B.
    captured_callback[0](SimpleNamespace(ipfs_hash="bafyA"), MagicMock())

    # Nothing lands under task B's id (the mis-attribution vector), and the
    # slot is left untouched so task B can finalize on its own callback later.
    assert "200" not in shared_state.get(beh_mod.OFFCHAIN_REQUEST_RESPONSES, {})
    assert shared_state[beh_mod.DONE_TASKS] == []
    assert behaviour._executing_task["requestId"] == 200


def test_handle_store_response_invalid_done_task_does_not_leak_envelope(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
) -> None:
    """Callback for an on-chain task whose done_task got cleared must leave shared-state untouched."""
    _seed_executing_task(behaviour, params_stub, is_offchain=False, req_id=42)
    captured_callback = _onchain_e2e_setup(behaviour, monkeypatch, fake_dialogue)
    behaviour._handle_done_task(task_result=_make_success_result())

    # Clear _done_task, forcing the invalid-done_task early return in _finalize_done_task.
    behaviour._done_task = None

    captured_callback[0](SimpleNamespace(ipfs_hash="bafyfakecid"), MagicMock())

    # No envelope leaked into the off-chain slot, and no done_task published.
    assert "42" not in shared_state.get(beh_mod.OFFCHAIN_REQUEST_RESPONSES, {})
    assert shared_state[beh_mod.DONE_TASKS] == []


def test_handle_done_task_onchain_use_offchain_false_leaves_shared_state_clean(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
) -> None:
    """With ``use_offchain`` off, the on-chain path emits no predict-api event and touches no shared-state envelope."""
    params_stub.use_offchain = False
    _seed_executing_task(behaviour, params_stub, is_offchain=False, req_id=77)
    captured_callback = _onchain_e2e_setup(behaviour, monkeypatch, fake_dialogue)

    behaviour._handle_done_task(task_result=_make_success_result())
    assert len(captured_callback) == 1
    captured_callback[0](SimpleNamespace(ipfs_hash="bafyfakecid"), MagicMock())

    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert "predict_api_event" not in done_tasks[0]
    assert "77" not in shared_state.get(beh_mod.OFFCHAIN_REQUEST_RESPONSES, {})


# ---------------------------------------------------------------------------
# _handle_store_response branches
# ---------------------------------------------------------------------------


def test_handle_store_response_no_executing_task(
    behaviour: Any, monkeypatch: Any
) -> None:
    """_handle_store_response logs error and returns early when no executing task."""
    behaviour._executing_task = None
    monkeypatch.setattr(beh_mod, "to_v1", lambda x: x)
    msg = SimpleNamespace(ipfs_hash="bafybeiabc")
    behaviour._handle_store_response(msg, MagicMock())  # should not raise


def test_handle_store_response_invalid_done_task_resets_state(
    behaviour: Any, monkeypatch: Any
) -> None:
    """_handle_store_response resets all state when done_task is None."""
    behaviour._executing_task = {"requestId": 1}
    behaviour._done_task = None
    monkeypatch.setattr(beh_mod, "to_v1", lambda x: x)
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    msg = SimpleNamespace(ipfs_hash="bafybeiabc")
    behaviour._handle_store_response(msg, MagicMock())
    assert behaviour._executing_task is None
    assert behaviour._done_task is None


def test_handle_done_task_offchain_oversized_settles_a_mech_fault_failure(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A response too large to address settles as a small mech-fault failure."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id="req-13")
    monkeypatch.setattr(
        beh_mod,
        "compute_cidv1",
        MagicMock(side_effect=[ValueError("exceeds single-block bound"), "bafysmall"]),
    )
    monkeypatch.setattr(beh_mod, "to_multihash", lambda x: f"mh:{x}")
    _stub_offchain_io(behaviour, monkeypatch)

    behaviour._handle_done_task(task_result=_make_success_result())

    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-13"]
    assert (stored["status"], stored["fault"]) == ("failed", beh_mod.FAULT_MECH)
    assert stored["error"] == "cid computation failed: exceeds single-block bound"
    assert stored["content_cid"] == "bafysmall"
    assert set(stored["response"]) == {
        "schema_version",
        "requestId",
        "tool",
        "executed_at",
        "result",
        "error",
        "fault",
    }
    assert shared_state[beh_mod.DONE_TASKS][0]["task_result"] == "mh:bafysmall"


def test_handle_done_task_offchain_unaddressable_failure_is_rejected(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """If even the failure response cannot be addressed, the request is rejected."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id="req-13")
    monkeypatch.setattr(
        beh_mod, "compute_cidv1", MagicMock(side_effect=ValueError("bound"))
    )
    sent, _ = _stub_offchain_io(behaviour, monkeypatch)

    behaviour._handle_done_task(task_result=None)

    assert sent == []
    assert shared_state[beh_mod.DONE_TASKS] == []
    assert behaviour._executing_task is None
    rejection = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-13"]
    assert rejection["status"] == "rejected"


def test_handle_done_task_offchain_clears_in_memory_request(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A successful off-chain delivery clears the buffered in_memory request."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id="req-14")
    shared_state[beh_mod.IN_MEMORY_REQUESTS] = {"req-14": "buffered-ipfs-data"}
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: None)
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", MagicMock())

    behaviour._handle_done_task(task_result=_make_success_result())

    assert "req-14" not in shared_state[beh_mod.IN_MEMORY_REQUESTS]
    assert behaviour._executing_task is None


def test_handle_done_task_offchain_clears_str_keyed_in_memory_request_with_int_req_id(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Post-ingress coercion: the pop must ``str(req_id)`` or the buffer leaks.

    The HTTP handler writes ``in_memory_requests[str(request_id)]``
    (``handlers.py`` — ``Dict[str, str]``), while ``_executing_task``
    now carries ``requestId`` as ``int`` for off-chain tasks (ingress
    coercion at ``handlers._enqueue_offchain_request``). The pop in
    ``_finalize_done_task`` therefore has to ``str(req_id)`` — a bare
    ``req_id`` (``int``) silently misses on a ``str``-keyed dict and
    every off-chain request leaks its full request JSON into shared
    state for the process lifetime.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=1400)
    # Handler-side shape: str key, ipfs_data value.
    shared_state[beh_mod.IN_MEMORY_REQUESTS] = {"1400": "buffered-ipfs-data"}
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: None)
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", MagicMock())

    behaviour._handle_done_task(task_result=_make_success_result())

    assert shared_state[beh_mod.IN_MEMORY_REQUESTS] == {}
    assert behaviour._executing_task is None


@pytest.fixture
def run_offchain_request(
    behaviour: Any,
    handler_context: Any,
    http_dialogue: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    done_future: Any,
) -> Callable[..., Dict[str, Any]]:
    """Return a runner taking a signed request from the HTTP intake to a done task."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True)
    behaviour._executing_task = None
    behaviour._all_tools = {"mytool": ("", "run", {"params": {}})}
    params_stub.use_offchain = True
    handler: Any = MechHttpHandler(name="http", skill_context=handler_context)
    for network_call in (
        "start_prometheus_server",
        "_initialise_offchain_verification_constants",
    ):
        monkeypatch.setattr(handler, network_call, MagicMock())
    balance = {"status": "ok", "available_amount": 10**18}
    monkeypatch.setattr(
        handler, "_check_offchain_requester_balance", lambda **_: balance
    )
    handler.setup()
    _install_verify_ok(handler, monkeypatch)
    for metric_call in ("set_gauge", "inc_counter", "observe_histogram"):
        monkeypatch.setattr(behaviour.mech_metrics, metric_call, MagicMock())

    def _run(metadata: Dict[str, Any], **body: str) -> Dict[str, Any]:
        ipfs_data = json.dumps({"prompt": REQUEST_TEXT, "tool": "mytool", **metadata})
        request = {
            "ipfs_hash": _ipfs_hash_for(ipfs_data),
            "request_id": "1401",
            "ipfs_data": ipfs_data,
            "delivery_rate": "123",
            "sender": "0x" + "01" * 20,
            "signature": "0x" + "00" * 65,
            "nonce": "0",
        }
        handler._handle_signed_requests(
            make_http_msg({**request, **body}), http_dialogue
        )
        deliver_msg, _, transaction, callback, keychain = _make_success_result()
        result = (deliver_msg, REQUEST_TEXT, transaction, callback, keychain)
        submit = MagicMock(return_value=done_future(result))
        monkeypatch.setattr(behaviour, "_submit_task", submit)
        behaviour._execute_task()  # picks the task up and starts the tool
        behaviour._execute_task()  # collects the result
        (done,) = shared_state[beh_mod.DONE_TASKS]
        return done

    return _run


def test_finished_task_carries_no_part_of_the_request_body(
    run_offchain_request: Any, shared_state: Dict[str, Any]
) -> None:
    """The request text reaches the predict-api event but not the pooled task.

    The check is on the whole serialized task, so a copy of the text under any
    field name fails it.

    :param run_offchain_request: runner from the HTTP intake to the done task.
    :param shared_state: shared_state fixture.
    """
    done = run_offchain_request({})
    assert REQUEST_TEXT not in json.dumps(done)
    (event,) = shared_state[beh_mod.PREDICT_API_EVENTS].values()
    assert REQUEST_TEXT in json.dumps(event)


@pytest.mark.parametrize(
    "metadata, body",
    [
        ({}, {"delivery_rate": " " * LONG_FIELD + "123"}),
        ({"model": "m" * LONG_FIELD}, {}),
        ({"model": ["m" * LONG_FIELD]}, {}),
    ],
    ids=["delivery_rate", "model", "model_not_a_string"],
)
def test_finished_task_size_does_not_follow_request_field_sizes(
    run_offchain_request: Any, metadata: Dict[str, Any], body: Dict[str, str]
) -> None:
    """A long request field leaves the finished task small."""
    done = run_offchain_request(metadata, **body)
    assert done["request_id"] == 1401
    assert done["delivery_rate"] == 123
    assert len(json.dumps(done)) < LONG_FIELD // 10


@pytest.mark.parametrize(
    "metadata, model",
    [
        ({}, None),
        ({"model": None}, None),
        ({"model": "m" * beh_mod.MAX_MODEL_CHARS}, "m" * beh_mod.MAX_MODEL_CHARS),
    ],
    ids=["absent", "null", "longest"],
)
def test_accepted_model_runs_the_tool(
    behaviour: Any,
    run_offchain_request: Any,
    metadata: Dict[str, Any],
    model: Optional[str],
) -> None:
    """The model reaches the tool and the finished task unchanged."""
    done = run_offchain_request(metadata)
    assert behaviour._submit_task.call_args.kwargs["model"] == model
    assert done["model"] == model


@pytest.mark.parametrize(
    "model",
    ["m" * (beh_mod.MAX_MODEL_CHARS + 1), 7, ["m"], {"m": 1}, False],
    ids=["one_over", "int", "list", "dict", "false"],
)
def test_refused_model_is_a_client_fault(
    behaviour: Any, run_offchain_request: Any, monkeypatch: Any, model: Any
) -> None:
    """The tool does not run and the failure is put on the request."""
    failed = MagicMock(wraps=behaviour._fail_as_client_fault)
    monkeypatch.setattr(behaviour, "_fail_as_client_fault", failed)
    done = run_offchain_request({"model": model})
    behaviour._submit_task.assert_not_called()
    failed.assert_called_once_with(
        f"model must be a string of at most {beh_mod.MAX_MODEL_CHARS} characters"
    )
    assert "model" not in done


@pytest.mark.parametrize(
    "tool_chars, kept",
    [(beh_mod.MAX_TOOL_CHARS, True), (beh_mod.MAX_TOOL_CHARS + 1, False)],
    ids=["longest", "one_over"],
)
def test_onchain_task_keeps_an_unknown_tool_name_only_within_the_bound(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    tool_chars: int,
    kept: bool,
) -> None:
    """Both requests finish; the task names the tool only within the bound."""
    _seed_executing_task(behaviour, params_stub, is_offchain=False)
    priority_mech = behaviour._get_designated_marketplace_mech_address()
    behaviour._executing_task["priorityMech"] = priority_mech
    del behaviour._executing_task["tool"]  # named by the request metadata
    for metric_call in ("set_gauge", "inc_counter", "observe_histogram"):
        monkeypatch.setattr(behaviour.mech_metrics, metric_call, MagicMock())
    tool = "t" * tool_chars
    metadata = json.dumps({"prompt": REQUEST_TEXT, "tool": tool})

    behaviour._handle_get_task(
        SimpleNamespace(files={"metadata.json": metadata}), MagicMock()
    )
    behaviour._handle_done_task(behaviour._get_executing_task_result())
    behaviour._finalize_done_task(beh_mod.compute_cidv1(b"response"))

    (done,) = shared_state[beh_mod.DONE_TASKS]
    assert done["tool"] == (tool if kept else None)


def test_finalize_done_task_no_executing_task_is_safe(
    behaviour: Any, monkeypatch: Any
) -> None:
    """_finalize_done_task guards a None executing task (logs, returns, no crash)."""
    behaviour._executing_task = None
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())

    behaviour._finalize_done_task("bafysomecid")  # must not raise

    assert behaviour._executing_task is None


def test_release_outstanding_nonce_drops_sender_entry_when_last_nonce_removed() -> None:
    """Removing the last outstanding nonce for a sender pops the sender key.

    Leaving an empty ``set()`` under the sender key would still make
    the admission gate's ``len(outstanding_by_sender[sender])``
    read succeed with ``0``, but a subsequent per-sender iteration
    would visit the empty entry uselessly. Prefer the explicit pop
    so the dict shrinks back to shape on the last drain.
    """
    shared_state: Dict[str, Any] = {
        beh_mod.OUTSTANDING_NONCES_BY_SENDER: {
            "0xabc": {5, 6},
            "0xdef": {1},
        },
    }
    executing = {"sender": "0xdef", "nonce": 1}

    beh_mod._release_outstanding_nonce(shared_state, executing)

    assert "0xdef" not in shared_state[beh_mod.OUTSTANDING_NONCES_BY_SENDER]
    assert shared_state[beh_mod.OUTSTANDING_NONCES_BY_SENDER]["0xabc"] == {5, 6}


def test_release_outstanding_nonce_is_noop_when_sender_missing() -> None:
    """A finalize whose sender never appeared in the outstanding set is a no-op.

    Covers the on-chain path (which never populates the set) and any
    rollback that already cleared its own entry before finalize ran.
    """
    shared_state: Dict[str, Any] = {
        beh_mod.OUTSTANDING_NONCES_BY_SENDER: {"0xabc": {1}},
    }
    executing = {"sender": "0xzzz", "nonce": 99}

    beh_mod._release_outstanding_nonce(shared_state, executing)  # must not raise

    assert shared_state[beh_mod.OUTSTANDING_NONCES_BY_SENDER] == {"0xabc": {1}}


def test_handle_store_response_dynamic_pricing_recorded(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any], monkeypatch: Any
) -> None:
    """_handle_store_response adds dynamic_tool_cost when tools_to_pricing has the tool."""
    from types import SimpleNamespace as NS

    my_mech = params_stub.agent_mech_contract_address.lower()
    params_stub.mech_to_config = {
        my_mech: NS(is_marketplace_mech=True, use_dynamic_pricing=False)
    }
    behaviour._executing_task = {
        "requestId": 1,
        "tool": "mytool",
        "contract_address": "0xmech",
    }
    behaviour._done_task = {"request_id": 1, "tool": "mytool", "mech_address": "0xmech"}
    behaviour._tools_to_pricing = {"mytool": 100}
    monkeypatch.setattr(beh_mod, "to_v1", lambda x: x)
    monkeypatch.setattr(beh_mod, "to_multihash", lambda x: f"mh:{x}")
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    msg = SimpleNamespace(ipfs_hash="bafybeiabc")
    behaviour._handle_store_response(msg, MagicMock())
    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert done_tasks[0]["dynamic_tool_cost"] == 100


# ---------------------------------------------------------------------------
# _build_ipfs_message / _build_ipfs_store_file_req / _build_ipfs_get_file_req
# ---------------------------------------------------------------------------


def test_build_ipfs_message_returns_message_and_dialogue(behaviour: Any) -> None:
    """_build_ipfs_message calls ipfs_dialogues.create and returns its results."""
    msg, dlg = behaviour._build_ipfs_message(
        performative=beh_mod.IpfsMessage.Performative.GET_FILES,  # type: ignore
        ipfs_hash="bafybeiabc",
    )
    assert msg is not None
    assert dlg is not None


def test_build_ipfs_store_file_req_returns_pair(behaviour: Any) -> None:
    """_build_ipfs_store_file_req delegates to _build_ipfs_message correctly."""
    msg, dlg = behaviour._build_ipfs_store_file_req({"metadata.json": '{"x":1}'})
    assert msg is not None
    assert dlg is not None


def test_build_ipfs_get_file_req_returns_pair(behaviour: Any) -> None:
    """_build_ipfs_get_file_req delegates to _build_ipfs_message correctly."""
    msg, dlg = behaviour._build_ipfs_get_file_req("bafybeiabc")
    assert msg is not None
    assert dlg is not None


# ---------------------------------------------------------------------------
# _request_payment_model
# ---------------------------------------------------------------------------


def test_request_payment_model_sets_inflight(behaviour: Any, params_stub: Any) -> None:
    """_request_payment_model puts a message and sets in_flight_req."""
    params_stub.in_flight_req = False
    behaviour._request_payment_model()
    assert params_stub.in_flight_req is True


# ---------------------------------------------------------------------------
# _handle_timeout_task
# ---------------------------------------------------------------------------


def test_handle_timeout_task_no_req_id_resets_state(
    behaviour: Any, params_stub: Any
) -> None:
    """_handle_timeout_task resets state immediately when req_id is missing."""
    behaviour._executing_task = {}  # no requestId
    behaviour._async_result = MagicMock()
    behaviour._handle_timeout_task()
    assert behaviour._executing_task is None
    assert behaviour._async_result is None


def test_finalize_done_task_composition_leaves_settling_populated(
    behaviour: Any, shared_state: Any
) -> None:
    """After release + reset the entry is in settling and gone from accepted.

    The finalize path runs
    ``_release_outstanding_nonce(shared_state, executing_task)`` then
    ``self._reset_executing_task()`` back to back. The release moves
    the entry from accepted to settling; the reset then fires
    ``_discard_outstanding_nonce`` as belt-and-braces before clearing
    the slot. This test crosses the seam directly so a future change
    to ``_discard_outstanding_nonce`` that also drained settling
    would trip here rather than only trip in a full end-to-end
    settlement scenario.

    :param behaviour: pytest fixture, TaskExecutionBehaviour.
    :param shared_state: pytest fixture, initial shared_state map.
    """
    sender = "0xSenderAddress"
    shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] = {sender: {5}}
    executing_task: Dict[str, Any] = {
        "requestId": 100,
        "sender": sender,
        "nonce": 5,
        "is_offchain": True,
    }
    # Mirror the two-line finalize suffix. Slot is bound at reset time
    # so ``_discard_outstanding_nonce`` sees the same executing_task
    # dict the release just consumed.
    behaviour._executing_task = executing_task
    beh_mod._release_outstanding_nonce(shared_state, executing_task)
    behaviour._reset_executing_task()

    assert sender not in shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER]
    assert shared_state[beh_mod.SETTLING_NONCES_BY_SENDER] == {sender: {5}}


def test_release_outstanding_nonce_settling_fallback_canonicalises_to_checksum(
    shared_state: Any,
) -> None:
    """Settling fallback writes under the EIP-55 checksum key when no accepted match.

    Handler-side consumers (``_reconcile_stale_accepted`` /
    ``_reconcile_stale_settling``, dedup, cap check) do exact-lookups
    on the checksum key. A raw wire ``sender`` that is not already
    keyed in the settling map is canonicalised to the checksum form
    so it agrees with the handler-side key shape.

    :param shared_state: pytest fixture, initial shared_state map.
    """
    from eth_utils import to_checksum_address as _canonical

    lower_addr = "0xabcdefabcdef0123456789abcdefabcdef012345"
    expected_checksum = _canonical(lower_addr)
    # No prior accepted or settling entry — release exercises the
    # fallback branch that has to build the settling key from scratch.
    shared_state.setdefault(beh_mod.ACCEPTED_NONCES_BY_SENDER, {})
    shared_state.setdefault(beh_mod.SETTLING_NONCES_BY_SENDER, {})
    beh_mod._release_outstanding_nonce(
        shared_state,
        {"sender": lower_addr, "nonce": 7, "is_offchain": True},
    )
    settling = shared_state[beh_mod.SETTLING_NONCES_BY_SENDER]
    # Key is EIP-55 checksum, not the raw lowercase wire value.
    assert expected_checksum in settling
    assert lower_addr not in settling
    assert settling[expected_checksum] == {7}


def test_handle_timeout_task_adds_back_to_queue(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_handle_timeout_task re-queues the task when timeout limit is not reached."""
    behaviour._executing_task = {"requestId": 7, "request_delivery_rate": 100}
    behaviour._async_result = None
    params_stub.request_id_to_num_timeouts[7] = 0
    params_stub.timeout_limit = 3
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    behaviour._handle_timeout_task()
    assert behaviour._executing_task is None
    assert any(t.get("requestId") == 7 for t in behaviour.pending_tasks)


def test_handle_timeout_task_drops_the_tasks_pending_ipfs_request(
    behaviour: Any, params_stub: Any, fake_dialogue: Any, monkeypatch: Any
) -> None:
    """A timed-out task's IPFS request is forgotten; another request's is kept."""
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    behaviour._executing_task = {"requestId": 8, "request_delivery_rate": 100}
    behaviour._async_result = None
    params_stub.request_id_to_num_timeouts[8] = 0
    params_stub.timeout_limit = 3
    params_stub.req_to_callback["other"] = lambda *_: None
    behaviour._task_ipfs_nonce = behaviour.send_message(
        object(), fake_dialogue, lambda *_: None, lambda _reason: None
    )
    nonce = fake_dialogue.dialogue_label.dialogue_reference[0]
    assert nonce in params_stub.req_to_callback

    behaviour._handle_timeout_task()

    assert nonce not in params_stub.req_to_callback
    assert nonce not in params_stub.req_to_error_callback
    assert nonce not in params_stub.req_to_deadline
    assert "other" in params_stub.req_to_callback
    assert behaviour._task_ipfs_nonce is None


def test_handle_timeout_task_limit_reached_calls_handle_done(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_handle_timeout_task calls _handle_done_task when timeout limit is reached."""
    behaviour._executing_task = {"requestId": 9, "request_delivery_rate": 100}
    behaviour._async_result = None
    params_stub.request_id_to_num_timeouts[9] = 0
    params_stub.timeout_limit = 1
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    handle_done_calls: list = []
    monkeypatch.setattr(
        behaviour, "_handle_done_task", lambda r: handle_done_calls.append(r)
    )
    behaviour._handle_timeout_task()
    assert len(handle_done_calls) == 1


def _setup_timeout_delivery_capture(
    behaviour: Any,
    monkeypatch: Any,
    fake_dialogue: Any,
    req_id: int,
) -> list:
    """Wire up a behaviour to capture the on-chain payload from a timeout delivery.

    Sets _executing_task with enough fields for _handle_done_task to run
    the full failure path, monkeypatches the IPFS store builder and
    send_message to capture the stored payload, and returns the capture
    list so the test can assert on the final response dict.

    :param behaviour: the TaskExecutionBehaviour instance.
    :param monkeypatch: pytest monkeypatch fixture.
    :param fake_dialogue: dialogue stub to return from the fake store builder.
    :param req_id: the requestId to seed.
    :returns: list that will be populated with the parsed payload dict.
    """
    behaviour._executing_task = {
        "requestId": req_id,
        "requestIdWithNonce": f"{req_id}-nonce",
        "contract_address": "0xmech",
        "tool": "some_tool",
        "model": "gpt-4o",
        "request_delivery_rate": 100,
    }
    behaviour._tools_to_package_hash["some_tool"] = "QmHash"
    behaviour._async_result = None
    behaviour.tool_execution_start_time = time.perf_counter() - 1.0
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    stored_payloads: list = []

    def capture_store(files: Dict[str, str], **k: Any) -> Tuple[object, Any]:
        stored_payloads.append(files)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_store_file_req", capture_store)
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda msg, dlg, cb, error_cb=None: None,
    )
    return stored_payloads


def test_handle_timeout_task_limit_reached_preserves_error_reason(
    behaviour: Any, params_stub: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """Terminal on-chain result contains error_reason detail when limit reached."""
    params_stub.request_id_to_num_timeouts[11] = 0
    params_stub.timeout_limit = 1
    stored = _setup_timeout_delivery_capture(behaviour, monkeypatch, fake_dialogue, 11)
    detail = "Request data could not be retrieved from IPFS (detail: timed out)"
    behaviour._handle_timeout_task(error_reason=detail)
    assert len(stored) == 1
    payload = json.loads(stored[0]["11"])
    assert "Task timed out 1 times during execution." in payload["result"]
    assert detail in payload["result"]


def test_handle_timeout_task_limit_reached_preserves_preexisting_reason(
    behaviour: Any, params_stub: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """Pre-existing _ipfs_error_reason is preserved into the on-chain result."""
    params_stub.request_id_to_num_timeouts[12] = 0
    params_stub.timeout_limit = 1
    stored = _setup_timeout_delivery_capture(behaviour, monkeypatch, fake_dialogue, 12)
    behaviour._ipfs_error_reason = "pre-existing reason"
    behaviour._handle_timeout_task()
    assert len(stored) == 1
    payload = json.loads(stored[0]["12"])
    assert "pre-existing reason" in payload["result"]


def test_handle_timeout_task_limit_reached_no_reason_generic_message(
    behaviour: Any, params_stub: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """With no reason set, on-chain result contains the generic timeout message."""
    params_stub.request_id_to_num_timeouts[13] = 0
    params_stub.timeout_limit = 1
    stored = _setup_timeout_delivery_capture(behaviour, monkeypatch, fake_dialogue, 13)
    behaviour._ipfs_error_reason = None
    behaviour._handle_timeout_task()
    assert len(stored) == 1
    payload = json.loads(stored[0]["13"])
    assert "Task timed out 1 times during execution." in payload["result"]
    assert "Last detail:" not in payload["result"]


# ---------------------------------------------------------------------------
# _check_for_new_marketplace_reqs / _check_undelivered_reqs_marketplace
# ---------------------------------------------------------------------------


def test_check_for_new_marketplace_reqs_inflight_sets_ts(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """When inflight, _check_for_new_marketplace_reqs stamps INFLIGHT_READ_TS."""
    params_stub.in_flight_req = True
    monkeypatch.setattr(time, "time", lambda: 1234.0)
    behaviour._check_for_new_marketplace_reqs()
    assert shared_state.get(beh_mod.INFLIGHT_READ_TS) == 1234.0


def test_check_for_new_marketplace_reqs_not_poll_time(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """When polling interval not elapsed, stamps LAST_READ_ATTEMPT_TS and returns."""
    params_stub.in_flight_req = False
    marketplace_key = beh_mod.RequestType.MARKETPLACE.value
    params_stub.req_params.last_polling = {marketplace_key: 1000.0}
    params_stub.polling_interval = 300.0
    monkeypatch.setattr(time, "time", lambda: 1100.0)
    behaviour._check_for_new_marketplace_reqs()
    assert shared_state.get(beh_mod.LAST_READ_ATTEMPT_TS) == 1100.0


def test_check_for_new_marketplace_reqs_no_from_block_populates(
    behaviour: Any,
    params_stub: Any,
    monkeypatch: Any,
) -> None:
    """When from_block is None, calls _populate_from_block and returns."""
    params_stub.in_flight_req = False
    marketplace_key = beh_mod.RequestType.MARKETPLACE.value
    params_stub.req_params.last_polling = {marketplace_key: 0.0}
    params_stub.polling_interval = 0.0
    params_stub.req_params.from_block = {marketplace_key: None}
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    populate_called: list = []
    monkeypatch.setattr(
        behaviour, "_populate_from_block", lambda: populate_called.append(True)
    )
    behaviour._check_for_new_marketplace_reqs()
    assert populate_called


def test_check_for_new_marketplace_reqs_full_poll(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Full poll path raises only the read flag and stamps both read timestamps."""
    params_stub.in_flight_req = False
    params_stub.in_flight_read_req = False
    params_stub.use_mech_marketplace = True
    marketplace_key = beh_mod.RequestType.MARKETPLACE.value
    params_stub.req_params.from_block = {marketplace_key: 100}
    params_stub.req_params.last_polling = {marketplace_key: 0.0}
    params_stub.polling_interval = 0.0
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    behaviour._check_for_new_marketplace_reqs()
    assert params_stub.in_flight_read_req is True
    assert params_stub.in_flight_req is False
    assert shared_state.get(beh_mod.LAST_READ_ATTEMPT_TS) == 1000.0
    assert shared_state.get(beh_mod.INFLIGHT_READ_TS) == 1000.0


def test_check_undelivered_reqs_marketplace_non_marketplace_returns(
    behaviour: Any, params_stub: Any
) -> None:
    """_check_undelivered_reqs_marketplace returns early when not marketplace."""
    params_stub.use_mech_marketplace = False
    behaviour._check_undelivered_reqs_marketplace()  # should not raise


def test_check_undelivered_reqs_marketplace_puts_message(
    behaviour: Any, params_stub: Any
) -> None:
    """_check_undelivered_reqs_marketplace sends a contract request."""
    params_stub.use_mech_marketplace = True
    marketplace_key = beh_mod.RequestType.MARKETPLACE.value
    params_stub.req_params.from_block = {marketplace_key: 100}
    behaviour._check_undelivered_reqs_marketplace()
    assert params_stub.req_type == marketplace_key


# ---------------------------------------------------------------------------
# send_data_via_acn
# ---------------------------------------------------------------------------


def test_send_data_via_acn_puts_message(behaviour: Any) -> None:
    """send_data_via_acn creates an ACN message and puts it on the outbox."""
    # Should not raise — stub outbox and dialogues accept any message
    behaviour.send_data_via_acn("0xsender", "req-1", {"foo": "bar"})


# ---------------------------------------------------------------------------
# Remaining coverage gaps
# ---------------------------------------------------------------------------


def test_has_executing_task_timed_out_no_executing_task(behaviour: Any) -> None:
    """_has_executing_task_timed_out returns False when executing_task is None."""
    behaviour._executing_task = None
    assert behaviour._has_executing_task_timed_out() is False


def test_download_tools_skips_already_loaded_tool(
    behaviour: Any, fake_dialogue: Any, monkeypatch: Any
) -> None:
    """_download_tools skips tools already in _all_tools and fetches the next one."""
    behaviour._tools_to_package_hash = {"tool1": "h1", "tool2": "h2"}
    behaviour._all_tools = {"tool1": ("py", "run", {})}  # tool1 already loaded
    monkeypatch.setattr(
        behaviour,
        "_build_ipfs_get_file_req",
        lambda h, timeout=None: (object(), fake_dialogue),
    )
    sent: list = []
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda msg, dlg, cb: sent.append(True),
    )
    behaviour._download_tools()
    # should have fetched tool2 (the missing one), not tool1
    assert behaviour._inflight_tool_req == "tool2"
    assert len(sent) == 1


def test_handle_get_tool_loads_and_stores(behaviour: Any, monkeypatch: Any) -> None:
    """_handle_get_tool calls ComponentPackageLoader.load and stores result."""
    behaviour._inflight_tool_req = "mytool"
    fake_yaml = {"params": {"default_model": "gpt-4o"}}
    monkeypatch.setattr(
        beh_mod.ComponentPackageLoader,
        "load",
        staticmethod(lambda files: (fake_yaml, "tool_py_src", "run")),
    )
    msg = SimpleNamespace(files={"component.yaml": "...", "tool.py": "..."})
    behaviour._handle_get_tool(msg, MagicMock())
    assert "mytool" in behaviour._all_tools
    tool_py, callable_method, component_yaml = behaviour._all_tools["mytool"]
    assert tool_py == "tool_py_src"
    assert callable_method == "run"
    assert behaviour._inflight_tool_req is None


def test_populate_from_block_sets_inflight(behaviour: Any, params_stub: Any) -> None:
    """_populate_from_block sends a ledger request and sets in_flight_req."""
    params_stub.in_flight_req = False
    behaviour._populate_from_block()
    assert params_stub.in_flight_req is True


def test_get_payment_types_requests_unknown_mech(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any]
) -> None:
    """_get_payment_types makes a contract call when unknown mechs are present."""
    params_stub.in_flight_req = False
    params_stub.agent_mech_contract_address = "0xmymech"
    # payment_info is empty and the task's mech is not our own
    shared_state[beh_mod.UNPROCESSED_TIMED_OUT_TASKS] = [
        {"priorityMech": "0xothermech", "requestId": 1}
    ]
    result = behaviour._get_payment_types()
    assert result is False
    assert params_stub.in_flight_req is True


def test_filter_out_incompatible_reqs_skips_own_mech_not_in_info(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any]
) -> None:
    """_filter_out_incompatible_reqs skips task for own mech not in payment_info."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    params_stub.agent_mech_contract_address = "0xmymech"
    params_stub.step_in_list_size = 20
    # priorityMech is our own mech but not in payment_info
    # → _get_payment_types() returns True (skipped from to_request)
    # → loop runs, req_mech not in payment_info → continue
    shared_state[beh_mod.UNPROCESSED_TIMED_OUT_TASKS] = [
        {"priorityMech": "0xmymech", "requestId": 2}
    ]
    behaviour._filter_out_incompatible_reqs()
    # The task should have been dropped (not added to timed_out_tasks)
    assert shared_state[beh_mod.TIMED_OUT_TASKS] == []


def test_filter_out_incompatible_reqs_same_payment_type(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any]
) -> None:
    """_filter_out_incompatible_reqs keeps tasks with matching payment type."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    params_stub.agent_mech_contract_address = "0xother"
    params_stub.step_in_list_size = 20
    shared_state[beh_mod.PAYMENT_MODEL] = "fixed"
    shared_state[beh_mod.PAYMENT_INFO] = {"0xmech1": "fixed"}
    shared_state[beh_mod.UNPROCESSED_TIMED_OUT_TASKS] = [
        {"priorityMech": "0xmech1", "requestId": 3}
    ]
    behaviour._filter_out_incompatible_reqs()
    # Task should be moved to timed_out_tasks
    assert any(t.get("requestId") == 3 for t in shared_state[beh_mod.TIMED_OUT_TASKS])


def test_execute_task_both_queues_empty_returns_cleanly(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any]
) -> None:
    """_execute_task returns without error when both pending and timed_out are empty."""
    params_stub.in_flight_req = False
    behaviour._executing_task = None
    assert shared_state[beh_mod.PENDING_TASKS] == []
    assert shared_state[beh_mod.TIMED_OUT_TASKS] == []
    behaviour._execute_task()  # should not raise


def test_handle_timeout_task_cancels_async_result(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """_handle_timeout_task cancels the in-flight async result."""
    behaviour._executing_task = {"requestId": 11, "request_delivery_rate": 100}
    mock_fut = MagicMock()
    behaviour._async_result = mock_fut
    params_stub.request_id_to_num_timeouts[11] = 0
    params_stub.timeout_limit = 3
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    behaviour._handle_timeout_task()
    mock_fut.cancel.assert_called_once()


def test_filter_out_incompatible_reqs_warning_for_unknown_mech(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any], monkeypatch: Any
) -> None:
    """_filter_out_incompatible_reqs logs a warning when a mech has no payment info."""
    params_stub.use_mech_marketplace = True
    params_stub.agent_mech_contract_address = "0xmymech"
    params_stub.step_in_list_size = 20
    shared_state[beh_mod.UNPROCESSED_TIMED_OUT_TASKS] = [
        {"priorityMech": "0xothermech", "requestId": 99}
    ]
    # Force _get_payment_types to return True to reach the inner loop
    monkeypatch.setattr(behaviour, "_get_payment_types", lambda: True)
    # payment_info does not contain "0xothermech" → triggers warning branch
    behaviour._filter_out_incompatible_reqs()
    # task should be dropped (not added to timed_out_tasks)
    assert shared_state[beh_mod.TIMED_OUT_TASKS] == []


def test_filter_out_incompatible_reqs_different_payment_type_drops_task(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any]
) -> None:
    """_filter_out_incompatible_reqs drops tasks with mismatched payment type."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = False
    params_stub.agent_mech_contract_address = "0xother"
    params_stub.step_in_list_size = 20
    shared_state[beh_mod.PAYMENT_MODEL] = "fixed"
    shared_state[beh_mod.PAYMENT_INFO] = {
        "0xmech1": "dynamic"
    }  # different from "fixed"
    shared_state[beh_mod.UNPROCESSED_TIMED_OUT_TASKS] = [
        {"priorityMech": "0xmech1", "requestId": 4}
    ]
    behaviour._filter_out_incompatible_reqs()
    # task with mismatched payment type should be filtered out
    assert shared_state[beh_mod.TIMED_OUT_TASKS] == []


# ---------------------------------------------------------------------------
# Phase 1: Response schema enrichment (_handle_done_task)
# ---------------------------------------------------------------------------

ISO_8601_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")

SAMPLE_TOOL = "sum"
SAMPLE_TOOL_HASH = "bafybei_sample_hash"


def _call_handle_done_task(
    behaviour: Any,
    monkeypatch: Any,
    fake_dialogue: Any,
    task_result: Any = None,
    tool: str = SAMPLE_TOOL,
    tool_hash: str = SAMPLE_TOOL_HASH,
) -> Dict[str, Any]:
    """Call _handle_done_task directly and capture the stored IPFS payload.

    :param behaviour: The TaskExecutionBehaviour instance.
    :param monkeypatch: pytest monkeypatch fixture.
    :param fake_dialogue: Dialogue stub.
    :param task_result: The 5-tuple task result, or None for failure path.
    :param tool: Tool name.
    :param tool_hash: Tool IPFS hash.
    :returns: Parsed JSON response dict that would be stored to IPFS.
    """
    req_id = 999
    behaviour._executing_task = {
        "requestId": req_id,
        "requestIdWithNonce": "999-nonce",
        "contract_address": "0xmech",
        "tool": tool,
        "model": "gpt-4o",
        "params": {"temperature": 0.7},
        "is_offchain": False,
        "request_delivery_rate": 100,
    }
    behaviour._tools_to_package_hash[tool] = tool_hash
    behaviour._invalid_request = task_result is None
    behaviour.tool_execution_start_time = time.perf_counter() - 1.5

    stored_payloads: list = []

    def capture_store(files: Dict[str, str], **k: Any) -> Tuple[object, Any]:
        stored_payloads.append(files)
        return object(), fake_dialogue

    monkeypatch.setattr(behaviour, "_build_ipfs_store_file_req", capture_store)
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda msg, dlg, cb, error_cb=None: None,
    )

    behaviour._handle_done_task(task_result)

    assert len(stored_payloads) == 1
    return json.loads(stored_payloads[0][str(req_id)])


def _make_success_result() -> Tuple[str, str, Dict, SimpleNamespace, object]:
    """Build a valid 5-tuple task result for the success path."""
    token_cb = SimpleNamespace(cost_dict={"input": 10}, actual_model="gpt-4o")
    return (
        "prediction: yes",
        "Will BTC hit $100k?",
        {"tx": "0xabc"},
        token_cb,
        object(),
    )


def test_handle_done_task_success_has_schema_version(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """Success response contains schema_version matching the module constant."""
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=_make_success_result()
    )
    assert payload["schema_version"] == beh_mod.RESPONSE_SCHEMA_VERSION


def test_handle_done_task_success_has_executed_at(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """Success response contains executed_at in ISO 8601 UTC with Z suffix."""
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=_make_success_result()
    )
    assert "executed_at" in payload
    assert ISO_8601_UTC_RE.match(
        payload["executed_at"]
    ), f"executed_at is not ISO 8601 UTC: {payload['executed_at']}"


def test_handle_done_task_success_metadata_has_tool_hash(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """Success metadata contains tool_hash matching _tools_to_package_hash."""
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=_make_success_result()
    )
    assert payload["metadata"]["tool_hash"] == SAMPLE_TOOL_HASH


def test_handle_done_task_success_metadata_has_execution_latency_ms(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """Success metadata contains execution_latency_ms as a positive integer."""
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=_make_success_result()
    )
    latency = payload["metadata"]["execution_latency_ms"]
    assert isinstance(latency, int)
    assert latency >= 0


def test_handle_done_task_failure_has_schema_version_and_executed_at(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """Failure response still contains schema_version and executed_at."""
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=None
    )
    assert payload["schema_version"] == beh_mod.RESPONSE_SCHEMA_VERSION
    assert "executed_at" in payload
    assert ISO_8601_UTC_RE.match(payload["executed_at"])


def test_handle_done_task_failure_has_no_metadata(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """Failure response does not contain metadata (no spurious tool_hash/latency)."""
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=None
    )
    assert "metadata" not in payload


# --- Phase 3: Runtime params enrichment ---


def _make_success_result_with_params(
    used_params: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, Dict, SimpleNamespace, Optional[Dict[str, Any]], object]:
    """Build a valid 6-tuple task result with runtime used_params."""
    token_cb = SimpleNamespace(cost_dict={"input": 10}, actual_model="gpt-4o")
    return (
        "prediction: yes",
        "Will BTC hit $100k?",
        {"tx": "0xabc"},
        token_cb,
        used_params,
        object(),  # keychain
    )


def test_handle_done_task_success_metadata_has_runtime_params(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """When tool returns a 6-tuple with used_params, metadata.params reflects runtime values."""
    runtime_params = {"model": "gpt-4o", "temperature": 0.0, "max_tokens": 500}
    result = _make_success_result_with_params(used_params=runtime_params)
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=result
    )
    assert payload["metadata"]["params"] == runtime_params
    # must NOT be the static component.yaml params
    assert payload["metadata"]["params"] != {"temperature": 0.7}


def test_handle_done_task_success_metadata_falls_back_to_tool_params(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """When tool returns a 5-tuple (old contract), metadata.params uses component.yaml values."""
    result = _make_success_result()  # 5-tuple, no used_params
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=result
    )
    # Falls back to executing_task["params"] which is {"temperature": 0.7}
    assert payload["metadata"]["params"] == {"temperature": 0.7}


def test_handle_done_task_success_6tuple_with_none_params_falls_back(
    behaviour: Any, monkeypatch: Any, fake_dialogue: Any
) -> None:
    """A 6-tuple with used_params=None falls back to component.yaml tool_params."""
    result = _make_success_result_with_params(used_params=None)
    payload = _call_handle_done_task(
        behaviour, monkeypatch, fake_dialogue, task_result=result
    )
    # used_params is None, so falls back to executing_task["params"]
    assert payload["metadata"]["params"] == {"temperature": 0.7}


# ---------------------------------------------------------------------------
# Malformed on-chain data: defensive error handling
# ---------------------------------------------------------------------------


def test_34_byte_multihash_data_skipped_gracefully(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    monkeypatch: Any,
    disable_polling: Callable[[], None],
) -> None:
    """34-byte multihash data (0x1220 prefix) is caught and skipped, not crashed."""
    disable_polling()
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    # Real failing data from production: 34-byte raw multihash
    data_34 = (
        b"\x12\x20\xab\x80\xef\x3c\xd4\xd9\xcb\xde"
        b"\xe7\x20\xa8\x09\xb9\xa5\xf0\xc6\x50\xc9"
        b"\xf6\x57\x6c\xa4\xb4\x56\x90\x42\x7f\xfb"
        b"\x97\x24\xd8\x31"
    )
    req_id = 777
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": data_34,
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0

    send_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda *a, **k: send_calls.append(1),
    )

    params_stub.in_flight_req = False
    behaviour.act()

    # Defensive try/except catches the ValueError, marks invalid
    assert behaviour._invalid_request is True
    # No IPFS message should have been sent
    assert len(send_calls) == 0


def test_empty_ipfs_data_sets_invalid_request(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    monkeypatch: Any,
    disable_polling: Callable[[], None],
) -> None:
    """Empty bytes data triggers graceful skip via Fix 2, not a crash."""
    disable_polling()
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    req_id = 888
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": b"",
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0

    send_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda *a, **k: send_calls.append(1),
    )

    params_stub.in_flight_req = False
    behaviour.act()

    assert behaviour._invalid_request is True
    assert len(send_calls) == 0


def test_non_bytes_ipfs_data_sets_invalid_request(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    monkeypatch: Any,
    disable_polling: Callable[[], None],
) -> None:
    """Non-bytes data field (e.g. None) is caught by Fix 2."""
    disable_polling()
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    req_id = 889
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": None,
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0

    send_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda *a, **k: send_calls.append(1),
    )

    params_stub.in_flight_req = False
    behaviour.act()

    assert behaviour._invalid_request is True
    assert len(send_calls) == 0


def test_malformed_ipfs_content_sets_invalid_request(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """Non-JSON IPFS content is caught and marked invalid."""
    patch_ipfs_multihash()
    disable_polling()
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    req_id = 999
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": b"valid-pointer",
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0

    # Return garbage (non-JSON) from IPFS
    garbage_response = SimpleNamespace(files={"task.json": "NOT VALID JSON {{{"})

    def answer_with_content(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        callback(garbage_response, dlg)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    params_stub.in_flight_req = False
    behaviour.act()
    _answer_download(params_stub, answer_with_content)
    params_stub.in_flight_req = False
    behaviour.act()

    assert behaviour._invalid_request is True


def test_empty_ipfs_files_sets_invalid_request(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """Empty files dict from IPFS is caught and marked invalid."""
    patch_ipfs_multihash()
    disable_polling()
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    req_id = 1000
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": b"valid-pointer",
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0

    # Return empty files from IPFS → IndexError on [0]
    empty_response = SimpleNamespace(files={})

    def answer_with_content(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Callable[[str], None],
    ) -> None:
        callback(empty_response, dlg)

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )

    params_stub.in_flight_req = False
    behaviour.act()
    _answer_download(params_stub, answer_with_content)
    params_stub.in_flight_req = False
    behaviour.act()

    assert behaviour._invalid_request is True


def test_valid_32_byte_data_still_works(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    fake_dialogue: Any,
    monkeypatch: Any,
    patch_ipfs_multihash: Callable[[], None],
    disable_polling: Callable[[], None],
) -> None:
    """Normal 32-byte data still processes correctly after the defensive fix."""
    patch_ipfs_multihash()
    disable_polling()
    monkeypatch.setattr(behaviour, "_ensure_payment_model", lambda: True)

    req_id = 42
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": req_id,
            "request_delivery_rate": 100,
            "data": b"\xa2" * 32,  # standard 32-byte digest
            "contract_address": "0xmech",
        }
    )
    params_stub.request_id_to_num_timeouts[req_id] = 0

    send_calls: list = []

    def send_message_stub(
        msg: Any,
        dlg: Any,
        callback: Callable[[Any, Any], None],
        error_callback: Any = None,
    ) -> None:
        send_calls.append(1)
        params_stub.in_flight_req = True

    monkeypatch.setattr(
        behaviour, "_build_ipfs_get_file_req", lambda *a, **k: (object(), fake_dialogue)
    )
    monkeypatch.setattr(behaviour, "send_message", send_message_stub)

    params_stub.in_flight_req = False
    behaviour.act()

    # Should NOT be marked invalid — normal path
    assert behaviour._invalid_request is False
    # The request data download was started, outside the task slot
    assert len(params_stub.background_ipfs_nonces) == 1
    assert send_calls == []


# ---------------------------------------------------------------------------
# IPFS task payload size cap
# ---------------------------------------------------------------------------


def test_handle_get_task_rejects_oversized_ipfs_payload(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """IPFS payload above cap is rejected before JSON parsing runs."""
    behaviour._executing_task = {"requestId": 99}
    behaviour._request_handling_deadline = None
    behaviour._invalid_request = False

    padding = "x" * (beh_mod.IPFS_MAX_TASK_BYTES + 1)
    payload = json.dumps({"prompt": padding, "tool": "sum"})
    msg = SimpleNamespace(files={"task.json": payload})

    loads_calls: list = []
    original_loads = beh_mod.json.loads

    def spy_loads(*args: Any, **kwargs: Any) -> Any:
        loads_calls.append(args)
        return original_loads(*args, **kwargs)

    monkeypatch.setattr(beh_mod.json, "loads", spy_loads)

    behaviour._handle_get_task(msg, MagicMock())

    assert behaviour._invalid_request is True
    assert loads_calls == [], "json.loads was called despite oversized payload"


# ---------------------------------------------------------------------------
# task_data prompt type and length validation
# ---------------------------------------------------------------------------


def _track_mech_lookup(calls: list) -> Callable[[], str]:
    """Return a stub for _get_designated_marketplace_mech_address that records calls."""

    def _lookup() -> str:
        calls.append(True)
        return "0xmech"

    return _lookup


def test_handle_get_task_rejects_non_string_prompt(
    behaviour: Any, monkeypatch: Any
) -> None:
    """Non-string prompt is rejected before the designated-mech lookup runs."""
    behaviour._executing_task = {"requestId": 7}
    behaviour._request_handling_deadline = None
    behaviour._invalid_request = False

    mech_lookup_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "_get_designated_marketplace_mech_address",
        _track_mech_lookup(mech_lookup_calls),
    )

    payload = json.dumps({"prompt": {"nested": "dict"}, "tool": "sum"})
    msg = SimpleNamespace(files={"task.json": payload})

    behaviour._handle_get_task(msg, MagicMock())

    assert behaviour._invalid_request is True
    assert mech_lookup_calls == [], "type check did not gate the happy path"


def test_handle_get_task_rejects_prompt_over_cap(
    behaviour: Any, monkeypatch: Any
) -> None:
    """Oversized prompt is rejected before the designated-mech lookup runs."""
    behaviour._executing_task = {"requestId": 8}
    behaviour._request_handling_deadline = None
    behaviour._invalid_request = False

    mech_lookup_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "_get_designated_marketplace_mech_address",
        _track_mech_lookup(mech_lookup_calls),
    )

    huge_prompt = "A" * (DEFAULT_MAX_PROMPT_BYTES + 1)
    payload = json.dumps({"prompt": huge_prompt, "tool": "sum"})
    msg = SimpleNamespace(files={"task.json": payload})

    behaviour._handle_get_task(msg, MagicMock())

    assert behaviour._invalid_request is True
    assert mech_lookup_calls == [], "prompt cap did not gate the happy path"


def test_handle_get_task_populates_in_memory_requests(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """Validated IPFS content lands in ``in_memory_requests`` keyed by ``str(req_id)``.

    ``_build_predict_api_event`` reads content from this cache when
    constructing the analytics row. The off-chain path writes here from
    ``handlers._enqueue_offchain_request``; the on-chain path must
    write from here in ``_handle_get_task`` after content validation so
    both paths hand real content to the analytics builder instead of
    the ``[offchain request]`` fallback.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    from types import SimpleNamespace as NS

    my_mech = "0xmymech"
    params_stub.mech_to_config = {
        my_mech: NS(is_marketplace_mech=True, use_dynamic_pricing=False)
    }
    other_mech = "0xothermech"
    behaviour._executing_task = {
        "requestId": 77,
        "priorityMech": other_mech,
        "request_delivery_rate": 100,
        "contract_address": "0xmech",
    }
    behaviour._request_handling_deadline = None
    behaviour._invalid_request = False
    behaviour.context.shared_state[beh_mod.IN_MEMORY_REQUESTS] = {}
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())

    task_data = {
        "prompt": "With the given question 'Will X happen?' and the `yes` option...",
        "tool": "unknown_tool",
        "nonce": "abc123",
        "request_context": {"market_id": "0xmarket", "market_prob": "0.42"},
    }
    msg = SimpleNamespace(files={"task.json": json.dumps(task_data)})

    behaviour._handle_get_task(msg, MagicMock())

    cached = behaviour.context.shared_state[beh_mod.IN_MEMORY_REQUESTS].get("77")
    assert cached is not None, "in_memory_requests not populated for request 77"
    assert json.loads(cached) == task_data


# ---------------------------------------------------------------------------
# Configurable prompt length bound
# ---------------------------------------------------------------------------

PROMPT_BOUND_REQ_ID = 78
RAISED_MAX_PROMPT_BYTES = 250_000
ONE_BYTE_CHAR = "A"
TWO_BYTE_CHAR = "\u00e9"
HALF_DEFAULT_MAX_PROMPT = DEFAULT_MAX_PROMPT_BYTES // 2


def _feed_prompt_to_get_task(
    behaviour: Any, monkeypatch: Any, prompt: str, max_prompt_bytes: int
) -> Optional[str]:
    """Run ``_handle_get_task`` on a prompt under a configured bound.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param prompt: the prompt carried by the request metadata.
    :param max_prompt_bytes: the configured ``max_prompt_bytes``.
    :return: the request metadata cached for execution, None if it was skipped.
    """
    behaviour.params.max_prompt_bytes = max_prompt_bytes
    behaviour._executing_task = {"requestId": PROMPT_BOUND_REQ_ID}
    behaviour._request_handling_deadline = None
    behaviour._invalid_request = False
    behaviour.context.shared_state[beh_mod.IN_MEMORY_REQUESTS] = {}
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    payload = json.dumps({"prompt": prompt, "tool": SAMPLE_TOOL})
    behaviour._handle_get_task(
        SimpleNamespace(files={"task.json": payload}), MagicMock()
    )
    return behaviour.context.shared_state[beh_mod.IN_MEMORY_REQUESTS].get(
        str(PROMPT_BOUND_REQ_ID)
    )


@pytest.mark.parametrize(
    "prompt, max_prompt_bytes",
    [
        ("", DEFAULT_MAX_PROMPT_BYTES),
        (ONE_BYTE_CHAR * DEFAULT_MAX_PROMPT_BYTES, DEFAULT_MAX_PROMPT_BYTES),
        (TWO_BYTE_CHAR * HALF_DEFAULT_MAX_PROMPT, DEFAULT_MAX_PROMPT_BYTES),
        (ONE_BYTE_CHAR * (DEFAULT_MAX_PROMPT_BYTES + 1), RAISED_MAX_PROMPT_BYTES),
        (ONE_BYTE_CHAR * RAISED_MAX_PROMPT_BYTES, RAISED_MAX_PROMPT_BYTES),
    ],
    ids=[
        "empty_default_bound",
        "at_default_bound",
        "multibyte_at_default_bound",
        "over_default_under_raised_bound",
        "at_raised_bound",
    ],
)
def test_handle_get_task_keeps_prompt_within_configured_bound(
    behaviour: Any, monkeypatch: Any, prompt: str, max_prompt_bytes: int
) -> None:
    """A prompt whose UTF-8 length is within ``max_prompt_bytes`` is kept."""
    cached = _feed_prompt_to_get_task(behaviour, monkeypatch, prompt, max_prompt_bytes)

    assert cached is not None
    assert json.loads(cached)["prompt"] == prompt


@pytest.mark.parametrize(
    "prompt, max_prompt_bytes",
    [
        (ONE_BYTE_CHAR * (DEFAULT_MAX_PROMPT_BYTES + 1), DEFAULT_MAX_PROMPT_BYTES),
        (TWO_BYTE_CHAR * (HALF_DEFAULT_MAX_PROMPT + 1), DEFAULT_MAX_PROMPT_BYTES),
        (ONE_BYTE_CHAR * (RAISED_MAX_PROMPT_BYTES + 1), RAISED_MAX_PROMPT_BYTES),
        (ONE_BYTE_CHAR * 2, 1),
    ],
    ids=[
        "one_byte_over_default_bound",
        "multibyte_over_default_bound_in_bytes_only",
        "one_byte_over_raised_bound",
        "over_lowered_bound",
    ],
)
def test_handle_get_task_skips_prompt_over_configured_bound(
    behaviour: Any, monkeypatch: Any, prompt: str, max_prompt_bytes: int
) -> None:
    """A prompt whose UTF-8 length exceeds ``max_prompt_bytes`` is skipped."""
    cached = _feed_prompt_to_get_task(behaviour, monkeypatch, prompt, max_prompt_bytes)

    prompt_bytes = len(prompt.encode("utf-8"))
    assert cached is None
    assert behaviour._invalid_request is True
    assert behaviour._client_fault is not None
    assert behaviour._client_fault[0] == (
        f"prompt is {prompt_bytes} bytes, over the {max_prompt_bytes} byte limit"
    )


def test_build_predict_api_event_survives_parser_recursion(
    behaviour: Any, shared_state: Dict[str, Any], monkeypatch: Any
) -> None:
    """The event is still built when the request text cannot be parsed."""
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, {"prompt": "hi", "tool": SAMPLE_TOOL}
    )
    build = functools.partial(
        behaviour._build_predict_api_event,
        done_task=done_task,
        cid="bafy-cid",
        executing_task=executing_task,
    )
    assert build()["request"]["prompt"] == "hi"

    monkeypatch.setattr(json, "loads", MagicMock(side_effect=RecursionError))
    assert build()["request"]["prompt"] != "hi"


@pytest.mark.parametrize("field", ["prompt", "tool", "model"])
def test_onchain_metadata_without_utf8_encoding_is_skipped(
    behaviour: Any, params_stub: Any, monkeypatch: Any, field: str
) -> None:
    """An on-chain request UTF-8 cannot encode is skipped, not prepared."""
    _seed_executing_task(behaviour, params_stub, is_offchain=False, req_id=59)
    prepared = MagicMock()
    monkeypatch.setattr(behaviour, "_prepare_task", prepared)
    metadata = {"prompt": "hi", "tool": "mytool", field: "\ud800"}

    behaviour._handle_get_task(
        SimpleNamespace(files={"metadata.json": json.dumps(metadata)}), MagicMock()
    )

    prepared.assert_not_called()
    assert behaviour._invalid_request is True


def test_build_predict_api_event_handles_metadata_without_utf8_encoding(
    behaviour: Any, shared_state: Dict[str, Any]
) -> None:
    """The event of a refused request is built and encodes as UTF-8."""
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, {"prompt": "\ud800", "tool": SAMPLE_TOOL}
    )

    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy-cid", executing_task=executing_task
    )

    assert event["request"]["prompt"] == "[unparseable payload]"
    json.dumps(event, ensure_ascii=False).encode("utf-8")


def test_build_predict_api_event_prompt_cap_is_independent_of_request_bound(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """The event prompt stays within its own cap under a raised request bound."""
    params_stub.max_prompt_bytes = RAISED_MAX_PROMPT_BYTES
    prompt = ONE_BYTE_CHAR + TWO_BYTE_CHAR * HALF_DEFAULT_MAX_PROMPT
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, {"prompt": prompt, "tool": SAMPLE_TOOL}
    )

    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy-cid", executing_task=executing_task
    )

    # The cap falls inside the last two-byte character, which is dropped whole.
    assert event["request"]["prompt"] == prompt[:-1]
    assert (
        len(event["request"]["prompt"].encode("utf-8"))
        == beh_mod.MAX_EVENT_PROMPT_BYTES - 1
    )


# ---------------------------------------------------------------------------
# Payment-model request deadline
# ---------------------------------------------------------------------------


def test_ensure_payment_model_resets_stuck_inflight_request(
    behaviour: Any, params_stub: Any
) -> None:
    """Stale payment-model in_flight_req is cleared after PAYMENT_MODEL_REQUEST_TIMEOUT."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = True
    behaviour._payment_model_request_sent_at = (
        time.time() - beh_mod.PAYMENT_MODEL_REQUEST_TIMEOUT - 1.0
    )

    result = behaviour._ensure_payment_model()

    assert result is False
    assert params_stub.in_flight_req is False
    assert behaviour._payment_model_request_sent_at is None


def test_ensure_payment_model_does_not_reset_fresh_inflight_request(
    behaviour: Any, params_stub: Any
) -> None:
    """Fresh payment-model request is not reset before the timeout elapses."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = True
    sent_at = time.time()
    behaviour._payment_model_request_sent_at = sent_at

    result = behaviour._ensure_payment_model()

    assert result is False
    assert params_stub.in_flight_req is True
    assert behaviour._payment_model_request_sent_at == sent_at


def test_ensure_payment_model_does_not_reset_inflight_from_other_flow(
    behaviour: Any, params_stub: Any
) -> None:
    """When no payment-model timestamp exists, in_flight_req is not tampered with."""
    params_stub.use_mech_marketplace = True
    params_stub.in_flight_req = True
    behaviour._payment_model_request_sent_at = None

    result = behaviour._ensure_payment_model()

    assert result is False
    assert params_stub.in_flight_req is True


# ---------------------------------------------------------------------------
# _iso_z + _build_predict_api_event timestamp normalisation
# ---------------------------------------------------------------------------


def test_iso_z_emits_z_suffix_on_utc_datetime() -> None:
    """``_iso_z`` renders a UTC instant with the ``Z`` suffix.

    Pinning the canonical form because the server's Pydantic
    ``AwareDatetime`` round-trip emits exactly this shape; a drift back to
    ``+00:00`` (the Python default for ``isoformat``) reintroduces the
    ``batch_hash`` mismatch that dropped every offchain delivery before
    this fix landed.
    """
    from datetime import datetime, timezone

    dt = datetime(2026, 6, 25, 13, 19, 6, 651013, tzinfo=timezone.utc)
    assert beh_mod._iso_z(dt) == "2026-06-25T13:19:06.651013Z"


def test_iso_z_converts_non_utc_offset_to_utc_z() -> None:
    """A non-UTC offset is rotated to UTC, then emitted with ``Z``.

    Plain ``.replace("+00:00", "Z")`` would leave ``+05:30`` untouched and
    the canonical-JSON bytes wouldn't match the server's UTC-normalised
    re-emit. ``_iso_z`` goes through ``astimezone(utc)`` to close that gap.
    """
    from datetime import datetime, timedelta, timezone

    ist = timezone(timedelta(hours=5, minutes=30))
    dt = datetime(2026, 6, 25, 18, 49, 6, 651013, tzinfo=ist)
    # Same wall-clock instant in UTC: 18:49 IST == 13:19 UTC.
    assert beh_mod._iso_z(dt) == "2026-06-25T13:19:06.651013Z"


def test_iso_z_naive_datetime_raises() -> None:
    """A naive datetime is a programming bug; surface it loudly.

    ``astimezone`` on a naive value raises ``ValueError`` in modern Python.
    The helper is documented as taking a tz-aware value; verifying the
    raise here pins the contract so a future refactor that swaps the
    helper out doesn't silently coerce naive values to local time.
    """
    from datetime import datetime

    with pytest.raises((ValueError, OSError)):
        beh_mod._iso_z(datetime(2026, 6, 25, 13, 19, 6))


def _predict_api_event_setup(
    behaviour: Any,
    shared_state: Dict[str, Any],
    request_data: Dict[str, Any],
    response_data: Optional[Dict[str, Any]] = None,
    req_id: str = "req-z",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Wire shared_state and return the done_task and executing_task dicts."""
    # Each test varies the request/response fields without re-deriving
    # the dict shape; this helper centralises the IN_MEMORY_REQUESTS +
    # OFFCHAIN_REQUEST_RESPONSES seeding that _build_predict_api_event reads.
    if response_data is None:
        response_data = {
            "result": "p_yes=0.7",
            "schema_version": "2.0",
            "executed_at": "2026-06-25T13:19:06.953661Z",
        }
    shared_state[beh_mod.IN_MEMORY_REQUESTS] = {req_id: json.dumps(request_data)}
    shared_state.setdefault(beh_mod.OFFCHAIN_REQUEST_RESPONSES, {})[req_id] = {
        "response": response_data
    }
    done_task = {
        "request_id": req_id,
        "is_offchain": True,
        "tool": request_data.get("tool", "prediction-offline"),
    }
    executing_task = {
        "requestId": req_id,
        "request_delivery_rate": 10**16,
        "is_offchain": True,
        "sender": "0xrequester",
    }
    return done_task, executing_task


def _capture_warnings(behaviour: Any, monkeypatch: Any) -> List[str]:
    """Record the ``%``-formatted warnings logged by ``behaviour``; return the record.

    :param behaviour: the behaviour whose context logger is patched
    :param monkeypatch: pytest monkeypatch fixture
    :return: the list the recorder appends to
    """
    seen: List[str] = []

    def _warning(msg: str, *args: Any) -> None:
        seen.append(msg % args)

    monkeypatch.setattr(behaviour.context.logger, "warning", _warning)
    return seen


def test_build_predict_api_event_emits_z_on_all_timestamps(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """All three timestamps end in Z (not +00:00) on the happy path."""
    # Regression guard for the production-silent BATCH_HASH_MISMATCH bug:
    # the mech hashed events with +00:00, the server's Pydantic re-emit
    # normalised to Z, and every offchain delivery was rejected at the
    # last auth-chain step.
    request_data = {
        "prompt": "Will BTC reach $100k?",
        "tool": "prediction-offline",
        "nonce": "uuid-1",
        "requested_at": "2026-06-25T13:19:06.651013+00:00",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy-cid", executing_task=executing_task
    )
    assert event["request"]["requested_at"].endswith("Z")
    assert "+00:00" not in event["request"]["requested_at"]
    assert event["response"]["executed_at"].endswith("Z")
    assert "+00:00" not in event["response"]["executed_at"]
    assert event["response"]["delivered_at"].endswith("Z")
    assert "+00:00" not in event["response"]["delivered_at"]


def test_build_predict_api_event_normalises_non_utc_requested_at(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """A non-UTC offset on requested_at rotates to UTC, then emits Z."""
    # Plain .replace("+00:00", "Z") would leave +05:30 untouched and the
    # canonical-JSON bytes wouldn't match the server's UTC re-emit. The
    # fix routes through datetime.fromisoformat(...).astimezone(utc).
    request_data = {
        "prompt": "noon in Mumbai",
        "tool": "prediction-offline",
        # 18:49:06 IST == 13:19:06 UTC.
        "requested_at": "2026-06-25T18:49:06.651013+05:30",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy-cid", executing_task=executing_task
    )
    assert event["request"]["requested_at"] == "2026-06-25T13:19:06.651013Z"


def test_build_predict_api_event_unix_requested_at_is_z(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """A Unix-int ``requested_at`` round-trips through UTC + ``Z``."""
    request_data = {
        "prompt": "via integer",
        "tool": "prediction-offline",
        # 2026-06-25T13:19:06Z
        "requested_at": 1782393546,
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy-cid", executing_task=executing_task
    )
    assert event["request"]["requested_at"] == "2026-06-25T13:19:06Z"


def test_build_predict_api_event_z_suffix_requested_at_is_parsed(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """A ``…Z`` requested_at parses on Python 3.10 (the version-dependent case)."""
    # datetime.fromisoformat rejects a trailing Z until Python 3.11; the
    # canonical Z form is what the server emits and what JS toISOString()
    # produces, so a requester re-using the server's timestamp shape would
    # otherwise silently fall back to executed_at and lose the real
    # request time. The .replace("Z", "+00:00") guards that.
    request_data = {
        "prompt": "trailing Z",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy-cid", executing_task=executing_task
    )
    assert event["request"]["requested_at"] == "2026-06-25T13:19:06.651013Z"


@pytest.mark.parametrize(
    "value, expected",
    [
        (1782393546, "2026-06-25T13:19:06Z"),
        (1782393546.5, "2026-06-25T13:19:06.500000Z"),
        ("2026-06-25T13:19:06Z", "2026-06-25T13:19:06Z"),
        ("2026-06-25T13:19:06+00:00", "2026-06-25T13:19:06Z"),
        ("2026-06-25T18:49:06+05:30", "2026-06-25T13:19:06Z"),
        ("2026-06-25T13:19:06", "2026-06-25T13:19:06Z"),
        (None, None),
        ("", None),
        (True, None),
        (float("nan"), None),
        (float("inf"), None),
        (99_999_999_999_999, None),
        ("not-a-timestamp", None),
        ("9999-12-31T23:59:59-14:00", None),
        ("0001-01-01T00:00:00+14:00", None),
        ([1782393546], None),
    ],
    ids=[
        "unix_int",
        "unix_float",
        "iso_z",
        "iso_utc_offset",
        "iso_non_utc_offset",
        "iso_naive_as_utc",
        "none",
        "empty",
        "bool",
        "nan",
        "inf",
        "unix_out_of_range",
        "garbage",
        "iso_overflow_high",
        "iso_overflow_low",
        "wrong_type",
    ],
)
def test_parse_timestamp(value: Any, expected: Optional[str]) -> None:
    """``_parse_timestamp`` yields an aware UTC datetime or ``None``, never raises."""
    parsed = beh_mod._parse_timestamp(value)
    if expected is None:
        assert parsed is None
    else:
        assert parsed is not None
        assert parsed.tzinfo is not None
        assert beh_mod._iso_z(parsed) == expected


ENQUEUE_TS = 1782393546.0  # 2026-06-25T13:19:06Z
ENQUEUE_ISO = "2026-06-25T13:19:06Z"
BODY_ISO = "2026-06-25T13:18:00Z"
EXECUTED_ISO = "2026-06-25T13:19:36.953661Z"
# Unix seconds past the range ``datetime`` can represent on a 64-bit host.
UNIX_OUT_OF_RANGE = 99_999_999_999_999
NOW = "now"  # the builder's own clock, used when ``executed_at`` is unusable
NO_REQUESTED_AT = "No usable requested_at for req_id=req-z"


@pytest.mark.parametrize(
    "body_requested_at, enqueued_at_local, executed_at, "
    "want_requested_at, want_executed_at, want_warnings",
    [
        (None, ENQUEUE_TS, EXECUTED_ISO, ENQUEUE_ISO, EXECUTED_ISO, ()),
        (BODY_ISO, ENQUEUE_TS, EXECUTED_ISO, ENQUEUE_ISO, EXECUTED_ISO, ()),
        (
            BODY_ISO,
            "yesterday",
            EXECUTED_ISO,
            BODY_ISO,
            EXECUTED_ISO,
            ("enqueued_at_local='yesterday' ",),
        ),
        (BODY_ISO, None, EXECUTED_ISO, BODY_ISO, EXECUTED_ISO, ()),
        (None, None, EXECUTED_ISO, EXECUTED_ISO, EXECUTED_ISO, (NO_REQUESTED_AT,)),
        (
            "not-a-timestamp",
            "yesterday",
            EXECUTED_ISO,
            EXECUTED_ISO,
            EXECUTED_ISO,
            (
                "enqueued_at_local='yesterday' ",
                "requested_at='not-a-timestamp' ",
                NO_REQUESTED_AT,
            ),
        ),
        (
            "9999-12-31T23:59:59-14:00",
            None,
            EXECUTED_ISO,
            EXECUTED_ISO,
            EXECUTED_ISO,
            ("requested_at='9999-12-31T23:59:59-14:00' ", NO_REQUESTED_AT),
        ),
        (
            "0001-01-01T00:00:00+14:00",
            None,
            EXECUTED_ISO,
            EXECUTED_ISO,
            EXECUTED_ISO,
            ("requested_at='0001-01-01T00:00:00+14:00' ", NO_REQUESTED_AT),
        ),
        (
            UNIX_OUT_OF_RANGE,
            None,
            EXECUTED_ISO,
            EXECUTED_ISO,
            EXECUTED_ISO,
            (f"requested_at={UNIX_OUT_OF_RANGE} ", NO_REQUESTED_AT),
        ),
        (
            BODY_ISO,
            None,
            UNIX_OUT_OF_RANGE,
            BODY_ISO,
            NOW,
            (f"executed_at={UNIX_OUT_OF_RANGE} ",),
        ),
        (
            None,
            ENQUEUE_TS,
            "not-a-timestamp",
            ENQUEUE_ISO,
            NOW,
            ("executed_at='not-a-timestamp' ",),
        ),
        (
            None,
            None,
            "not-a-timestamp",
            NOW,
            NOW,
            ("executed_at='not-a-timestamp' ", NO_REQUESTED_AT),
        ),
    ],
    ids=[
        "enqueue_stamp_only",
        "enqueue_stamp_beats_body",
        "bad_stamp_falls_back_to_body",
        "no_stamp_uses_body",
        "nothing_uses_executed_at",
        "bad_stamp_and_bad_body_uses_executed_at",
        "body_overflow_high_uses_executed_at",
        "body_overflow_low_uses_executed_at",
        "body_unix_out_of_range_uses_executed_at",
        "executed_at_unix_out_of_range_uses_now",
        "bad_executed_at_uses_now",
        "nothing_and_bad_executed_at_uses_now",
    ],
)
def test_build_predict_api_event_timestamp_precedence(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    body_requested_at: Any,
    enqueued_at_local: Any,
    executed_at: Any,
    want_requested_at: str,
    want_executed_at: str,
    want_warnings: Tuple[str, ...],
) -> None:
    """``requested_at`` prefers the enqueue stamp, then the body, then ``executed_at``, warning on each fallback.

    :param behaviour: behaviour under test
    :param params_stub: params fixture (unused, keeps the context wired)
    :param shared_state: shared state fixture
    :param monkeypatch: pytest monkeypatch fixture
    :param body_requested_at: ``requested_at`` in the request body, or absent
    :param enqueued_at_local: receipt stamp on the executing task, or absent
    :param executed_at: ``executed_at`` in the stored response
    :param want_requested_at: expected ``requested_at`` or ``NOW``
    :param want_executed_at: expected ``executed_at`` or ``NOW``
    :param want_warnings: expected warning prefixes, in emission order
    """
    warnings = _capture_warnings(behaviour, monkeypatch)
    request_data: Dict[str, Any] = {
        "prompt": "precedence",
        "tool": "prediction-offline",
    }
    if body_requested_at is not None:
        request_data["requested_at"] = body_requested_at
    response_data = {
        "result": "p_yes=0.7",
        "schema_version": "2.0",
        "executed_at": executed_at,
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data, response_data=response_data
    )
    if enqueued_at_local is not None:
        executing_task["enqueued_at_local"] = enqueued_at_local
    event = behaviour._build_predict_api_event(
        done_task=done_task,
        cid="bafy-cid",
        executing_task=executing_task,
        response=response_data,
    )
    delivered_at = event["response"]["delivered_at"]
    assert delivered_at.endswith("Z")
    got_executed = event["response"]["executed_at"]
    if want_executed_at == NOW:
        assert got_executed == delivered_at
    else:
        assert got_executed == want_executed_at
        assert got_executed != delivered_at
    got_requested = event["request"]["requested_at"]
    if want_requested_at == NOW:
        assert got_requested == delivered_at
    else:
        assert got_requested == want_requested_at
    assert len(warnings) == len(want_warnings), warnings
    for got, want in zip(warnings, want_warnings):
        assert got.startswith(want), got


@pytest.mark.parametrize(
    "metadata, expected, warns",
    [
        ({"execution_latency_ms": 1234}, 1234, False),
        ({"execution_latency_ms": 0}, 0, False),
        ({"execution_latency_ms": 12.9}, 12, False),
        ({"execution_latency_ms": -5}, None, True),
        ({"execution_latency_ms": True}, None, True),
        ({"execution_latency_ms": "fast"}, None, True),
        ({"execution_latency_ms": float("nan")}, None, True),
        ({"execution_latency_ms": float("inf")}, None, True),
        ({}, None, False),
        (None, None, False),
    ],
    ids=[
        "int",
        "zero",
        "float_truncates",
        "negative_dropped",
        "bool_dropped",
        "string_dropped",
        "nan_dropped",
        "inf_dropped",
        "missing_key",
        "no_metadata",
    ],
)
def test_build_predict_api_event_execution_latency_ms_from_metadata(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    metadata: Optional[Dict[str, Any]],
    expected: Optional[int],
    warns: bool,
) -> None:
    """``execution_latency_ms`` comes from the metadata when valid, else NULL plus a warning.

    :param behaviour: behaviour under test
    :param params_stub: params fixture (unused, keeps the context wired)
    :param shared_state: shared state fixture
    :param monkeypatch: pytest monkeypatch fixture
    :param metadata: response metadata dict, or ``None`` for no metadata key
    :param expected: expected ``execution_latency_ms`` in the event
    :param warns: whether a warning naming the rejected value is expected
    """
    warnings = _capture_warnings(behaviour, monkeypatch)
    request_data = {"prompt": "latency", "tool": "prediction-offline"}
    response_data: Dict[str, Any] = {
        "result": "p_yes=0.7",
        "schema_version": "2.0",
        "executed_at": "2026-06-25T13:19:36Z",
    }
    if metadata is not None:
        response_data["metadata"] = metadata
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data, response_data=response_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task,
        cid="bafy-cid",
        executing_task=executing_task,
        response=response_data,
    )
    assert event["response"]["execution_latency_ms"] == expected
    latency_warnings = [w for w in warnings if w.startswith("execution_latency_ms=")]
    if warns:
        prefix = f"execution_latency_ms={(metadata or {})['execution_latency_ms']!r} "
        assert len(latency_warnings) == 1 and latency_warnings[0].startswith(prefix)
    else:
        assert latency_warnings == []


def test_build_predict_api_event_malformed_requested_at_falls_back(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """A non-ISO requested_at falls back to executed_at without crashing."""
    # Catches a malformed requester payload (manual curl, a stale client)
    # so the FSM round doesn't die on a ValueError from fromisoformat.
    # The fallback ends in Z because executed_at does.
    request_data = {
        "prompt": "garbled",
        "tool": "prediction-offline",
        "requested_at": "not-a-timestamp",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy-cid", executing_task=executing_task
    )
    assert event["request"]["requested_at"].endswith("Z")


# ---------------------------------------------------------------------------
# _execute_task offchain-skip branch
# ---------------------------------------------------------------------------


def test_execute_task_offchain_dispatches_via_handle_get_task_no_ipfs_get(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Offchain pending task dispatches via _handle_get_task with no IPFS GET."""
    # The handler short-circuits the IPFS upload but #457 left the
    # symmetric short-circuit on the get-side missing. This patch feeds a
    # synthetic IpfsMessage (the inline ipfs_data wrapped in
    # SimpleNamespace(files={"metadata.json": ...})) straight into
    # _handle_get_task instead. Asserting both halves: the synthetic
    # message reaches _handle_get_task, and send_message is never called
    # (which would be the IPFS GET).
    params_stub.in_flight_req = False
    behaviour._executing_task = None
    behaviour._invalid_request = False
    inline_payload = json.dumps(
        {"prompt": "What is 2+2?", "tool": "prediction-offline", "nonce": "u-1"}
    )
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": "req-off-1",
            "request_delivery_rate": 10**16,
            "is_offchain": True,
            "data": b"\x00" * 32,
            "ipfs_data": inline_payload,
            "sender": "0xrequester",
        }
    )
    handle_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "_handle_get_task",
        lambda msg, dlg: handle_calls.append((msg, dlg)),
    )
    send_calls: list = []
    monkeypatch.setattr(
        behaviour,
        "send_message",
        lambda *a, **k: send_calls.append((a, k)),
    )
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())

    behaviour._execute_task()

    assert len(handle_calls) == 1, "offchain branch must call _handle_get_task once"
    msg, _ = handle_calls[0]
    # Synthetic SimpleNamespace carries the inline payload under
    # metadata.json so _handle_get_task's downstream parse runs unchanged.
    assert msg.files == {"metadata.json": inline_payload}
    assert send_calls == [], "offchain branch must NOT issue an IPFS GET"


def test_execute_task_offchain_missing_ipfs_data_sets_invalid_request(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Offchain task without inline ipfs_data sets _invalid_request, no dispatch."""
    # Defensive guard: a buffered offchain task without ipfs_data is a
    # handler bug; the patch sets _invalid_request=True so the FSM cleans
    # up rather than dispatching with a None payload that would crash
    # deeper in the pipeline.
    params_stub.in_flight_req = False
    behaviour._executing_task = None
    behaviour._invalid_request = False
    shared_state[beh_mod.PENDING_TASKS].append(
        {
            "requestId": "req-off-bad",
            "request_delivery_rate": 10**16,
            "is_offchain": True,
            "data": b"\x00" * 32,
            # No ``ipfs_data`` field at all — the off-chain handler should
            # never produce this, but defend against it anyway.
            "sender": "0xrequester",
        }
    )
    handle_calls: list = []
    monkeypatch.setattr(
        behaviour, "_handle_get_task", lambda msg, dlg: handle_calls.append(1)
    )
    send_calls: list = []
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: send_calls.append(1))
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", MagicMock())

    behaviour._execute_task()

    assert behaviour._invalid_request is True
    assert handle_calls == []
    assert send_calls == []


# ---------------------------------------------------------------------------
# On-chain write path: source field on _build_predict_api_event
# ---------------------------------------------------------------------------
#
# After the on-chain write path lands, _build_predict_api_event sets a
# top-level ``source`` field on the returned event dict based on the
# task's ``is_offchain`` flag:
#   - is_offchain=True  → source="mech_offchain" (the paid HTTP path).
#   - is_offchain=False → source="mech_onchain"  (the on-chain rails).
# The predict-api server uses this field to tag both mech_requests and
# mech_responses rows for the analytics ETL. See
# ``autonolas-marketplace/docs/onchain_write_path_scope.md`` §3.


def test_build_predict_api_event_offchain_task_carries_mech_offchain_source(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """A task with ``is_offchain=True`` produces ``source='mech_offchain'``."""
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["source"] == "mech_offchain"
    # Response payload's is_offchain field still reflects the underlying
    # delivery path (kept in lock-step with the source for clarity).
    assert event["response"]["is_offchain"] is True


def test_build_predict_api_event_onchain_task_carries_mech_onchain_source(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """A task with ``is_offchain=False`` produces ``source='mech_onchain'``.

    The on-chain marketplace path lands here when the mech delivers an
    on-chain request via ``deliverMarketplaceWithSignatures``. The
    per-row response.is_offchain flag also flips false to keep the
    analytics lake's two signals (which path + which source) consistent.

    :param behaviour: the wired ``task_execution`` behaviour under test.
    :param params_stub: params fixture — indirectly consumed by
        ``_predict_api_event_setup`` to populate ``self.params`` bits.
    :param shared_state: shared_state fixture used by
        ``_predict_api_event_setup`` to build ``done_task`` / ``executing_task``.
    """
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    # Flip the flags on both halves: the source decision keys on the
    # executing_task; the response payload's is_offchain mirrors it.
    executing_task["is_offchain"] = False
    done_task["is_offchain"] = False
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["source"] == "mech_onchain"
    assert event["response"]["is_offchain"] is False


def test_build_predict_api_event_carries_request_tx_hash_on_onchain_task(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """On-chain requests thread ``executing_task['tx_hash']`` onto the event.

    The marketplace-contract wrapper captures the tx that emitted the
    ``MarketplaceRequest`` event and stashes it under
    ``executing_task['tx_hash']``. The predict-api row's
    ``request_tx_hash`` needs it so consumers can link back to
    Etherscan; without this pass-through mech-analytics rows come back
    NULL and the marketplace-app renders N/A for on-chain rows.

    :param behaviour: Behaviour under test.
    :param params_stub: Params-like namespace.
    :param shared_state: Shared-state mapping the behaviour reads from.
    """
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    executing_task["is_offchain"] = False
    executing_task["tx_hash"] = "0x" + "ab" * 32
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["request"]["request_tx_hash"] == "0x" + "ab" * 32


def test_build_predict_api_event_omits_request_tx_hash_on_offchain_task(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """Off-chain path has no on-chain request event; the field is None."""
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    # ``is_offchain=True`` remains from _predict_api_event_setup default,
    # and ``tx_hash`` is intentionally absent — matches the shape the
    # off-chain HTTP handler produces.
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["request"]["request_tx_hash"] is None


def test_build_predict_api_event_writes_hex_payment_type_from_shared_state(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """The event's ``payment_type`` is the bytes32 hex of the cached payment_model.

    Predict-api's ``mech_requests.payment_type`` was blank for 100% of
    rows because upstream contract-event readers did not attach a
    payment-type key to the task dict, and this build fell back to
    ``executing_task.get('payment_type')`` which was always absent.
    Reading from ``shared_state[PAYMENT_MODEL]`` — populated once at
    startup by the mech-type handler from the ``paymentType()`` view —
    puts the authoritative on-chain value on the event without a
    per-event contract call. Consumers (marketplace FE) map the hash to
    a human label; the pipeline carries the hash unchanged.

    :param behaviour: Behaviour under test.
    :param params_stub: Params-like namespace.
    :param shared_state: Shared-state mapping the behaviour reads from.
    """
    # 32-byte payment-model hash — the shape returned by the mech
    # contract's ``paymentType()`` view. Value is arbitrary here; the
    # invariant is that whatever is in shared_state ends up hex-encoded
    # on the event.
    payment_model_bytes = bytes.fromhex("ab" * 32)
    shared_state[beh_mod.PAYMENT_MODEL] = payment_model_bytes
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    # ``bytes.hex()`` returns lowercase hex with no ``0x`` prefix,
    # matching how the constants in
    # ``packages/valory/contracts/olas_mech/contract.py`` are declared.
    assert event["request"]["payment_type"] == "ab" * 32


def test_build_predict_api_event_writes_none_payment_type_when_shared_state_empty(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """Startup race: PAYMENT_MODEL not yet cached → ``payment_type`` is None.

    Defensive fallback for the window between agent start and the first
    ``get_mech_type`` handler response. ``_ensure_payment_model`` gates
    the ``act`` step on this cache being populated, so in the ordinary
    flow ``self.payment_model`` is bytes by the time an event is built,
    but this test pins the None-safe accessor so a regression that
    dropped the guard would not raise ``AttributeError`` on ``.hex()``.

    :param behaviour: Behaviour under test.
    :param params_stub: Params-like namespace.
    :param shared_state: Shared-state mapping the behaviour reads from.
    """
    shared_state.pop(beh_mod.PAYMENT_MODEL, None)
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["request"]["payment_type"] is None


def test_build_predict_api_event_payment_type_ignores_executing_task_key(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """A bogus ``executing_task['payment_type']`` does not shadow shared_state.

    The prior shape read ``executing_task.get('payment_type')`` and
    coerced through ``str(x or '') or None``. Nothing in the mech's
    contract readers ever populated that key in production, so the
    fallback was always None — but the coupling meant any future writer
    that put a value there would silently override the authoritative
    cache. Now the cache wins; ``executing_task`` is not consulted for
    this field.

    :param behaviour: Behaviour under test.
    :param params_stub: Params-like namespace.
    :param shared_state: Shared-state mapping the behaviour reads from.
    """
    shared_state[beh_mod.PAYMENT_MODEL] = bytes.fromhex("cd" * 32)
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    # Bogus stray key on the task — must be ignored.
    executing_task["payment_type"] = "hijacked_value"
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["request"]["payment_type"] == "cd" * 32


def test_build_predict_api_event_response_delivery_tx_hash_placeholder(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """The response leaves ``delivery_tx_hash=None`` for the post-tx enricher.

    ``_build_predict_api_event`` runs at task-finalize time, before the
    settlement tx exists. The post-tx settlement behaviour stamps every
    delivered event's ``response.delivery_tx_hash`` from
    ``synchronized_data.final_tx_hash`` before signing the batch (see
    ``task_submission_abci/behaviours.py``). This test pins the
    placeholder shape so a future refactor that stops emitting the key
    entirely gets caught.

    :param behaviour: Behaviour under test.
    :param params_stub: Params-like namespace.
    :param shared_state: Shared-state mapping the behaviour reads from.
    """
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert "delivery_tx_hash" in event["response"]
    assert event["response"]["delivery_tx_hash"] is None


def test_build_predict_api_event_placeholder_only_when_request_data_empty(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """No IPFS content received → ``[offchain request]`` placeholder.

    The pre-fix logic gated on ``request_data.get('prompt') or
    '[offchain request]'`` — that also triggered when the payload was
    present but the prompt inside was legitimately empty (e.g.
    propose-question generates its own question and has no user
    prompt). The new gate only substitutes the placeholder when
    ``request_data`` is empty at the dict level.

    :param behaviour: Behaviour under test.
    :param params_stub: Params-like namespace.
    :param shared_state: Shared-state mapping the behaviour reads from.
    """
    # Populate IN_MEMORY_REQUESTS with a task that has an empty prompt
    # only via the missing-key path: shape ``_predict_api_event_setup``
    # around no request_data at all.
    req_id = "req-empty-payload"
    shared_state[beh_mod.IN_MEMORY_REQUESTS] = {}
    shared_state.setdefault(beh_mod.OFFCHAIN_REQUEST_RESPONSES, {})[req_id] = {
        "response": {"result": "r", "executed_at": "2026-06-25T00:00:00Z"}
    }
    done_task = {"request_id": req_id, "is_offchain": True, "tool": "propose-question"}
    executing_task = {
        "requestId": req_id,
        "request_delivery_rate": 10**16,
        "is_offchain": True,
        "sender": "0xrequester",
    }
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["request"]["prompt"] == "[offchain request]"


def test_build_predict_api_event_empty_prompt_stays_empty_when_payload_present(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """Propose-question payload with ``prompt=''`` must NOT get the placeholder.

    The whole point of the fix: a real IPFS payload landed, its
    ``prompt`` field is legitimately empty (propose-question generates
    the question itself). The previous ``or`` gate misattributed
    those rows to the empty-IPFS placeholder bucket. Predict-api and
    downstream analytics tolerate ``prompt=""`` — that's the honest
    shape.

    :param behaviour: Behaviour under test.
    :param params_stub: Params-like namespace.
    :param shared_state: Shared-state mapping the behaviour reads from.
    """
    request_data = {
        "prompt": "",
        "tool": "propose-question",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["request"]["prompt"] == ""


def test_build_predict_api_event_marketplace_task_falls_back_to_requester_key(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """Marketplace-delivered tasks carry `requester` (not `sender`); requester still populates.

    Pending marketplace tasks come from
    ``MechMarketplaceContract.get_marketplace_undelivered_reqs``, which
    keys the requester as ``requester`` and carries no ``sender`` field.
    The delivered predict-api row must still populate ``request.requester``
    or the analytics-side join breaks.

    The shared ``_predict_api_event_setup`` fixture always stamps
    ``sender`` on ``executing_task`` (that's the off-chain HTTP shape).
    This test deletes it and injects ``requester`` alone, exercising the
    ``sender or requester`` fallback added in ``_build_predict_api_event``.

    :param behaviour: task_execution behaviour under test.
    :param params_stub: params fixture — consumed by
        ``_predict_api_event_setup`` to populate ``self.params`` bits.
    :param shared_state: shared_state fixture used by
        ``_predict_api_event_setup`` for ``IN_MEMORY_REQUESTS`` /
        ``OFFCHAIN_REQUEST_RESPONSES`` seeding.
    """
    request_data = {
        "prompt": "on-chain marketplace delivery",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    # Marketplace shape: only ``requester``, no ``sender``. Also flip the
    # per-row provenance so this is the on-chain path.
    del executing_task["sender"]
    executing_task["requester"] = "0xMARKETPLACE_REQUESTER"
    executing_task["is_offchain"] = False
    done_task["is_offchain"] = False
    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafy", executing_task=executing_task
    )
    assert event["request"]["requester"] == "0xMARKETPLACE_REQUESTER"
    assert event["source"] == "mech_onchain"


# ---------------------------------------------------------------------------
# content_cid / response_cid semantics on _build_predict_api_event
# ---------------------------------------------------------------------------
#
# Predict-api's ``mech_requests.content_cid`` is defined as the request-body
# CID (the CID the mech fetches the request payload from), and
# ``mech_responses.response_cid`` is the response-body CID. The builder must
# carry them under those columns, not swap them.


def test_build_predict_api_event_content_cid_is_request_cid_not_response_cid(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """``request.content_cid`` carries the request CID; ``response.response_cid`` carries the response CID."""
    request_data = {
        "prompt": "Will BTC reach $100k?",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    request_cid = "bafyREQUESTcid"
    response_cid = "bafyRESPONSEcid"
    executing_task["request_cid"] = request_cid

    event = behaviour._build_predict_api_event(
        done_task=done_task, cid=response_cid, executing_task=executing_task
    )

    assert event["request"]["content_cid"] == request_cid
    assert event["request"]["content_cid"] != response_cid
    assert event["response"]["response_cid"] == response_cid


def test_build_predict_api_event_content_cid_falls_back_to_response_cid_when_missing(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """A missing ``request_cid`` on the executing_task falls back to the response CID.

    The defensive fallback keeps the predict-api row schema-valid on an
    edge-case task shape where the request CID couldn't be derived
    (e.g. malformed on-chain ``data`` bytes surviving past the
    ``_execute_task`` guard, or a legacy path that doesn't populate
    ``request_cid``). The regular happy path is covered by the sibling
    test above; this pins the fallback so a future refactor doesn't
    silently start emitting NULL.

    :param behaviour: task_execution behaviour under test.
    :param params_stub: params fixture — consumed by
        ``_predict_api_event_setup`` to populate ``self.params`` bits.
    :param shared_state: shared_state fixture used by
        ``_predict_api_event_setup`` for ``IN_MEMORY_REQUESTS`` /
        ``OFFCHAIN_REQUEST_RESPONSES`` seeding.
    """
    request_data = {
        "prompt": "p",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    done_task, executing_task = _predict_api_event_setup(
        behaviour, shared_state, request_data
    )
    executing_task.pop("request_cid", None)

    event = behaviour._build_predict_api_event(
        done_task=done_task, cid="bafyRESPONSEcid", executing_task=executing_task
    )

    assert event["request"]["content_cid"] == "bafyRESPONSEcid"
    assert event["response"]["response_cid"] == "bafyRESPONSEcid"


# ---------------------------------------------------------------------------
# _finalize_done_task ingress gate: use_offchain drives predict_api_event
# attach vs skip. Direct-call tests on _build_predict_api_event above pass
# the builder inputs by hand and never traverse the gate, so a flag flip
# would go uncaught. These pair the gate on/off with an offchain and a
# marketplace-onchain shape to pin the exact condition
# (use_offchain AND (is_offchain OR is_marketplace_delivery)).
# ---------------------------------------------------------------------------


def _finalize_gate_setup(
    behaviour: Any,
    shared_state: Dict[str, Any],
    params_stub: Any,
    monkeypatch: Any,
    *,
    is_offchain: bool,
    is_marketplace_mech: bool,
    req_id: str = "req-gate",
) -> None:
    """Wire the minimum ``behaviour`` state for a ``_finalize_done_task`` call.

    Seeds ``_executing_task`` / ``_done_task`` in the same shape the
    happy-path ``_handle_store_response`` test does, plus
    ``IN_MEMORY_REQUESTS`` / ``OFFCHAIN_REQUEST_RESPONSES`` so
    ``_build_predict_api_event`` can produce a real event when the gate
    lets it. ``to_multihash`` is monkeypatched to a cheap prefix so
    ``_finalize_done_task`` doesn't try to run the real multihash logic.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param shared_state: shared_state fixture.
    :param params_stub: params fixture.
    :param monkeypatch: pytest monkeypatch fixture used to swap
        ``to_multihash`` and ``set_gauge``.
    :param is_offchain: value stamped on both the executing_task and
        the done_task; drives the ``is_offchain`` branch of the gate.
    :param is_marketplace_mech: value on the ``mech_to_config`` entry;
        drives the ``is_marketplace_delivery`` branch of the gate.
    :param req_id: request id used across the seeded structures.
    """
    request_data = {
        "prompt": "gate-check",
        "tool": "prediction-offline",
        "requested_at": "2026-06-25T13:19:06.651013Z",
    }
    response_data = {
        "result": "p_yes=0.7",
        "schema_version": "2.0",
        "executed_at": "2026-06-25T13:19:06.953661Z",
    }
    shared_state[beh_mod.IN_MEMORY_REQUESTS] = {req_id: json.dumps(request_data)}
    shared_state.setdefault(beh_mod.OFFCHAIN_REQUEST_RESPONSES, {})[req_id] = {
        "response": response_data
    }
    my_mech = params_stub.agent_mech_contract_address.lower()
    params_stub.mech_to_config = {
        my_mech: SimpleNamespace(
            is_marketplace_mech=is_marketplace_mech,
            use_dynamic_pricing=False,
        )
    }
    behaviour._executing_task = {
        "requestId": req_id,
        "request_delivery_rate": 10**16,
        "is_offchain": is_offchain,
        "sender": "0xrequester",
    }
    behaviour._done_task = {
        "request_id": req_id,
        "is_offchain": is_offchain,
        "tool": "prediction-offline",
        "mech_address": my_mech,
    }
    monkeypatch.setattr(beh_mod, "to_multihash", lambda x: f"mh:{x}")
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())


def test_finalize_done_task_attaches_predict_api_event_when_use_offchain_on(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """``use_offchain=True`` + off-chain HTTP delivery: event attached to done_task.

    Pins the ingress-side gate on. This is the shape the post-settlement
    behaviour then reads off ``synchronized_data.done_tasks`` after
    consensus replication.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture with ``use_offchain=True``.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    params_stub.use_offchain = True
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task("bafycid")
    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert "predict_api_event" not in done_tasks[0]
    events = shared_state.get(beh_mod.PREDICT_API_EVENTS, {})
    entry = events[str(done_tasks[0]["request_id"])]
    assert "written_at" in entry
    assert entry["event"].get("source") == "mech_offchain"


def test_finalize_done_task_attaches_cost_dict_from_response(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """The response's ``cost_dict`` lands on the done task and on the predict-api event.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture with ``use_offchain=True``.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    params_stub.use_offchain = True
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    cost_dict = {"total_cost": 0.5, "input_tokens": 10}
    behaviour._finalize_done_task("bafycid", response={"cost_dict": cost_dict})
    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert done_tasks[0]["cost_dict"] == cost_dict
    event = shared_state[beh_mod.PREDICT_API_EVENTS][str(done_tasks[0]["request_id"])]
    assert event["event"]["response"]["cost_dict"] == cost_dict


CAP_ONE_USD_6DEC = 1_000_000


def _priced_task(**extra: Any) -> Dict[str, Any]:
    """A done task shaped for ``_price_done_task``."""
    return {"request_id": "r1", **extra}


# A tool floor below the 1e16 cap the finalize gate fixture signs.
CONFIGURED_TOOL_FLOOR = 4 * 10**15


def _set_price_params(
    params_stub: Any, decimals: int = 6, fixed: int = 0, fee_bp: int = 0
) -> None:
    params_stub.payment_token_decimals = decimals
    params_stub.fixed_cost_per_request = fixed
    params_stub.marketplace_fee_bp = fee_bp


def test_price_is_measured_plus_fixed_grossed_up_for_fee(
    behaviour: Any, params_stub: Any
) -> None:
    """Price is (V + F) / (1 - fee): 0.5 USD spend, 0.012 USD share, 15% fee."""
    _set_price_params(params_stub, decimals=6, fixed=12_000, fee_bp=1500)
    task = _priced_task(cost_dict={"total_cost": 0.5})
    # (500_000 + 12_000) * 10_000 / 8_500 = 602_352.9 -> 602_353
    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == 602_353


def test_price_keeps_sub_cent_costs(behaviour: Any, params_stub: Any) -> None:
    """A 0.002 USD run is exactly 2e15 at 18 decimals, not rounded to a cent."""
    _set_price_params(params_stub, decimals=18)
    task = _priced_task(cost_dict={"total_cost": 0.002})
    assert behaviour._price_done_task(task, 10**18) == 2 * 10**15


def test_price_rounds_fee_gross_up_up(behaviour: Any, params_stub: Any) -> None:
    """A fractional grossed-up unit rounds up, never down."""
    _set_price_params(params_stub, decimals=6, fee_bp=1500)
    task = _priced_task(cost_dict={"total_cost": 0.000001})
    # 1 unit * 10_000 / 8_500 = 1.18 -> 2
    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == 2


@pytest.mark.parametrize(
    "floor, expected", [(800_000, 800_000), (10, 500_000), (500_000, 500_000)]
)
def test_price_is_the_higher_of_computed_and_floor(
    behaviour: Any, params_stub: Any, floor: int, expected: int
) -> None:
    """The tools_to_pricing floor wins when higher; the computed price otherwise."""
    _set_price_params(params_stub, decimals=6)
    task = _priced_task(cost_dict={"total_cost": 0.5}, dynamic_tool_cost=floor)
    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == expected


def test_price_clamps_to_cap_and_warns(behaviour: Any, params_stub: Any) -> None:
    """A price above the signed cap is clamped to the cap and logged."""
    _set_price_params(params_stub, decimals=6)
    behaviour.context.logger = MagicMock()
    task = _priced_task(cost_dict={"total_cost": 0.5})
    assert behaviour._price_done_task(task, 50) == 50
    behaviour.context.logger.warning.assert_called_once()


MINIMUM_CHARGE = MINIMUM_CHARGE_BASE_UNITS
SUB_CENT_COST_USD = 0.0042
SUB_CENT_COST_6DEC = 4_200
TOOL_FLOOR = 30
UNLISTED_TOOL = "unlisted-tool"
LISTED_TOOL = "listed-tool"


UNMEASURED_TOOL = "mytool"
LISTED_MINIMUM_CAP = 15_000
MECH_DELIVERY_RATE = 10_000


def _set_mech_delivery_rate(params_stub: Any, rate: Optional[int]) -> None:
    """Configure the marketplace mech's delivery rate, or none."""
    (mech,) = params_stub.mech_to_config
    params_stub.mech_to_max_delivery_rate = {} if rate is None else {mech: rate}


@pytest.mark.parametrize(
    "minimum_caps, priced, mech_rate, cap, expected",
    [
        # a listed minimum cap is charged, pricing on or off
        (
            {UNMEASURED_TOOL: LISTED_MINIMUM_CAP},
            True,
            MECH_DELIVERY_RATE,
            CAP_ONE_USD_6DEC,
            LISTED_MINIMUM_CAP,
        ),
        (
            {UNMEASURED_TOOL: LISTED_MINIMUM_CAP},
            False,
            MECH_DELIVERY_RATE,
            CAP_ONE_USD_6DEC,
            LISTED_MINIMUM_CAP,
        ),
        # a listed minimum below the mech rate is not raised to it
        ({UNMEASURED_TOOL: 500}, True, MECH_DELIVERY_RATE, CAP_ONE_USD_6DEC, 500),
        # a tool with no listed minimum keeps the mech delivery rate when priced
        ({}, True, MECH_DELIVERY_RATE, CAP_ONE_USD_6DEC, MECH_DELIVERY_RATE),
        (
            {"othertool": LISTED_MINIMUM_CAP},
            True,
            MECH_DELIVERY_RATE,
            CAP_ONE_USD_6DEC,
            MECH_DELIVERY_RATE,
        ),
        # ... and only the minimum charge with pricing off or no rate configured
        ({}, False, MECH_DELIVERY_RATE, CAP_ONE_USD_6DEC, MINIMUM_CHARGE),
        ({}, True, None, CAP_ONE_USD_6DEC, MINIMUM_CHARGE),
        # the signed cap still bounds it: exactly at, and one below
        (
            {UNMEASURED_TOOL: LISTED_MINIMUM_CAP},
            True,
            MECH_DELIVERY_RATE,
            LISTED_MINIMUM_CAP,
            LISTED_MINIMUM_CAP,
        ),
        (
            {UNMEASURED_TOOL: LISTED_MINIMUM_CAP},
            True,
            MECH_DELIVERY_RATE,
            LISTED_MINIMUM_CAP - 1,
            LISTED_MINIMUM_CAP - 1,
        ),
    ],
)
def test_unmeasured_run_without_a_floor_is_charged_the_least_accepted(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    minimum_caps: Dict[str, int],
    priced: bool,
    mech_rate: Optional[int],
    cap: int,
    expected: int,
) -> None:
    """No measured cost and no floor charges what intake accepts for the tool, up to the cap."""
    _set_price_params(params_stub)
    params_stub.tools_to_minimum_cap = dict(minimum_caps)
    _set_mech_delivery_rate(params_stub, mech_rate)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = priced
    task = _priced_task(tool=UNMEASURED_TOOL)

    assert behaviour._price_done_task(task, cap) == expected


def test_unmeasured_run_is_logged_at_info(behaviour: Any, params_stub: Any) -> None:
    """The unmeasured fallback is an expected configuration, logged at info."""
    _set_price_params(params_stub)
    behaviour.context.logger = MagicMock()

    behaviour._price_done_task(_priced_task(), CAP_ONE_USD_6DEC)

    behaviour.context.logger.warning.assert_not_called()
    (message,) = behaviour.context.logger.info.call_args.args
    assert "No measured cost or tool floor" in message


def test_measured_run_is_not_raised_to_the_least_accepted(
    behaviour: Any, params_stub: Any, shared_state: Dict[str, Any]
) -> None:
    """A measured sub-cent cost is charged as measured, below the tool's minimum cap."""
    _set_price_params(params_stub)
    params_stub.tools_to_minimum_cap = {UNMEASURED_TOOL: LISTED_MINIMUM_CAP}
    _set_mech_delivery_rate(params_stub, MECH_DELIVERY_RATE)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    task = _priced_task(
        tool=UNMEASURED_TOOL, cost_dict={"total_cost": SUB_CENT_COST_USD}
    )

    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == SUB_CENT_COST_6DEC


def test_unmeasured_run_is_charged_the_fixed_share_when_it_is_the_minimum(
    behaviour: Any, params_stub: Any
) -> None:
    """With a fixed share set, the minimum charge of an unmeasured run is that share."""
    _set_price_params(params_stub, decimals=6, fixed=12_000, fee_bp=1500)
    # 12_000 * 10_000 / 8_500 = 14_117.6 -> 14_118
    assert behaviour._price_done_task(_priced_task(), CAP_ONE_USD_6DEC) == 14_118


@pytest.mark.parametrize(
    "cost_dict, floor, cap, expected",
    [
        # measured, no floor: the measured cost, sub-cent included
        ({"total_cost": SUB_CENT_COST_USD}, None, CAP_ONE_USD_6DEC, SUB_CENT_COST_6DEC),
        # measured below a floor: the floor
        ({"total_cost": 0.00001}, TOOL_FLOOR, CAP_ONE_USD_6DEC, TOOL_FLOOR),
        # unmeasured with a floor: the floor
        (None, TOOL_FLOOR, CAP_ONE_USD_6DEC, TOOL_FLOOR),
        # unmeasured, no floor: the minimum charge
        (None, None, CAP_ONE_USD_6DEC, MINIMUM_CHARGE),
        # a cap exactly at the price is charged in full; one below clamps
        (
            {"total_cost": SUB_CENT_COST_USD},
            None,
            SUB_CENT_COST_6DEC,
            SUB_CENT_COST_6DEC,
        ),
        (
            {"total_cost": SUB_CENT_COST_USD},
            None,
            SUB_CENT_COST_6DEC - 1,
            SUB_CENT_COST_6DEC - 1,
        ),
        # a cap exactly at the minimum charge, and a cap of zero
        (None, None, MINIMUM_CHARGE, MINIMUM_CHARGE),
        (None, None, 0, 0),
    ],
)
def test_price_without_a_required_floor(
    behaviour: Any,
    params_stub: Any,
    cost_dict: Any,
    floor: Optional[int],
    cap: int,
    expected: int,
) -> None:
    """The price is the measured cost or the floor, at least the minimum charge, up to the cap."""
    _set_price_params(params_stub)
    extra: Dict[str, Any] = {}
    if cost_dict is not None:
        extra["cost_dict"] = cost_dict
    if floor is not None:
        extra["dynamic_tool_cost"] = floor
    assert behaviour._price_done_task(_priced_task(**extra), cap) == expected


@pytest.mark.parametrize(
    "cost_dict", [{}, {"total_cost": None}, {"input_cost": 0.1}, "not-a-dict", None]
)
def test_price_treats_cost_dict_without_total_as_no_cost(
    behaviour: Any, params_stub: Any, cost_dict: Any
) -> None:
    """A cost_dict without total_cost is 'no cost', so the floor applies."""
    _set_price_params(params_stub)
    task = _priced_task(cost_dict=cost_dict, dynamic_tool_cost=30)
    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == 30


def test_price_zero_cost_with_tokens_charges_only_the_fixed_share(
    behaviour: Any, params_stub: Any
) -> None:
    """A measured run that cost 0 charges F grossed up; the minimum charge when F is 0."""
    _set_price_params(params_stub, decimals=6, fixed=12_000, fee_bp=1500)
    task = _priced_task(cost_dict={"total_cost": 0.0, "total_tokens": 120})
    # 12_000 * 10_000 / 8_500 = 14_117.6 -> 14_118
    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == 14_118
    _set_price_params(params_stub, decimals=6)
    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == MINIMUM_CHARGE


def test_price_treats_an_unused_callback_as_not_measured(
    behaviour: Any, params_stub: Any
) -> None:
    """An untouched callback's zeroed dict is 'not measured': floor or minimum charge."""
    _set_price_params(params_stub, decimals=6)
    behaviour.context.logger = MagicMock()
    pristine = beh_mod.TokenCounterCallback().cost_dict
    assert (
        behaviour._price_done_task(_priced_task(cost_dict=pristine), 70)
        == MINIMUM_CHARGE
    )
    behaviour.context.logger.warning.assert_not_called()
    floored = _priced_task(cost_dict=pristine, dynamic_tool_cost=30)
    assert behaviour._price_done_task(floored, 70) == 30


def test_price_treats_an_unpriced_only_run_as_not_measured(
    behaviour: Any, params_stub: Any
) -> None:
    """A callback that only saw an unpriced model is 'not measured': floor or minimum."""
    _set_price_params(params_stub, decimals=6)
    behaviour.context.logger = MagicMock()
    callback = beh_mod.TokenCounterCallback()
    callback(
        "unknown-model-xyz", lambda text, model: 0, input_tokens=10, output_tokens=10
    )
    assert (
        behaviour._price_done_task(_priced_task(cost_dict=callback.cost_dict), 70)
        == MINIMUM_CHARGE
    )
    floored = _priced_task(cost_dict=callback.cost_dict, dynamic_tool_cost=30)
    assert behaviour._price_done_task(floored, 70) == 30


def test_price_of_an_unpriced_run_with_a_reported_cost_ignores_its_tokens(
    behaviour: Any, params_stub: Any
) -> None:
    """The tokens of an unpriced model do not change what its reported cost is charged."""
    _set_price_params(params_stub, decimals=6, fixed=12_000, fee_bp=1500)
    prices = []
    for tokens in ({}, {"input_tokens": 1_200, "output_tokens": 340}):
        callback = beh_mod.TokenCounterCallback()
        callback("unknown-model-xyz", lambda text, model: 0, call_cost=0.02, **tokens)
        task = _priced_task(cost_dict=callback.cost_dict)
        prices.append(behaviour._price_done_task(task, CAP_ONE_USD_6DEC))
    assert callback.cost_dict["total_tokens"] == 1_540
    # (20_000 + 12_000) * 10_000 / 8_500 = 37_647.05 -> 37_648
    assert prices == [37_648, 37_648]


def test_price_treats_a_partly_unpriced_run_as_not_measured(
    behaviour: Any, params_stub: Any
) -> None:
    """One priced call plus one unpriced call is not charged at the priced part alone."""
    _set_price_params(params_stub, decimals=6)
    behaviour.context.logger = MagicMock()
    callback = beh_mod.TokenCounterCallback()
    callback(
        "gpt-6.1-sol", lambda text, model: 0, input_tokens=1000, output_tokens=1000
    )
    callback(
        "unknown-model-xyz", lambda text, model: 0, input_tokens=10, output_tokens=10
    )
    assert callback.cost_dict["total_cost"] > 0
    task = _priced_task(cost_dict=callback.cost_dict, dynamic_tool_cost=30)
    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == 30
    behaviour.context.logger.warning.assert_called_once()
    assert "incomplete" in behaviour.context.logger.warning.call_args.args[0]


@pytest.mark.parametrize("total_cost", ["0.5", float("nan"), float("inf"), -0.01, True])
def test_price_ignores_unusable_total_cost(
    behaviour: Any, params_stub: Any, total_cost: Any
) -> None:
    """Unusable total_cost values are ignored with a warning, never raised on."""
    _set_price_params(params_stub, decimals=6)
    behaviour.context.logger = MagicMock()
    task = _priced_task(cost_dict={"total_cost": total_cost}, dynamic_tool_cost=30)
    assert behaviour._price_done_task(task, CAP_ONE_USD_6DEC) == 30
    behaviour.context.logger.warning.assert_called_once()


PRICING_EVENT_FIELDS = (
    "measured_cost",
    "fixed_cost",
    "marketplace_fee_bp",
    "tool_floor",
    "computed_price",
    "payment_token_decimals",
    "pricing_mode",
    "settled_at",
)


@pytest.mark.parametrize(
    "is_nvm, max_rates, expected",
    [
        (True, {}, (20_000, "nvm_floor")),
        (False, {"0xmech": 7_000}, (7_000, "onchain_max")),
        (False, {}, (CAP_ONE_USD_6DEC, "onchain_max")),
    ],
)
def test_onchain_charge_and_mode(
    behaviour: Any,
    params_stub: Any,
    monkeypatch: Any,
    is_nvm: bool,
    max_rates: Dict[str, int],
    expected: Any,
) -> None:
    """On-chain, an NVM mech charges the floor and any other mech its own max."""
    monkeypatch.setattr(behaviour, "_mech_is_nvm", lambda: is_nvm)
    params_stub.mech_to_max_delivery_rate = max_rates
    task = _priced_task(dynamic_tool_cost=20_000)
    assert (
        behaviour._charged_delivery_rate(task, False, CAP_ONE_USD_6DEC, 1) == expected
    )


@pytest.mark.parametrize(
    "pricing, expected_mode",
    [
        ({"measured_cost": None, "tool_floor": None}, "cap_and_actual"),
        ({"measured_cost": 5_000, "tool_floor": None}, "cap_and_actual"),
        ({"measured_cost": None, "tool_floor": 20_000}, "cap_and_actual"),
        ({}, "cap_and_actual"),
    ],
)
def test_offchain_mode_names_where_the_rate_came_from(
    behaviour: Any,
    shared_state: Dict[str, Any],
    pricing: Dict[str, Any],
    expected_mode: str,
) -> None:
    """With the flag on, an answered run's price is labelled ``cap_and_actual``."""
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    task = _priced_task(pricing=pricing)
    _, mode = behaviour._charged_delivery_rate(task, True, 10_000, 9_000)
    assert mode == expected_mode


def test_charge_is_unknown_without_a_signed_rate(
    behaviour: Any, params_stub: Any
) -> None:
    """No signed rate means no charge and no pricing mode."""
    assert behaviour._charged_delivery_rate(_priced_task(), True, None, None) == (
        None,
        None,
    )


def test_price_is_none_without_a_signed_rate(behaviour: Any, params_stub: Any) -> None:
    """Without a signed rate there is no cap to price against."""
    _set_price_params(params_stub)
    task = _priced_task(cost_dict={"total_cost": 0.5})
    assert behaviour._price_done_task(task, None) is None


def test_finalize_done_task_stores_price_and_reports_it(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """The price lands on the done task, the poll envelope and the predict-api event.

    The gate fixture signs a cap of 1e16 at 18 decimals; a 0.005 USD run with
    the 15% fee prices at 5e15 * 10_000 / 8_500, rounded up.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture with ``use_offchain=True``.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    params_stub.use_offchain = True
    _set_price_params(params_stub, decimals=18, fee_bp=1500)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task(
        "bafycid", response={"cost_dict": {"total_cost": 0.005}}
    )
    done_task = shared_state[beh_mod.DONE_TASKS][0]
    assert done_task["actual_delivery_rate"] == 5_882_352_941_176_471
    envelope = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-gate"]
    assert envelope["delivery_rate"] == 5_882_352_941_176_471
    event = shared_state[beh_mod.PREDICT_API_EVENTS][str(done_task["request_id"])]
    response = event["event"]["response"]
    assert response["actual_delivery_rate"] == "5882352941176471"
    assert {k: response[k] for k in PRICING_EVENT_FIELDS} == {
        "measured_cost": str(5 * 10**15),
        "fixed_cost": "0",
        "marketplace_fee_bp": 1500,
        "tool_floor": None,
        "computed_price": "5882352941176471",
        "payment_token_decimals": 18,
        "pricing_mode": "cap_and_actual",
        "settled_at": None,
    }


def test_finalize_done_task_reports_the_cap_when_the_flag_is_off(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Flag off: the stored rate and the poll envelope carry the signed cap, not the price.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    _set_price_params(params_stub, decimals=18, fee_bp=1500)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = False
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task(
        "bafycid", response={"cost_dict": {"total_cost": 0.005}}
    )
    done_task = shared_state[beh_mod.DONE_TASKS][0]
    assert done_task["actual_delivery_rate"] == 10**16
    assert done_task["pricing"]["pricing_mode"] == "signed_cap"
    envelope = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-gate"]
    assert envelope["delivery_rate"] == 10**16


@pytest.mark.parametrize("cap_and_actual", [True, False])
@pytest.mark.parametrize(
    "seeded_floor, seeded_cost_dict",
    [
        ("not-a-number", None),
        (1, None),
        ([1], None),
        (None, {"total_cost": 0.000001, "total_tokens": 5}),
        (1, {"total_cost": 0.000001, "total_tokens": 5}),
        (None, "not-a-dict"),
    ],
)
def test_finalize_done_task_prices_from_the_mech_values_only(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    cap_and_actual: bool,
    seeded_floor: Any,
    seeded_cost_dict: Any,
) -> None:
    """A floor or cost already on the task is not what the run is priced from.

    With no configured floor for the tool and no cost in the response, the
    done task carries neither field, whatever the task held before.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param cap_and_actual: whether the cap-and-actual flag is on.
    :param seeded_floor: a ``dynamic_tool_cost`` put on the task beforehand.
    :param seeded_cost_dict: a ``cost_dict`` put on the task beforehand.
    """
    _set_price_params(params_stub, decimals=18)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = cap_and_actual
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._tools_to_pricing = {}
    if seeded_floor is not None:
        behaviour._done_task["dynamic_tool_cost"] = seeded_floor
    if seeded_cost_dict is not None:
        behaviour._done_task["cost_dict"] = seeded_cost_dict

    behaviour._finalize_done_task("bafycid", response={"result": "p_yes=0.7"})

    done_task = shared_state[beh_mod.DONE_TASKS][0]
    assert "dynamic_tool_cost" not in done_task
    assert "cost_dict" not in done_task
    assert done_task["pricing"]["tool_floor"] is None
    assert done_task["pricing"]["measured_cost"] is None


def test_finalize_done_task_takes_the_floor_from_the_configured_map(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """The configured floor of the tool replaces any floor already on the task.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    _set_price_params(params_stub, decimals=18)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._tools_to_pricing = {"prediction-offline": CONFIGURED_TOOL_FLOOR}
    behaviour._done_task["dynamic_tool_cost"] = 1

    behaviour._finalize_done_task("bafycid", response={"result": "p_yes=0.7"})

    done_task = shared_state[beh_mod.DONE_TASKS][0]
    assert done_task["dynamic_tool_cost"] == CONFIGURED_TOOL_FLOOR
    assert done_task["pricing"]["tool_floor"] == CONFIGURED_TOOL_FLOOR
    assert done_task["actual_delivery_rate"] == CONFIGURED_TOOL_FLOOR


def test_flag_off_reports_the_computed_price_next_to_the_cap(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Flag off: the event charges the cap and still carries the price the run would cost.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    _set_price_params(params_stub, decimals=18, fee_bp=1500)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = False
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task(
        "bafycid", response={"cost_dict": {"total_cost": 0.005}}
    )
    done_task = shared_state[beh_mod.DONE_TASKS][0]
    event = shared_state[beh_mod.PREDICT_API_EVENTS][str(done_task["request_id"])]
    response = event["event"]["response"]
    assert response["actual_delivery_rate"] == str(10**16)
    assert response["computed_price"] == "5882352941176471"


NVM_TOKEN_PAYMENT_TYPE = bytes.fromhex(beh_mod.PAYMENT_TYPE_TOKEN_NVM)
FIXED_PRICE_PAYMENT_TYPE = bytes(32)


@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize(
    "payment_type, tools_to_pricing, max_rates, expected",
    [
        (NVM_TOKEN_PAYMENT_TYPE, {"prediction-offline": 123}, {"0xmech": 777}, 123),
        (NVM_TOKEN_PAYMENT_TYPE, {}, {"0xmech": 777}, 777),
        (FIXED_PRICE_PAYMENT_TYPE, {"prediction-offline": 123}, {"0xmech": 777}, 777),
        (FIXED_PRICE_PAYMENT_TYPE, {}, {}, 10**16),
    ],
)
def test_finalize_done_task_reports_what_the_onchain_deliver_charges(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    flag: bool,
    payment_type: bytes,
    tools_to_pricing: Dict[str, int],
    max_rates: Dict[str, int],
    expected: int,
) -> None:
    """On-chain: NVM mechs report the tool floor, every other mech its max rate.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param flag: the cap-and-actual flag, which must not matter on-chain.
    :param payment_type: the mech payment type published at boot.
    :param tools_to_pricing: the per-tool floors the behaviour is configured with.
    :param max_rates: the ``mech_to_max_delivery_rate`` param.
    :param expected: the rate settlement will charge.
    """
    params_stub.mech_to_max_delivery_rate = max_rates
    _set_price_params(params_stub, decimals=18, fee_bp=1500)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = flag
    shared_state[beh_mod.PAYMENT_MODEL] = payment_type
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=False,
        is_marketplace_mech=True,
    )
    behaviour._tools_to_pricing = tools_to_pricing
    behaviour._finalize_done_task(
        "bafycid", response={"cost_dict": {"total_cost": 0.005}}
    )
    assert shared_state[beh_mod.DONE_TASKS][0]["actual_delivery_rate"] == expected


def test_finalize_done_task_treats_a_missing_flag_as_off(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Without the shared-state flag an off-chain task is charged the signed cap.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    _set_price_params(params_stub, decimals=18, fee_bp=1500)
    shared_state.pop(beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED, None)
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task(
        "bafycid", response={"cost_dict": {"total_cost": 0.005}}
    )
    assert shared_state[beh_mod.DONE_TASKS][0]["actual_delivery_rate"] == 10**16


@pytest.mark.parametrize("decimals, warns", [(18, True), (6, False)])
def test_finalize_done_task_warns_once_on_default_decimals_with_the_flag_on(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    decimals: int,
    warns: bool,
) -> None:
    """The first flag-on off-chain price with 18 decimals logs one warning.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param decimals: the configured ``payment_token_decimals``.
    :param warns: whether the warning is expected.
    """
    _set_price_params(params_stub, decimals=decimals, fee_bp=1500)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour.context.logger = MagicMock()
    behaviour._finalize_done_task(
        "bafycid", response={"cost_dict": {"total_cost": 0.005}}
    )
    behaviour._warn_once_on_default_decimals(is_offchain=True)
    calls = [
        c
        for c in behaviour.context.logger.warning.call_args_list
        if "payment_token_decimals=18" in str(c)
    ]
    assert len(calls) == (1 if warns else 0)


@pytest.mark.parametrize(
    "response", [None, {}, {"cost_dict": None}, {"cost_dict": "not-a-dict"}]
)
def test_finalize_done_task_leaves_cost_dict_absent_without_one(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    response: Any,
) -> None:
    """No usable ``cost_dict`` on the response leaves the done_task without one.

    Settlement treats an absent key as "no measured cost" and falls back to
    the tool floor or the signed cap, so nothing must fabricate the key.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param response: the response envelope handed to ``_finalize_done_task``.
    """
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task("bafycid", response=response)
    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert "cost_dict" not in done_tasks[0]


def test_finalize_done_task_attaches_predict_api_event_on_marketplace_delivery(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """``use_offchain=True`` + on-chain marketplace delivery: event still attached.

    The gate accepts ``is_marketplace_delivery`` too, so on-chain
    marketplace tasks flow into the same predict-api write path with
    ``source='mech_onchain'``. Regression against a docstring drift
    that was suggesting the condition was marketplace-only.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture with ``use_offchain=True``.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    params_stub.use_offchain = True
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=False,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task("bafycid")
    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert "predict_api_event" not in done_tasks[0]
    events = shared_state.get(beh_mod.PREDICT_API_EVENTS, {})
    entry = events[str(done_tasks[0]["request_id"])]
    assert "written_at" in entry
    assert entry["event"].get("source") == "mech_onchain"


def test_finalize_done_task_sweeps_stale_predict_api_events_on_write(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A write drops entries older than the TTL and preserves fresh ones.

    Bounds cache growth on agents whose settlement is stuck: the
    on-write sweep runs regardless of whether a post-settlement
    prune ever fires. ``malformed`` and ``bad-written-at`` cover
    the guard branches (F4).

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture with ``use_offchain=True``.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    params_stub.use_offchain = True
    now = time.time()
    shared_state[beh_mod.PREDICT_API_EVENTS] = {
        "fresh": {"event": {"src": "off"}, "written_at": now - 60},
        "stale": {
            "event": {"src": "off"},
            "written_at": now - beh_mod.PREDICT_API_EVENT_TTL_SECONDS - 60,
        },
        "malformed": "not-a-dict",
        "bad-written-at": {"event": {"src": "off"}, "written_at": "yesterday"},
    }
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    fresh_req_id = str(behaviour._done_task["request_id"])
    behaviour._finalize_done_task("bafycid")
    events = shared_state[beh_mod.PREDICT_API_EVENTS]
    assert "fresh" in events
    assert "stale" not in events
    assert "malformed" not in events
    assert "bad-written-at" not in events
    assert fresh_req_id in events


def test_finalize_done_task_omits_predict_api_event_when_use_offchain_off(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """``use_offchain=False``: no ``predict_api_event`` on the done_task even for an off-chain HTTP delivery.

    The Phase-1 dark ship promise: nothing rides consensus replication
    when the flag is off. Pairs with the egress-side gate test in
    ``task_submission_abci/tests/test_onchain_write_path.py``.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture, flipped to ``use_offchain=False`` here.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    params_stub.use_offchain = False
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task("bafycid")
    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert "predict_api_event" not in done_tasks[0]
    assert not shared_state.get(beh_mod.PREDICT_API_EVENTS)


# ---------------------------------------------------------------------------
# Round-5 review: outstanding-nonce lifecycle across accepted / settling /
# rejected paths, and the tool-not-installed drop for off-chain tasks.
# ---------------------------------------------------------------------------


def test_release_outstanding_nonce_moves_accepted_to_settling(
    shared_state: Any,
) -> None:
    """Release moves the sender+nonce from accepted → settling.

    The admission gate on the handler side computes the next-expected
    slot as ``on_chain + len(accepted) + len(settling)``; a release
    that dropped the entry from accepted without adding it to settling
    would under-count the slot during the release/settlement gap
    (several ABCI rounds), letting a duplicate wire nonce re-enter
    under a colliding request_id.

    :param shared_state: pytest fixture, initial shared_state map.
    """
    sender = "0xSender"
    shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] = {sender: {0, 1, 2}}
    beh_mod._release_outstanding_nonce(
        shared_state,
        {"sender": sender, "nonce": 0, "is_offchain": True},
    )
    assert shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] == {sender: {1, 2}}
    assert shared_state[beh_mod.SETTLING_NONCES_BY_SENDER] == {sender: {0}}


def test_discard_outstanding_nonce_drops_from_accepted_only(
    shared_state: Any,
) -> None:
    """Discard removes from accepted and leaves settling untouched.

    ``_discard_outstanding_nonce`` runs on the rejection / drop paths
    (``_record_offchain_failure``, the defensive net inside
    ``_reset_executing_task``). A task in ``settling`` has, by
    definition, already been released by ``_release_outstanding_nonce``
    on the finalize path and is waiting for on-chain settlement to
    drain it. Clearing it here would collapse the admission gate's
    three-state accounting back into a two-state one and reintroduce
    the release/settlement-gap regression this split exists to
    prevent.

    :param shared_state: pytest fixture, initial shared_state map.
    """
    sender = "0xSender"
    shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] = {sender: {5}}
    shared_state[beh_mod.SETTLING_NONCES_BY_SENDER] = {sender: {3, 4}}
    # Case: nonce present in accepted — drop from accepted, leave settling.
    beh_mod._discard_outstanding_nonce(
        shared_state,
        {"sender": sender, "nonce": 5, "is_offchain": True},
    )
    assert sender not in shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER]
    assert shared_state[beh_mod.SETTLING_NONCES_BY_SENDER] == {sender: {3, 4}}
    # Case: nonce present in settling only — settling is untouched.
    beh_mod._discard_outstanding_nonce(
        shared_state,
        {"sender": sender, "nonce": 4, "is_offchain": True},
    )
    assert shared_state[beh_mod.SETTLING_NONCES_BY_SENDER] == {sender: {3, 4}}


def test_release_outstanding_nonce_case_insensitive_sender_match(
    shared_state: Any,
) -> None:
    """Release matches sender case-insensitively across the accepted map.

    ``executing_task`` carries the raw wire sender value; the
    handler-side admission gate keys on the checksum-cased address.
    Without case-insensitive matching a mixed-case wire value would
    miss the accepted entry and leak the nonce.

    :param shared_state: pytest fixture, initial shared_state map.
    """
    checksum = "0xABCDEFabcdef0123456789ABCDEFabcdef012345"
    shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] = {checksum: {7}}
    beh_mod._release_outstanding_nonce(
        shared_state,
        {"sender": checksum.lower(), "nonce": 7, "is_offchain": True},
    )
    assert checksum not in shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER]
    assert shared_state[beh_mod.SETTLING_NONCES_BY_SENDER] == {checksum: {7}}


def test_handle_get_task_offchain_typo_tool_settles_as_client_fault(
    behaviour: Any,
    params_stub: Any,
    monkeypatch: Any,
    shared_state: Any,
) -> None:
    """An off-chain request for a tool the mech lacks settles at its signed cap.

    Off-chain tasks never carry ``priorityMech``, so the tool-not-installed
    branch fires for a typo. The run is skipped, settled as a client fault,
    and the nonce moves to the settling set rather than lingering.

    :param behaviour: pytest fixture, TaskExecutionBehaviour.
    :param params_stub: pytest fixture, params namespace.
    :param monkeypatch: pytest fixture, per-test monkeypatch helper.
    :param shared_state: pytest fixture, initial shared_state map.
    """
    sender = "0xSenderAddress"
    shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] = {sender: {42}}
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=55)
    behaviour._executing_task.update(
        {"request_delivery_rate": 100, "sender": sender, "nonce": 42}
    )
    behaviour._executing_task.pop("tool")
    _stub_offchain_io(behaviour, monkeypatch)
    msg = SimpleNamespace(
        files={"task.json": json.dumps({"prompt": "hi", "tool": "unknown_tool"})}
    )

    behaviour._handle_get_task(msg, MagicMock())
    behaviour._handle_done_task(behaviour._get_executing_task_result())

    assert behaviour._executing_task is None
    assert sender not in shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER]
    assert shared_state[beh_mod.SETTLING_NONCES_BY_SENDER] == {sender: {42}}
    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["55"]
    assert (stored["status"], stored["fault"], stored["delivery_rate"]) == (
        "failed",
        beh_mod.FAULT_CLIENT,
        100,
    )
    assert stored["error"] == "tool unknown_tool is not available on this mech"
    assert shared_state[beh_mod.DONE_TASKS][0]["actual_delivery_rate"] == 100


MALFORMED_CAP = 100


@pytest.mark.parametrize(
    "payload, error",
    [
        ("{not json", "request metadata is not valid JSON"),
        (
            "[" * (MAX_METADATA_NESTING + 1) + "]" * (MAX_METADATA_NESTING + 1),
            "request metadata is not valid JSON",
        ),
        (
            json.dumps({"prompt": "\ud800", "tool": "mytool"}),
            "request metadata is not valid JSON",
        ),
        (
            json.dumps(["prompt", "tool"]),
            "request metadata must be a JSON object with string 'prompt' and "
            "'tool' fields",
        ),
        (
            json.dumps({"prompt": "hi"}),
            "request metadata must be a JSON object with string 'prompt' and "
            "'tool' fields",
        ),
        (
            json.dumps({"prompt": None, "tool": "mytool"}),
            "request metadata must be a JSON object with string 'prompt' and "
            "'tool' fields",
        ),
        (
            json.dumps({"prompt": "x" * (DEFAULT_MAX_PROMPT_BYTES + 1), "tool": "t"}),
            f"prompt is {DEFAULT_MAX_PROMPT_BYTES + 1} bytes, over the "
            f"{DEFAULT_MAX_PROMPT_BYTES} byte limit",
        ),
        (
            "x" * (beh_mod.IPFS_MAX_TASK_BYTES + 1),
            f"request metadata is {beh_mod.IPFS_MAX_TASK_BYTES + 1} bytes, over "
            f"the {beh_mod.IPFS_MAX_TASK_BYTES} byte limit",
        ),
    ],
    ids=[
        "not_json",
        "nested_over_bound",
        "prompt_without_utf8_encoding",
        "not_an_object",
        "no_tool",
        "prompt_not_a_string",
        "prompt_over_limit",
        "metadata_over_limit",
    ],
)
def test_offchain_malformed_request_is_skipped_and_charged_the_signed_cap(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    payload: str,
    error: str,
) -> None:
    """Signed, funded metadata the mech cannot run settles as a client fault.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param payload: the inline request metadata.
    :param error: the error the requester must see.
    """
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=56)
    behaviour._executing_task["request_delivery_rate"] = MALFORMED_CAP
    behaviour.request_id_to_delivery_rate_info[56] = MALFORMED_CAP
    behaviour._tools_to_package_hash = {"priced_tool": "bafytool"}
    behaviour._tools_to_pricing = {"priced_tool": MALFORMED_CAP + 1}
    behaviour._executing_task["priorityMech"] = (
        behaviour._get_designated_marketplace_mech_address()
    )
    prepared = MagicMock()
    monkeypatch.setattr(behaviour, "_prepare_task", prepared)
    _stub_offchain_io(behaviour, monkeypatch)

    behaviour._handle_get_task(
        SimpleNamespace(files={"metadata.json": payload}), MagicMock()
    )
    behaviour._handle_done_task(behaviour._get_executing_task_result())

    prepared.assert_not_called()
    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["56"]
    assert {k: stored[k] for k in ("status", "error", "fault", "delivery_rate")} == {
        "status": "failed",
        "error": error,
        "fault": beh_mod.FAULT_CLIENT,
        "delivery_rate": MALFORMED_CAP,
    }
    assert shared_state[beh_mod.DONE_TASKS][0]["actual_delivery_rate"] == MALFORMED_CAP


def test_get_task_treats_parser_recursion_as_invalid_metadata(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """A request is a client fault when the parser runs out of recursion."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=58)
    prepared = MagicMock()
    monkeypatch.setattr(behaviour, "_prepare_task", prepared)
    monkeypatch.setattr(json, "loads", MagicMock(side_effect=RecursionError))

    behaviour._handle_get_task(
        SimpleNamespace(files={"metadata.json": '{"prompt": "hi", "tool": "t"}'}),
        MagicMock(),
    )

    prepared.assert_not_called()
    assert behaviour._invalid_request is True
    assert behaviour._client_fault is not None
    assert behaviour._client_fault[0] == "request metadata is not valid JSON"


def test_offchain_well_formed_request_is_prepared_not_failed(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Metadata that passes every check runs the tool and records no fault."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=57)
    behaviour.request_id_to_delivery_rate_info[57] = MALFORMED_CAP
    behaviour._tools_to_package_hash = {"priced_tool": "bafytool"}
    behaviour._tools_to_pricing = {"priced_tool": MALFORMED_CAP}
    prepared = MagicMock()
    monkeypatch.setattr(behaviour, "_prepare_task", prepared)
    _stub_offchain_io(behaviour, monkeypatch)
    payload = json.dumps({"prompt": "hi", "tool": "priced_tool"})

    behaviour._handle_get_task(
        SimpleNamespace(files={"metadata.json": payload}), MagicMock()
    )

    prepared.assert_called_once()
    assert behaviour._client_fault is None
    assert behaviour._invalid_request is False


def test_reset_executing_task_defensive_discard_on_offchain_task(
    behaviour: Any,
    shared_state: Any,
) -> None:
    """``_reset_executing_task`` discards nonce for any lingering off-chain task.

    Belt-and-braces: any drop path a future refactor forgets to
    thread ``_record_offchain_failure`` / ``_release_outstanding_nonce``
    through cannot leak the sender's outstanding-nonce entry — the
    reset itself unconditionally discards.

    :param behaviour: pytest fixture, TaskExecutionBehaviour.
    :param shared_state: pytest fixture, initial shared_state map.
    """
    sender = "0xSenderAddress"
    shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] = {sender: {9}}
    behaviour._executing_task = {
        "requestId": 1,
        "sender": sender,
        "nonce": 9,
        "is_offchain": True,
    }
    behaviour._reset_executing_task()
    assert sender not in shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER]
    assert behaviour._executing_task is None


def test_reset_executing_task_noop_on_onchain_task(
    behaviour: Any,
    shared_state: Any,
) -> None:
    """``_reset_executing_task`` never touches the maps on on-chain tasks.

    Guards against a defensive discard that fires for every reset
    and accidentally drops off-chain state populated by an unrelated
    request from the same sender.

    :param behaviour: pytest fixture, TaskExecutionBehaviour.
    :param shared_state: pytest fixture, initial shared_state map.
    """
    sender = "0xSenderAddress"
    shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] = {sender: {9}}
    behaviour._executing_task = {
        "requestId": 1,
        # No is_offchain flag → treated as on-chain by _reset defense.
    }
    behaviour._reset_executing_task()
    assert shared_state[beh_mod.ACCEPTED_NONCES_BY_SENDER] == {sender: {9}}


# ---------------------------------------------------------------------------
# Off-chain metrics: source label, deliveries / failures / latency, queue gauges
# ---------------------------------------------------------------------------

_OFFCHAIN_LABELS = {"chain": "gnosis", "mech_address": "0xmechaddr"}


@pytest.mark.parametrize(
    "task, expected",
    [
        (None, beh_mod.SOURCE_ONCHAIN),
        ({}, beh_mod.SOURCE_ONCHAIN),
        ({"is_offchain": False}, beh_mod.SOURCE_ONCHAIN),
        ({"is_offchain": True}, beh_mod.SOURCE_OFFCHAIN),
    ],
    ids=["none", "no-flag", "flag-false", "flag-true"],
)
def test_source_label_values(task: Any, expected: str) -> None:
    """Only an explicit truthy ``is_offchain`` maps to the off-chain label.

    :param task: the task dict under test.
    :param expected: the label value.
    """
    assert beh_mod._source_label(task) == expected


def test_mech_metrics_per_tool_series_carry_source_label() -> None:
    """The per-tool collectors must declare ``source`` or every call site raises."""
    metrics = beh_mod.MechMetrics()
    for collector in (
        metrics.mech_tasks_completed_total,
        metrics.mech_tasks_failed_total,
        metrics.mech_tasks_timed_out_total,
        metrics.mech_tool_preparation_time,
        metrics.mech_tool_execution_time,
    ):
        assert "source" in collector._labelnames
        assert "tool" in collector._labelnames
    for collector in (
        metrics.mech_offchain_deliveries_total,
        metrics.mech_offchain_failures_total,
        metrics.mech_offchain_delivery_latency_seconds,
        metrics.mech_offchain_pending_requests,
        metrics.mech_offchain_pending_oldest_age_seconds,
    ):
        assert {"chain", "mech_address"} <= set(collector._labelnames)


def test_record_offchain_delivery_counts_and_observes_latency(
    behaviour: Any, monkeypatch: Any
) -> None:
    """A stamped task increments deliveries and observes receive→ready latency."""
    inc = MagicMock()
    obs = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", obs)
    task = {"requestId": 7, beh_mod.ENQUEUED_AT_LOCAL: time.time() - 5.0}

    behaviour._record_offchain_delivery(task, "mytool")

    inc.assert_called_once_with(
        behaviour.mech_metrics.mech_offchain_deliveries_total,
        1,
        tool="mytool",
        **_OFFCHAIN_LABELS,
    )
    obs.assert_called_once()
    args, kwargs = obs.call_args
    assert args[0] is behaviour.mech_metrics.mech_offchain_delivery_latency_seconds
    assert 4.5 <= args[1] <= 6.0
    assert kwargs == {"tool": "mytool", **_OFFCHAIN_LABELS}


@pytest.mark.parametrize(
    "task",
    [
        {"requestId": 7},
        {"requestId": 7, beh_mod.ENQUEUED_AT_LOCAL: "not-a-number"},
        {"requestId": 7, beh_mod.ENQUEUED_AT_LOCAL: time.time() + 3600},
    ],
    ids=["no-stamp", "bad-stamp", "future-stamp"],
)
def test_record_offchain_delivery_skips_latency_without_valid_stamp(
    behaviour: Any, monkeypatch: Any, task: Dict[str, Any]
) -> None:
    """The delivery is still counted; the histogram is skipped, never fed junk."""
    inc = MagicMock()
    obs = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", obs)

    behaviour._record_offchain_delivery(task, None)

    inc.assert_called_once()
    assert inc.call_args.kwargs["tool"] == "unknown"
    obs.assert_not_called()


@pytest.mark.parametrize(
    "metric_reason",
    [
        None,
        beh_mod.OFFCHAIN_FAILURE_CID_FAILED,
        beh_mod.OFFCHAIN_FAILURE_TOOL_NOT_INSTALLED,
    ],
    ids=["default", "cid_failed", "tool_not_installed"],
)
def test_record_offchain_failure_counts_bounded_reason(
    behaviour: Any, shared_state: Dict[str, Any], monkeypatch: Any, metric_reason: Any
) -> None:
    """The failures counter gets the bounded label, never the free-text reason."""
    inc = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    behaviour._executing_task = {"requestId": 9, "is_offchain": True, "tool": "x"}
    behaviour._tools_to_package_hash = {"x": "bafyx"}
    free_text = "Cannot step in. Tool x is not installed. Ignoring request 9."

    if metric_reason is None:
        behaviour._record_offchain_failure("9", free_text)
        expected = beh_mod.OFFCHAIN_FAILURE_EXECUTION_FAILED
    else:
        behaviour._record_offchain_failure("9", free_text, metric_reason=metric_reason)
        expected = metric_reason

    inc.assert_called_once_with(
        behaviour.mech_metrics.mech_offchain_failures_total,
        1,
        tool="x",
        reason=expected,
        fault=beh_mod.FAULT_MECH,
        **_OFFCHAIN_LABELS,
    )
    # The human-readable reason still reaches the requester unchanged.
    assert shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["9"]["reason"] == free_text


@pytest.mark.parametrize(
    "tool, label",
    [("x", "x"), ("not_a_tool", "unknown"), ("", "unknown"), (None, "unknown")],
    ids=["served_tool", "unserved_tool", "empty", "none"],
)
def test_offchain_failure_tool_label_is_bounded_to_served_tools(
    behaviour: Any, monkeypatch: Any, tool: Optional[str], label: str
) -> None:
    """Only a tool the mech serves becomes a label value; anything else is unknown."""
    inc = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    behaviour._tools_to_package_hash = {"x": "bafyx"}

    behaviour._count_offchain_failure(
        beh_mod.OFFCHAIN_FAILURE_TOOL_NOT_INSTALLED, beh_mod.FAULT_CLIENT, tool
    )

    assert inc.call_args.kwargs["tool"] == label


def _metric_calls(mock: MagicMock, metric: Any) -> List[Any]:
    """Return the kwargs of every call of ``mock`` targeting ``metric``."""
    out = []
    for c in mock.call_args_list:
        target = c.args[0] if c.args else c.kwargs.get("metric")
        if target is metric:
            out.append({k: v for k, v in c.kwargs.items() if k != "metric"})
    return out


def test_handle_done_task_offchain_success_emits_source_and_delivery_metrics(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """The off-chain success path tags per-tool series ``offchain`` and counts the delivery."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=11)
    behaviour._executing_task[beh_mod.ENQUEUED_AT_LOCAL] = time.time() - 2.0
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: None)
    inc = MagicMock()
    obs = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", obs)

    behaviour._handle_done_task(task_result=_make_success_result())

    m = behaviour.mech_metrics
    assert _metric_calls(inc, m.mech_tasks_completed_total) == [
        {"tool": "mytool", "source": beh_mod.SOURCE_OFFCHAIN}
    ]
    assert _metric_calls(obs, m.mech_tool_execution_time)[0]["source"] == (
        beh_mod.SOURCE_OFFCHAIN
    )
    assert len(_metric_calls(inc, m.mech_offchain_deliveries_total)) == 1
    assert len(_metric_calls(obs, m.mech_offchain_delivery_latency_seconds)) == 1
    assert _metric_calls(inc, m.mech_tasks_failed_total) == []


def test_handle_done_task_invalid_request_uses_bounded_failure_reason(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """``mech_tasks_failed_total`` gets ``execution_failed``, not the tool's error text."""
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id="req-15")
    behaviour._invalid_request = True
    behaviour._ipfs_error_reason = "tool boom for request req-15"
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: None)
    inc = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", MagicMock())

    behaviour._handle_done_task(task_result=None)

    m = behaviour.mech_metrics
    assert _metric_calls(inc, m.mech_tasks_failed_total) == [
        {
            "tool": "mytool",
            "reason": beh_mod.FAILURE_REASON_EXECUTION_FAILED,
            "source": beh_mod.SOURCE_OFFCHAIN,
        }
    ]
    # Off-chain failure counted once, delivery not counted.
    assert _metric_calls(inc, m.mech_offchain_failures_total) == [
        {
            "tool": "mytool",
            "reason": beh_mod.OFFCHAIN_FAILURE_EXECUTION_FAILED,
            "fault": beh_mod.FAULT_MECH,
            **_OFFCHAIN_LABELS,
        }
    ]
    assert _metric_calls(inc, m.mech_offchain_deliveries_total) == []


OFFCHAIN_RUN_COST_USD = 0.005
# 0.005 USD at 6 decimals is 5_000 units; grossed up for a 15% fee, rounded up.
OFFCHAIN_RUN_PRICE = 5_883


def _tool_result(deliver_msg: Optional[str]) -> Tuple[Any, ...]:
    """A 5-tuple tool result carrying ``deliver_msg`` and a measured spend."""
    token_cb = SimpleNamespace(
        cost_dict={"total_cost": OFFCHAIN_RUN_COST_USD}, actual_model="gpt-4o"
    )
    return (deliver_msg, "Will BTC hit $100k?", {"tx": "0xabc"}, token_cb, object())


def _run_priced_offchain_task(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    deliver_msg: Optional[str],
    fixed: int = 0,
) -> Tuple[list, MagicMock]:
    """Run ``_handle_done_task`` for a signed off-chain request with pricing on.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param deliver_msg: the tool's answer, or None for a run with no answer.
    :param fixed: ``fixed_cost_per_request`` in USD micro-units.
    :return: the captured ``send_message`` calls and the ``inc_counter`` mock.
    """
    params_stub.use_offchain = True
    _set_price_params(params_stub, decimals=6, fixed=fixed, fee_bp=1500)
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id="req-31")
    behaviour._executing_task["request_delivery_rate"] = CAP_ONE_USD_6DEC
    send_calls: list = []
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: send_calls.append(a))
    inc = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", MagicMock())
    behaviour._handle_done_task(task_result=_tool_result(deliver_msg))
    return send_calls, inc


# 0.012 USD fixed share at 6 decimals, grossed up for a 15% fee, rounded up.
FIXED_SHARE_USD_6DEC = 12_000
MECH_FAULT_CHARGE = 14_118


def test_offchain_run_with_no_answer_is_a_mech_fault_charged_the_minimum(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A run with no answer settles at the minimum charge, not its reported spend."""
    send_calls, inc = _run_priced_offchain_task(
        behaviour,
        params_stub,
        shared_state,
        monkeypatch,
        deliver_msg=None,
        fixed=FIXED_SHARE_USD_6DEC,
    )

    assert send_calls == []
    done_task = shared_state[beh_mod.DONE_TASKS][0]
    assert done_task["actual_delivery_rate"] == MECH_FAULT_CHARGE
    assert done_task["pricing"]["pricing_mode"] == beh_mod.PRICING_FAILED_FLOOR
    assert done_task["pricing"]["measured_cost"] is None
    envelope = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-31"]
    assert {k: envelope[k] for k in ("status", "error", "fault", "delivery_rate")} == {
        "status": "failed",
        "error": beh_mod.NO_RESULT_ERROR,
        "fault": beh_mod.FAULT_MECH,
        "delivery_rate": MECH_FAULT_CHARGE,
    }
    m = behaviour.mech_metrics
    assert _metric_calls(inc, m.mech_offchain_failures_total) == [
        {
            "tool": "mytool",
            "reason": beh_mod.OFFCHAIN_FAILURE_NO_RESULT,
            "fault": beh_mod.FAULT_MECH,
            **_OFFCHAIN_LABELS,
        }
    ]
    assert _metric_calls(inc, m.mech_offchain_deliveries_total) == []
    assert _metric_calls(inc, m.mech_tasks_failed_total) == [
        {
            "tool": "mytool",
            "reason": beh_mod.FAILURE_REASON_EXECUTION_FAILED,
            "source": beh_mod.SOURCE_OFFCHAIN,
        }
    ]


def test_offchain_run_with_an_answer_is_priced_from_its_spend(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A run with an answer settles at its grossed-up spend, below the signed cap."""
    _run_priced_offchain_task(
        behaviour, params_stub, shared_state, monkeypatch, deliver_msg="yes"
    )

    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert done_tasks[0]["actual_delivery_rate"] == OFFCHAIN_RUN_PRICE
    assert done_tasks[0]["pricing"]["pricing_mode"] == beh_mod.PRICING_CAP_AND_ACTUAL
    envelope = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-31"]
    assert envelope["status"] == "ok"
    assert envelope["delivery_rate"] == OFFCHAIN_RUN_PRICE


def test_onchain_run_with_no_answer_is_still_delivered(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
) -> None:
    """On-chain requests are paid up front, so a run with no answer is still delivered."""
    _seed_executing_task(behaviour, params_stub, is_offchain=False, req_id=32)
    captured_callback = _onchain_e2e_setup(behaviour, monkeypatch, fake_dialogue)

    behaviour._handle_done_task(task_result=_tool_result(None))

    assert len(captured_callback) == 1
    captured_callback[0](SimpleNamespace(ipfs_hash="bafyfakecid"), MagicMock())
    done_tasks = shared_state[beh_mod.DONE_TASKS]
    assert len(done_tasks) == 1
    assert done_tasks[0]["request_id"] == 32
    assert "32" not in shared_state.get(beh_mod.OFFCHAIN_REQUEST_RESPONSES, {})


@pytest.mark.parametrize(
    "is_offchain, expected_source",
    [(True, beh_mod.SOURCE_OFFCHAIN), (False, beh_mod.SOURCE_ONCHAIN)],
    ids=["offchain", "onchain"],
)
def test_handle_timeout_task_tags_timed_out_counter_with_source(
    behaviour: Any,
    params_stub: Any,
    monkeypatch: Any,
    is_offchain: bool,
    expected_source: str,
) -> None:
    """Timeouts split by request path like every other per-tool series."""
    behaviour._executing_task = {
        "requestId": 7,
        "request_delivery_rate": 100,
        "tool": "mytool",
        "is_offchain": is_offchain,
    }
    behaviour._async_result = None
    params_stub.request_id_to_num_timeouts[7] = 0
    params_stub.timeout_limit = 3
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    inc = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())

    behaviour._handle_timeout_task()

    assert _metric_calls(inc, behaviour.mech_metrics.mech_tasks_timed_out_total) == [
        {"tool": "mytool", "source": expected_source}
    ]


def test_update_queue_gauges_splits_offchain_and_reports_oldest_age(
    behaviour: Any, shared_state: Dict[str, Any], monkeypatch: Any
) -> None:
    """Off-chain pending count and oldest age come from the stamped subset only."""
    now = time.time()
    shared_state[beh_mod.PENDING_TASKS].extend(
        [
            {"requestId": 1},  # on-chain, no stamp
            {"requestId": 2, "is_offchain": True, beh_mod.ENQUEUED_AT_LOCAL: now - 100},
            {"requestId": 3, "is_offchain": True, beh_mod.ENQUEUED_AT_LOCAL: now - 10},
            {
                "requestId": 4,
                "is_offchain": True,
            },  # accepted pre-stamp, ignored for age
        ]
    )
    gauge = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", gauge)

    behaviour._update_queue_gauges()

    m = behaviour.mech_metrics
    values = {c.args[0]: (c.args[1], c.kwargs) for c in gauge.call_args_list}
    assert values[m.mech_pending_queue_len] == (4, {})
    assert values[m.mech_offchain_pending_requests] == (3, _OFFCHAIN_LABELS)
    age, labels = values[m.mech_offchain_pending_oldest_age_seconds]
    assert 99 <= age <= 101
    assert labels == _OFFCHAIN_LABELS


def test_update_queue_gauges_empty_queue_publishes_zeros(
    behaviour: Any, monkeypatch: Any
) -> None:
    """No pending work → the off-chain gauges read 0, not a stale prior value."""
    gauge = MagicMock()
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", gauge)

    behaviour._update_queue_gauges()

    m = behaviour.mech_metrics
    values = {c.args[0]: c.args[1] for c in gauge.call_args_list}
    assert values[m.mech_offchain_pending_requests] == 0
    assert values[m.mech_offchain_pending_oldest_age_seconds] == 0


def test_execute_task_refreshes_gauges_while_request_in_flight(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """Gauges refresh before the in-flight early return, so they never go stale mid-task."""
    params_stub.in_flight_req = True
    behaviour._executing_task = None
    refresh = MagicMock()
    monkeypatch.setattr(behaviour, "_update_queue_gauges", refresh)

    behaviour._execute_task()

    refresh.assert_called_once_with()


def test_finalize_done_task_attaches_replay_inputs_to_preimage_record(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Off-chain finalize stores the done_task and event on the delivered record.

    A restart after this point must be able to rebuild the deliver tx and
    the predict-api row from the kv_store alone, so the record has to
    carry both, JSON-detached from the live dicts.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    from packages.valory.skills.task_execution.utils import preimage

    params_stub.use_offchain = True
    params_stub.preimage_retention_enabled = True
    preimage.init_shared_state(shared_state, retention_enabled=True)
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    preimage.record_settlement(
        shared_state, "req-gate", "{}", "bafycid", preimage.STATUS_DELIVERED, 1.0
    )
    behaviour._finalize_done_task("bafycid")
    record = shared_state[preimage.PREIMAGE_RECORDS]["req-gate"]
    live_task = shared_state[beh_mod.DONE_TASKS][0]
    assert record[preimage.FIELD_DONE_TASK]["task_result"] == live_task["task_result"]
    assert record[preimage.FIELD_DONE_TASK] is not live_task
    assert record[preimage.FIELD_PREDICT_API_EVENT]["source"] == "mech_offchain"
    assert "req-gate" in shared_state[preimage.PREIMAGE_WRITE_QUEUE]


def test_finalize_done_task_leaves_record_alone_when_retention_disabled(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """With retention off (ship-dark default) no replay inputs are written."""
    from packages.valory.skills.task_execution.utils import preimage

    params_stub.use_offchain = True
    params_stub.preimage_retention_enabled = False
    preimage.init_shared_state(shared_state)
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._finalize_done_task("bafycid")
    assert shared_state[preimage.PREIMAGE_RECORDS] == {}
    assert shared_state[preimage.PREIMAGE_WRITE_QUEUE] == []


def test_offchain_tool_exception_is_settled_as_failed_not_ok(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A tool that raises is never served as a successful off-chain delivery.

    ``_get_executing_task_result`` turns a tool exception into ``None``
    without setting ``_invalid_request``; the run must still come out
    ``failed``, both on the poll and on the predict-api event.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    params_stub.use_offchain = True
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=True,
        is_marketplace_mech=True,
    )
    behaviour._invalid_request = False  # the tool raised; the flag stays unset

    behaviour._handle_done_task(None)

    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-gate"]
    assert stored["status"] == "failed"
    event = shared_state[beh_mod.PREDICT_API_EVENTS]["req-gate"]["event"]["response"]
    assert (event["status"], event["result"]) == ("failed", None)


def test_onchain_tool_exception_still_delivers(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
) -> None:
    """The on-chain path is unchanged: those requesters paid at request time.

    Pins that the off-chain rejection guard did not leak into the on-chain
    branch, which must still upload and deliver a failure result.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param fake_dialogue: dialogue stub fixture.
    """
    params_stub.use_offchain = False
    _finalize_gate_setup(
        behaviour,
        shared_state,
        params_stub,
        monkeypatch,
        is_offchain=False,
        is_marketplace_mech=True,
    )
    behaviour._invalid_request = False
    sent: List[Any] = []
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: sent.append(a))

    behaviour._handle_done_task(None)

    # The on-chain path still goes to IPFS rather than rejecting. The fixture
    # pre-seeds the response map, so assert no rejection was written over it.
    assert sent, "on-chain failure should still be uploaded and delivered"
    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-gate"]
    assert stored.get("status") != "rejected"


TOOL_ERROR = ValueError("Gemini API error: model not available")
TOOL_ERROR_REASON = "ValueError: Gemini API error: model not available"
CONFIGURED_API_KEY = "AIzaSy-configured-test-key"


def _failed_future(exc: BaseException) -> Future:
    """A completed tool future that raises ``exc`` from ``result()``."""
    fut: Future = Future()
    fut.set_exception(exc)
    return fut


def _finish_tool_run(
    behaviour: Any, params_stub: Any, is_offchain: bool, req_id: Any, future: Future
) -> None:
    """Seed an executing task whose tool future is done, then run one execute step.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param is_offchain: whether the task came through the off-chain path.
    :param req_id: the request id of the task.
    :param future: the executor future the tool run produced.
    """
    _seed_executing_task(behaviour, params_stub, is_offchain=is_offchain, req_id=req_id)
    behaviour._async_result = future
    params_stub.in_flight_req = False
    behaviour._execute_task()


def _stub_offchain_io(behaviour: Any, monkeypatch: Any) -> Tuple[list, MagicMock]:
    """Capture ``send_message`` and the counters; silence gauges and histograms.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :return: the captured ``send_message`` calls and the ``inc_counter`` mock.
    """
    sent: list = []
    inc = MagicMock()
    monkeypatch.setattr(behaviour, "send_message", lambda *a, **k: sent.append(a))
    monkeypatch.setattr(behaviour.mech_metrics, "inc_counter", inc)
    monkeypatch.setattr(behaviour.mech_metrics, "set_gauge", MagicMock())
    monkeypatch.setattr(behaviour.mech_metrics, "observe_histogram", MagicMock())
    return sent, inc


class InvalidRequestError(ValueError):
    """Stands in for the class a tool defines to flag a client fault."""


class InvalidRequestErrorV2(ValueError):
    """A near miss on the client-fault class name."""


def _priced_failed_run(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    exc: BaseException,
    cap_and_actual: bool = True,
    floor: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], MagicMock]:
    """Run an off-chain task whose tool raises ``exc`` through to settlement.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    :param exc: what the tool future raises.
    :param cap_and_actual: the settlement flag.
    :param floor: the tool floor for ``mytool``, if any.
    :return: the done task, the poll envelope and the ``inc_counter`` mock.
    """
    params_stub.use_offchain = True
    _set_price_params(params_stub, decimals=6, fixed=FIXED_SHARE_USD_6DEC, fee_bp=1500)
    pricing = {} if floor is None else {"mytool": floor}
    params_stub.tools_to_pricing = pricing
    behaviour._tools_to_pricing = pricing
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = cap_and_actual
    _, inc = _stub_offchain_io(behaviour, monkeypatch)
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id="req-41")
    behaviour._executing_task["request_delivery_rate"] = CAP_ONE_USD_6DEC
    behaviour._async_result = _failed_future(exc)
    params_stub.in_flight_req = False
    behaviour._execute_task()
    return (
        shared_state[beh_mod.DONE_TASKS][0],
        shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-41"],
        inc,
    )


@pytest.mark.parametrize(
    "exc, fault",
    [
        (ToolError("InvalidRequestError", "prompt is empty"), beh_mod.FAULT_CLIENT),
        (InvalidRequestError("prompt is empty"), beh_mod.FAULT_CLIENT),
        (ValueError("prompt is empty"), beh_mod.FAULT_MECH),
        (ToolError("ValueError", "prompt is empty"), beh_mod.FAULT_MECH),
        (InvalidRequestErrorV2("prompt is empty"), beh_mod.FAULT_MECH),
        (ToolError("invalidrequesterror", "prompt is empty"), beh_mod.FAULT_MECH),
        (ToolError("InvalidRequest", "prompt is empty"), beh_mod.FAULT_MECH),
        (RuntimeError("provider outage"), beh_mod.FAULT_MECH),
    ],
    ids=[
        "tool_error_named_invalid_request",
        "local_class_named_invalid_request",
        "plain_value_error",
        "tool_error_named_value_error",
        "near_miss_name",
        "wrong_case",
        "prefix_only",
        "runtime_error",
    ],
)
def test_offchain_fault_is_set_by_the_exception_class_name_only(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    exc: BaseException,
    fault: str,
) -> None:
    """Only a class named exactly ``InvalidRequestError`` is the client's fault."""
    _, envelope, _ = _priced_failed_run(
        behaviour, params_stub, shared_state, monkeypatch, exc
    )

    assert envelope["fault"] == fault


def test_offchain_client_fault_is_charged_the_signed_cap(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A client fault settles at the full signed cap with the tool's error."""
    exc = ToolError("InvalidRequestError", "prompt is empty")
    done_task, envelope, inc = _priced_failed_run(
        behaviour, params_stub, shared_state, monkeypatch, exc
    )

    assert done_task["actual_delivery_rate"] == CAP_ONE_USD_6DEC
    assert done_task["pricing"]["pricing_mode"] == beh_mod.PRICING_SIGNED_CAP
    assert {k: v for k, v in envelope.items() if k != "response"} == {
        "request_id": "req-41",
        "status": "failed",
        "error": "InvalidRequestError: prompt is empty",
        "fault": beh_mod.FAULT_CLIENT,
        "content_cid": envelope["content_cid"],
        "delivery_rate": CAP_ONE_USD_6DEC,
    }
    assert _metric_calls(inc, behaviour.mech_metrics.mech_offchain_failures_total) == [
        {
            "tool": "mytool",
            "reason": beh_mod.OFFCHAIN_FAILURE_INVALID_REQUEST,
            "fault": beh_mod.FAULT_CLIENT,
            **_OFFCHAIN_LABELS,
        }
    ]


@pytest.mark.parametrize(
    "floor, expected",
    [(None, MECH_FAULT_CHARGE), (20_000, 20_000), (10_000, MECH_FAULT_CHARGE)],
    ids=["fixed_share_only", "floor_above_fixed_share", "floor_below_fixed_share"],
)
def test_offchain_mech_fault_is_charged_the_minimum_charge(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    floor: Optional[int],
    expected: int,
) -> None:
    """A mech fault settles at max(1, tool floor, grossed-up fixed share)."""
    done_task, envelope, _ = _priced_failed_run(
        behaviour,
        params_stub,
        shared_state,
        monkeypatch,
        RuntimeError("provider outage"),
        floor=floor,
    )

    assert done_task["actual_delivery_rate"] == expected
    assert done_task["pricing"]["pricing_mode"] == beh_mod.PRICING_FAILED_FLOOR
    assert envelope["delivery_rate"] == expected
    assert envelope["error"] == "RuntimeError: provider outage"


def test_flag_off_mech_fault_reports_the_minimum_as_computed_price(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """Flag off: a mech-fault run is charged the cap, and the event records the minimum it would pay.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    _priced_failed_run(
        behaviour,
        params_stub,
        shared_state,
        monkeypatch,
        RuntimeError("provider outage"),
        cap_and_actual=False,
    )

    event = shared_state[beh_mod.PREDICT_API_EVENTS]["req-41"]["event"]["response"]
    assert event["actual_delivery_rate"] == str(CAP_ONE_USD_6DEC)
    assert event["computed_price"] == str(MECH_FAULT_CHARGE)


def test_offchain_tool_priced_above_the_signed_rate_is_a_mech_fault(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A tool price above the signed rate at run time is the operator's change.

    The tool is skipped and the run settles as a mech fault at the minimum
    charge without the tool floor, well under the signed cap.

    :param behaviour: TaskExecutionBehaviour fixture.
    :param params_stub: params fixture.
    :param shared_state: shared_state fixture.
    :param monkeypatch: pytest monkeypatch fixture.
    """
    _set_price_params(params_stub, decimals=6, fixed=FIXED_SHARE_USD_6DEC, fee_bp=1500)
    pricing = {"priced_tool": CAP_ONE_USD_6DEC + 1}
    params_stub.tools_to_pricing = pricing
    behaviour._tools_to_pricing = pricing
    shared_state[beh_mod.preimage_buffer.CAP_AND_ACTUAL_ENABLED] = True
    _stub_offchain_io(behaviour, monkeypatch)
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=58)
    behaviour._tools_to_package_hash = {"priced_tool": "bafytool"}
    behaviour._executing_task["request_delivery_rate"] = CAP_ONE_USD_6DEC
    behaviour.request_id_to_delivery_rate_info[58] = CAP_ONE_USD_6DEC
    prepared = MagicMock()
    monkeypatch.setattr(behaviour, "_prepare_task", prepared)
    payload = json.dumps({"prompt": "hi", "tool": "priced_tool"})

    behaviour._handle_get_task(
        SimpleNamespace(files={"metadata.json": payload}), MagicMock()
    )
    behaviour._handle_done_task(behaviour._get_executing_task_result())

    prepared.assert_not_called()
    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["58"]
    assert {k: stored[k] for k in ("status", "error", "fault", "delivery_rate")} == {
        "status": "failed",
        "error": f"tool priced_tool is priced at {CAP_ONE_USD_6DEC + 1}, above "
        f"the signed delivery rate {CAP_ONE_USD_6DEC}",
        "fault": beh_mod.FAULT_MECH,
        "delivery_rate": MECH_FAULT_CHARGE,
    }
    done_task = shared_state[beh_mod.DONE_TASKS][0]
    assert done_task["pricing"]["pricing_mode"] == beh_mod.PRICING_FAILED_FLOOR
    assert done_task["pricing"]["tool_floor"] is None


@pytest.mark.parametrize(
    "fault, floors, cap, expected",
    [
        # a mech fault with no floor and no fixed share pays the minimum charge
        (beh_mod.FAULT_MECH, {}, CAP_ONE_USD_6DEC, MINIMUM_CHARGE_BASE_UNITS),
        # only another tool is floored: still the minimum charge
        (
            beh_mod.FAULT_MECH,
            {"othertool": 20_000},
            CAP_ONE_USD_6DEC,
            MINIMUM_CHARGE_BASE_UNITS,
        ),
        # the tool's own floor applies
        (beh_mod.FAULT_MECH, {"mytool": 20_000}, CAP_ONE_USD_6DEC, 20_000),
        # a cap exactly at the minimum charge, and a cap of zero
        (
            beh_mod.FAULT_MECH,
            {},
            MINIMUM_CHARGE_BASE_UNITS,
            MINIMUM_CHARGE_BASE_UNITS,
        ),
        (beh_mod.FAULT_MECH, {}, 0, 0),
        # a client fault pays the signed cap whatever the floors
        (beh_mod.FAULT_CLIENT, {}, CAP_ONE_USD_6DEC, CAP_ONE_USD_6DEC),
        (beh_mod.FAULT_CLIENT, {"mytool": 20_000}, 50, 50),
    ],
)
def test_failed_run_price_without_a_required_floor(
    behaviour: Any,
    params_stub: Any,
    fault: str,
    floors: Dict[str, int],
    cap: int,
    expected: int,
) -> None:
    """A mech fault pays the minimum charge up to the cap; a client fault pays the cap."""
    _set_price_params(params_stub)
    params_stub.tools_to_pricing = dict(floors)
    task = _priced_task(tool="mytool")
    if "mytool" in floors:
        task["dynamic_tool_cost"] = floors["mytool"]

    assert behaviour._price_failed_run(task, cap, fault) == expected


def test_offchain_mech_fault_is_never_charged_above_the_signed_cap(
    behaviour: Any, params_stub: Any
) -> None:
    """The minimum charge is clamped to the cap the requester signed."""
    _set_price_params(params_stub, decimals=6, fixed=FIXED_SHARE_USD_6DEC, fee_bp=1500)
    task = _priced_task(tool="mytool")

    assert behaviour._price_failed_run(task, 10_000, beh_mod.FAULT_MECH) == 10_000
    assert behaviour._price_failed_run(task, None, beh_mod.FAULT_MECH) is None


@pytest.mark.parametrize(
    "exc, fault",
    [
        (ToolError("InvalidRequestError", "bad"), beh_mod.FAULT_CLIENT),
        (RuntimeError("down"), beh_mod.FAULT_MECH),
    ],
    ids=["client_fault", "mech_fault"],
)
def test_offchain_failed_run_settles_at_the_signed_cap_with_the_flag_off(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    exc: BaseException,
    fault: str,
) -> None:
    """With cap-and-actual off a failed run still settles, at the signed value."""
    done_task, envelope, _ = _priced_failed_run(
        behaviour, params_stub, shared_state, monkeypatch, exc, cap_and_actual=False
    )

    assert done_task["actual_delivery_rate"] == CAP_ONE_USD_6DEC
    assert done_task["pricing"]["pricing_mode"] == beh_mod.PRICING_SIGNED_CAP
    assert (envelope["status"], envelope["fault"]) == ("failed", fault)
    assert envelope["delivery_rate"] == CAP_ONE_USD_6DEC


def test_offchain_failed_run_event_reports_status_error_and_charge(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """The predict-api event carries the failure and its charge in accepted fields."""
    # ``fault`` rides inside ``raw_content`` only: a top-level key the server
    # does not know would change the signed batch hash it recomputes.
    _priced_failed_run(
        behaviour,
        params_stub,
        shared_state,
        monkeypatch,
        ToolError("InvalidRequestError", "prompt is empty"),
    )

    event = shared_state[beh_mod.PREDICT_API_EVENTS]["req-41"]["event"]["response"]
    assert (event["status"], event["result"], event["error"]) == (
        "failed",
        None,
        "InvalidRequestError: prompt is empty",
    )
    assert event["actual_delivery_rate"] == str(CAP_ONE_USD_6DEC)
    assert event["computed_price"] == str(CAP_ONE_USD_6DEC)
    assert event["pricing_mode"] == beh_mod.PRICING_SIGNED_CAP
    assert event["raw_content"]["fault"] == beh_mod.FAULT_CLIENT
    assert "fault" not in event


def test_offchain_failed_run_commits_its_failure_response(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """The CID on the poll envelope commits to the failure response it serves."""
    done_task, envelope, _ = _priced_failed_run(
        behaviour, params_stub, shared_state, monkeypatch, RuntimeError("down")
    )

    response = envelope["response"]
    assert (response["result"], response["fault"]) == (None, beh_mod.FAULT_MECH)
    assert envelope["content_cid"] == beh_mod.compute_cidv1(
        json.dumps(response).encode("utf-8")
    )
    assert done_task["task_result"] == beh_mod.to_multihash(envelope["content_cid"])


def test_offchain_tool_error_message_hides_configured_api_keys(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """An API key the tool echoes into its error never reaches the requester."""
    _stub_offchain_io(behaviour, monkeypatch)
    behaviour._keychain = beh_mod.KeyChain({"google_api_key": [CONFIGURED_API_KEY]})
    exc = RuntimeError(
        f"403 Forbidden for url: https://x.test/v1?key={CONFIGURED_API_KEY}"
    )

    _finish_tool_run(behaviour, params_stub, True, "req-42", _failed_future(exc))

    reason = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["req-42"]["error"]
    assert (
        reason
        == "RuntimeError: 403 Forbidden for url: https://x.test/v1?key=[redacted]"
    )


# A configured key that contains words the keychain also holds as settings.
KEY_WITH_SETTING_WORDS = "AIzaSy-google-true-raw-0123456789"
SETTINGS_AND_KEY_KEYCHAIN = beh_mod.KeyChain(
    {
        "search_provider": ["google"],
        "return_source_content": ["true"],
        "source_content_mode": ["raw"],
        "google_api_key": [KEY_WITH_SETTING_WORDS],
    }
)


def test_tool_error_reason_masks_keys_but_not_setting_values() -> None:
    """A key holding setting words is masked whole; the words elsewhere stay."""
    exc = ValueError(f"google search (raw, true) rejected key {KEY_WITH_SETTING_WORDS}")

    reason = beh_mod._tool_error_reason(exc, SETTINGS_AND_KEY_KEYCHAIN)

    assert reason == "ValueError: google search (raw, true) rejected key [redacted]"


def test_tool_error_reason_masks_a_longer_key_before_one_it_contains() -> None:
    """A key that contains another configured key is masked whole."""
    short_key, long_key = "abcdefghijkl", "abcdefghijkl-0123456789"
    keychain = beh_mod.KeyChain({"first": [short_key], "second": [long_key]})

    reason = beh_mod._tool_error_reason(ValueError(f"bad key {long_key}"), keychain)

    assert reason == "ValueError: bad key [redacted]"


def test_tool_error_reason_masks_a_key_that_straddles_the_cap() -> None:
    """Masking runs before the cut, so no prefix of a key survives at the edge."""
    prefix = "x" * (495 - len("ValueError: "))
    exc = ValueError(prefix + KEY_WITH_SETTING_WORDS)

    reason = beh_mod._tool_error_reason(exc, SETTINGS_AND_KEY_KEYCHAIN)

    assert reason == "ValueError: " + prefix + "[reda"
    assert KEY_WITH_SETTING_WORDS[:4] not in reason


@pytest.mark.parametrize(
    "message, expected",
    [
        (
            "Rate limit reached for gpt-4o in organization org-AbCdEf0123456789 "
            "on tokens per min (TPM)",
            "Rate limit reached for gpt-4o in organization [redacted] "
            "on tokens per min (TPM)",
        ),
        ("quota for project proj_AbCdEf0123456789", "quota for project [redacted]"),
        ("user user-AbCdEf0123456789 is blocked", "user [redacted] is blocked"),
        (
            "rate limit for your organization (8e2b1c3d-1111-4a2b-9c3d-0123456789ab)",
            "rate limit for your organization ([redacted])",
        ),
        (
            "Incorrect API key provided: sk-proj-abc123XYZ",
            "Incorrect API key provided: [redacted]",
        ),
        ("org-chart and user-agent are fine", "org-chart and user-agent are fine"),
        ("task-0123456789abcdef not found", "task-0123456789abcdef not found"),
        ("", ""),
    ],
    ids=[
        "openai_org",
        "openai_project",
        "openai_user",
        "uuid_org",
        "unconfigured_sk_key",
        "short_suffix_kept",
        "no_word_boundary_kept",
        "empty",
    ],
)
def test_tool_error_reason_masks_account_identifiers(
    message: str, expected: str
) -> None:
    """Provider account ids never reach the requester; ordinary words do."""
    reason = beh_mod._tool_error_reason(RuntimeError(message), None)

    assert reason == (f"RuntimeError: {expected}" if expected else "RuntimeError")


@pytest.mark.parametrize("is_offchain", [True, False], ids=["offchain", "onchain"])
def test_tool_raise_counts_one_failed_task_for_its_tool(
    behaviour: Any, params_stub: Any, monkeypatch: Any, is_offchain: bool
) -> None:
    """A run whose tool raised is in mech_tasks_failed_total once, by tool."""
    _, inc = _stub_offchain_io(behaviour, monkeypatch)
    monkeypatch.setattr(
        behaviour, "_build_ipfs_store_file_req", lambda files: (object(), object())
    )

    _finish_tool_run(
        behaviour, params_stub, is_offchain, 49, _failed_future(TOOL_ERROR)
    )

    source = beh_mod.SOURCE_OFFCHAIN if is_offchain else beh_mod.SOURCE_ONCHAIN
    assert _metric_calls(inc, behaviour.mech_metrics.mech_tasks_failed_total) == [
        {
            "tool": "mytool",
            "reason": beh_mod.FAILURE_REASON_EXECUTION_FAILED,
            "source": source,
        }
    ]


def test_failure_counted_before_execution_is_not_counted_again(
    behaviour: Any, params_stub: Any, monkeypatch: Any
) -> None:
    """A request refused on price is one failed task, under its own reason."""
    _, inc = _stub_offchain_io(behaviour, monkeypatch)
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=50)
    behaviour._count_task_failure("mytool", beh_mod.FAILURE_REASON_PRICING_INVALID)
    behaviour._fail_as_mech_fault("tool mytool is priced above the signed rate")

    behaviour._handle_done_task(task_result=None)

    assert _metric_calls(inc, behaviour.mech_metrics.mech_tasks_failed_total) == [
        {
            "tool": "mytool",
            "reason": beh_mod.FAILURE_REASON_PRICING_INVALID,
            "source": beh_mod.SOURCE_OFFCHAIN,
        }
    ]


@pytest.mark.parametrize(
    "exc, expected",
    [
        (ValueError(""), "ValueError"),
        (ValueError("x" * (500 - len("ValueError: "))), "ValueError: " + "x" * 488),
        (ValueError("x" * 489), "ValueError: " + "x" * 488),
        (ValueError("x" * 5_000), "ValueError: " + "x" * 488),
    ],
    ids=["empty_message", "exactly_at_cap", "one_over_cap", "far_over_cap"],
)
def test_tool_error_reason_is_cut_to_the_cap(exc: Exception, expected: str) -> None:
    """The requester-facing text never exceeds MAX_TOOL_ERROR_CHARS."""
    assert beh_mod.MAX_TOOL_ERROR_CHARS == 500
    assert beh_mod._tool_error_reason(exc, None) == expected


def test_onchain_tool_error_message_is_delivered_and_marked_failed(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
) -> None:
    """On-chain still delivers, carrying the tool's message; the event row is failed."""
    params_stub.use_offchain = True
    captured_callback = _onchain_e2e_setup(behaviour, monkeypatch, fake_dialogue)

    _finish_tool_run(behaviour, params_stub, False, 43, _failed_future(TOOL_ERROR))

    assert captured_callback[0].keywords["response"]["result"] == TOOL_ERROR_REASON
    captured_callback[0](SimpleNamespace(ipfs_hash="bafyfakecid"), MagicMock())
    event = shared_state[beh_mod.PREDICT_API_EVENTS]["43"]["event"]["response"]
    assert (event["status"], event["error"], event["result"]) == (
        "failed",
        TOOL_ERROR_REASON,
        None,
    )
    assert behaviour._tool_error_reason is None


def test_tool_error_message_does_not_carry_over_to_the_next_task(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """The next run that fails without raising gets its own reason, not the last error."""
    _stub_offchain_io(behaviour, monkeypatch)
    _finish_tool_run(behaviour, params_stub, True, "req-44", _failed_future(TOOL_ERROR))

    _finish_tool_run(
        behaviour, params_stub, True, "req-45", _failed_future(TimeoutError())
    )

    responses = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]
    assert responses["req-44"]["error"] == TOOL_ERROR_REASON
    assert responses["req-45"]["error"] == "Invalid response"


def test_new_task_starts_without_a_tool_error_message(
    behaviour: Any, shared_state: Dict[str, Any], monkeypatch: Any
) -> None:
    """Picking up the next pending task clears any message left in the slot."""
    _stub_offchain_io(behaviour, monkeypatch)
    monkeypatch.setattr(behaviour, "_build_ipfs_get_file_req", lambda *a: (None, None))
    behaviour._tool_error_reason = TOOL_ERROR_REASON
    shared_state[beh_mod.PENDING_TASKS].append(
        _mark_download_finished(
            behaviour,
            {
                "requestId": 46,
                "request_delivery_rate": 100,
                "data": b"fake-ipfs-pointer",
            },
        )
    )

    behaviour._execute_task()

    assert behaviour._executing_task["requestId"] == 46
    assert behaviour._tool_error_reason is None


def test_timeout_after_a_tool_error_reports_the_timeout_reason(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """A run that reaches the timeout limit is a mech fault with the timeout message."""
    sent, _ = _stub_offchain_io(behaviour, monkeypatch)
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    params_stub.request_id_to_num_timeouts[47] = 0
    params_stub.timeout_limit = 1
    _seed_executing_task(behaviour, params_stub, is_offchain=True, req_id=47)
    behaviour._tool_error_reason = TOOL_ERROR_REASON

    behaviour._handle_timeout_task()

    stored = shared_state[beh_mod.OFFCHAIN_REQUEST_RESPONSES]["47"]
    assert (stored["status"], stored["fault"], stored["error"]) == (
        "failed",
        beh_mod.FAULT_MECH,
        "Task timed out 1 times during execution. ",
    )
    assert sent == []
    assert [t["request_id"] for t in shared_state[beh_mod.DONE_TASKS]] == [47]


def test_onchain_store_timeout_after_a_tool_error_records_a_failed_run(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    fake_dialogue: Any,
) -> None:
    """The tool raised, then its store reply timed out at the limit: still failed."""
    params_stub.use_offchain = True
    captured_callback = _onchain_e2e_setup(behaviour, monkeypatch, fake_dialogue)
    monkeypatch.setattr(beh_mod, "ProcessPool", lambda max_workers: MagicMock())
    params_stub.request_id_to_num_timeouts[48] = 0
    params_stub.timeout_limit = 1
    _finish_tool_run(behaviour, params_stub, False, 48, _failed_future(TOOL_ERROR))

    behaviour._handle_timeout_task()
    captured_callback[-1](SimpleNamespace(ipfs_hash="bafyfakecid"), MagicMock())

    event = shared_state[beh_mod.PREDICT_API_EVENTS]["48"]["event"]["response"]
    assert (event["status"], event["result"], event["error"]) == (
        "failed",
        None,
        "Task timed out 1 times during execution. ",
    )


@pytest.mark.parametrize(
    "helper, state_key",
    [
        (beh_mod._release_outstanding_nonce, beh_mod.ACCEPTED_NONCES_BY_SENDER),
        (beh_mod._discard_outstanding_nonce, beh_mod.ACCEPTED_NONCES_BY_SENDER),
        (beh_mod._discard_settling_nonce, beh_mod.SETTLING_NONCES_BY_SENDER),
    ],
)
def test_sequential_nonce_helpers_ignore_explicit_nonce_tasks(
    shared_state: Any, helper: Any, state_key: str
) -> None:
    """An explicit-nonce task never touches the sequential accepted/settling sets.

    Its nonce is a requester-chosen value that may collide numerically with
    a real sequential slot of the same sender.

    :param shared_state: pytest fixture, initial shared_state map.
    :param helper: the bookkeeping helper under test.
    :param state_key: the set the helper would otherwise mutate.
    """
    sender = "0xSender"
    shared_state[state_key] = {sender: {7}}
    helper(
        shared_state,
        {
            "sender": sender,
            "nonce": 7,
            "is_offchain": True,
            beh_mod.NONCE_MODE_KEY: beh_mod.NONCE_MODE_EXPLICIT,
        },
    )
    assert shared_state[state_key] == {sender: {7}}
    assert beh_mod.SETTLING_NONCES_BY_SENDER not in shared_state or shared_state[
        beh_mod.SETTLING_NONCES_BY_SENDER
    ] == {sender: {7}}


# ---------------------------------------------------------------------------
# setup() propagates openai_base_url into the process env so the OpenAI SDK
# picks it up at client instantiation time, in this process and in the pebble
# worker processes it forks.
# ---------------------------------------------------------------------------


def test_setup_exports_openai_base_url_when_set(
    context_stub: SimpleNamespace,
    params_stub: SimpleNamespace,
    monkeypatch: Any,
) -> None:
    """When openai_base_url is set, setup() puts it on os.environ."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    params_stub.openai_base_url = "https://proxy.example/mechs-openai/gw-key/v1"

    b = TaskExecutionBehaviour(name="task_execution", skill_context=context_stub)
    b.setup()

    assert (
        os.environ["OPENAI_BASE_URL"] == "https://proxy.example/mechs-openai/gw-key/v1"
    )


def test_setup_does_not_clear_openai_base_url_when_unset(
    context_stub: SimpleNamespace,
    params_stub: SimpleNamespace,
    monkeypatch: Any,
) -> None:
    """Empty openai_base_url must not wipe a pre-existing env value."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://preset.example/v1")
    params_stub.openai_base_url = ""

    b = TaskExecutionBehaviour(name="task_execution", skill_context=context_stub)
    b.setup()

    assert os.environ["OPENAI_BASE_URL"] == "https://preset.example/v1"


def test_setup_overwrites_existing_openai_base_url(
    context_stub: SimpleNamespace,
    params_stub: SimpleNamespace,
    monkeypatch: Any,
) -> None:
    """The deployment value is authoritative over any shell-inherited one."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://preset.example/v1")
    params_stub.openai_base_url = "https://proxy.example/mechs-openai/gw-key/v1"

    b = TaskExecutionBehaviour(name="task_execution", skill_context=context_stub)
    b.setup()

    assert (
        os.environ["OPENAI_BASE_URL"] == "https://proxy.example/mechs-openai/gw-key/v1"
    )


# ---------------------------------------------------------------------------
# The marketplace read and task pick-up are independent legs
# ---------------------------------------------------------------------------

OFFCHAIN_REQUEST_ID = 4242
OFFCHAIN_PROMPT = '{"prompt": "hi", "tool": "sum"}'


def _offchain_pending_task() -> Dict[str, Any]:
    """Build an accepted off-chain task as the HTTP handler enqueues it.

    :return: the pending-task dict.
    """
    return {
        "requestId": OFFCHAIN_REQUEST_ID,
        "request_delivery_rate": 1,
        "data": b"ptr",
        "contract_address": "0xmech",
        "is_offchain": True,
        "ipfs_data": OFFCHAIN_PROMPT,
    }


def test_execute_task_picks_up_offchain_task_while_the_read_is_outstanding(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    patch_ipfs_multihash: Callable,
) -> None:
    """An outstanding chain read does not hold back off-chain pick-up."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    params_stub.in_flight_read_req = True
    shared_state[beh_mod.PENDING_TASKS].append(_offchain_pending_task())
    handled: List[Any] = []
    monkeypatch.setattr(
        behaviour, "_handle_get_task", lambda *a, **k: handled.append(True)
    )

    behaviour._execute_task()

    assert shared_state[beh_mod.PENDING_TASKS] == []
    assert behaviour._executing_task is not None
    assert behaviour._executing_task["requestId"] == OFFCHAIN_REQUEST_ID
    assert handled


def test_execute_task_waits_while_a_task_leg_is_in_flight(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
) -> None:
    """The executor's own flag still gates pick-up."""
    params_stub.in_flight_req = True
    params_stub.in_flight_read_req = False
    shared_state[beh_mod.PENDING_TASKS].append(_offchain_pending_task())

    behaviour._execute_task()

    assert len(shared_state[beh_mod.PENDING_TASKS]) == 1
    assert behaviour._executing_task is None


def test_marketplace_read_is_not_dispatched_while_a_read_is_outstanding(
    behaviour: Any,
    params_stub: Any,
    monkeypatch: Any,
) -> None:
    """Only one marketplace read is outstanding at a time."""
    marketplace_key = beh_mod.RequestType.MARKETPLACE.value
    params_stub.in_flight_req = False
    params_stub.in_flight_read_req = True
    params_stub.req_params.from_block = {marketplace_key: 100}
    params_stub.req_params.last_polling = {marketplace_key: 0.0}
    params_stub.polling_interval = 0.0
    dispatched: List[Any] = []
    monkeypatch.setattr(
        behaviour,
        "_check_undelivered_reqs_marketplace",
        lambda: dispatched.append(True),
    )

    behaviour._check_for_new_marketplace_reqs()

    assert dispatched == []


def test_status_check_waits_while_the_read_is_outstanding(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """The pending-status check does not add a second contract call to the read's."""
    params_stub.in_flight_req = False
    params_stub.in_flight_read_req = True
    params_stub.use_mech_marketplace = True
    behaviour.last_status_check_time = 0.0
    shared_state[beh_mod.PENDING_TASKS].append(
        {"requestId": 1, "request_delivery_rate": 1}
    )
    monkeypatch.setattr(time, "time", lambda: 1_000_000.0)

    behaviour._update_pending_tasks()

    assert behaviour.last_status_check_time == 0.0


def test_payment_types_read_waits_while_the_read_is_outstanding(
    behaviour: Any,
    params_stub: Any,
) -> None:
    """The mech-types read does not add a second contract call to the read's."""
    params_stub.in_flight_req = False
    params_stub.in_flight_read_req = True

    assert behaviour._get_payment_types() is False


# ---------------------------------------------------------------------------
# The head read paired with each marketplace scan
# ---------------------------------------------------------------------------

PAIRED_HEAD = 1_500_000


def _due_poll(params_stub: Any, from_block: int = 100) -> str:
    """Put the poll cadence and bookmark in a state where a scan is due.

    :param params_stub: the params fixture to configure.
    :param from_block: the bookmark the scan would start from.
    :return: the marketplace request-type key.
    """
    marketplace_key = beh_mod.RequestType.MARKETPLACE.value
    params_stub.in_flight_req = False
    params_stub.in_flight_read_req = False
    params_stub.use_mech_marketplace = True
    params_stub.req_params.from_block = {marketplace_key: from_block}
    params_stub.req_params.last_polling = {marketplace_key: 0.0}
    params_stub.polling_interval = 0.0
    return marketplace_key


def test_poll_reads_the_head_before_dispatching_the_scan(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """With no head paired yet, the poll reads the head and holds the scan back."""
    marketplace_key = _due_poll(params_stub)
    dispatched: List[Any] = []
    monkeypatch.setattr(
        behaviour,
        "_check_undelivered_reqs_marketplace",
        lambda: dispatched.append(True),
    )

    behaviour._check_for_new_marketplace_reqs()

    assert dispatched == []
    assert params_stub.req_type == beh_mod.RequestType.SCAN_HEAD.value
    assert params_stub.in_flight_read_req is True
    assert params_stub.in_flight_req is False
    # the cadence is not consumed, so the next tick still sees a poll as due
    assert params_stub.req_params.last_polling[marketplace_key] == 0.0
    assert shared_state.get(beh_mod.MARKETPLACE_SCAN_HEAD) is None


def test_poll_dispatches_the_scan_once_a_head_is_paired(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
) -> None:
    """With a head paired, the poll dispatches the scan and consumes the cadence."""
    marketplace_key = _due_poll(params_stub)
    shared_state[beh_mod.MARKETPLACE_SCAN_HEAD] = PAIRED_HEAD
    dispatched: List[Any] = []
    monkeypatch.setattr(
        behaviour,
        "_check_undelivered_reqs_marketplace",
        lambda: dispatched.append(True),
    )
    head_reads: List[Any] = []
    monkeypatch.setattr(
        behaviour, "_request_scan_head", lambda: head_reads.append(True)
    )
    monkeypatch.setattr(time, "time", lambda: 2000.0)

    behaviour._check_for_new_marketplace_reqs()

    assert dispatched == [True]
    assert head_reads == []
    assert params_stub.in_flight_read_req is True
    assert params_stub.req_params.last_polling[marketplace_key] == 2000.0


def test_head_read_and_scan_never_overlap(
    behaviour: Any,
    params_stub: Any,
    monkeypatch: Any,
) -> None:
    """While either leg of the read is outstanding, neither is dispatched again."""
    _due_poll(params_stub)
    params_stub.in_flight_read_req = True
    dispatched: List[Any] = []
    monkeypatch.setattr(
        behaviour,
        "_check_undelivered_reqs_marketplace",
        lambda: dispatched.append("scan"),
    )
    monkeypatch.setattr(
        behaviour, "_request_scan_head", lambda: dispatched.append("head")
    )

    behaviour._check_for_new_marketplace_reqs()

    assert dispatched == []


def test_execute_task_picks_up_offchain_task_while_the_head_read_is_outstanding(
    behaviour: Any,
    params_stub: Any,
    shared_state: Dict[str, Any],
    monkeypatch: Any,
    patch_ipfs_multihash: Callable,
) -> None:
    """The head read is part of the read leg, so pick-up does not wait for it either."""
    patch_ipfs_multihash()
    params_stub.in_flight_req = False
    params_stub.in_flight_read_req = True
    params_stub.req_type = beh_mod.RequestType.SCAN_HEAD.value
    shared_state[beh_mod.PENDING_TASKS].append(_offchain_pending_task())
    monkeypatch.setattr(behaviour, "_handle_get_task", lambda *a, **k: None)

    behaviour._execute_task()

    assert shared_state[beh_mod.PENDING_TASKS] == []
    assert behaviour._executing_task is not None


def test_cold_start_head_read_owns_the_marketplace_request_type(
    behaviour: Any,
    params_stub: Any,
) -> None:
    """The cold-start bookmark read is tagged marketplace, not scan-head."""
    params_stub.req_type = None
    params_stub.in_flight_req = False

    behaviour._populate_from_block()

    assert params_stub.req_type == beh_mod.RequestType.MARKETPLACE.value
    assert params_stub.in_flight_req is True
    assert params_stub.in_flight_read_req is False


def test_failed_head_read_waits_out_the_poll_interval(
    behaviour: Any,
    params_stub: Any,
    monkeypatch: Any,
) -> None:
    """A failed head read backs off instead of being retried on the next tick."""
    marketplace_key = _due_poll(params_stub)
    params_stub.polling_interval = 300.0
    params_stub.req_params.last_polling[marketplace_key] = 1000.0
    monkeypatch.setattr(time, "time", lambda: 1100.0)
    head_reads: List[Any] = []
    monkeypatch.setattr(
        behaviour, "_request_scan_head", lambda: head_reads.append(True)
    )

    behaviour._check_for_new_marketplace_reqs()

    assert head_reads == []
