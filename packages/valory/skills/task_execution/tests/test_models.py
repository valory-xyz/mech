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

"""Tests for the task_execution skill's models."""

from types import SimpleNamespace
from typing import Any, Dict, List, cast
from unittest.mock import MagicMock

import pytest
from aea.exceptions import AEAEnforceError

import packages.valory.skills.task_execution.models as m

SAMPLE_API_KEYS = {"openai": ["sample-value-1", "sample-value-2"]}
UNKNOWN_CONFIG_KEY = "not_a_task_execution_param"
UNREAD_KWARGS_WARNING = "have not been set"

# Every optional key Params reads, with values that Params stores unchanged.
OPTIONAL_PARAMS: Dict[str, Any] = {
    "step_in_list_size": 7,
    "mech_events_chain_id": 100,
    "gnosis_ledger_rpc": "http://gnosis.rpc",
    "polygon_ledger_rpc": "http://polygon.rpc",
    "base_ledger_rpc": "http://base.rpc",
    "optimism_ledger_rpc": "http://optimism.rpc",
    "robinhood_ledger_rpc": "http://robinhood.rpc",
    "arbitrum_ledger_rpc": "http://arbitrum.rpc",
    "celo_ledger_rpc": "http://celo.rpc",
    "ethereum_ledger_rpc": "http://ethereum.rpc",
    "use_offchain": True,
    "mech_terms_url": "https://example.com/terms",
    "preimage_retention_enabled": False,
    "preimage_retention_seconds": 60,
    "preimage_incomplete_cap_seconds": 120,
    "preimage_sweep_interval": 30.0,
    "preimage_key_prefix": "sample_prefix/",
    "preimage_list_page_size": 10,
    "preimage_max_write_attempts": 2,
    "preimage_max_list_attempts": 3,
}


def _unread_kwargs_warnings(logger: MagicMock) -> List[str]:
    """Return the framework warnings listing kwargs that reached ``Model`` unread.

    :param logger: the logger spy on the skill context.
    :return: the matching warning messages.
    """
    messages = [str(call.args[0]) for call in logger.warning.call_args_list]
    return [message for message in messages if UNREAD_KWARGS_WARNING in message]


@pytest.fixture
def logger_spy(params_kwargs: Dict[str, Any]) -> MagicMock:
    """Swap the skill context for one whose logger records calls.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :return: the logger spy.
    """
    logger = MagicMock()
    params_kwargs["skill_context"] = SimpleNamespace(
        skill_id=params_kwargs["skill_context"].skill_id, logger=logger
    )
    return logger


def test_params_consume_their_config_keys(
    params_kwargs: Dict[str, Any], logger_spy: MagicMock
) -> None:
    """
    Every key Params reads is taken out of kwargs before the base ``Model`` sees them.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :param logger_spy: logger recording the framework's warnings.
    """
    params_kwargs.update(OPTIONAL_PARAMS, api_keys=SAMPLE_API_KEYS)
    p: m.Params = m.Params(name="params", **params_kwargs)

    assert _unread_kwargs_warnings(logger_spy) == []
    assert p.api_keys == SAMPLE_API_KEYS
    for key, value in OPTIONAL_PARAMS.items():
        assert getattr(p, key) == value, key


def test_params_report_only_config_keys_they_do_not_read(
    params_kwargs: Dict[str, Any], logger_spy: MagicMock
) -> None:
    """
    A key Params does not know is the only one the framework reports as unread.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :param logger_spy: logger recording the framework's warnings.
    """
    params_kwargs.update(api_keys=SAMPLE_API_KEYS, **{UNKNOWN_CONFIG_KEY: 1})
    m.Params(name="params", **params_kwargs)

    (warning,) = _unread_kwargs_warnings(logger_spy)
    assert UNKNOWN_CONFIG_KEY in warning
    assert "api_keys" not in warning
    assert SAMPLE_API_KEYS["openai"][0] not in warning


def test_params_init_derivations(
    params_kwargs: Dict[str, Any], dialogue_skill_context: Any
) -> None:
    """
    Initialize Params and verify derived fields and defaults.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    :param dialogue_skill_context: Minimal skill context passed through in kwargs.
    :type dialogue_skill_context: Any
    """
    p: m.Params = m.Params(name="params", **params_kwargs)

    # basic mirrors
    assert p.polling_interval == 12.5
    assert p.task_deadline == 111.0
    assert p.cleanup_freq == 77

    # lower-casing of mech keys + dataclass conversion
    assert set(p.mech_to_config.keys()) == {"0xmech"}
    cfg: m.MechConfig = p.mech_to_config["0xmech"]
    assert isinstance(cfg, m.MechConfig)
    assert cfg.use_dynamic_pricing is True
    assert cfg.is_marketplace_mech is False

    # agent_mech_contract_addresses derived from keys
    assert p.agent_mech_contract_addresses == ["0xmech"]

    # marketplace flag computed from address
    assert p.use_mech_marketplace is False  # ZERO_ADDRESS -> disabled

    # default counters/maps
    assert p.request_id_to_num_timeouts[123] == 0  # defaultdict
    assert p.req_to_callback == {}
    assert p.req_to_error_callback == {}
    assert p.req_to_deadline == {}

    # request params structure
    assert p.req_params.from_block == {"legacy": None, "marketplace": None}
    assert p.req_params.last_polling == {"legacy": None, "marketplace": None}


def test_params_openai_base_url_defaults_empty(
    params_kwargs: Dict[str, Any],
) -> None:
    """openai_base_url defaults to '' when the kwarg is absent."""
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.openai_base_url == ""


def test_params_openai_base_url_passthrough(
    params_kwargs: Dict[str, Any],
) -> None:
    """openai_base_url is carried through from kwargs verbatim."""
    params_kwargs["openai_base_url"] = "https://proxy.example/mechs-openai/gw-key/v1"
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.openai_base_url == ("https://proxy.example/mechs-openai/gw-key/v1")


def test_params_openai_base_url_none_treated_as_empty(
    params_kwargs: Dict[str, Any],
) -> None:
    """A None kwarg (autonomy's unresolved-default sentinel) coerces to ''."""
    params_kwargs["openai_base_url"] = None
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.openai_base_url == ""


def test_mech_config_from_dict_defaults_and_values() -> None:
    """Build MechConfig from dict and verify defaulted flags and overrides."""
    assert m.MechConfig.from_dict({}) == m.MechConfig(False, False)
    assert m.MechConfig.from_dict({"use_dynamic_pricing": True}) == m.MechConfig(
        True, False
    )
    assert m.MechConfig.from_dict({"is_marketplace_mech": True}) == m.MechConfig(
        False, True
    )
    assert m.MechConfig.from_dict(
        {"use_dynamic_pricing": True, "is_marketplace_mech": True}
    ) == m.MechConfig(True, True)


def test_request_params_defaults() -> None:
    """Ensure RequestParams default maps for from_block and last_polling."""
    rp: m.RequestParams = m.RequestParams()
    assert rp.from_block == {"legacy": None, "marketplace": None}
    assert rp.last_polling == {"legacy": None, "marketplace": None}


def test_params_marketplace_flag_true(params_kwargs: Dict[str, Any]) -> None:
    """
    Set a non-zero marketplace address and ensure use_mech_marketplace is True.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    """
    params_kwargs["mech_marketplace_address"] = "0xabc123"
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.use_mech_marketplace is True


def test_params_price_inputs_default(params_kwargs: Dict[str, Any]) -> None:
    """The fixed share defaults to 0 and the fee to 15%."""
    for key in ("fixed_cost_per_request", "marketplace_fee_bp"):
        params_kwargs.pop(key, None)
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert (p.fixed_cost_per_request, p.marketplace_fee_bp) == (0, 1500)


def test_params_require_payment_token_decimals(params_kwargs: Dict[str, Any]) -> None:
    """Decimals have no default: a missing value fails at startup, not per task."""
    params_kwargs.pop("payment_token_decimals")
    with pytest.raises(AEAEnforceError, match="payment_token_decimals"):
        m.Params(name="params", **params_kwargs)


def test_params_tools_pricing_rejects_negative_floor(
    params_kwargs: Dict[str, Any],
) -> None:
    """A negative tool floor is refused; it would otherwise price below zero."""
    params_kwargs["tools_to_package_hash"] = {"sum": "h1"}
    params_kwargs["tools_to_pricing"] = {"sum": -1}
    with pytest.raises(AEAEnforceError, match="tools_to_pricing"):
        m.Params(name="params", **params_kwargs)


SERVED_TOOLS = {"sum": "h1", "mul": "h2"}


def test_params_minimum_cap_may_list_some_of_the_served_tools(
    params_kwargs: Dict[str, Any],
) -> None:
    """A minimum cap is optional per tool, and absent by default."""
    params_kwargs["tools_to_package_hash"] = dict(SERVED_TOOLS)
    assert m.Params(name="params", **dict(params_kwargs)).tools_to_minimum_cap == {}

    params_kwargs["tools_to_minimum_cap"] = {"sum": 200}
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.tools_to_minimum_cap == {"sum": 200}


@pytest.mark.parametrize(
    "caps, message",
    [
        ({"div": 200}, "Unknown tools in tools_to_minimum_cap: div"),
        ({"sum": -1}, "whole numbers >= 0"),
        ({"sum": 1.5}, "whole numbers >= 0"),
        ({"sum": "200"}, "whole numbers >= 0"),
        ({"sum": True}, "whole numbers >= 0"),
        ({"sum": None}, "whole numbers >= 0"),
    ],
    ids=["unserved_tool", "negative", "fraction", "text", "bool", "none"],
)
def test_params_minimum_cap_rejects_unusable_entries(
    params_kwargs: Dict[str, Any], caps: Dict[str, Any], message: str
) -> None:
    """A cap for a tool the mech does not serve, or one that is not a whole number, stops startup."""
    params_kwargs["tools_to_package_hash"] = dict(SERVED_TOOLS)
    params_kwargs["tools_to_minimum_cap"] = caps
    with pytest.raises(AEAEnforceError, match=message):
        m.Params(name="params", **params_kwargs)


@pytest.mark.parametrize(
    "tool, floor, listed, expected_charge, expected_cap",
    [
        ("sum", 50, 200, 100, 200),
        ("sum", 150, 120, 150, 150),
        ("sum", 50, 0, 100, 100),
        ("mul", 0, 0, 100, 100),
        (None, 0, 0, 100, 100),
    ],
    ids=[
        "cap_above_charge",
        "cap_below_floor",
        "zero_cap",
        "tool_not_listed",
        "unknown_tool",
    ],
)
def test_minimum_cap_is_the_larger_of_the_listed_cap_and_the_minimum_charge(
    tool: Any, floor: int, listed: int, expected_charge: int, expected_cap: int
) -> None:
    """The minimum cap never drops below the minimum charge, which it does not change."""
    params = SimpleNamespace(
        fixed_cost_per_request=85,
        payment_token_decimals=6,
        marketplace_fee_bp=1500,
        tools_to_pricing={"sum": floor},
        tools_to_minimum_cap={"sum": listed} if listed else {},
    )
    assert m.minimum_charge(params, tool) == expected_charge
    assert m.minimum_cap(params, tool) == expected_cap


def test_params_price_inputs_keep_explicit_zero(params_kwargs: Dict[str, Any]) -> None:
    """An explicit 0 fee or 0 fixed share stays 0 instead of falling back to the default."""
    params_kwargs.update(
        payment_token_decimals=6, fixed_cost_per_request=0, marketplace_fee_bp=0
    )
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert (
        p.payment_token_decimals,
        p.fixed_cost_per_request,
        p.marketplace_fee_bp,
    ) == (
        6,
        0,
        0,
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("payment_token_decimals", 5),
        ("fixed_cost_per_request", -1),
        ("marketplace_fee_bp", 10_000),
        ("marketplace_fee_bp", -1),
    ],
)
def test_params_price_inputs_reject_out_of_range(
    params_kwargs: Dict[str, Any], field: str, value: int
) -> None:
    """Decimals below 6, a negative fixed share, or a fee outside [0, 10000) are refused."""
    params_kwargs[field] = value
    with pytest.raises(AEAEnforceError, match=field):
        m.Params(name="params", **params_kwargs)


def test_params_max_prompt_bytes_defaults_when_unset(
    params_kwargs: Dict[str, Any],
) -> None:
    """An unset or null ``max_prompt_bytes`` keeps the default bound."""
    assert "max_prompt_bytes" not in params_kwargs
    unset: m.Params = m.Params(name="params", **params_kwargs)
    params_kwargs["max_prompt_bytes"] = None
    null: m.Params = m.Params(name="params", **params_kwargs)

    assert m.DEFAULT_MAX_PROMPT_BYTES == 100_000
    assert unset.max_prompt_bytes == m.DEFAULT_MAX_PROMPT_BYTES
    assert null.max_prompt_bytes == m.DEFAULT_MAX_PROMPT_BYTES


@pytest.mark.parametrize("value", [1, 250_000, m.SINGLE_BLOCK_BYTES - 1])
def test_params_max_prompt_bytes_accepts_values_below_single_block_bound(
    params_kwargs: Dict[str, Any], value: int
) -> None:
    """A positive integer below the single-block bound is used as configured."""
    params_kwargs["max_prompt_bytes"] = value
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.max_prompt_bytes == value


@pytest.mark.parametrize(
    "value",
    [0, -1, m.SINGLE_BLOCK_BYTES, m.SINGLE_BLOCK_BYTES + 1, 1.5, "250000", True, []],
    ids=[
        "zero",
        "negative",
        "single_block_bound",
        "over_single_block_bound",
        "float",
        "string",
        "bool",
        "list",
    ],
)
def test_params_max_prompt_bytes_rejects_values_outside_bound(
    params_kwargs: Dict[str, Any], value: Any
) -> None:
    """A value that is not an integer in (0, single-block bound) fails at startup."""
    params_kwargs["max_prompt_bytes"] = value
    with pytest.raises(AEAEnforceError, match="max_prompt_bytes"):
        m.Params(name="params", **params_kwargs)


def test_single_block_bound_matches_offchain_request_bound() -> None:
    """The bound ``max_prompt_bytes`` is checked against is the request-file bound."""
    from packages.valory.skills.task_execution import handlers

    assert m.SINGLE_BLOCK_BYTES == handlers.MAX_IPFS_DATA_BYTES == 256 * 1024


def test_params_tools_pricing_keys_match_ok(params_kwargs: Dict[str, Any]) -> None:
    """
    When tools_to_pricing keys match tools_to_package_hash, initialization succeeds.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    """
    params_kwargs["tools_to_package_hash"] = {"sum": "h1", "mul": "h2"}
    params_kwargs["tools_to_pricing"] = {"sum": 10, "mul": 20}
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.tools_to_pricing == {"sum": 10, "mul": 20}


def test_params_tools_pricing_keys_mismatch_raises(
    params_kwargs: Dict[str, Any],
) -> None:
    """
    A priced tool the mech does not serve should raise an enforcement error.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    """
    params_kwargs["tools_to_package_hash"] = {"sum": "h1"}
    params_kwargs["tools_to_pricing"] = {"mul": 20}  # mismatch
    with pytest.raises(AEAEnforceError) as ei:
        m.Params(name="params", **params_kwargs)
    assert "Unknown tools in tools_to_pricing: mul" in str(ei.value)


@pytest.mark.parametrize("pricing", [{}, {"sum": 10}, {"sum": 0}])
def test_params_tools_pricing_may_leave_tools_out(
    params_kwargs: Dict[str, Any], pricing: Dict[str, int]
) -> None:
    """A tool the mech serves may have no floor; the listed ones keep theirs.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :param pricing: the tools_to_pricing map under test.
    """
    params_kwargs["tools_to_package_hash"] = {"sum": "h1", "mul": "h2"}
    params_kwargs["tools_to_pricing"] = pricing
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.tools_to_pricing == pricing
    assert m.minimum_charge(p, "mul") == m.MINIMUM_CHARGE_BASE_UNITS


def test_params_missing_required_key_raises(
    dialogue_skill_context: Any, params_kwargs: Dict[str, Any]
) -> None:
    """
    Missing a required key (e.g., num_agents) should raise an enforcement error.

    :param dialogue_skill_context: Minimal skill context passed through in kwargs.
    :type dialogue_skill_context: Any
    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    """
    bad: Dict[str, Any] = params_kwargs.copy()
    bad.pop("num_agents")
    with pytest.raises(AEAEnforceError):
        m.Params(name="params", **bad)


def test_params_wrong_type_raises(
    dialogue_skill_context: Any, params_kwargs: Dict[str, Any]
) -> None:
    """
    Wrong type for a required key (e.g., agent_index as str) should raise an enforcement error.

    :param dialogue_skill_context: Minimal skill context passed through in kwargs.
    :type dialogue_skill_context: Any
    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    """
    bad: Dict[str, Any] = params_kwargs.copy()
    bad["agent_index"] = "not-an-int"
    with pytest.raises(AEAEnforceError):
        m.Params(name="params", **bad)


def test_params_empty_mech_to_config_raises_value_error(
    params_kwargs: Dict[str, Any],
) -> None:
    """Empty mech_to_config should raise ValueError when no address can be set."""
    params_kwargs["mech_to_config"] = {}
    with pytest.raises(ValueError, match="No mech contract addresses found"):
        m.Params(name="params", **params_kwargs)


@pytest.mark.parametrize(
    "mech_to_config, fallback, expected",
    [
        (
            {
                "0xlegacy": m.MechConfig(
                    use_dynamic_pricing=False, is_marketplace_mech=False
                ),
                "0xmarket": m.MechConfig(
                    use_dynamic_pricing=False, is_marketplace_mech=True
                ),
            },
            "0xlegacy",
            "0xmarket",
        ),
        (
            {
                "0xlegacy": m.MechConfig(
                    use_dynamic_pricing=False, is_marketplace_mech=False
                )
            },
            "0xlegacy",
            "0xlegacy",
        ),
        ({}, "0xonly", "0xonly"),
    ],
    ids=["prefers-marketplace-mech", "falls-back-to-first", "empty-config"],
)
def test_metrics_mech_address_prefers_marketplace_mech(
    mech_to_config: Dict[str, Any], fallback: str, expected: str
) -> None:
    """The label picks the marketplace mech, else the first configured mech.

    :param mech_to_config: the per-mech config map.
    :param fallback: ``agent_mech_contract_address``.
    :param expected: the label value.
    """
    params = cast(
        m.MetricsParams,
        SimpleNamespace(
            mech_to_config=mech_to_config,
            agent_mech_contract_address=fallback,
            default_chain_id="gnosis",
        ),
    )
    assert m.metrics_mech_address(params) == expected


def test_offchain_metric_labels_pairs_chain_with_marketplace_mech() -> None:
    """One helper feeds every off-chain series so the two skills cannot drift."""
    params = cast(
        m.MetricsParams,
        SimpleNamespace(
            mech_to_config={
                "0xmarket": m.MechConfig(
                    use_dynamic_pricing=False, is_marketplace_mech=True
                )
            },
            agent_mech_contract_address="0xother",
            default_chain_id=100,
        ),
    )
    assert m.offchain_metric_labels(params) == {
        "chain": "100",
        "mech_address": "0xmarket",
    }


def test_metrics_mech_address_is_lower_cased_regardless_of_config_case() -> None:
    """A checksummed address in config must not split one mech into two label values.

    task_execution lower-cases its mech keys and task_submission_abci keeps the
    configured case; both go through this helper, so it normalises.
    """
    params = cast(
        m.MetricsParams,
        SimpleNamespace(
            mech_to_config={
                "0xFf82123dFB52ab75C417195c5fDB87630145ae81": m.MechConfig(
                    use_dynamic_pricing=False, is_marketplace_mech=True
                )
            },
            agent_mech_contract_address="0xAbC",
            default_chain_id="gnosis",
        ),
    )
    assert (
        m.metrics_mech_address(params) == "0xff82123dfb52ab75c417195c5fdb87630145ae81"
    )
    fallback = cast(
        m.MetricsParams,
        SimpleNamespace(
            mech_to_config={}, agent_mech_contract_address="0xAbC", default_chain_id="1"
        ),
    )
    assert m.metrics_mech_address(fallback) == "0xabc"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("https://www.valory.xyz/terms/mechs", "https://www.valory.xyz/terms/mechs"),
        (
            "  https://www.valory.xyz/terms/mechs  ",
            "https://www.valory.xyz/terms/mechs",
        ),
        ("", ""),
        ("   ", ""),
        (None, ""),
    ],
    ids=["set", "stripped", "empty", "whitespace", "none"],
)
def test_params_mech_terms_url_is_stripped_and_defaults_to_empty(
    params_kwargs: Dict[str, Any], given: Any, expected: str
) -> None:
    """
    ``mech_terms_url`` is stripped; blank or null means no terms are advertised.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    :param given: the configured value.
    :type given: Any
    :param expected: the value Params must expose.
    :type expected: str
    """
    params_kwargs["mech_terms_url"] = given
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.mech_terms_url == expected


def test_params_mech_terms_url_absent_means_none_advertised(
    params_kwargs: Dict[str, Any],
) -> None:
    """
    A skill config without the key advertises no terms.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    """
    params_kwargs.pop("mech_terms_url", None)
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.mech_terms_url == ""


def test_params_preimage_retention_is_on_by_default(
    params_kwargs: Dict[str, Any],
) -> None:
    """
    A skill config without the retention keys gets the durable buffer switched on.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    """
    for key in (
        "preimage_retention_enabled",
        "preimage_retention_seconds",
        "preimage_incomplete_cap_seconds",
    ):
        params_kwargs.pop(key, None)
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.preimage_retention_enabled is True
    assert p.preimage_retention_seconds == 86400
    assert p.preimage_incomplete_cap_seconds == 7 * 86400


def test_params_preimage_retention_can_be_switched_off(
    params_kwargs: Dict[str, Any],
) -> None:
    """
    An explicit False opts the mech out of the durable buffer.

    :param params_kwargs: Baseline keyword arguments used to construct Params.
    :type params_kwargs: Dict[str, Any]
    """
    params_kwargs["preimage_retention_enabled"] = False
    p: m.Params = m.Params(name="params", **params_kwargs)
    assert p.preimage_retention_enabled is False


HELPER_TOOL = "sum"
HELPER_LISTED_CAP = 15_000
HELPER_MECH_RATE = 10_000


@pytest.mark.parametrize(
    "minimum_caps, priced, mech_rate, expected",
    [
        ({HELPER_TOOL: HELPER_LISTED_CAP}, True, HELPER_MECH_RATE, HELPER_LISTED_CAP),
        ({HELPER_TOOL: HELPER_LISTED_CAP}, False, HELPER_MECH_RATE, HELPER_LISTED_CAP),
        ({HELPER_TOOL: 500}, True, HELPER_MECH_RATE, 500),
        ({}, True, HELPER_MECH_RATE, HELPER_MECH_RATE),
        ({}, False, HELPER_MECH_RATE, m.MINIMUM_CHARGE_BASE_UNITS),
        ({}, True, None, m.MINIMUM_CHARGE_BASE_UNITS),
    ],
)
def test_accepted_minimum_cap(
    minimum_caps: Dict[str, int],
    priced: bool,
    mech_rate: Any,
    expected: int,
) -> None:
    """A tool with no listed minimum keeps the mech delivery rate only when priced."""
    params = SimpleNamespace(
        payment_token_decimals=6,
        fixed_cost_per_request=0,
        marketplace_fee_bp=0,
        tools_to_pricing={},
        tools_to_minimum_cap=dict(minimum_caps),
    )
    assert m.accepted_minimum_cap(params, HELPER_TOOL, mech_rate, priced) == expected


@pytest.mark.parametrize(
    "floors, expected",
    [
        ({}, False),
        ({"sum": 1, "mul": 2}, False),
        ({"sum": 1}, True),
        ({"mul": 0}, True),
    ],
)
def test_is_partial_floor_map(floors: Dict[str, int], expected: bool) -> None:
    """A map is partial when it floors some served tools but not all."""
    assert m.is_partial_floor_map(floors, {"sum": "h1", "mul": "h2"}) is expected
