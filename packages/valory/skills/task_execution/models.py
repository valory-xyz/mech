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

"""This module contains the shared state for the abci skill of Mech."""

import dataclasses
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Set

from aea.exceptions import enforce
from aea.skills.base import Model

from packages.valory.skills.abstract_round_abci.utils import check_type
from packages.valory.skills.task_execution.utils.local_cid import (
    _MAX_BLOCK_BYTES as SINGLE_BLOCK_BYTES,
)

ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"
BASIS_POINTS = 10_000
# fixed_cost_per_request is expressed in USD with this many decimals.
USD_DECIMALS = 6
# The least a failed run is priced at before the cap clamp, so a batch made of
# failed runs never sums to zero, which BalanceTrackerBase.sol:269 rejects. A
# requester who signed a cap of 0 is still clamped to 0.
FAILED_RUN_MIN_RATE = 1
# The least ``minimum_charge`` returns, in payment-asset base units, so no
# accepted run is charged zero. An off-chain request whose signed cap is below
# the minimum charge (any cap of 0) is refused at acceptance.
MINIMUM_CHARGE_BASE_UNITS = 1
# ``pricing_mode`` on the predict-api event: the rule that set the charge.
PRICING_CAP_AND_ACTUAL = "cap_and_actual"
PRICING_FAILED_FLOOR = "failed_floor"
PRICING_SIGNED_CAP = "signed_cap"
PRICING_NVM_FLOOR = "nvm_floor"
PRICING_ONCHAIN_MAX = "onchain_max"
# ``max_prompt_bytes`` when the deployment sets none: the bound on the UTF-8
# byte length of a request's ``prompt`` field.
DEFAULT_MAX_PROMPT_BYTES = 100_000


def prompt_byte_length(prompt: str) -> int:
    """Return the size of ``prompt`` as measured against ``max_prompt_bytes``.

    The off-chain accept check and the execution check both measure with
    this, so a prompt one of them admits is never refused by the other.

    :param prompt: the decoded ``prompt`` field of the request metadata.
    :return: the UTF-8 byte length of the prompt.
    """
    return len(prompt.encode("utf-8"))


@dataclasses.dataclass
class MechConfig:
    """Mech config dataclass."""

    use_dynamic_pricing: bool
    is_marketplace_mech: bool

    @staticmethod
    def from_dict(raw_dict: Dict[str, bool]) -> "MechConfig":
        """From dict."""
        return MechConfig(
            use_dynamic_pricing=raw_dict.get("use_dynamic_pricing", False),
            is_marketplace_mech=raw_dict.get("is_marketplace_mech", False),
        )


@dataclasses.dataclass
class RequestParams:
    """Mech Req Params dataclass."""

    from_block: Dict[str, Optional[int]] = dataclasses.field(
        default_factory=lambda: {"legacy": None, "marketplace": None}
    )
    last_polling: Dict[str, Optional[float]] = dataclasses.field(
        default_factory=lambda: {"legacy": None, "marketplace": None}
    )


class MetricsParams(Protocol):
    """The subset of skill params the Prometheus label helpers read.

    Both ``task_execution.Params`` and ``task_submission_abci.Params``
    satisfy it structurally, and so does a test stub carrying these three
    attributes.
    """

    mech_to_config: Dict[str, "MechConfig"]
    agent_mech_contract_address: str
    default_chain_id: str


def metrics_mech_address(params: MetricsParams) -> str:
    """Return the mech address used as the ``mech_address`` Prometheus label.

    Off-chain requests are always delivered through the marketplace mech,
    so prefer the first ``mech_to_config`` entry flagged
    ``is_marketplace_mech``; fall back to the first configured mech so
    legacy single-mech deployments still get a stable label. Lower-cased:
    ``task_execution.Params`` lower-cases its mech keys and
    ``task_submission_abci.Params`` keeps the configured case, and one
    mech must be one label value across both skills.

    :param params: the skill params.
    :return: the label value.
    """
    for mech, config in params.mech_to_config.items():
        if config.is_marketplace_mech:
            return str(mech).lower()
    return str(params.agent_mech_contract_address).lower()


def offchain_metric_labels(params: MetricsParams) -> Dict[str, str]:
    """Return the ``chain`` / ``mech_address`` labels shared by every off-chain series.

    :param params: the skill params.
    :return: the label kwargs.
    """
    return {
        "chain": str(params.default_chain_id),
        "mech_address": metrics_mech_address(params),
    }


class PricingParams(Protocol):
    """The subset of skill params the price helpers read."""

    fixed_cost_per_request: int
    payment_token_decimals: int
    marketplace_fee_bp: int
    tools_to_pricing: Dict[str, int]
    tools_to_minimum_cap: Dict[str, int]


def gross_up_for_fee(amount: int, fee_bp: int) -> int:
    """Return the smallest charge that leaves ``amount`` after the marketplace fee.

    :param amount: what the mech must keep, in payment-asset base units.
    :param fee_bp: the marketplace fee in basis points, below ``BASIS_POINTS``.
    :return: ``ceil(amount * BASIS_POINTS / (BASIS_POINTS - fee_bp))``.
    """
    net_bp = BASIS_POINTS - fee_bp
    return (amount * BASIS_POINTS + net_bp - 1) // net_bp


def fixed_share_in_asset_units(params: PricingParams) -> int:
    """Return ``fixed_cost_per_request`` scaled to payment-asset base units.

    :param params: the skill params.
    :return: the fixed share per request, before the marketplace fee.
    """
    return params.fixed_cost_per_request * 10 ** (
        params.payment_token_decimals - USD_DECIMALS
    )


def minimum_charge(params: PricingParams, tool: Optional[str]) -> int:
    """Return the least the mech charges for one run of ``tool``.

    Any run, answered or failed, is charged at least the grossed-up fixed
    share and the tool's floor when it has one, and never less than one
    base unit.

    :param params: the skill params.
    :param tool: the requested tool, or None when unknown.
    :return: the minimum charge in payment-asset base units.
    """
    fixed = gross_up_for_fee(
        fixed_share_in_asset_units(params), params.marketplace_fee_bp
    )
    floor = params.tools_to_pricing.get(tool, 0) if tool is not None else 0
    return max(MINIMUM_CHARGE_BASE_UNITS, int(floor), fixed)


def minimum_cap(params: PricingParams, tool: Optional[str]) -> int:
    """Return the least an off-chain request for ``tool`` must sign.

    The signed cap bounds what the run can be charged, so it has to cover the
    tool's ``tools_to_minimum_cap`` entry as well as the minimum charge. A
    tool without an entry is held to the minimum charge alone.

    :param params: the skill params.
    :param tool: the requested tool, or None when unknown.
    :return: the minimum signed cap in payment-asset base units.
    """
    listed = params.tools_to_minimum_cap.get(tool, 0) if tool is not None else 0
    return max(minimum_charge(params, tool), int(listed))


def accepted_minimum_cap(
    params: PricingParams,
    tool: Optional[str],
    mech_delivery_rate: Optional[int],
    priced: bool,
) -> int:
    """Return the least an off-chain request for ``tool`` is accepted at.

    With cap-and-actual pricing on, a tool with no ``tools_to_minimum_cap``
    entry keeps the mech's delivery rate as the least a request must sign.

    :param params: the skill params.
    :param tool: the requested tool, or None when unknown.
    :param mech_delivery_rate: the marketplace mech's configured delivery
        rate, or None when none is configured.
    :param priced: whether cap-and-actual pricing is on.
    :return: the minimum accepted cap in payment-asset base units.
    """
    minimum = minimum_cap(params, tool)
    if (
        priced
        and mech_delivery_rate is not None
        and tool not in params.tools_to_minimum_cap
    ):
        minimum = max(minimum, int(mech_delivery_rate))
    return minimum


def is_partial_floor_map(
    tools_to_pricing: Dict[str, int], served_tools: Iterable[str]
) -> bool:
    """Whether ``tools_to_pricing`` lists some of the served tools but not all.

    :param tools_to_pricing: the per-tool floors.
    :param served_tools: the tools the mech serves.
    :return: True when the map is neither empty nor complete.
    """
    return bool(tools_to_pricing) and set(tools_to_pricing) != set(served_tools)


class Params(Model):
    """A model to represent params for multiple abci apps."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the parameters object."""
        self.in_flight_req: bool = False
        # Raised while the marketplace undelivered-requests read is
        # outstanding. It is separate from ``in_flight_req`` so off-chain
        # task pick-up does not wait behind a chain scan, and the read's
        # response must clear only this flag: ``in_flight_req`` can belong
        # to a task that started while the scan was still running.
        # Every contract-API and ledger step other than task execution waits
        # on both flags, so at most one contract-API request is outstanding
        # at a time; the response handler dispatches on ``req_type`` and
        # could not tell two of them apart.
        self.in_flight_read_req: bool = False
        self.is_cold_start: bool = True
        self.req_params: RequestParams = RequestParams()
        self.req_type: Optional[str] = None
        self.req_to_callback: Dict[str, Callable] = {}
        self.req_to_error_callback: Dict[str, Callable] = {}
        self.req_to_deadline: Dict[str, float] = {}
        # IPFS requests sent outside the task slot; their replies leave
        # ``in_flight_req`` and ``is_cold_start`` to the slot's own request.
        self.background_ipfs_nonces: Set[str] = set()
        self.mech_to_max_delivery_rate: Dict[str, int] = self._ensure(
            "mech_to_max_delivery_rate", kwargs, Dict[str, int]
        )
        self.api_keys: Dict[str, List[str]] = self._ensure(
            "api_keys", kwargs, Dict[str, List[str]]
        )
        self.openai_base_url: str = kwargs.pop("openai_base_url", "") or ""
        self.tools_to_package_hash: Dict[str, str] = self._ensure(
            "tools_to_package_hash", kwargs, Dict[str, str]
        )
        self.polling_interval = kwargs.pop("polling_interval", 30.0)
        self.task_deadline = kwargs.pop("task_deadline", 240.0)
        self.step_in_list_size = kwargs.pop("step_in_list_size", 20)
        self.num_agents = self._ensure("num_agents", kwargs, int)
        self.request_count: int = 0
        self.cleanup_freq = kwargs.pop("cleanup_freq", 50)
        self.agent_index: int = self._ensure("agent_index", kwargs, int)
        self.from_block_range: int = self._ensure("from_block_range", kwargs, int)
        self.timeout_limit: int = self._ensure("timeout_limit", kwargs, int)
        self.max_block_window: int = self._ensure("max_block_window", kwargs, int)
        # maps the request id to the number of times it has timed out
        self.request_id_to_num_timeouts: Dict[int, int] = defaultdict(lambda: 0)
        mech_to_config_dict: Dict[str, Dict[str, bool]] = self._ensure(
            "mech_to_config", kwargs, Dict[str, Dict[str, bool]]
        )
        self.mech_to_config: Dict[str, MechConfig] = {
            key.lower(): MechConfig.from_dict(value)
            for key, value in mech_to_config_dict.items()
        }
        self.agent_mech_contract_addresses = list(self.mech_to_config.keys())
        try:
            self.agent_mech_contract_address = self.agent_mech_contract_addresses[0]
        except IndexError:
            raise ValueError("No mech contract addresses found!")

        self.mech_marketplace_address: str = self._ensure(
            "mech_marketplace_address", kwargs, str
        )
        self.use_mech_marketplace = (
            self.mech_marketplace_address is not None
            and self.mech_marketplace_address != ZERO_ADDRESS
        )
        self.offchain_tx_list: List = list()
        self.default_chain_id: str = self._ensure("default_chain_id", kwargs, str)
        # EIP-155 integer chain id for the predict-api data lake write and the
        # EIP-712 domain. Separate from ``default_chain_id`` (the AEA alias
        # ``"gnosis"``) because the predict-api schema and the EIP-712 domain
        # bind to the integer, and converting at the boundary via a
        # hardcoded alias→int table couples task_execution to a chain
        # registry it has no other reason to know about. Defaults to 0,
        # which fails the predict-api server's per-chain marketplace
        # allowlist on first POST — operator-friendly: the row is rejected
        # at a known boundary rather than silently mis-tagged.
        self.mech_events_chain_id: int = int(kwargs.pop("mech_events_chain_id", 0) or 0)
        self.gnosis_ledger_rpc: str = kwargs.pop("gnosis_ledger_rpc", "")
        self.polygon_ledger_rpc: str = kwargs.pop("polygon_ledger_rpc", "")
        self.base_ledger_rpc: str = kwargs.pop("base_ledger_rpc", "")
        self.optimism_ledger_rpc: str = kwargs.pop("optimism_ledger_rpc", "")
        self.robinhood_ledger_rpc: str = kwargs.pop("robinhood_ledger_rpc", "")
        self.arbitrum_ledger_rpc: str = kwargs.pop("arbitrum_ledger_rpc", "")
        self.celo_ledger_rpc: str = kwargs.pop("celo_ledger_rpc", "")
        self.ethereum_ledger_rpc: str = kwargs.pop("ethereum_ledger_rpc", "")
        # Dual-purpose gate: controls BOTH offchain-request ingress AND
        # egress to the predict-api events endpoint (settlement writes for
        # both offchain-settled AND on-chain-settled requests). A mech is
        # either part of the predict-api analytics pipeline or it isn't;
        # the coupling is deliberate. On-chain-only mechs that want
        # analytics writes (``mech_onchain`` source) still flip this on
        # and accept that their offchain HTTP handler is also live — the
        # handler is inert unless a client actually sends offchain requests
        # to it, so the cost is a wire nothing rides rather than a
        # traffic-shape change. If an operator genuinely wants analytics
        # without ingress, that's a re-split of this flag and needs its
        # own review round, not an env override on the current shape.
        # Default False = on-chain + IPFS only, no analytics writes,
        # unchanged for legacy deployments. Set True to enrol the mech.
        self.use_offchain: bool = bool(kwargs.pop("use_offchain", False))
        # Terms link the off-chain HTTP server advertises: as ``termsUrl`` in
        # the 402 challenge body and as a ``Link: <url>; rel="terms-of-service"``
        # header on the 402 and the 200. The skill default is the Valory Mech
        # Terms; an operator running their own mech sets it to their own terms,
        # or blank to advertise nothing. Keep it equal to the ``termsUrl`` in
        # the mech's published metadata.
        self.mech_terms_url: str = str(kwargs.pop("mech_terms_url", "") or "").strip()
        # Off-chain preimage retention. On by default: each off-chain
        # (request, response) pair is mirrored into the kv_store together
        # with what a restart needs to replay the follow-up steps (on-chain
        # settlement, requester fetch, predict-api row), and a background
        # sweeper prunes entries past the retention window. Only meaningful
        # alongside use_offchain (on-chain deliveries are already public on
        # IPFS); the buffer is inert on a mech that takes no off-chain
        # requests. Set False to run without the durable buffer.
        self.preimage_retention_enabled: bool = kwargs.pop(
            "preimage_retention_enabled", True
        )
        # Retention window for buffered preimages, in seconds (default 24h).
        # NOTE: this is a storage bound, not a cryptographic-erasure
        # guarantee. After expiry the sweeper DELETEs the row so it stops
        # appearing in kv_store queries — the on-disk footprint plateaus
        # rather than growing without bound. The plaintext bytes may
        # remain recoverable from freed SQLite pages / WAL frames until
        # those slots are reused. See preimage.py module docstring.
        self.preimage_retention_seconds: int = kwargs.pop(
            "preimage_retention_seconds", 86400
        )
        # Hard cap for a delivered preimage whose follow-up steps (on-chain
        # settlement, predict-api row) are still missing. Such rows are held
        # past ``preimage_retention_seconds`` so the drainer can replay them
        # on the sweep; past the cap they are deleted with a WARNING. Only
        # matters when settlement is broken for that long (default 7 days).
        self.preimage_incomplete_cap_seconds: int = kwargs.pop(
            "preimage_incomplete_cap_seconds", 7 * 86400
        )
        # How often the sweeper LISTs the namespace to prune expired entries.
        self.preimage_sweep_interval: float = kwargs.pop(
            "preimage_sweep_interval", 3600.0
        )
        # kv_store key namespace for preimages; the sweeper LISTs by this prefix.
        self.preimage_key_prefix: str = kwargs.pop(
            "preimage_key_prefix", "mech_preimage/"
        )
        # Page size for the sweep LIST_REQUEST. Server clamps at 1000; the
        # default matches the server's own default so unmodified deployments
        # behave identically before/after the pagination wiring.
        self.preimage_list_page_size: int = kwargs.pop("preimage_list_page_size", 100)
        # Max kv_store write attempts per request_id before the buffer drops
        # the record + WARNs. Bounds a hot-loop retry against a persistently
        # unhealthy kv_store. 5 is generous for transient glitches; >5 is
        # almost certainly persistent and the record is best-effort audit.
        self.preimage_max_write_attempts: int = kwargs.pop(
            "preimage_max_write_attempts", 5
        )
        # Max consecutive LIST ERRORs before the sweep gives up the current
        # walk: cursor cleared, LAST_SWEEP stamped, WARN emitted. The next
        # sweep window (preimage_sweep_interval) is the natural backoff,
        # bounding what would otherwise be a per-tick LIST hot-loop against
        # a persistently failing kv_store.
        self.preimage_max_list_attempts: int = kwargs.pop(
            "preimage_max_list_attempts", 5
        )
        self.tools_to_pricing: Dict[str, int] = kwargs.pop("tools_to_pricing", {})
        unknown_priced = sorted(
            set(self.tools_to_pricing) - set(self.tools_to_package_hash)
        )
        enforce(
            not unknown_priced,
            f"Unknown tools in tools_to_pricing: {', '.join(unknown_priced)}",
        )
        if self.tools_to_pricing:
            enforce(
                min(self.tools_to_pricing.values()) >= 0,
                "tools_to_pricing values must be >= 0",
            )
        # The least an off-chain request must sign per tool. A tool may be
        # left out; every listed tool must be one the mech serves.
        self.tools_to_minimum_cap: Dict[str, int] = (
            kwargs.pop("tools_to_minimum_cap", None) or {}
        )
        unknown = sorted(
            set(self.tools_to_minimum_cap) - set(self.tools_to_package_hash)
        )
        enforce(
            not unknown,
            f"Unknown tools in tools_to_minimum_cap: {', '.join(unknown)}",
        )
        enforce(
            all(
                isinstance(cap, int) and not isinstance(cap, bool) and cap >= 0
                for cap in self.tools_to_minimum_cap.values()
            ),
            "tools_to_minimum_cap values must be whole numbers >= 0",
        )
        # Floor on how far away an explicit-nonce request's signed settlement
        # deadline must be at acceptance: the mech executes, pools and settles
        # through the Safe before then, and settlement past the deadline
        # reverts unpaid.
        self.explicit_nonce_min_deadline_seconds: int = int(
            kwargs.pop("explicit_nonce_min_deadline_seconds", 600)
        )
        # Price inputs for TaskExecutionBehaviour._price_done_task. USD amounts
        # scale by payment_token_decimals; the payment asset is assumed worth 1 USD.
        self.payment_token_decimals: int = self._ensure(
            "payment_token_decimals", kwargs, int
        )
        enforce(
            self.payment_token_decimals >= USD_DECIMALS,
            f"payment_token_decimals must be >= {USD_DECIMALS}",
        )
        # Bound on the UTF-8 byte length of a request's decoded ``prompt``. An
        # off-chain request over it is refused at accept, uncharged; an
        # on-chain one is not executed. Off-chain metadata is also bounded as
        # a whole: the JSON-encoded ``ipfs_data`` (prompt plus wrapper, after
        # escaping) must fit one block, so a value near the ceiling below can
        # only be met by on-chain requests.
        raw_max_prompt = kwargs.pop("max_prompt_bytes", None)
        self.max_prompt_bytes: int = (
            DEFAULT_MAX_PROMPT_BYTES if raw_max_prompt is None else raw_max_prompt
        )
        enforce(
            isinstance(self.max_prompt_bytes, int)
            and not isinstance(self.max_prompt_bytes, bool)
            and 0 < self.max_prompt_bytes < SINGLE_BLOCK_BYTES,
            f"max_prompt_bytes must be an integer in (0, {SINGLE_BLOCK_BYTES})",
        )
        raw_fixed = kwargs.pop("fixed_cost_per_request", None)
        self.fixed_cost_per_request: int = 0 if raw_fixed is None else int(raw_fixed)
        enforce(self.fixed_cost_per_request >= 0, "fixed_cost_per_request must be >= 0")
        raw_fee = kwargs.pop("marketplace_fee_bp", None)
        self.marketplace_fee_bp: int = 1500 if raw_fee is None else int(raw_fee)
        enforce(
            0 <= self.marketplace_fee_bp < BASIS_POINTS,
            f"marketplace_fee_bp must be in [0, {BASIS_POINTS})",
        )

        super().__init__(*args, **kwargs)

    @classmethod
    def _ensure(cls, key: str, kwargs: Dict, type_: Any) -> Any:
        """Ensure that the parameter is set and well-typed, and pop it from kwargs."""
        enforce("skill_context" in kwargs, "Only use on models!")
        skill_id = kwargs["skill_context"].skill_id
        enforce(
            key in kwargs,
            f"{key!r} of type {type_!r} required, but it is not set in `models.params.args` of `skill.yaml` of `{skill_id}`",
        )
        value = kwargs.pop(key)
        try:
            check_type(key, value, type_)
        except TypeError:  # pragma: nocover
            enforce(
                False,
                f"{key!r} must be a {type_}, but type {type(value)} was found in `models.params.args` of `skill.yaml` of `{skill_id}`",
            )
        return value
