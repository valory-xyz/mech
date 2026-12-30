# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------------
#
#   Copyright 2026 Valory AG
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


"""Tests for bounded parsing of request metadata."""

import json
from typing import Any

import pytest

from packages.valory.skills.task_execution.utils import request_metadata
from packages.valory.skills.task_execution.utils.request_metadata import (
    MAX_METADATA_NESTING,
    exceeds_metadata_nesting,
    load_request_metadata,
)

ONE_OVER = MAX_METADATA_NESTING + 1


def _nested(depth: int, opening: str = "[", closing: str = "]") -> str:
    """Return JSON nested ``depth`` levels.

    :param depth: the number of levels.
    :param opening: the text opening one level.
    :param closing: the text closing one level.
    :return: the JSON text.
    """
    return opening * depth + "1" + closing * depth


@pytest.mark.parametrize(
    "text, expected",
    [
        pytest.param(_nested(MAX_METADATA_NESTING), False, id="lists_at_bound"),
        pytest.param(_nested(ONE_OVER), True, id="lists_over_bound"),
        pytest.param(
            _nested(MAX_METADATA_NESTING, '{"a":', "}"), False, id="objects_at_bound"
        ),
        pytest.param(_nested(ONE_OVER, '{"a":', "}"), True, id="objects_over_bound"),
        pytest.param(_nested(51, '[{"a":', "}]"), True, id="mixed_over_bound"),
        pytest.param(
            f"[[], {_nested(MAX_METADATA_NESTING - 1)}]", False, id="siblings_at_bound"
        ),
        pytest.param(
            f"[[], {_nested(MAX_METADATA_NESTING)}]", True, id="siblings_over_bound"
        ),
        pytest.param("[" * ONE_OVER, True, id="never_closed"),
        pytest.param("[" + "[]," * 500 + "[]]", False, id="wide_not_deep"),
        pytest.param(json.dumps({"p": "[{" * 500}), False, id="brackets_in_string"),
        pytest.param(
            json.dumps({"p": '\\"' + "[" * 500}), False, id="after_escaped_quote"
        ),
        pytest.param(
            '{"p": "\\\\", "x": ' + _nested(ONE_OVER) + "}",
            True,
            id="after_string_ending_in_backslash",
        ),
        pytest.param('"' + "[" * 500, False, id="unterminated_string"),
        pytest.param('"' + "[" * 500 + "\\", False, id="ends_on_backslash"),
        pytest.param("", False, id="empty"),
    ],
)
def test_exceeds_metadata_nesting(text: str, expected: bool) -> None:
    """Only brackets outside strings count, and only simultaneous ones.

    :param text: the metadata text.
    :param expected: whether it is over the bound.
    """
    assert exceeds_metadata_nesting(text) is expected


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
def test_load_request_metadata_reads_encoded_bytes(encoding: str) -> None:
    """Bytes parse in every encoding ``json.loads`` accepts.

    :param encoding: the encoding of the content.
    """
    value = {"prompt": "é [x]", "tool": "t"}
    content = json.dumps(value, ensure_ascii=False).encode(encoding)
    assert load_request_metadata(content) == value
    assert load_request_metadata(bytearray(content)) == value


def test_load_request_metadata_parses_up_to_the_bound() -> None:
    """Metadata at the bound parses; one level more is refused unparsed."""
    text = _nested(MAX_METADATA_NESTING)
    assert load_request_metadata(text) == json.loads(text)
    with pytest.raises(ValueError, match=f"deeper than {MAX_METADATA_NESTING} levels"):
        load_request_metadata(_nested(ONE_OVER))
    with pytest.raises(ValueError, match=f"deeper than {MAX_METADATA_NESTING} levels"):
        load_request_metadata(_nested(ONE_OVER).encode("utf-8"))


@pytest.mark.parametrize(
    "content, error",
    [
        pytest.param("{not json", ValueError, id="not_json"),
        pytest.param("", ValueError, id="empty"),
        pytest.param(b"\xff\xfe\xfd", ValueError, id="undecodable"),
        pytest.param(None, TypeError, id="none"),
        pytest.param({"tool": "t"}, TypeError, id="already_parsed"),
    ],
)
def test_load_request_metadata_rejects_malformed_content(
    content: Any, error: Any
) -> None:
    """Content that is not JSON text raises what callers catch.

    :param content: the malformed content.
    :param error: the expected exception type.
    """
    with pytest.raises(error):
        load_request_metadata(content)


def test_load_request_metadata_reports_parser_recursion_as_invalid(
    monkeypatch: Any,
) -> None:
    """A parser that runs out of recursion reads as invalid JSON.

    :param monkeypatch: pytest monkeypatch fixture.
    """

    def _raise(_: str) -> None:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(request_metadata.json, "loads", _raise)
    with pytest.raises(ValueError, match="nested too deeply to parse"):
        load_request_metadata('{"tool": "t"}')
