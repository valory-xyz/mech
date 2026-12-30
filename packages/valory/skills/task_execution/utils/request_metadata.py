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


"""Bounded parsing of request metadata JSON.

Pure functions. No I/O. Every parse of requester-supplied metadata goes
through ``load_request_metadata`` so the nesting bound and the UTF-8 check hold
at each of them.
"""

import json
import re
from typing import Any, Union

# Deepest array / object nesting accepted in request metadata. Metadata is a
# nearly flat object, so the bound leaves ample room for extra fields.
MAX_METADATA_NESTING = 100

# A string literal (closed or running to the end of the text) or one bracket.
# Strings are consumed whole, so brackets inside them are never counted.
_STRING_OR_BRACKET = re.compile(
    r'"[^"\\]*(?:\\.[^"\\]*)*(?:"|\\?\Z)|[\[\]{}]', re.DOTALL
)


class MetadataEncodingError(ValueError):
    """Request metadata holds text that has no UTF-8 encoding."""


def exceeds_metadata_nesting(text: str) -> bool:
    """Return True iff ``text`` nests deeper than ``MAX_METADATA_NESTING``.

    :param text: the JSON text, which need not be well-formed.
    :return: True when arrays and objects nest beyond the bound.
    """
    if text.count("[") + text.count("{") <= MAX_METADATA_NESTING:
        return False
    depth = 0
    for match in _STRING_OR_BRACKET.finditer(text):
        token = match.group()
        if token in ("[", "{"):
            depth += 1
            if depth > MAX_METADATA_NESTING:
                return True
        elif token in ("]", "}"):
            depth -= 1
    return False


def load_request_metadata(content: Union[str, bytes, bytearray]) -> Any:
    """Parse request metadata that is within the bound and encodable as UTF-8.

    :param content: the metadata JSON, as text or encoded bytes.
    :return: the parsed value, whose every key and string encodes as UTF-8.
    :raises MetadataEncodingError: when a key or string has no UTF-8 encoding.
    :raises TypeError: when the content is neither text nor bytes.
    :raises ValueError: when the content is not valid JSON or nests too deeply.
    """
    if isinstance(content, (bytes, bytearray)):
        content = content.decode(json.detect_encoding(content), "surrogatepass")
    if not isinstance(content, str):
        raise TypeError(f"metadata must be text or bytes, not {type(content).__name__}")
    if exceeds_metadata_nesting(content):
        raise ValueError(f"nested deeper than {MAX_METADATA_NESTING} levels")
    try:
        parsed = json.loads(content)
        json.dumps(parsed, ensure_ascii=False).encode("utf-8")
    except RecursionError as e:
        raise ValueError("nested too deeply to parse") from e
    except UnicodeEncodeError as e:
        raise MetadataEncodingError("text is not encodable as UTF-8") from e
    return parsed


def is_metadata_encodable(content: str) -> bool:
    """Return False iff the metadata parses but holds text UTF-8 cannot encode.

    Metadata that does not parse at all returns True; the execution check
    refuses it.

    :param content: the metadata JSON text.
    :return: whether the parsed keys and strings all encode as UTF-8.
    """
    try:
        load_request_metadata(content)
    except MetadataEncodingError:
        return False
    except ValueError:
        return True
    return True
