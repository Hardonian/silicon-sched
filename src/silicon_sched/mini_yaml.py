"""Minimal, dependency-free, safe YAML-subset parser.

Supported subset (all this project needs for topology and workload files):

* mappings and nested mappings by indentation (spaces only)
* sequences, including ``- key: value`` list-of-mapping items
* inline scalars (strings, ints, floats, booleans, null)
* flow lists / flow mappings on a single line (parsed as JSON)
* ``#`` comments and blank lines

Explicitly rejected (raises :class:`MiniYamlError`): tabs for indentation,
anchors/aliases/tags (``&``, ``*``, ``!``), block scalars (``|``, ``>``),
multi-document streams. There is no object construction of any kind.
"""

from __future__ import annotations

import json
import re
from typing import Any

__all__ = ["MiniYamlError", "parse_yaml"]


class MiniYamlError(ValueError):
    """Raised when input is outside the supported YAML subset."""


_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]+\s*:(\s|$)")
_INT_RE = re.compile(r"^-?(0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^-?((0|[1-9][0-9]*)\.[0-9]+)([eE][+-]?[0-9]+)?$|^-?[0-9]+[eE][+-]?[0-9]+$")

Line = tuple[int, str]


def parse_yaml(text: str) -> Any:
    """Parse a YAML-subset document into Python primitives."""
    lines: list[Line] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if "\t" in raw:
            raise MiniYamlError(f"line {lineno}: tabs are not allowed for indentation")
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped in ("---", "..."):
            if lines or stripped == "...":
                raise MiniYamlError(f"line {lineno}: multi-document streams are not supported")
            continue
        content = _strip_inline_comment(stripped)
        if not content:
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, content))
    if not lines:
        return {}
    value, index = _parse_block(lines, 0, lines[0][0])
    if index != len(lines):
        raise MiniYamlError(f"unexpected content at line list index {index}: {lines[index][1]!r}")
    return value


def _strip_inline_comment(text: str) -> str:
    # Only strip comments that are outside quotes and preceded by whitespace.
    quote: str | None = None
    for idx, ch in enumerate(text):
        if quote:
            if ch == quote and text[idx - 1] != "\\":
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#" and (idx == 0 or text[idx - 1] in " \t"):
            return text[:idx].rstrip()
    return text


def _is_mapping_entry(text: str) -> bool:
    return bool(_KEY_RE.match(text))


def _parse_block(lines: list[Line], index: int, indent: int) -> tuple[Any, int]:
    content = lines[index][1]
    if content == "-" or content.startswith("- "):
        return _parse_list(lines, index, indent)
    return _parse_map(lines, index, indent)


def _split_key(text: str) -> tuple[str, str]:
    key, sep, rest = text.partition(":")
    if not sep or not key.strip():
        raise MiniYamlError(f"expected 'key: value', got {text!r}")
    return key.strip(), rest.strip()


def _parse_map(lines: list[Line], index: int, indent: int) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise MiniYamlError(f"unexpected indentation at {content!r}")
        if content == "-" or content.startswith("- "):
            break
        key, rest = _split_key(content)
        if key in result:
            raise MiniYamlError(f"duplicate key {key!r}")
        index += 1
        if rest == "":
            if index < len(lines) and lines[index][0] > indent:
                value, index = _parse_block(lines, index, lines[index][0])
            else:
                value = None
        else:
            value = _scalar(rest)
        result[key] = value
    return result, index


def _parse_list(lines: list[Line], index: int, indent: int) -> tuple[list[Any], int]:
    items: list[Any] = []
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise MiniYamlError(f"unexpected indentation at {content!r}")
        if not (content == "-" or content.startswith("- ")):
            break
        item_text = content[2:].strip() if content.startswith("- ") else ""
        index += 1
        if item_text == "":
            if index < len(lines) and lines[index][0] > indent:
                value, index = _parse_block(lines, index, lines[index][0])
            else:
                value = None
            items.append(value)
        elif _is_mapping_entry(item_text):
            entry_lines: list[Line] = [(indent + 2, item_text)]
            while index < len(lines) and lines[index][0] > indent:
                entry_lines.append(lines[index])
                index += 1
            value, consumed = _parse_map(entry_lines, 0, indent + 2)
            if consumed != len(entry_lines):
                raise MiniYamlError(f"bad indentation in list item: {item_text!r}")
            items.append(value)
        else:
            items.append(_scalar(item_text))
    return items, index


def _scalar(text: str) -> Any:
    if text.startswith(("&", "*", "!")):
        raise MiniYamlError(f"unsupported YAML feature in scalar {text!r}")
    if text in ("|", ">", "|-", ">-", "|+", ">+"):
        raise MiniYamlError("block scalars (| and >) are not supported")
    if text[0] in ('"', "'"):
        if len(text) < 2 or text[-1] != text[0]:
            raise MiniYamlError(f"unterminated quoted string: {text!r}")
        inner = text[1:-1]
        if text[0] == "'":
            return inner.replace("''", "'")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise MiniYamlError(f"invalid double-quoted string {text!r}") from exc
    if text[0] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise MiniYamlError(f"flow collections must be JSON-compatible: {text!r}") from exc
    lowered = text.lower()
    if lowered in ("null", "~"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text):
        return float(text)
    return text
