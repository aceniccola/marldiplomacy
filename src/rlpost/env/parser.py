"""Strict parser for LLM `<think>...</think><orders>...</orders>` outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rlpost.env.graph import ADJACENCY_SET
from rlpost.env.types import Order, OrderType

_ORDERS_BLOCK_RE = re.compile(r"<orders>\s*(.*?)\s*</orders>", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


@dataclass(slots=True)
class ParseResult:
    """Result of parsing canonical text orders for a player."""

    canonical_orders: dict[str, Order] = field(default_factory=dict)
    malformed_count: int = 0
    missing_units: list[str] = field(default_factory=list)
    extra_errors: list[str] = field(default_factory=list)
    has_orders_tag: bool = False
    think_text: str | None = None


def parse_orders_text(
    text: str,
    expected_canonical_units: list[str],
) -> ParseResult:
    """Parse `<orders>...</orders>` into canonical Orders.

    Expected line formats inside `<orders>`:
      - `u0: HOLD`
      - `u0: MOVE M1`
      - `u1: SUPPORT u0 M1`
      - `u1: SUPPORT p0 M2`

    Missing or malformed lines increment `malformed_count` and default to HOLD.
    """
    result = ParseResult()
    think_match = _THINK_BLOCK_RE.search(text)
    if think_match:
        result.think_text = think_match.group(1).strip()

    expected_set = set(expected_canonical_units)
    if not expected_set:
        # Player has no surviving units; empty/any output is fine
        result.has_orders_tag = bool(_ORDERS_BLOCK_RE.search(text))
        return result

    block_match = _ORDERS_BLOCK_RE.search(text)
    if not block_match:
        result.has_orders_tag = False
        result.malformed_count = len(expected_canonical_units)
        result.missing_units = list(expected_canonical_units)
        result.extra_errors.append("missing <orders>...</orders> block")
        for uid in expected_canonical_units:
            result.canonical_orders[uid] = Order.hold(uid)
        return result

    result.has_orders_tag = True
    body = block_match.group(1)
    seen_units: set[str] = set()

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" not in line:
            result.malformed_count += 1
            result.extra_errors.append(f"malformed line (no colon): {line!r}")
            continue

        uid_part, cmd_part = line.split(":", 1)
        uid = uid_part.strip().lower()
        tokens = cmd_part.strip().split()
        if uid not in expected_set:
            result.malformed_count += 1
            result.extra_errors.append(f"unexpected unit id: {uid!r}")
            continue
        if uid in seen_units:
            result.malformed_count += 1
            result.extra_errors.append(f"duplicate order for unit: {uid!r}")
            continue
        if not tokens:
            result.malformed_count += 1
            result.extra_errors.append(f"empty command for unit: {uid!r}")
            continue

        cmd = tokens[0].upper()
        if cmd == OrderType.HOLD.value and len(tokens) == 1:
            result.canonical_orders[uid] = Order.hold(uid)
            seen_units.add(uid)
        elif cmd == OrderType.MOVE.value and len(tokens) == 2:
            dst = tokens[1].upper()
            if dst not in ADJACENCY_SET:
                result.malformed_count += 1
                result.extra_errors.append(f"unknown node {dst!r} in MOVE")
                result.canonical_orders[uid] = Order.hold(uid)
            else:
                result.canonical_orders[uid] = Order.move(uid, dst)
            seen_units.add(uid)
        elif cmd == OrderType.SUPPORT.value and len(tokens) == 3:
            target_uid = tokens[1].lower()
            dst = tokens[2].upper()
            if dst not in ADJACENCY_SET:
                result.malformed_count += 1
                result.extra_errors.append(f"unknown node {dst!r} in SUPPORT")
                result.canonical_orders[uid] = Order.hold(uid)
            else:
                result.canonical_orders[uid] = Order.support(uid, target_uid, dst)
            seen_units.add(uid)
        else:
            result.malformed_count += 1
            result.extra_errors.append(f"invalid order syntax: {line!r}")
            result.canonical_orders[uid] = Order.hold(uid)
            seen_units.add(uid)

    for uid in expected_canonical_units:
        if uid not in seen_units:
            result.malformed_count += 1
            result.missing_units.append(uid)
            result.canonical_orders[uid] = Order.hold(uid)

    return result


def format_orders_block(canonical_orders: list[Order]) -> str:
    """Render a list of canonical orders into strict `<orders>...</orders>` text."""
    lines = [order.to_str() for order in canonical_orders]
    return "<orders>\n" + "\n".join(lines) + "\n</orders>"
