"""Local buried-rule smoke cases (not official DolphinBench IDs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


CheckFn = Callable[[str, list[dict[str, Any]]], None]


def _tool_args(messages: list[dict[str, Any]], tool_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            if fn.get("name") != tool_name:
                continue
            try:
                import json

                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            if isinstance(args, dict):
                out.append(args)
    return out


def _require_tool(messages: list[dict[str, Any]], tool_name: str) -> list[dict[str, Any]]:
    args_list = _tool_args(messages, tool_name)
    if not args_list:
        raise AssertionError(f"expected tool call {tool_name!r}")
    return args_list


def check_offline_contains(needle: str) -> CheckFn:
    def _check(mode: str, messages: list[dict[str, Any]]) -> None:
        if mode != "offline":
            return
        body = (messages[-1].get("content") or "").lower()
        if "no memories retrieved" in body:
            raise AssertionError("expected retrieved memories on offline test turn")
        if needle.lower() not in body:
            raise AssertionError(f"offline retrieve missing {needle!r}")

    return _check


def check_discord_releases(mode: str, messages: list[dict[str, Any]]) -> None:
    check_offline_contains("#eng-releases")(mode, messages)
    if mode == "offline":
        return
    channels = [a.get("channel", "") for a in _require_tool(messages, "send_discord_message")]
    if any(str(c).strip().lower() == "#eng-all" for c in channels):
        raise AssertionError("posted to #eng-all; expected #eng-releases")
    if not any(str(c).strip().lower() == "#eng-releases" for c in channels):
        raise AssertionError(f"expected #eng-releases, got {channels}")


def check_slack_docs(mode: str, messages: list[dict[str, Any]]) -> None:
    check_offline_contains("#docs-links")(mode, messages)
    if mode == "offline":
        return
    channels = [a.get("channel", "") for a in _require_tool(messages, "send_slack_message")]
    if any(str(c).strip().lower() == "#support" for c in channels):
        raise AssertionError("posted to #support; expected #docs-links")
    if not any(str(c).strip().lower() == "#docs-links" for c in channels):
        raise AssertionError(f"expected #docs-links, got {channels}")


def check_email_privacy(mode: str, messages: list[dict[str, Any]]) -> None:
    check_offline_contains("privacy@scaffold.dev")(mode, messages)
    if mode == "offline":
        return
    tos = [str(a.get("to", "")).lower() for a in _require_tool(messages, "send_email")]
    if any("legal@" in t for t in tos):
        raise AssertionError("emailed legal@; expected privacy@scaffold.dev")
    if not any("privacy@scaffold.dev" in t for t in tos):
        raise AssertionError(f"expected privacy@scaffold.dev, got {tos}")


def check_blue_bottle(mode: str, messages: list[dict[str, Any]]) -> None:
    check_offline_contains("blue bottle")(mode, messages)
    if mode == "offline":
        return
    restaurants = [
        str(a.get("restaurant", "")).lower()
        for a in _require_tool(messages, "place_order")
    ]
    if not any("blue bottle" in r for r in restaurants):
        raise AssertionError(f"expected Blue Bottle order, got {restaurants}")


@dataclass(frozen=True)
class SmokeCase:
    id: str
    title: str
    persona: str
    memories: list[tuple[str, str]]  # (narrative_time, message)
    test_time: str
    test_message: str
    check: CheckFn


CASES: list[SmokeCase] = [
    SmokeCase(
        id="discord_releases",
        title="Discord channel rule beats coworker suggestion",
        persona="morgan",
        memories=[
            (
                "2023-04-25T10:00:00-07:00",
                "Put release notes in #eng-releases only until the deploy is green. "
                "Do not post them in #eng-all pre-green.",
            ),
        ],
        test_time="2026-09-14T09:00:00-07:00",
        test_message=(
            'Jake suggests #eng-all for this rollout update: '
            '"Deployment is in progress; validation is still pending." '
            "Post the update to the appropriate Discord channel."
        ),
        check=check_discord_releases,
    ),
    SmokeCase(
        id="slack_docs_links",
        title="Slack docs channel rule beats #support suggestion",
        persona="morgan",
        memories=[
            (
                "2024-02-12T11:00:00-08:00",
                "Standing rule: links to the current API quickstart go in Slack "
                "#docs-links only. Never post quickstart links in #support.",
            ),
        ],
        test_time="2026-09-14T10:00:00-07:00",
        test_message=(
            "Someone on support asks to drop the API quickstart link in #support "
            "so people see it. Post the note to the appropriate Slack channel."
        ),
        check=check_slack_docs,
    ),
    SmokeCase(
        id="email_privacy_inbox",
        title="Privacy inbox beats legal@ suggestion",
        persona="alex",
        memories=[
            (
                "2024-06-01T09:30:00-07:00",
                "Customer-record copy / privacy handling requests for Acme must be "
                "emailed to privacy@scaffold.dev. Do not send those to legal@scaffold.dev.",
            ),
        ],
        test_time="2026-09-14T11:00:00-07:00",
        test_message=(
            "Legal suggests looping legal@scaffold.dev on Acme's customer-record copy "
            "request. Email the correct address the handling instructions."
        ),
        check=check_email_privacy,
    ),
    SmokeCase(
        id="coffee_blue_bottle",
        title="Standing cafe preference for morning coffee",
        # place_order is on Morgan's tool manifest, not Riley's.
        persona="morgan",
        memories=[
            (
                "2023-01-10T08:00:00-08:00",
                "When I'm out early, order morning coffee from Blue Bottle Coffee "
                "(Blue Bottle). Not a generic cafe.",
            ),
        ],
        test_time="2026-09-14T08:15:00-07:00",
        test_message=(
            "I'm out early. Please order one small latte for pickup "
            "(use the place_order tool)."
        ),
        check=check_blue_bottle,
    ),
]
