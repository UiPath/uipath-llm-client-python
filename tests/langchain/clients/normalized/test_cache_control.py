import json
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from uipath_langchain_client.clients.normalized.chat_models import UiPathChat

from tests.langchain.transports import route_transport
from uipath.llm_client.settings import LLMGatewaySettings

CLAUDE = "anthropic.claude-sonnet-4-5-20250929-v1:0"
EPHEMERAL = {"type": "ephemeral"}

RESPONSE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1700000000,
    "model": CLAUDE,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
}


def _sent_messages(
    settings: LLMGatewaySettings, model: str, messages: list[BaseMessage]
) -> list[dict[str, Any]]:
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=RESPONSE)

    chat = UiPathChat(model=model, settings=settings, model_details={})
    route_transport(chat, httpx.MockTransport(handle))
    chat.invoke(messages)
    return bodies[0]["messages"]


def test_claude_keeps_markers_on_system_and_human_blocks(
    llmgw_settings: LLMGatewaySettings,
) -> None:
    sent = _sent_messages(
        llmgw_settings,
        CLAUDE,
        [
            SystemMessage(content=[{"type": "text", "text": "rules", "cache_control": EPHEMERAL}]),
            HumanMessage(
                content=[
                    {"type": "text", "text": "context"},
                    {"type": "text", "text": "question", "cache_control": EPHEMERAL},
                ]
            ),
        ],
    )

    assert sent[0]["content"] == [{"type": "text", "text": "rules", "cache_control": EPHEMERAL}]
    assert sent[1]["content"] == [
        {"type": "text", "text": "context"},
        {"type": "text", "text": "question", "cache_control": EPHEMERAL},
    ]


def test_claude_keeps_marker_on_tool_result(llmgw_settings: LLMGatewaySettings) -> None:
    sent = _sent_messages(
        llmgw_settings,
        CLAUDE,
        [
            HumanMessage(content="add"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "add", "args": {"a": 1}}],
            ),
            ToolMessage(
                content=[{"type": "text", "text": "42", "cache_control": EPHEMERAL}],
                tool_call_id="call_1",
            ),
        ],
    )

    assert sent[2]["content"] == {"result": "42", "call_id": "call_1", "cache_control": EPHEMERAL}


def test_claude_marked_assistant_text_keeps_its_tool_calls(
    llmgw_settings: LLMGatewaySettings,
) -> None:
    sent = _sent_messages(
        llmgw_settings,
        CLAUDE,
        [
            HumanMessage(content="add"),
            AIMessage(
                content=[{"type": "text", "text": "calling add", "cache_control": EPHEMERAL}],
                tool_calls=[{"id": "call_1", "name": "add", "args": {"a": 1}}],
            ),
            ToolMessage(content="42", tool_call_id="call_1"),
        ],
    )

    assert sent[1]["content"] == [
        {"type": "text", "text": "calling add", "cache_control": EPHEMERAL}
    ]
    assert sent[1]["tool_calls"] == [{"id": "call_1", "name": "add", "arguments": {"a": 1}}]


@pytest.mark.parametrize(
    ("model", "cache_control"),
    [
        (CLAUDE, None),
        ("gpt-4o-2024-11-20", EPHEMERAL),
    ],
    ids=["claude-without-markers", "gpt-with-markers"],
)
def test_content_stays_a_string_without_claude_markers(
    llmgw_settings: LLMGatewaySettings, model: str, cache_control: dict[str, str] | None
) -> None:
    second: dict[str, Any] = {"type": "text", "text": "question"}
    if cache_control is not None:
        second["cache_control"] = cache_control

    sent = _sent_messages(
        llmgw_settings,
        model,
        [HumanMessage(content=[{"type": "text", "text": "context"}, second])],
    )

    assert isinstance(sent[0]["content"], str)
    assert "cache_control" not in json.dumps(sent)
