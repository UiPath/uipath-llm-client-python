import json
from typing import Any

import httpx
import pytest
from google.genai.types import (
    FunctionCallingConfig,
    FunctionCallingConfigMode,
    FunctionDeclaration,
    Tool,
    ToolConfig,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessageChunk, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel
from uipath_langchain_client.clients.google.chat_models import UiPathChatGoogleGenerativeAI
from uipath_langchain_client.factory import get_chat_model

from tests.langchain.transports import route_transport
from uipath.llm_client.settings import LLMGatewaySettings
from uipath.llm_client.utils.exceptions import UiPathError

NAME = "2nd_Salesforce_Lookup"
ALIAS = "_2nd_Salesforce_Lookup"
SIGNATURES = "__gemini_function_call_thought_signatures__"
ARGS = {"reportID": "00042"}


class ReportInput(BaseModel):
    reportID: str


def _lookup(name: str) -> StructuredTool:
    return StructuredTool(
        name=name,
        description="Look up a Salesforce report",
        args_schema=ReportInput,
        func=lambda reportID: f"Report {reportID}",
        metadata={"tool_type": "integration"},
    )


def _signed_call(name: str) -> dict[str, Any]:
    return {"functionCall": {"name": name, "args": ARGS}, "thoughtSignature": "c2ln"}


@pytest.fixture
def gemini_transport(
    monkeypatch: pytest.MonkeyPatch, llmgw_settings: LLMGatewaySettings
) -> tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]]:
    monkeypatch.setattr(
        llmgw_settings,
        "get_model_info",
        lambda *args, **kwargs: {"vendor": "VertexAI", "modelFamily": "GoogleGemini"},
    )
    chat = get_chat_model("gemini-2.5-flash", client_settings=llmgw_settings)
    assert isinstance(chat, UiPathChatGoogleGenerativeAI)
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        if "functionResponse" in payload["contents"][-1]["parts"][0]:
            part = {"text": "done"}
        else:
            part = _signed_call(payload["tools"][0]["functionDeclarations"][0]["name"])
        response = {
            "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}]
        }
        if request.headers.get("X-UiPath-Streaming-Enabled") == "true":
            return httpx.Response(
                200,
                text=f"data: {json.dumps(response)}\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=response)

    transport = httpx.MockTransport(handle)
    route_transport(chat, transport, transport)
    return chat, requests


@pytest.mark.parametrize("method", ["invoke", "ainvoke", "stream", "astream"])
async def test_signed_tool_round_trip(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]], method: str
) -> None:
    chat, requests = gemini_transport
    chat.disable_streaming = method == "ainvoke"
    tool = _lookup(NAME)
    expected = convert_to_openai_tool(tool)["function"]
    bound = chat.bind_tools([tool], tool_config={"function_calling_config": {"mode": "ANY"}})
    prompt = "Look up report 00042"
    if method == "ainvoke":
        reply = await bound.ainvoke(prompt)
    elif method == "invoke":
        reply = bound.invoke(prompt)
    else:
        chunks = (
            list(bound.stream(prompt))
            if method == "stream"
            else [chunk async for chunk in bound.astream(prompt)]
        )
        first = chunks[0]
        assert isinstance(first, AIMessageChunk)
        assert first.tool_call_chunks[0]["name"] == first.tool_calls[0]["name"] == NAME
        reply = first + chunks[1:]
        assert isinstance(reply, AIMessageChunk)

    assert (requests[0].url.params.get("alt") == "sse") == (method in ("stream", "astream"))
    (call,) = reply.tool_calls
    assert call["name"] == NAME
    assert call["args"] == ARGS
    assert call["id"]
    assert reply.additional_kwargs[SIGNATURES] == {call["id"]: "c2ln"}
    assert reply.additional_kwargs["function_call"] == {"name": NAME, "arguments": json.dumps(ARGS)}

    registry = {tool.name: tool}
    result = registry[call["name"]].invoke(call)
    assert isinstance(result, ToolMessage)
    assert result.content == "Report 00042"
    history = [prompt, reply, result]
    saved = reply.model_dump()
    assert (await bound.ainvoke(history)).text == "done"
    assert reply.model_dump() == saved
    assert result.name == tool.name == NAME

    for request in requests:
        body = json.loads(request.content)
        assert body["toolConfig"]["functionCallingConfig"] == {"mode": "ANY"}
        (declaration,) = body["tools"][0]["functionDeclarations"]
        assert declaration["name"] == ALIAS
        schema = declaration.get("parametersJsonSchema") or declaration["parameters_json_schema"]
        assert json.dumps(schema, sort_keys=True) == json.dumps(
            expected["parameters"], sort_keys=True
        )

    contents = json.loads(requests[1].content)["contents"]
    assert json.dumps(contents[1]["parts"], sort_keys=True) == json.dumps(
        [_signed_call(ALIAS)], sort_keys=True
    )
    assert contents[2]["parts"][0]["functionResponse"]["name"] == ALIAS

    # A later turn may no longer offer the tool that produced this history.
    await chat.ainvoke(history)
    assert json.loads(requests[2].content)["contents"] == contents


@pytest.mark.parametrize(
    ("name", "wire_name"),
    [(NAME, ALIAS), ("-lookup", "_-lookup"), ("1" * 64, "_" + "1" * 63), ("Get_2-nd", "Get_2-nd")],
)
def test_forced_choice_and_repeated_bindings(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
    name: str,
    wire_name: str,
) -> None:
    chat, requests = gemini_transport
    bound = chat.bind_tools([_lookup(name), _lookup("other")], tool_choice=name)
    original = chat.bind_tools([_lookup(wire_name)])
    for model, expected in [(bound, name), (original, wire_name), (bound, name)]:
        assert model.invoke("Look up a report").tool_calls[0]["name"] == expected
        body = json.loads(requests[-1].content)
        declarations = body["tools"][0]["functionDeclarations"]
        if model is bound:
            assert [item["name"] for item in declarations] == [wire_name, "other"]
            config = body["toolConfig"]["functionCallingConfig"]
            assert (config.get("allowedFunctionNames") or config["allowed_function_names"]) == [
                wire_name
            ]
        else:
            assert declarations[0]["name"] == wire_name
            assert "toolConfig" not in body


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_event_callbacks_see_original_name_once(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
    asynchronous: bool,
) -> None:
    chat, _ = gemini_transport
    names: list[str] = []

    class Recorder(BaseCallbackHandler):
        def on_llm_new_token(self, token: object, **kwargs: Any) -> None:
            names.extend(call["name"] for call in kwargs["chunk"].message.tool_calls)

    chat.callbacks = [Recorder()]
    tools = [convert_to_openai_tool(_lookup(NAME))]
    if asynchronous:
        stream = await chat.astream_events("Look up a report", version="v3", tools=tools)
        reply = await stream
    else:
        reply = chat.stream_events("Look up a report", version="v3", tools=tools).output
    assert reply.tool_calls[0]["name"] == NAME
    assert names == [NAME]


def test_direct_native_tools_are_not_mutated(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
) -> None:
    chat, requests = gemini_transport
    tool = Tool(function_declarations=[FunctionDeclaration(name=NAME)])
    config = ToolConfig(
        function_calling_config=FunctionCallingConfig(
            mode=FunctionCallingConfigMode.ANY, allowed_function_names=[NAME]
        )
    )
    original_tool = tool.model_dump()
    original_config = config.model_dump()
    reply = chat.invoke("Look up a report", tools=[tool], tool_config=config)
    assert reply.tool_calls[0]["name"] == NAME
    assert tool.model_dump() == original_tool
    assert config.model_dump() == original_config
    body = json.loads(requests[0].content)
    assert body["tools"][0]["functionDeclarations"][0]["name"] == ALIAS
    choice = body["toolConfig"]["functionCallingConfig"]
    assert (choice.get("allowedFunctionNames") or choice["allowed_function_names"]) == [ALIAS]


@pytest.mark.parametrize("names", [(ALIAS, NAME), ("1" * 63 + "a", "1" * 63 + "b")])
def test_ambiguous_names_fail_before_transport(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
    names: tuple[str, str],
) -> None:
    chat, requests = gemini_transport
    bound = chat.bind_tools([_lookup(name) for name in names])
    with pytest.raises(UiPathError) as error:
        bound.invoke("Look up a report")
    assert isinstance(error.value.__cause__, ValueError)
    assert all(repr(name) in str(error.value) for name in names)
    assert not requests


def test_invalid_tool_call_preserves_error_and_chunk_fields() -> None:
    chunk = AIMessageChunk(
        content="",
        tool_call_chunks=[tool_call_chunk(name=ALIAS, args="bad", id="call", index=2)],
        usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
        response_metadata={"finish_reason": "STOP"},
    )
    chunk.invalid_tool_calls[0]["error"] = "Invalid arguments"
    expected = chunk.model_copy(deep=True)
    expected.invalid_tool_calls[0]["name"] = NAME
    expected.tool_call_chunks[0]["name"] = NAME
    UiPathChatGoogleGenerativeAI._restore_tool_names(chunk, {ALIAS: NAME})
    assert chunk == expected
