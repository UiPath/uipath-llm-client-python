import json
from typing import Annotated, Any, Literal

import httpx
import pytest
from google.genai.types import (
    FunctionCallingConfig,
    FunctionCallingConfigMode,
    Tool,
    ToolConfig,
    UrlContext,
)
from langchain_core.tools import InjectedToolArg, StructuredTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel
from uipath_langchain_client.clients.google.chat_models import UiPathChatGoogleGenerativeAI
from uipath_langchain_client.factory import get_chat_model

from tests.langchain.transports import route_transport
from uipath.llm_client.settings import LLMGatewaySettings


class CategorizeInput(BaseModel):
    instructions: dict[str, str]
    context: str | None = None
    connection_id: Annotated[str, InjectedToolArg]


class TranslateInput(BaseModel):
    text: str
    language: Literal["fr"] | Literal["ro"]


def _integration_tool(name: str, schema: type[BaseModel]) -> StructuredTool:
    return StructuredTool(
        name=name,
        description=f"Run {name}",
        args_schema=schema,
        func=lambda **kwargs: "",
        metadata={"tool_type": "integration"},
    )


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
        response = {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
            ],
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


def _declarations(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        declaration["name"]: declaration
        for tool in payload["tools"]
        for declaration in tool.get("functionDeclarations", [])
    }


def _json_schema(declaration: dict[str, Any]) -> dict[str, Any]:
    if "parametersJsonSchema" in declaration:
        return declaration["parametersJsonSchema"]
    return declaration["parameters_json_schema"]


@tool
def update_labels(labels: dict[str, str]) -> None:
    """Update labels."""


def lookup(text: str) -> str:
    """Look up text."""
    return text


def test_tool_declarations_preserve_model_facing_schemas(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
) -> None:
    chat, requests = gemini_transport
    categorize = _integration_tool("categorize", CategorizeInput)
    translate = _integration_tool("translate", TranslateInput)
    control = {
        "name": "control",
        "description": "Ordinary tool",
        "parameters": {"type": "object", "properties": {"text": {"const": "fixed"}}},
    }
    tools = [categorize, update_labels, control, translate, lookup]
    expected = [convert_to_openai_tool(item)["function"] for item in tools]
    chat.bind_tools(
        tools,
        tool_config=ToolConfig(
            function_calling_config=FunctionCallingConfig(mode=FunctionCallingConfigMode.ANY)
        ),
    ).invoke("Use a tool")

    payload = json.loads(requests[0].content)
    declarations = _declarations(payload)
    assert list(declarations) == [function["name"] for function in expected]
    for function in expected:
        declaration = declarations[function["name"]]
        assert declaration["description"] == function["description"]
        assert "parameters" not in declaration
        assert _json_schema(declaration) == function["parameters"]

    schema = _json_schema(declarations["categorize"])
    assert schema["properties"]["instructions"]["additionalProperties"] == {"type": "string"}
    assert schema["required"] == ["instructions"]
    assert "context" in schema["properties"]
    assert "connection_id" not in schema["properties"]
    choices = _json_schema(declarations["translate"])["properties"]["language"]
    assert {choice["const"] for choice in choices["anyOf"]} == {"fr", "ro"}
    assert payload["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"


def test_google_builtin_uses_upstream_fallback(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
) -> None:
    chat, requests = gemini_transport
    tools = [_integration_tool("categorize", CategorizeInput), {"url_context": {}}]
    chat.bind_tools(tools).invoke("Use a tool")

    payload = json.loads(requests[0].content)
    assert any("urlContext" in item for item in payload["tools"])
    assert "parameters" in _declarations(payload)["categorize"]


@pytest.mark.parametrize("native", [Tool(url_context=UrlContext()), {"url_context": {}}])
def test_single_google_builtin_uses_upstream_fallback(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
    native: Tool | dict[str, Any],
) -> None:
    chat, requests = gemini_transport
    chat.invoke("Use a tool", tools=native)

    assert json.loads(requests[0].content)["tools"] == [{"urlContext": {}}]


@pytest.mark.parametrize("name", ["categorize", "2nd_Salesforce_Lookup"])
def test_integration_tool_trace_keeps_structured_definitions(
    name: str,
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
) -> None:
    chat, _ = gemini_transport
    tools = [_integration_tool(name, CategorizeInput), update_labels, lookup]

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor = LangChainInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        chat.bind_tools(tools).invoke("Use a tool")
    finally:
        instrumentor.uninstrument()

    (span,) = [span for span in exporter.get_finished_spans() if span.name == type(chat).__name__]
    attributes = span.attributes or {}
    expected_tools = [convert_to_openai_tool(tool) for tool in tools]
    actual_tools = [
        json.loads(str(attributes[f"llm.tools.{index}.tool.json_schema"]))
        for index in range(len(expected_tools))
    ]
    assert actual_tools == expected_tools
    assert json.loads(str(attributes["llm.invocation_parameters"]))["tools"] == expected_tools


@pytest.mark.parametrize("tool_choice", ["required", "translate"])
async def test_integration_tool_streaming_with_tool_choice(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
    tool_choice: str,
) -> None:
    chat, requests = gemini_transport
    translate = _integration_tool("translate", TranslateInput)
    bound = chat.bind_tools([translate], tool_choice=tool_choice)

    assert "".join([chunk.text async for chunk in bound.astream("Use a tool")]) == "ok"

    request = requests[0]
    assert request.url.params["alt"] == "sse"
    payload = json.loads(request.content)
    declarations = _declarations(payload)
    assert (
        _json_schema(declarations["translate"])
        == convert_to_openai_tool(translate)["function"]["parameters"]
    )
    config = payload["toolConfig"]["functionCallingConfig"]
    assert config["mode"] == "ANY"
    names = config.get("allowedFunctionNames") or config["allowed_function_names"]
    assert set(names) == {"translate"}


def test_repeated_invocations_preserve_empty_object_schema(
    gemini_transport: tuple[UiPathChatGoogleGenerativeAI, list[httpx.Request]],
) -> None:
    class EmptyInput(BaseModel):
        pass

    chat, requests = gemini_transport
    tool = _integration_tool("refresh", EmptyInput)
    bound = chat.bind_tools([tool])
    for _ in range(2):
        bound.invoke("Refresh")
        declaration = _declarations(json.loads(requests[-1].content))["refresh"]
        assert _json_schema(declaration) == {"type": "object", "properties": {}}
