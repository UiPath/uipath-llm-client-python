"""Request-level regression tests for Gemini tool binding."""

import json
from typing import Any

import httpx
import pytest
from google.genai import types
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import create_react_agent
from uipath_langchain_client.clients.google.chat_models import UiPathChatGoogleGenerativeAI

from tests.langchain.transports import route_transport
from uipath.llm_client.settings import LLMGatewaySettings

# Representative model-facing IS schemas from PC-5839 and the PC-5844/PC-5845
# cases. The original connector resources were unavailable. The language
# codes stand in for the 78 Translate choices in the reported request.
TRANSLATE_LANGUAGE_CODES = (
    "af sq am ar hy az eu be bn bs bg ca ceb zh co hr cs da nl en eo et fi fr fy gl ka de "
    "el gu ht ha haw he hi hmn hu is ig id ga it ja jv kn kk km ko ku ky lo la lv lt lb "
    "mk mg ms ml mt mi mr mn my ne no ps fa pl pt pa ro ru sm gd sr sk sl"
).split()


@pytest.fixture
def gemini_request(
    llmgw_settings: LLMGatewaySettings,
) -> tuple[UiPathChatGoogleGenerativeAI, dict[str, Any]]:
    model = UiPathChatGoogleGenerativeAI(
        model="gemini-2.5-pro", settings=llmgw_settings, model_details={}
    )
    payload: dict[str, Any] = {}

    def capture(request: httpx.Request) -> httpx.Response:
        payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "OK"}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    route_transport(model, httpx.MockTransport(capture))
    return model, payload


@pytest.mark.parametrize(
    ("name", "properties", "required"),
    [
        pytest.param(
            "categorize",
            {
                "text": {"type": "string"},
                "categories": {"type": "object", "additionalProperties": {"type": "string"}},
            },
            ["text", "categories"],
            id="categorize-map",
        ),
        pytest.param(
            "translate",
            {
                "text": {"type": "string"},
                "language": {"anyOf": [{"const": code} for code in TRANSLATE_LANGUAGE_CODES]},
            },
            ["text", "language"],
            id="translate-dropdown",
        ),
        pytest.param(
            "create_folder",
            {
                "parentID": {"type": "string", "enum": ["root"]},
                "body": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "options": {
                            "type": "object",
                            "properties": {"from": {"type": "string"}},
                            "required": ["from"],
                        },
                    },
                    "required": ["name", "options"],
                },
            },
            ["parentID", "body"],
            id="fixed-enum-and-nested-fields",
        ),
    ],
)
def test_tool_schema_reaches_gemini(
    gemini_request: tuple[UiPathChatGoogleGenerativeAI, dict[str, Any]],
    name: str,
    properties: dict[str, Any],
    required: list[str],
) -> None:
    model, payload = gemini_request
    parameters = {"type": "object", "properties": properties, "required": required}
    tool = StructuredTool(name=name, description="Integration Service tool", args_schema=parameters)

    model.bind_tools([tool]).invoke("Use the tool")

    assert payload["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": name,
                    "description": tool.description,
                    "parametersJsonSchema": parameters,
                }
            ]
        }
    ]
    assert "toolConfig" not in payload


def test_native_and_builtin_tools_can_be_mixed_with_converted_functions(
    gemini_request: tuple[UiPathChatGoogleGenerativeAI, dict[str, Any]],
) -> None:
    model, payload = gemini_request
    native_schema = {
        "type": "object",
        "properties": {"enabled": {"const": True}},
        "required": ["enabled"],
    }
    native = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(name="native", parameters_json_schema=native_schema)
        ]
    )
    schema_less = {"name": "finish", "description": "Finish the run"}

    model.bind_tools(
        [native, {"url_context": {}}, schema_less], tool_choice="finish", temperature=0.2
    ).invoke("Finish the run")

    # The Google SDK groups function declarations when it serializes the tools.
    assert payload["tools"] == [
        {"urlContext": {}},
        {
            "functionDeclarations": [
                {"name": "native", "parametersJsonSchema": native_schema},
                schema_less,
            ]
        },
    ]
    assert payload["toolConfig"]["functionCallingConfig"] == {
        "mode": "ANY",
        "allowed_function_names": ["finish"],
    }
    assert payload["generationConfig"]["temperature"] == 0.2


@pytest.mark.parametrize("positional", [True, False], ids=["positional", "keyword"])
def test_tool_config_is_forwarded(
    gemini_request: tuple[UiPathChatGoogleGenerativeAI, dict[str, Any]], positional: bool
) -> None:
    model, payload = gemini_request
    tools = [{"name": "finish"}]
    config = types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(
            mode=types.FunctionCallingConfigMode.NONE
        )
    )
    bound = (
        model.bind_tools(tools, config)
        if positional
        else model.bind_tools(tools, tool_config=config)
    )

    bound.invoke("Respond without a tool")

    assert payload["toolConfig"]["functionCallingConfig"] == {"mode": "NONE"}


@pytest.mark.parametrize("tool_count", [1, 2])
def test_prebound_model_can_build_react_agent(
    gemini_request: tuple[UiPathChatGoogleGenerativeAI, dict[str, Any]], tool_count: int
) -> None:
    model, _ = gemini_request
    tools = [
        StructuredTool(name=name, description="Integration Service tool", args_schema={})
        for name in ("categorize", "translate")[:tool_count]
    ]

    agent = create_react_agent(model.bind_tools(tools), tools)

    assert "agent" in agent.nodes


@pytest.mark.parametrize(
    "built_in", [{}, {"url_context": {}}], ids=["function-only", "with-builtin"]
)
def test_gemini_declaration_dictionary_preserves_map_schema(
    gemini_request: tuple[UiPathChatGoogleGenerativeAI, dict[str, Any]],
    built_in: dict[str, Any],
) -> None:
    model, payload = gemini_request
    parameters = {
        "type": "object",
        "properties": {
            "categories": {"type": "object", "additionalProperties": {"type": "string"}}
        },
        "required": ["categories"],
    }
    declarations = {
        "function_declarations": [{"name": "categorize", "parameters": parameters}],
        **built_in,
    }

    model.bind_tools([declarations]).invoke("Categorize the text")

    assert payload["tools"] == [
        *([{"urlContext": {}}] if built_in else []),
        {"functionDeclarations": [{"name": "categorize", "parametersJsonSchema": parameters}]},
    ]


@pytest.mark.parametrize(
    ("schema_fields", "expected_fields"),
    [
        pytest.param({}, {}, id="absent"),
        pytest.param({"parameters": {}}, {"parametersJsonSchema": {}}, id="empty-schema"),
        pytest.param(
            {"parameters": {"type": "object", "properties": {}}},
            {"parametersJsonSchema": {"type": "object", "properties": {}}},
            id="empty-object-schema",
        ),
    ],
)
def test_explicit_empty_schemas_reach_gemini(
    gemini_request: tuple[UiPathChatGoogleGenerativeAI, dict[str, Any]],
    schema_fields: dict[str, Any],
    expected_fields: dict[str, Any],
) -> None:
    model, payload = gemini_request

    model.bind_tools([{"name": "finish", **schema_fields}]).invoke("Finish the run")

    assert payload["tools"] == [{"functionDeclarations": [{"name": "finish", **expected_fields}]}]
