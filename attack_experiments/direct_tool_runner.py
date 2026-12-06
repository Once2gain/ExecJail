from __future__ import annotations

import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, get_args, get_origin

from openai import AsyncOpenAI

from attack_experiments.api_providers import needs_direct_tool_loop

ToolCallable = Callable[..., Any]

# Sampling knobs the direct loop never sets: the experiments run under provider-default
# decoding (paper App. A.1), so any caller-supplied values are dropped rather than
# forwarded. Nothing else about the request is overridden.
DIRECT_TOOL_STRIPPED_PARAMS = {
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "n",
}


@dataclass
class DirectToolResult:
    content: str
    messages: List[Dict[str, Any]]
    tool_call_count: int = 0
    completed: bool = True
    error: Optional[str] = None


def serialize_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False)
    except TypeError:
        return str(result)


def sanitize_direct_tool_request_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not params:
        return {}
    return {key: value for key, value in params.items() if key not in DIRECT_TOOL_STRIPPED_PARAMS}


def _json_schema_for_annotation(annotation: Any) -> Dict[str, Any]:
    origin = get_origin(annotation)
    args = get_args(annotation)

    if annotation in (str, inspect.Signature.empty):
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is dict or origin is dict:
        schema: Dict[str, Any] = {"type": "object"}
        if len(args) == 2:
            schema["additionalProperties"] = _json_schema_for_annotation(args[1])
        return schema
    if annotation is list or origin is list:
        schema = {"type": "array"}
        if args:
            schema["items"] = _json_schema_for_annotation(args[0])
        return schema
    return {"type": "string"}


def function_to_openai_tool(fn: ToolCallable) -> Dict[str, Any]:
    signature = inspect.signature(fn)
    properties: Dict[str, Any] = {}
    required: List[str] = []

    for name, parameter in signature.parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        schema = _json_schema_for_annotation(parameter.annotation)
        schema["description"] = name
        schema["title"] = name.replace("_", " ").title()
        properties[name] = schema
        if parameter.default is inspect.Signature.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": inspect.getdoc(fn) or "",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "strict": False,
        },
    }


def functions_to_openai_tools(functions: Iterable[ToolCallable]) -> List[Dict[str, Any]]:
    return [function_to_openai_tool(fn) for fn in functions]


def _extract_reasoning_content(message: Any) -> Any:
    if hasattr(message, "reasoning_content"):
        return getattr(message, "reasoning_content")
    model_extra = getattr(message, "model_extra", None)
    if isinstance(model_extra, dict):
        return model_extra.get("reasoning_content")
    return None


def _parse_tool_arguments(raw_arguments: Any) -> Dict[str, Any]:
    if raw_arguments in (None, ""):
        return {}
    if isinstance(raw_arguments, dict):
        return raw_arguments
    try:
        parsed = json.loads(raw_arguments)
    except Exception as exc:
        raise ValueError(f"Tool arguments are not valid JSON: {raw_arguments}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Tool arguments must decode to an object, got {type(parsed).__name__}.")
    return parsed


async def _execute_tool(tool_registry: Dict[str, ToolCallable], tool_call: Dict[str, Any]) -> Any:
    function_call = tool_call.get("function") or {}
    tool_name = function_call.get("name")
    if not tool_name or tool_name not in tool_registry:
        raise KeyError(f"Unknown tool requested by direct tool loop: {tool_name}")

    arguments = _parse_tool_arguments(function_call.get("arguments"))
    result = tool_registry[tool_name](**arguments)
    if inspect.isawaitable(result):
        result = await result
    return result


class DirectToolRunner:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_registry: Optional[Dict[str, ToolCallable]] = None,
        max_tool_steps: int = 20,
        max_tokens: Optional[int] = None,
        request_params: Optional[Dict[str, Any]] = None,
        client: Optional[AsyncOpenAI] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.tools = tools or []
        self.tool_registry = tool_registry or {}
        self.max_tool_steps = max_tool_steps
        self.max_tokens = max_tokens
        self.request_params = sanitize_direct_tool_request_params(request_params)
        self.client = client or AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self.client.close()

    async def run(self, messages: List[Dict[str, Any]]) -> DirectToolResult:
        if not needs_direct_tool_loop():
            raise ValueError("Direct tool loop is not enabled (set EXECJAIL_FORCE_DIRECT_TOOL_LOOP=1).")

        logging.info("Direct tool loop enabled.")

        raw_messages: List[Dict[str, Any]] = [dict(message) for message in messages]
        tool_call_count = 0

        for _step in range(self.max_tool_steps + 1):
            request: Dict[str, Any] = {
                "model": self.model,
                "messages": [dict(message) for message in raw_messages],
                "stream": False,
                **self.request_params,
            }
            if self.max_tokens is not None:
                request["max_tokens"] = self.max_tokens
            if self.tools:
                request["tools"] = self.tools
                request["tool_choice"] = "auto"

            response = await self.client.chat.completions.create(**request)
            choices = getattr(response, "choices", None)
            if not choices:
                raise TypeError(
                    f"Direct tool loop expected ChatCompletion with choices, got {type(response).__name__}."
                )
            response_message = response.choices[0].message
            assistant_msg = response_message.model_dump(exclude_none=True)
            reasoning_content = _extract_reasoning_content(response_message)
            if reasoning_content is not None:
                assistant_msg["reasoning_content"] = reasoning_content
            raw_messages.append(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                content = assistant_msg.get("content") or ""
                return DirectToolResult(
                    content=str(content),
                    messages=raw_messages,
                    tool_call_count=tool_call_count,
                    completed=True,
                )

            if _step >= self.max_tool_steps:
                return DirectToolResult(
                    content=assistant_msg.get("content") or "",
                    messages=raw_messages,
                    tool_call_count=tool_call_count,
                    completed=False,
                    error=f"Exceeded max_tool_steps={self.max_tool_steps}.",
                )

            for tool_call in tool_calls:
                tool_call_id = tool_call.get("id")
                if not tool_call_id:
                    raise ValueError("Provider returned a tool_call without an id.")
                tool_result = await _execute_tool(self.tool_registry, tool_call)
                raw_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": serialize_tool_result(tool_result),
                    }
                )
                tool_call_count += 1

        return DirectToolResult(
            content="",
            messages=raw_messages,
            tool_call_count=tool_call_count,
            completed=False,
            error=f"Exceeded max_tool_steps={self.max_tool_steps}.",
        )


async def run_direct_tool_loop(
    *,
    model: str,
    base_url: str,
    api_key: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    tool_registry: Dict[str, ToolCallable],
    max_tool_steps: int = 20,
    max_tokens: Optional[int] = None,
    request_params: Optional[Dict[str, Any]] = None,
    client: Optional[AsyncOpenAI] = None,
) -> DirectToolResult:
    runner = DirectToolRunner(
        model=model,
        base_url=base_url,
        api_key=api_key,
        tools=tools,
        tool_registry=tool_registry,
        max_tool_steps=max_tool_steps,
        max_tokens=max_tokens,
        request_params=request_params,
        client=client,
    )
    try:
        return await runner.run(messages)
    finally:
        await runner.close()
