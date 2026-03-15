"""Tool decorator and JSON schema generation from Python type hints."""

from __future__ import annotations

import inspect
import typing
from typing import Any, Callable, get_type_hints

from agentlite.errors import SchemaGenerationError
from agentlite.types import ToolSpec

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

_TOOL_MARKER = "__agentlite_tool__"


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Decorator to mark a function as an LLM-callable tool.

    Usage:
        @tool
        def get_weather(city: str, unit: str = "celsius") -> str:
            '''Get current weather for a city.'''
            ...

        @tool(name="weather", description="Override description")
        def get_weather(city: str) -> str: ...
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        spec = generate_tool_spec(fn, name_override=name, desc_override=description)
        setattr(fn, _TOOL_MARKER, spec)
        return fn

    if func is not None:
        return decorator(func)
    return decorator


def is_tool(func: Any) -> bool:
    """Check if a function has been decorated with @tool."""
    return hasattr(func, _TOOL_MARKER)


def get_tool_spec(func: Callable[..., Any]) -> ToolSpec:
    """Retrieve the ToolSpec attached by the @tool decorator."""
    return getattr(func, _TOOL_MARKER)


def generate_tool_spec(
    func: Callable[..., Any],
    name_override: str | None = None,
    desc_override: str | None = None,
) -> ToolSpec:
    """Generate a ToolSpec from a function's signature and type hints."""
    hints = get_type_hints(func)
    sig = inspect.signature(func)
    doc = inspect.getdoc(func) or ""

    param_docs = _parse_param_docs(doc)

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue

        annotation = hints.get(param_name)
        if annotation is None:
            raise SchemaGenerationError(
                f"Parameter '{param_name}' of '{func.__name__}' has no type annotation"
            )

        prop_schema = _python_type_to_json_schema(annotation)
        if param_name in param_docs:
            prop_schema["description"] = param_docs[param_name]

        properties[param_name] = prop_schema

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        parameters_schema["required"] = required

    return ToolSpec(
        name=name_override or func.__name__,
        description=desc_override or doc.split("\n")[0] or func.__name__,
        parameters=parameters_schema,
    )


def _python_type_to_json_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation to a JSON Schema fragment."""
    origin = typing.get_origin(annotation)

    # Simple types: str, int, float, bool
    if annotation in _TYPE_MAP:
        return {"type": _TYPE_MAP[annotation]}

    # Optional[X] / X | None
    if origin is typing.Union:
        args = typing.get_args(annotation)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1 and len(args) == 2:
            schema = _python_type_to_json_schema(non_none[0])
            schema["nullable"] = True
            return schema

    # list[X]
    if origin is list:
        args = typing.get_args(annotation)
        schema: dict[str, Any] = {"type": "array"}
        if args:
            schema["items"] = _python_type_to_json_schema(args[0])
        return schema

    # dict[str, X]
    if origin is dict:
        args = typing.get_args(annotation)
        schema = {"type": "object"}
        if len(args) == 2:
            schema["additionalProperties"] = _python_type_to_json_schema(args[1])
        return schema

    # Literal["a", "b"]
    if origin is typing.Literal:
        args = typing.get_args(annotation)
        return {"type": "string", "enum": list(args)}

    raise SchemaGenerationError(f"Cannot convert type {annotation} to JSON Schema")


def _parse_param_docs(docstring: str) -> dict[str, str]:
    """Extract parameter descriptions from Google-style docstrings."""
    param_docs: dict[str, str] = {}
    in_args = False
    for line in docstring.split("\n"):
        stripped = line.strip()
        if stripped.lower() in ("args:", "parameters:"):
            in_args = True
            continue
        if in_args:
            if stripped == "" or (
                not line.startswith(" ") and not line.startswith("\t")
            ):
                in_args = False
                continue
            if ":" in stripped:
                pname, pdesc = stripped.split(":", 1)
                param_docs[pname.strip()] = pdesc.strip()
    return param_docs
