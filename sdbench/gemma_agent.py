"""Strict native Gemma Agent views; generated text and token evidence stay raw."""
from copy import deepcopy
import json

from .agent import NATIVE_TOOL_ARGUMENTS, THOUGHT_CLOSE, THOUGHT_OPEN, parse_action


def tool_images_inside_response_template(template):
    """Keep canonical content-part images within their tool-response boundary.

    The pinned Gemma template closes the text response before appending its
    images. Derive an in-memory template that delays only that closing token;
    weights and processor files remain immutable. Unknown template structures
    require explicit review rather than silently reintroducing loose images.
    """
    replacements = (
        ('macro format_tool_response_block(tool_name, response)',
         'macro format_tool_response_block(tool_name, response, close_block=true)'),
        ("    {{- '<tool_response|>' -}}\n{%- endmacro -%}",
         "    {%- if close_block -%}{{- '<tool_response|>' -}}{%- endif -%}\n{%- endmacro -%}"),
        ('{{- format_tool_response_block(ns_tname.name, ns_txt.s) -}}',
         '{{- format_tool_response_block(ns_tname.name, ns_txt.s, close_block=false) -}}'),
        ("                            {%- endfor -%}\n                        {%- else -%}\n"
         "                            {{- format_tool_response_block(ns_tname.name, tool_body) -}}",
         "                            {%- endfor -%}\n                            {{- '<tool_response|>' -}}\n"
         "                        {%- else -%}\n"
         "                            {{- format_tool_response_block(ns_tname.name, tool_body) -}}"),
    )
    if not isinstance(template, str):
        raise ValueError('unsupported Gemma native tool template')
    if all(template.count(after) == 1 for _, after in replacements):
        return template
    if any(template.count(before) != 1 for before, _ in replacements):
        raise ValueError('unsupported Gemma native tool template; review image response boundaries')
    for before, after in replacements:
        template = template.replace(before, after, 1)
    return template


def _validate_action(action):
    name = action.get("action")
    key = NATIVE_TOOL_ARGUMENTS.get(name)
    if key is None or set(action) != {"action", key} or not isinstance(action[key], str):
        raise ValueError("native action requires one supported tool and its single string argument")
    return name, key


def split_response(text, *, thought_open=False):
    """Parse only a complete final action, retaining the exact thought body.

    ``thought_open`` describes an opening already present in the actual prompt.
    It is added solely to this validation view, never to the response or tokens.
    A redundant nested opening fails the same strict grammar as any other nest.
    """
    if type(thought_open) is not bool:
        raise ValueError("thought_open must be a boolean")
    if not isinstance(text, str):
        raise ValueError("native response must be a string")
    view = THOUGHT_OPEN + text if thought_open else text
    action = parse_action(view, allow_thinking=True, allow_native_tools=True)
    _validate_action(action)
    remainder, reasoning = view.strip(), ""
    while remainder.startswith(THOUGHT_OPEN):
        body, _, remainder = remainder[len(THOUGHT_OPEN):].partition(THOUGHT_CLOSE)
        if body:
            reasoning = body
        remainder = remainder.strip()
    if not remainder.startswith("<|tool_call>"):
        if remainder.startswith("```json\n") and remainder.endswith("\n```"):
            remainder = remainder[8:-4]
        pairs = json.loads(remainder, object_pairs_hook=list)
        if len(pairs) != len(action):
            raise ValueError("native action JSON must not contain duplicate keys")
    return action, reasoning


def assistant_message(text, action_id, *, thought_open=False):
    """Represent one validated action for the unchanged processor template."""
    if not isinstance(action_id, str) or not action_id.strip():
        raise ValueError("action_id must be a nonempty string")
    action, reasoning = split_response(text, thought_open=thought_open)
    name, key = _validate_action(action)
    return {"role": "assistant", "content": "", "reasoning": reasoning, "raw_content": text,
            "tool_calls": [{"id": action_id, "type": "function", "function": {
                "name": name, "arguments": {key: action[key]}}}]}, action


def tool_schemas(actions):
    """Build fresh standard function schemas in caller-specified availability order."""
    if isinstance(actions, (str, bytes)):
        raise ValueError("actions must be an iterable of supported tool names")
    try:
        names = list(actions)
    except TypeError as error:
        raise ValueError("actions must be an iterable of supported tool names") from error
    seen, result = set(), []
    descriptions = {
        "bash": "Run a shell command in the task workspace.",
        "finish": "Finish the task with the final answer.",
        "local_text_search": "Search the local text collection by text query.",
        "local_text_to_image_search": "Search local images by text query.",
        "local_image_search": "Search local images using an available image identifier.",
    }
    for name in names:
        if not isinstance(name, str) or name not in NATIVE_TOOL_ARGUMENTS or name in seen:
            raise ValueError("actions must contain unique supported tool names")
        seen.add(name)
        key = NATIVE_TOOL_ARGUMENTS[name]
        result.append({"type": "function", "function": {"name": name,
            "description": descriptions[name], "parameters": {"type": "object",
                "properties": {key: {"type": "string"}}, "required": [key],
                "additionalProperties": False}}})
    return result


def validate_tool_schemas(tools):
    """Reject malformed or ambiguous advertised actions before model execution."""
    if not isinstance(tools, list) or not tools:
        raise ValueError("native tools must be a nonempty list of function schemas")
    seen = set()
    for schema in tools:
        if not isinstance(schema, dict) or schema.get("type") != "function":
            raise ValueError("native tools require function schemas")
        function = schema.get("function")
        if not isinstance(function, dict):
            raise ValueError("native tool schema requires a function object")
        name = function.get("name")
        if not isinstance(name, str) or name not in NATIVE_TOOL_ARGUMENTS or name in seen:
            raise ValueError("native tool schemas require unique supported names")
        seen.add(name)
        key, parameters = NATIVE_TOOL_ARGUMENTS[name], function.get("parameters")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise ValueError("native tool schema requires object parameters")
        properties = parameters.get("properties")
        if (not isinstance(properties, dict) or set(properties) != {key}
                or not isinstance(properties[key], dict) or properties[key].get("type") != "string"
                or parameters.get("required") != [key]
                or parameters.get("additionalProperties") is not False):
            raise ValueError("native tool schema requires exactly one required string argument")
    return deepcopy(tools)
