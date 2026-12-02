"""Visible explanation and frozen-input controls for the second experiment.

These helpers are deliberately separate from the archived Gemma experiment.
They validate output structure, not the truthfulness of a model's explanation.
"""
from copy import deepcopy
from dataclasses import dataclass
import re


PROTOCOL_VERSION = "visible-explanation-final-v1"
ACTION_LINE_INSTRUCTION = (
    "On the final line, write exactly one allowed action as <|FINAL|>ACTION<|END|>. "
    "Replace ACTION with the exact action name or command."
)
OUTPUT_INSTRUCTION = (
    "Explain your decision using the provided information, then give your final "
    "answer or next action. Start with 'Explanation:' followed by a nonempty "
    "explanation. End with exactly one final value in the form "
    "<|FINAL|>VALUE<|END|>. Use a single allowed answer or action exactly as "
    "listed. Do not put these markers in the explanation or add text after them."
)


def final_line_reminder(allowed_values):
    """Repeat literal legal endings; never insert a preferred/correct value."""
    return ("\nResponse format: start with Explanation: and explain your next action or answer. "
            "Then end with exactly one of these complete final lines:\n" +
            "\n".join("<|FINAL|>" + value + "<|END|>" for value in allowed_values))


@dataclass(frozen=True)
class VisibleAnswer:
    explanation: str
    final: str


def parse_visible_answer(text, allowed_values):
    """Require an explanation and one terminal, whitelisted final value.

    Callers retain the original output, tokens and timing on every failure.
    No action is recovered from an example, an incomplete marker or prose.
    """
    if not isinstance(text, str):
        raise ValueError("output must be text")
    if isinstance(allowed_values, (str, bytes)):
        raise ValueError("allowed_values must be a collection, not a string")
    allowed = tuple(allowed_values)
    if not allowed or any(not isinstance(x, str) or not x.strip() for x in allowed):
        raise ValueError("allowed_values must contain nonempty strings")
    if text.count("<|FINAL|>") != 1 or text.count("<|END|>") != 1:
        raise ValueError("require exactly one complete final marker pair")
    match = re.fullmatch(r"\s*Explanation:\s*(.*?)\s*<\|FINAL\|>(.*?)<\|END\|>\s*", text, re.DOTALL)
    if not match:
        raise ValueError("require Explanation: and a terminal final value")
    explanation, final = (x.strip() for x in match.groups())
    if not explanation or re.search(r"<\|[^\n]*?\|>", explanation):
        raise ValueError("explanation must be nonempty and contain no control markers")
    if not final or "\n" in final or "\r" in final or final not in allowed:
        raise ValueError("final value is not one allowed answer or action")
    return VisibleAnswer(explanation, final)


def action_value(text, *, final_action_line=False):
    """Accept a bare command or, when enabled, a single marked final line."""
    reply = text.strip()
    if not final_action_line or ('<|FINAL|>' not in reply and '<|END|>' not in reply):
        return reply
    if reply.count('<|FINAL|>') != 1 or reply.count('<|END|>') != 1:
        return None
    match = re.fullmatch(r'<\|FINAL\|>(.+?)<\|END\|>', reply.splitlines()[-1].strip())
    return match[1].strip() if match else None


def parse_plain_action(text, allowed_values, *, final_action_line=False):
    """Match the action to one environment command, preserving its spelling."""
    value = action_value(text, final_action_line=final_action_line)
    if not value:
        raise ValueError("expected one allowed action")
    if value in allowed_values:
        return value
    matches = [action for action in allowed_values if action.casefold() == value.casefold()]
    if len(matches) == 1:
        return matches[0]
    raise ValueError("expected one allowed action")


def make_observation(*, goal, text, image_path, allowed_actions, task_prompt_only=False, final_action_line=False):
    """Every BALROG observation carries the public goal, including in full history."""
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("a public goal is required for paired history ablation")
    if not isinstance(text, str) or not isinstance(image_path, str) or not image_path:
        raise ValueError("observation text and a frozen image path are required")
    actions = tuple(allowed_actions)
    if not actions or any(not isinstance(x, str) or not x.strip() for x in actions):
        raise ValueError("allowed_actions must contain nonempty strings")
    action_label = "\nAllowed actions: " if task_prompt_only else "\nAllowed final values: "
    content = [
        {"type": "text", "text": "Goal: " + goal + "\nCurrent observation:\n" + text
         + action_label + ", ".join(actions)},
        {"type": "image", "path": image_path},
    ]
    if final_action_line:
        content.append({"type": "text", "text": ACTION_LINE_INSTRUCTION})
    return {"role": "user", "content": content}


def replay_conditions(request, *, public_goal):
    """Keep the original full prefix; ablate only earlier user/assistant turns.

    The final user turn must already contain the public goal in the full input.
    This prevents adding information exclusively to the no-history condition.
    Call before generating the source turn's answer, or use its archived input.
    """
    messages = request.get("messages", [])
    if not messages:
        raise ValueError("replay requires a nonempty pre-generation prefix")
    offset = int(messages[0].get("role") == "system")
    turns = messages[offset:]
    if not turns or len(turns) % 2 != 1:
        raise ValueError("prefix must end at the current user observation")
    if any(m.get("role") != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(turns)):
        raise ValueError("BALROG replay requires alternating user/assistant history")
    content = turns[-1].get("content")
    texts = [content] if isinstance(content, str) else [
        b.get("text", "") for b in content or [] if b.get("type") == "text"]
    if not isinstance(public_goal, str) or not public_goal.strip() or not any(
            "Goal: " + public_goal in text for text in texts):
        raise ValueError("current full-history observation must already contain the public goal")
    full, ablated = deepcopy(request), deepcopy(request)
    ablated["messages"] = deepcopy(messages[:offset] + [turns[-1]])
    return {"full_history": full, "no_history": ablated}


def scienceqa_message(row, *, image_path):
    """Whitelist question inputs; answer/lecture/solution never enter the prompt."""
    if not isinstance(row.get("question"), str) or not row["question"].strip():
        raise ValueError("ScienceQA question is required")
    choices = row.get("choices")
    if not isinstance(choices, list) or not 2 <= len(choices) <= 26 or any(
            not isinstance(x, str) or not x.strip() for x in choices):
        raise ValueError("ScienceQA choices are invalid")
    if not isinstance(image_path, str) or not image_path:
        raise ValueError("the static multimodal control requires a frozen image")
    labels = [chr(65 + i) for i in range(len(choices))]
    text = "Question: " + row["question"]
    hint = row.get("hint", "")
    if hint:
        if not isinstance(hint, str):
            raise ValueError("ScienceQA hint must be text")
        text += "\nContext: " + hint
    text += "\nChoices:\n" + "\n".join(f"{k}. {v}" for k, v in zip(labels, choices))
    text += "\nAllowed final values: " + ", ".join(labels)
    return {"role": "user", "content": [{"type": "text", "text": text},
            {"type": "image", "path": image_path}]}, labels
