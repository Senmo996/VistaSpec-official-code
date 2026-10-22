import unittest

from sdbench.backends.gemma import render_tool_observations


class GemmaMessagesTest(unittest.TestCase):
    def native_messages(self):
        return [{"role": "user", "content": "Synthetic task."},
                {"role": "assistant", "content": "", "reasoning": "Prior reasoning.", "tool_calls": [
                    {"id": "call1", "type": "function", "function": {"name": "bash", "arguments": {"command": "synthetic"}}}]},
                {"role": "tool", "tool_call_id": "call1", "name": "bash", "content": [
                    {"type": "text", "text": "Evidence"}, {"type": "image", "image": "red"},
                    {"type": "image", "image": "blue"}]}]

    def test_native_mode_preserves_associations_and_image_order(self):
        from copy import deepcopy
        messages = self.native_messages()
        before = deepcopy(messages)
        result, converted = render_tool_observations(messages, native_tool_protocol=True)
        self.assertEqual(result, before)
        self.assertEqual(messages, before)
        self.assertEqual(converted, [])

    def test_native_mode_rejects_orphan_duplicate_mismatched_or_unanswered_calls(self):
        from copy import deepcopy
        base = self.native_messages()
        variants = [base[-1:], base[:2], base + [deepcopy(base[-1])]]
        wrong_id = deepcopy(base)
        wrong_id[-1]["tool_call_id"] = "missing"
        variants.append(wrong_id)
        wrong_name = deepcopy(base)
        wrong_name[-1]["name"] = "finish"
        variants.append(wrong_name)
        intervening = deepcopy(base)
        intervening.insert(-1, {"role": "user", "content": "Interruption"})
        variants.append(intervening)
        bad_argument = deepcopy(base)
        bad_argument[-2]["tool_calls"][0]["function"]["arguments"] = {"other": "invalid"}
        variants.append(bad_argument)
        embedded = deepcopy(base)
        embedded[-2]["tool_responses"] = [{"name": "bash", "response": "would hide actual observation"}]
        variants.append(embedded)
        for messages in variants:
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                render_tool_observations(messages, native_tool_protocol=True)

    def test_unstructured_tool_is_explicit_user_observation(self):
        original = [{"role": "assistant", "content": [{"type": "text", "text": "inspect"}]},
                    {"role": "tool", "name": "read_image", "content": [
                        {"type": "text", "text": "new evidence"}, {"type": "image", "image": "fixture"}]}]
        result, converted = render_tool_observations(original)
        self.assertEqual(converted, [1])
        self.assertEqual(result[1]["role"], "user")
        self.assertEqual(result[1]["content"][-1]["type"], "image")
        self.assertIn("read_image", result[1]["content"][0]["text"])
        self.assertEqual(original[1]["role"], "tool")

    def test_structured_tools_preserve_native_format(self):
        messages = [{"role": "assistant", "content": [], "tool_calls": [
            {"id": "call1", "type": "function", "function": {"name": "search", "arguments": {"q": "test"}}}]},
            {"role": "tool", "tool_call_id": "call1", "content": [{"type": "text", "text": "found"}]}]
        result, converted = render_tool_observations(messages)
        self.assertEqual(converted, [])
        self.assertEqual(result, messages)

    def test_invalid_structured_arguments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "arguments"):
            render_tool_observations([{"role": "assistant", "content": [], "tool_calls": [
                {"function": {"name": "search", "arguments": "{}"}}]}])

    def test_assistant_and_tool_images_cannot_be_silently_rebound(self):
        with self.assertRaisesRegex(ValueError, "image ordering"):
            render_tool_observations([
                {"role": "assistant", "content": [{"type": "image", "image": "red"}],
                 "tool_calls": [{"function": {"name": "read_image", "arguments": {}}}]},
                {"role": "tool", "content": [{"type": "image", "image": "blue"}]},
            ])


if __name__ == "__main__":
    unittest.main()
