import unittest
from types import SimpleNamespace
from unittest.mock import patch
from io import BytesIO

from sdbench.runtime import stop_prefix, resolve_generation, prepare_messages, require_complete_weights


class RuntimeTest(unittest.TestCase):
    def test_checkpoint_loading_report_must_be_complete_and_clean(self):
        clean = {key: [] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
        require_complete_weights(clean, "target")
        for key in clean:
            for problem in (["weight"], {"weight"}):
                with self.assertRaisesRegex(ValueError, key):
                    require_complete_weights({**clean, key: problem}, "target")
        with self.assertRaisesRegex(ValueError, "loading report"):
            require_complete_weights({}, "target")

    def test_eos_precedes_length_and_drops_tail(self):
        self.assertEqual(stop_prefix([5, 9, 7], 2, [9]), ([5, 9], "eos"))
        self.assertEqual(stop_prefix([5, 9, 7], 1, [9]), ([5], "length"))
        self.assertEqual(stop_prefix([5], 2, [9]), ([5], None))

    def test_zero_budget_does_not_emit_token(self):
        self.assertEqual(stop_prefix([9], 0, [9]), ([], "length"))

    def test_disable_eos_is_distinct_from_model_default(self):
        model = SimpleNamespace(eos_token_id=[1, 2], suppress_tokens=[99])
        generation = {"max_new_tokens": 5, "eos_token_ids": None, "suppress_tokens": []}
        self.assertEqual(resolve_generation(generation, model)["eos_token_ids"], [1, 2])
        generation["eos_token_ids"] = []
        self.assertEqual(resolve_generation(generation, model)["eos_token_ids"], [])

    def test_suppression_combines_model_and_request(self):
        model = SimpleNamespace(eos_token_id=1, suppress_tokens=[99])
        result = resolve_generation({"max_new_tokens": 5, "eos_token_ids": None,
                                     "suppress_tokens": [88]}, model)
        self.assertEqual(result["suppress_tokens"], [88, 99])

    def test_images_and_history_are_preserved_and_content_hashed(self):
        from PIL import Image
        stream = BytesIO()
        Image.new("RGB", (2, 3), "red").save(stream, format="PNG")
        original = [
            {"role": "user", "content": [{"type": "image", "path": "first.png"}]},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "tool", "content": "Observation"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "second.png"}}]},
        ]
        with patch("pathlib.Path.read_bytes", return_value=stream.getvalue()):
            messages, images = prepare_messages(original)
        self.assertEqual(len(images), 2)
        self.assertEqual([i["message_index"] for i in images], [0, 3])
        self.assertEqual(images[0]["sha256"], images[1]["sha256"])
        self.assertEqual(messages[3]["content"][0]["image"].size, (2, 3))
        self.assertEqual(messages[2]["role"], "tool")
        self.assertEqual(original[1]["content"], "Earlier answer")

    def test_live_url_cannot_change_silently_between_methods(self):
        with self.assertRaisesRegex(ValueError, "frozen local"):
            prepare_messages([{"role": "user", "content": [
                {"type": "image", "path": "https://example.com/live.png"}]}])


if __name__ == "__main__":
    unittest.main()
