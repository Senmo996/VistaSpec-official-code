"""Real-processor regressions for ownership of images in tool observations."""
import importlib
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(importlib.util.find_spec('torch') is None, 'Gemma environment required')
class ToolImageBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor
        cls.processor = AutoProcessor.from_pretrained(ROOT / 'models/gemma-4-12B-it', local_files_only=True)
        cls.original = cls.processor.chat_template

    def fixed_template(self):
        from sdbench import gemma_agent
        fix = getattr(gemma_agent, 'tool_images_inside_response_template', None)
        self.assertTrue(callable(fix), 'native tool-image boundary repair must exist')
        return fix(self.original)

    def messages(self, tool_content):
        from PIL import Image
        return [
            {'role': 'user', 'content': [{'type': 'image', 'image': Image.new('RGB', (32, 32), 'red')},
                                       {'type': 'text', 'text': 'Inspect the tool image.'}]},
            {'role': 'assistant', 'content': '', 'reasoning': 'Need the tool evidence.',
             'tool_calls': [{'id': 'one', 'type': 'function', 'function': {
                 'name': 'local_text_search', 'arguments': {'query': 'fixture'}}}]},
            {'role': 'tool', 'name': 'local_text_search', 'tool_call_id': 'one', 'content': tool_content}]

    def render(self, messages, template, *, tokenize=False):
        from sdbench.gemma_agent import tool_schemas
        options = dict(chat_template=template, add_generation_prompt=True, enable_thinking=True,
                       preserve_thinking=True, tools=tool_schemas(['local_text_search', 'finish']))
        if tokenize:
            options.update(return_dict=True, return_tensors='pt', processor_kwargs={
                'padding': False, 'truncation': False, 'return_mm_token_type_ids': True})
        return self.processor.apply_chat_template(messages, tokenize=tokenize, **options)

    def test_images_are_inside_their_tool_response_and_thought_follows_it(self):
        from PIL import Image
        messages = self.messages([{'type': 'text', 'text': 'Exact feedback.'},
                                 {'type': 'image', 'image': Image.new('RGB', (32, 32), 'blue')},
                                 {'type': 'image', 'image': Image.new('RGB', (32, 32), 'green')}])
        prompt = self.render(messages, self.fixed_template())
        body = prompt.split('<|tool_response>', 1)[1].split('<tool_response|>', 1)[0]
        self.assertEqual(body.count('<|image|>'), 2)
        self.assertIn('Exact feedback.', body)
        self.assertTrue(prompt.endswith('<tool_response|><|channel>thought\n'))
        self.assertEqual(prompt.count('<|image|>'), 3)
        self.assertIn('Need the tool evidence.', prompt)

    def test_text_only_and_initial_prompt_are_byte_identical(self):
        fixed = self.fixed_template()
        for content in ['Exact string feedback.', [{'type': 'text', 'text': 'One.'}, {'type': 'text', 'text': 'Two.'}], []]:
            messages = self.messages(content)
            self.assertEqual(self.render(messages, fixed), self.render(messages, self.original))
        messages = self.messages('unused')[:1]
        self.assertEqual(self.render(messages, fixed), self.render(messages, self.original))

    def test_preprocessed_images_and_token_multiset_are_preserved(self):
        from PIL import Image
        import torch
        from collections import Counter
        messages = self.messages([{'type': 'text', 'text': 'Evidence.'},
                                 {'type': 'image', 'image': Image.new('RGB', (32, 32), 'blue')}])
        original = self.render(messages, self.original, tokenize=True)
        fixed = self.render(messages, self.fixed_template(), tokenize=True)
        for key in ('pixel_values', 'image_position_ids'):
            self.assertTrue(torch.equal(original[key], fixed[key]), key)
        self.assertEqual(Counter(original['input_ids'][0].tolist()), Counter(fixed['input_ids'][0].tolist()))
        self.assertEqual(original['input_ids'].shape, fixed['input_ids'].shape)

    def test_multiple_observations_keep_separate_image_ownership(self):
        from PIL import Image
        messages = self.messages([{'type': 'image', 'image': Image.new('RGB', (32, 32), 'blue')}])
        messages += [
            {'role': 'assistant', 'content': '', 'reasoning': 'Next observation.', 'tool_calls': [
                {'id': 'two', 'type': 'function', 'function': {'name': 'local_text_search', 'arguments': {'query': 'next'}}}]},
            {'role': 'tool', 'name': 'local_text_search', 'tool_call_id': 'two', 'content': [
                {'type': 'image', 'image': Image.new('RGB', (32, 32), 'green')},
                {'type': 'image', 'image': Image.new('RGB', (32, 32), 'white')}]}]
        prompt = self.render(messages, self.fixed_template())
        blocks = prompt.split('<|tool_response>')[1:]
        self.assertEqual([b.split('<tool_response|>', 1)[0].count('<|image|>') for b in blocks], [1, 2])
        self.assertEqual(prompt.count('<|turn>model'), 1)

    def test_repair_is_idempotent_and_unknown_template_is_rejected(self):
        fixed = self.fixed_template()
        from sdbench.gemma_agent import tool_images_inside_response_template
        self.assertEqual(tool_images_inside_response_template(fixed), fixed)
        with self.assertRaisesRegex(ValueError, 'unsupported.*template'):
            tool_images_inside_response_template('unknown template with tool messages')


if __name__ == '__main__':
    unittest.main()
