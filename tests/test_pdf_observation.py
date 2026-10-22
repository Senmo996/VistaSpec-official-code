"""Offline synthetic PDFs exercise real Poppler tools and agent provenance."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest
from unittest.mock import patch

import test_web_tools as web_fixture
from test_web_tools import PUBLIC_URL, response


def synthetic_pdf(pages=2):
    """Build a tiny original PDF without a PDF package or external fixture."""
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>', b'']
    objects.append(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
    kids = []
    for number in range(1, pages + 1):
        page_id = len(objects) + 1
        kids.append(f'{page_id} 0 R')
        stream = f'BT /F1 24 Tf 30 100 Td (Synthetic page {number}) Tj ET'.encode()
        objects.append((f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] '
                        f'/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>').encode())
        objects.append(b'<< /Length ' + str(len(stream)).encode() + b' >>\nstream\n' + stream + b'\nendstream')
    objects[1] = f'<< /Type /Pages /Count {pages} /Kids [{" ".join(kids)}] >>'.encode()
    output = bytearray(b'%PDF-1.4\n')
    offsets = [0]
    for index, value in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f'{index} 0 obj\n'.encode() + value + b'\nendobj\n')
    start = len(output)
    output.extend(f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode())
    for offset in offsets[1:]:
        output.extend(f'{offset:010d} 00000 n \n'.encode())
    output.extend(f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n'.encode())
    return bytes(output)


@unittest.skipUnless(all(shutil.which(x) for x in ('pdfinfo', 'pdftotext', 'pdftoppm')), 'requires Poppler')
class PDFObservationTest(unittest.TestCase):
    setUp = web_fixture.WebToolsTest.setUp
    transport = web_fixture.WebToolsTest.transport

    def invoke(self, tools, page=None, seconds=5):
        action = {'action': 'visit_page' if page is None else 'view_pdf_page', 'url': PUBLIC_URL}
        if page is not None:
            action['page'] = page
        return tools(action, seconds)

    def test_pdf_visit_returns_bounded_page_text_without_an_image(self):
        tools = self.WebTools(self.directory, max_text_chars=1000)
        with self.transport(responses=[response(synthetic_pdf(), mime='application/pdf')]):
            result = self.invoke(tools)
        self.assertEqual(result['exit_code'], 0, result)
        self.assertEqual(result['page_count'], 2)
        self.assertIn('Page 1', result['content'])
        self.assertIn('Synthetic page 2', result['content'])
        self.assertIn('view_pdf_page', result['content'])
        self.assertLessEqual(len(result['content']), 1000)
        self.assertEqual(tools.stats['successful_images'], 0)
        self.assertEqual(Path(result['decoded_path']).read_bytes(), synthetic_pdf())
        self.assertFalse(list(self.directory.glob('*.png')))

    def test_selected_pdf_page_is_real_png_with_private_original_provenance(self):
        tools = self.WebTools(self.directory)
        prior = self.directory / 'previous.png'
        prior.write_bytes(b'preserved')
        with self.transport(responses=[response(synthetic_pdf(), mime='application/pdf')]):
            result = self.invoke(tools, 2)
        self.assertEqual(result['exit_code'], 0, result)
        original, rendered = Path(result['decoded_path']), Path(result['rendered_path'])
        self.assertEqual(original.read_bytes(), synthetic_pdf())
        self.assertEqual(result['source_pdf_sha256'], hashlib.sha256(synthetic_pdf()).hexdigest())
        self.assertEqual(result['rendered_sha256'], hashlib.sha256(rendered.read_bytes()).hexdigest())
        self.assertEqual(result['image_sha256'], result['rendered_sha256'])
        self.assertEqual(result['image_path'], str(rendered))
        self.assertEqual(result['rendered_bytes'], rendered.stat().st_size)
        self.assertEqual((result['page'], result['page_count']), (2, 2))
        self.assertEqual(result['render_scale_to'], 1400)
        from PIL import Image
        with Image.open(rendered) as image:
            self.assertEqual(image.format, 'PNG')
            self.assertEqual(max(image.size), 1400)
            self.assertLessEqual(image.width * image.height, 1960000)
        for path in self.directory.iterdir():
            if path != prior:
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(prior.read_bytes(), b'preserved')
        self.assertEqual(tools.stats['successful_images'], 1)

    def test_invalid_page_types_rejected_before_download(self):
        tools = self.WebTools(self.directory)
        for value in (True, False, 0, -1, 1001, 1.0, '1'):
            with self.subTest(page=value), self.assertRaises(ValueError):
                self.invoke(tools, value)
        self.assertEqual(tools.stats['calls'], 0)

    def test_pdf_excerpt_parses_only_first_twenty_pages(self):
        tools = self.WebTools(self.directory, max_text_chars=16000)
        with self.transport(responses=[response(synthetic_pdf(21), mime='application/pdf')]):
            result = self.invoke(tools)
        self.assertEqual(result['exit_code'], 0, result)
        self.assertEqual(result['page_count'], 21)
        self.assertEqual(result['text_pages'], 20)
        self.assertIn('Synthetic page 20', result['content'])
        self.assertNotIn('Synthetic page 21', result['content'])

    def test_existing_render_is_never_overwritten(self):
        tools = self.WebTools(self.directory)
        saved = []
        def command(web, config):
            path = Path(config['rendered_path'])
            with path.open('xb') as stream: stream.write(b'prior artifact')
            saved.append(path)
            return [sys.executable, '-B', '-c', web_fixture.FAKE_TRANSPORT,
                    json.dumps(config), json.dumps({'responses': [response(synthetic_pdf(), mime='application/pdf')]})]
        with patch.object(self.WebTools, '_command', command):
            result = self.invoke(tools, 1)
        self.assertEqual(result['exit_code'], 1)
        self.assertEqual(saved[0].read_bytes(), b'prior artifact')
        self.assertEqual(tools.stats['successful_images'], 0)

    def test_pdf_deadline_stops_poppler_descendant(self):
        tools = self.WebTools(self.directory)
        pid_path = self.directory / 'poppler.pid'
        # Transport is in memory; only the parser is replaced by a genuinely
        # blocked child process to check the production process-group deadline.
        hook = '''
real_popen = web_fetch.subprocess.Popen
def blocked_pdf(arguments, **kwargs):
    code = "import os,time; open(" + repr(fixture['pid_path']) + ", 'w').write(str(os.getpid())); time.sleep(10)"
    return real_popen([sys.executable, '-c', code], **kwargs)
web_fetch.subprocess.Popen = blocked_pdf
'''
        script = web_fixture.FAKE_TRANSPORT.replace('web_fetch.main(json.loads(sys.argv[1]))',
                                                    hook + '\nweb_fetch.main(json.loads(sys.argv[1]))')
        def command(web, config):
            return [sys.executable, '-B', '-c', script, json.dumps(config),
                    json.dumps({'pid_path': str(pid_path), 'responses': [response(synthetic_pdf(), mime='application/pdf')]})]
        started = time.monotonic()
        with patch.object(self.WebTools, '_command', command):
            result = self.invoke(tools, 1, seconds=0.6)
        self.assertLess(time.monotonic() - started, 1.2)
        self.assertEqual(result['error_type'], 'TimeoutError')
        self.assertEqual(Path(result['body_path']).read_bytes(), synthetic_pdf())
        pid = int(pid_path.read_text())
        proc_stat = Path(f'/proc/{pid}/stat')
        if proc_stat.exists():
            # A reparented zombie has exited; no parser may remain runnable.
            self.assertEqual(proc_stat.read_text().split()[2], 'Z')
        self.assertEqual(tools.stats['successful_images'], 0)

    def test_executor_rejects_tampered_pdf_source_render_and_page_metadata(self):
        from sdbench.mmbc_agent import ToolExecutor
        for target in ('source', 'render', 'page'):
            with self.subTest(target=target):
                tools = self.WebTools(self.directory)
                with self.transport(responses=[response(synthetic_pdf(), mime='application/pdf')]):
                    observation = self.invoke(tools, 1)
                self.assertEqual(observation['exit_code'], 0)
                if target == 'page':
                    observation['page_count'] = 3
                else:
                    path = Path(observation['decoded_path' if target == 'source' else 'rendered_path'])
                    path.write_bytes(path.read_bytes() + b'tampering')
                class Replay:
                    directory = tools.directory
                    def __call__(self, action, remaining): return observation
                executor = ToolExecutor(Replay(), [])
                result = executor({'action': 'view_pdf_page', 'url': PUBLIC_URL, 'page': 1}, 5)
                self.assertEqual(result['exit_code'], 1)
                self.assertEqual(executor.context_images, 0)
                self.assertNotIn('verified_image', result)

    def test_out_of_range_and_false_pdf_mime_fail_with_original_retained(self):
        for body, mime, page in ((synthetic_pdf(), 'application/pdf', 3),
                                 (b'not a PDF', 'application/pdf', 1),
                                 (synthetic_pdf(), 'text/plain', 1)):
            with self.subTest(mime=mime, page=page):
                tools = self.WebTools(self.directory)
                with self.transport(responses=[response(body, mime=mime)]):
                    result = self.invoke(tools, page)
                self.assertEqual(result['exit_code'], 1)
                self.assertEqual(Path(result['body_path']).read_bytes(), body)
                self.assertEqual(tools.stats['successful_images'], 0)
                self.assertNotIn('image_path', result)

    def test_executor_delivers_pdf_page_and_shares_image_attempt_budget(self):
        from sdbench.agent import run_agent
        from sdbench.mmbc_agent import ToolExecutor, ImageLimitError, TOOL_INSTRUCTIONS
        class Client:
            request_timeout = 10
            def __init__(self): self.requests = []
            def send(self, request):
                self.requests.append(request)
                action = ({'action': 'view_pdf_page', 'url': PUBLIC_URL, 'page': 2}
                          if len(self.requests) == 1 else {'action': 'finish', 'answer': 'observed'})
                return {'response': {'output_text': json.dumps(action), 'output_token_ids': [1], 'timings': {}}, 'cycles': []}
        tools = self.WebTools(self.directory / 'downloads')
        executor = ToolExecutor(tools, [])
        client = Client()
        with self.transport(responses=[response(synthetic_pdf(), mime='application/pdf')]):
            result = run_agent(client, {'request_id': 'pdf-fixture', 'benchmark': 'fixture',
                'task_id': 'one', 'turn_id': 0, 'messages': [{'role': 'user', 'content': 'Inspect document.'}],
                'generation': {'max_new_tokens': 32}}, executor, TOOL_INSTRUCTIONS,
                directory=self.directory / 'agent', max_turns=2, max_seconds=10)
        self.assertEqual(result['termination'], 'finished')
        blocks = client.requests[1]['messages'][-1]['content']
        self.assertEqual(blocks[1]['type'], 'image')
        self.assertEqual(executor.view_attempts, 1)
        entry = executor.downloads[0]
        self.assertTrue(entry['accepted'])
        self.assertEqual(entry['source_url'], PUBLIC_URL)
        self.assertEqual(entry['page'], 2)
        self.assertEqual(entry['page_count'], 2)
        self.assertEqual(Path(entry['source_pdf_path']).read_bytes(), synthetic_pdf())
        self.assertEqual(entry['source_pdf_sha256'], hashlib.sha256(synthetic_pdf()).hexdigest())
        with self.transport(responses=[response(web_fixture.WebToolsTest.image_bytes(), mime='image/png')]):
            executor({'action': 'view_image', 'url': PUBLIC_URL}, 5)
        with self.assertRaises(ImageLimitError):
            executor({'action': 'view_pdf_page', 'url': PUBLIC_URL, 'page': 1}, 5)


if __name__ == '__main__':
    unittest.main()
