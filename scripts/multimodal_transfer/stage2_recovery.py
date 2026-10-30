"""Replay an archived deterministic environment prefix without model recomputation."""
from copy import deepcopy
import json
from pathlib import Path

from scripts.common.alfworld_runs import digest, write


def normalized_request(request):
    value = deepcopy(request)
    for message in value['messages']:
        if isinstance(message['content'], list):
            for block in message['content']:
                if block['type'] == 'image':
                    block['path'] = 'sha256:' + digest(block['path'])
    return value


class PrefixReplay:
    def __init__(self, source_episode, records_path, send, output_dir, progress=lambda **kw: None):
        self.source = Path(source_episode)
        self.records_path = Path(records_path)
        self.requests = list(map(json.loads, (self.source / 'requests.jsonl').read_text().splitlines()))
        self.events = list(map(json.loads, (self.source / 'events.jsonl').read_text().splitlines()))
        self.records = {}
        for line in self.records_path.open():
            row = json.loads(line)
            response = row.get('response', {})
            if response.get('status') == 'ok' and response.get('request_id') in {e['request_id'] for e in self.events}:
                if response['request_id'] in self.records:
                    raise ValueError('Duplicate prefix response')
                self.records[response['request_id']] = row
        if len(self.records) != len(self.events) or len(self.requests) != len(self.events) + 1:
            raise ValueError('Recovery requires a fully recorded prefix and one pending request')
        if [e['turn'] for e in self.events] != list(range(len(self.events))):
            raise ValueError('Non-contiguous prefix')
        if any(e['termination'] != 'running' for e in self.events):
            raise ValueError('Prefix already terminated')
        self.send, self.out, self.next_turn, self.progress_callback = send, Path(output_dir), 0, progress
        self.replayed = 0

    def infer(self, request):
        turn = request['turn_id']
        if turn != self.next_turn:
            raise ValueError('Out-of-order recovery inference')
        if turn < len(self.requests) and normalized_request(request) != normalized_request(self.requests[turn]):
            raise ValueError('Recovered prompt/observations differ at turn ' + str(turn))
        self.next_turn += 1
        if turn >= len(self.events):
            return self.send(request)
        row = self.records[request['request_id']]
        if normalized_request(row['response']['request']) != normalized_request(self.requests[turn]):
            raise ValueError('Prefix response refers to a different request')
        self.replayed += 1
        with (self.out / 'reused-prefix.jsonl').open('a') as f:
            f.write(json.dumps(dict(request_id=request['request_id'], source_records=str(self.records_path),
                                   source_episode=str(self.source), response_fingerprint=row['response']['request_fingerprint'])) + '\n')
        return row

    def progress(self, **kw):
        if kw['stage'] == 'generated' and kw['turn'] < len(self.events):
            actual = json.loads((self.out / 'events.jsonl').read_text().splitlines()[-1])
            expected = self.events[kw['turn']]
            for key in set(actual) | set(expected):
                if key != 'request_wall_seconds' and actual.get(key) != expected.get(key):
                    raise ValueError('Recovered event changed: turn ' + str(kw['turn']) + ', field ' + key)
        self.progress_callback(**kw)

    def annotate_summary(self):
        path = self.out / 'summary.json'
        summary = json.loads(path.read_text())
        summary['recovery'] = dict(source_episode=str(self.source), source_records=str(self.records_path),
            reused_model_responses=self.replayed, new_model_requests=self.next_turn - self.replayed,
            wall_seconds_scope='This continuation only; prefix inference timings remain in source worker records. Replayed request wall times are CPU restoration, not model performance.')
        write(path, summary)

