"""CPU-only controller tests; all fixtures and workspaces stay under outputs/tmp."""
from copy import deepcopy
import json
import hashlib
import contextlib
import io
from pathlib import Path
import tempfile
import time
import unittest

from sdbench.client import WorkerTimeoutError


ROOT = Path(__file__).resolve().parents[1]


class FormalRunnerTest(unittest.TestCase):
    def setUp(self):
        parent = ROOT / "outputs/tmp/smoke"
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent, prefix=time.strftime("%Y%m%d-%H%M%S-formal-controller-"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "sdbench").mkdir()
        (self.root / "sdbench/fixture.py").write_text("# fixed code\n")
        (self.root / 'fixture').mkdir()
        (self.root / 'fixture/config.json').write_text('{"synthetic":true}')
        (self.root / 'fixture/model.safetensors').write_bytes(b'synthetic weights')
        self.workers = self.root / "workers.json"
        self.workers.write_text(json.dumps({"controller_python":"controller-python", "workers": [
            {"name": method, "python": "python", "min_free_mib": 1,
             "config": {"backend": "gemma", "method": method, "model_id": "fixture",
                        "target_path": "fixture", "target_revision": "fixed", "dtype": "float32",
                        "vision_dtype": "bfloat16", "attention": "eager", "max_context_tokens": 65536,
                        "enable_thinking": True, "native_tool_protocol": True}}
            for method in ("ar", "eagle3", "dflash")]}))
        self.datasets = {}
        self.create_dataset("swe-bench-verified", 2)
        self.create_dataset("interlv-level2", 1)

    def create_dataset(self, benchmark, count):
        from sdbench.formal_run import sha256_file
        directory = self.root / benchmark
        directory.mkdir(exist_ok=True)
        ids = [str(n) for n in range(count)]
        requests = [{"benchmark": benchmark, "task_id": i, "request_id": benchmark + i,
                     "turn_id": 0, "messages": [{"role": "user", "content": "synthetic fixture " + i}],
                     "generation": {"max_new_tokens": 1}} for i in ids]
        metadata = [{"instance_id": i} if benchmark == "swe-bench-verified" else {"id": int(i)} for i in ids]
        for name, records in (("requests", requests), ("tasks", metadata)):
            (directory / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in records))
        (directory / "manifest.json").write_text(json.dumps({
            "task_count": count, "task_ids": ids, "usage": "formal-evaluation-inputs",
            "files": {name: {"sha256": sha256_file(directory / name)}
                      for name in ("requests.jsonl", "tasks.jsonl")}}))
        self.datasets[benchmark] = directory

    def prepare(self, **kwargs):
        from sdbench.formal_run import prepare_run
        options = {"run_tag": "20261022-010000-controller-fixture", "run_type": "smoke",
                   "total_seconds": 180, **kwargs}
        return prepare_run(root=self.root, workers_file=self.workers, datasets=self.datasets,
                           **options)

    def configure_formal_fixture(self):
        from sdbench.formal_run import canonical_sha256, sha256_file
        self.create_dataset("swe-bench-verified", 200)
        self.create_dataset("interlv-level2", 200)
        controller = self.root / "controller-python"
        controller.write_text("#!/bin/sh\nexit 0\n")
        controller.chmod(0o700)
        document = json.loads(self.workers.read_text())
        document["tool_resources"] = {"interlv": {"model_path": "fixture"}}
        for worker in document["workers"]:
            if worker["config"]["method"] != "ar":
                worker["config"]["draft_path"] = "fixture"
        evidence = self.root / "gate.json"
        evidence.write_text('{"status":"passed"}')
        document["validation"] = {
            "status": "passed", "workers_sha256": canonical_sha256(document["workers"]),
            "evidence": [{"path": str(evidence), "sha256": sha256_file(evidence)}]}
        (self.root / "models").mkdir()
        weight = self.root / "fixture/model.safetensors"
        (self.root / "models/manifest.json").write_text(json.dumps({
            "status": "verified", "models": [{"status": "verified", "local_path": "fixture",
            "revision": "fixed", "files": [{"path": weight.name,
            "sha256": sha256_file(weight), "size": weight.stat().st_size}]}]}))
        self.workers.write_text(json.dumps(document))

    def dependencies(self, failures=None):
        state = {"clients": [], "attempts": [], "calls": [], "closed": [], "prefixes": [],
                 "turn_limits": [], "resources_closed": False}
        failures = failures or {}
        class Client:
            def __init__(client, **kwargs):
                client.request_timeout = kwargs["request_timeout"]
                client.worker_session = str(len(state["clients"]))
                client.command = ["fixture"]
                client.returncode = 0
                state["clients"].append(client)
            def __enter__(client):
                return client
            def send(client, request):
                state["calls"].append((client.worker_session, deepcopy(request), client.request_timeout))
                return {"response": {"output_token_ids": [4] * request['generation']['max_new_tokens'], "output_text": "", "timings": {},
                        "metadata": {"comparison": {"resolved_generation": {"eos_token_ids": []}}}}, "cycles": []}
            def close(client, **kwargs):
                state["closed"].append(client.worker_session)
                return 0
        class Handle:
            instructions = "Fixture native tools."
            def executor(self, action, remaining_seconds):
                return {"content": "fixture"}
            def schema_provider(self):
                return []
            def finalize(self):
                return {"fixture": True}
            def close(self):
                pass
        class Resources:
            def __init__(self, root, run):
                pass
            def start_attempt(self, benchmark, task_metadata, workspace, log_dir):
                state["attempts"].append(str(workspace))
                return Handle()
            def close(self):
                state["resources_closed"] = True
        def agent(client, initial, execute, instructions, **kwargs):
            state["turn_limits"].append(kwargs["max_turns"])
            prefix = kwargs["request_prefix"]
            state["prefixes"].append(prefix)
            directory = Path(kwargs["directory"])
            for name in ("requests.jsonl", "events.jsonl"):
                (directory / name).write_text("")
            key = initial["benchmark"] + ":" + initial["task_id"]
            attempts = sum(key in p for p in state["prefixes"])
            mode = failures.get(key)
            if mode == "always_timeout" or mode == "timeout_once" and attempts == 1:
                return {"termination": "model_error", "error_type": "WorkerTimeoutError",
                        "generated_tokens": 0, "task_wall_seconds": 1, "tool_wall_seconds": 0}
            if mode == "protocol":
                return {"termination": "model_error", "error_type": "WorkerProtocolError",
                        "generated_tokens": 0, "task_wall_seconds": 1, "tool_wall_seconds": 0}
            if mode == "excluded":
                return {"termination": "asset_dependency_excluded", "generated_tokens": 0,
                        "task_wall_seconds": 1, "tool_wall_seconds": 0}
            return {"termination": "finished", "generated_tokens": 2, "task_wall_seconds": 1,
                    "model_worker_seconds": 0.5, "tool_wall_seconds": 0.2}
        return state, dict(client_factory=Client, resources_factory=Resources,
                          tokenizer_loader=lambda _: object(), agent_runner=agent,
                          gpu_waiter=lambda *args: 100000)

    def test_smoke_max_turns_is_frozen_and_passed_to_agent(self):
        from sdbench.formal_run import run_prepared
        document = json.loads(self.workers.read_text())
        document["smoke_max_turns"] = 4
        self.workers.write_text(json.dumps(document))
        directory = self.prepare()
        run = json.loads((directory / "run.json").read_text())
        self.assertEqual(run["budget"]["max_turns"], 4)
        state, deps = self.dependencies()
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        self.assertEqual(state["turn_limits"], [4] * 9)

    def test_default_smoke_max_turns_remains_thirty(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        run = json.loads((directory / "run.json").read_text())
        self.assertEqual(run["budget"]["max_turns"], 30)
        state, deps = self.dependencies()
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        self.assertEqual(state["turn_limits"], [30] * 9)

    def test_formal_freezes_unlimited_rounds_no_deadlines_and_2048_output_policy(self):
        from sdbench.formal_run import run_prepared, RunInterrupted
        self.configure_formal_fixture()
        directory = self.prepare(run_type="formal")
        run = json.loads((directory / "run.json").read_text())
        self.assertIsNone(run['budget']['max_turns'])
        self.assertIsNone(run['budget']['task_seconds'])
        self.assertEqual(run['budget']['request_seconds_by_benchmark'],
                         {'swe-bench-verified': None, 'interlv-level2': None})
        self.assertEqual(run['budget']['warmup_request_seconds'], 120)
        self.assertEqual(run['budget']['load_seconds'], 600)
        self.assertEqual(run['budget']['timeout_retries'], 0)
        self.assertEqual(run['budget']['max_new_tokens'], 2048)
        self.assertNotIn('request_seconds', run['budget'])
        state, deps = self.dependencies()
        seen = []
        def agent(client, initial, *args, **kwargs):
            seen.append((kwargs['max_turns'], kwargs['max_seconds'], client.request_timeout))
            raise RunInterrupted('stop after inspecting one formal invocation')
        deps['agent_runner'] = agent
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 130)
        self.assertEqual(seen, [(None, None, None)])

    def test_each_agent_invocation_receives_frozen_budget_after_separate_warmup(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        state, deps = self.dependencies()
        original = deps['agent_runner']
        seen = []
        def agent(client, initial, *args, **kwargs):
            seen.append((initial['benchmark'], kwargs['max_seconds'], client.request_timeout))
            result = original(client, initial, *args, **kwargs)
            client.request_timeout = 1  # Each new trajectory must select its own frozen policy.
            return result
        deps['agent_runner'] = agent
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        self.assertEqual(len(seen), 9)
        for benchmark, seconds, request_timeout in seen:
            self.assertIsNone(seconds)
            self.assertIsNone(request_timeout)
        self.assertEqual([call[2] for call in state['calls']], [600, 120] * 9)

    def test_controller_reads_frozen_budget_instead_of_runtime_defaults(self):
        from sdbench import formal_run
        from unittest.mock import patch
        # Distinct values make accidental runtime constants observable without real waiting.
        budget = {**formal_run.BUDGET, 'task_seconds': 3500,
                  'request_seconds_by_benchmark': {'swe-bench-verified': None, 'interlv-level2': 110},
                  'warmup_request_seconds': 100, 'load_seconds': 500}
        with patch.object(formal_run, 'BUDGET', budget):
            directory = self.prepare()
        state, deps = self.dependencies()
        original = deps['agent_runner']
        seen = []
        def agent(client, initial, *args, **kwargs):
            seen.append((initial['benchmark'], kwargs['max_seconds'], client.request_timeout))
            return original(client, initial, *args, **kwargs)
        deps['agent_runner'] = agent
        self.assertEqual(formal_run.run_prepared(root=self.root, run_dir=directory, **deps), 0)
        for benchmark, seconds, request_timeout in seen:
            self.assertEqual(seconds, 3500)
            self.assertEqual(request_timeout, 3500 if benchmark == 'swe-bench-verified' else 110)
        self.assertEqual([call[2] for call in state['calls']], [500, 100] * 9)

    def test_formal_rejects_smoke_max_turns_even_when_thirty(self):
        self.configure_formal_fixture()
        document = json.loads(self.workers.read_text())
        for index, value in enumerate((4, 30, None)):
            with self.subTest(value=value):
                document["smoke_max_turns"] = value
                self.workers.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "smoke_max_turns"):
                    self.prepare(run_type="formal", run_tag=f"20261022-010000-formal-override-{index}")

    def test_smoke_max_turns_rejects_out_of_range_or_noninteger_values(self):
        document = json.loads(self.workers.read_text())
        for index, value in enumerate((0, 31, True, False, 4.0, "4", None)):
            with self.subTest(value=value):
                document["smoke_max_turns"] = value
                self.workers.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "smoke_max_turns"):
                    self.prepare(run_tag=f"20261022-010000-invalid-limit-{index}")

    def test_smoke_max_turns_accepts_inclusive_bounds(self):
        document = json.loads(self.workers.read_text())
        for value in (1, 30):
            with self.subTest(value=value):
                document["smoke_max_turns"] = value
                self.workers.write_text(json.dumps(document))
                directory = self.prepare(run_tag=f"20261022-010000-bound-limit-{value}")
                run = json.loads((directory / "run.json").read_text())
                self.assertEqual(run["budget"]["max_turns"], value)

    def test_prepare_freezes_full_matrix_and_round_robin_blocks(self):
        self.create_dataset("swe-bench-verified", 200)
        self.create_dataset("interlv-level2", 200)
        directory = self.prepare()
        plan = json.loads((directory / "plan.json").read_text())
        self.assertEqual(len(plan["items"]), 400 * 3)
        self.assertEqual(plan["blocks"][0]["methods"], ["ar", "eagle3", "dflash"])
        self.assertEqual(plan["blocks"][1]["methods"], ["eagle3", "dflash", "ar"])
        self.assertEqual(len(plan["blocks"][0]["task_ids"]), 1)
        self.assertEqual(len(plan["blocks"][-1]["task_ids"]), 8)
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_input_and_code_drift_are_rejected_before_workers_start(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        (self.root / "sdbench/fixture.py").write_text("# changed\n")
        state, deps = self.dependencies()
        with self.assertRaisesRegex(ValueError, "changed"):
            run_prepared(root=self.root, run_dir=directory, **deps)
        self.assertEqual(state["clients"], [])

    def test_controller_interpreter_is_separate_from_workers(self):
        directory=self.prepare()
        run=json.loads((directory/'run.json').read_text())
        self.assertEqual(run['actual_command'][0],str(self.root/'controller-python'))
        self.assertEqual(run['controller_python'],'controller-python')

    def test_actual_model_file_changes_are_rejected_before_workers_start(self):
        from sdbench.formal_run import run_prepared
        directory=self.prepare()
        (self.root/'fixture/config.json').write_text('{"synthetic":"changed"}')
        state,deps=self.dependencies()
        with self.assertRaisesRegex(ValueError,'changed'):
            run_prepared(root=self.root,run_dir=directory,**deps)
        self.assertEqual(state['clients'],[])

    def test_new_model_asset_cannot_change_loader_choice_after_prepare(self):
        from sdbench.formal_run import run_prepared
        directory=self.prepare()
        (self.root/'fixture/generation_config.json').write_text('{"eos_token_id":7}')
        state,deps=self.dependencies()
        with self.assertRaisesRegex(ValueError,'inventory changed'):
            run_prepared(root=self.root,run_dir=directory,**deps)
        self.assertEqual(state['clients'],[])

    def test_formal_weights_must_match_verified_manifest(self):
        from sdbench.formal_run import _freeze_models, sha256_file
        document=json.loads(self.workers.read_text())
        document['tool_resources']={'interlv':{'model_path':'fixture'}}
        for worker in document['workers']:
            if worker['config']['method']!='ar':worker['config']['draft_path']='fixture'
        (self.root/'models').mkdir()
        weight=self.root/'fixture/model.safetensors'
        (self.root/'models/manifest.json').write_text(json.dumps({'status':'verified','models':[
            {'status':'verified','local_path':'fixture','revision':'fixed','files':[
                {'path':weight.name,'sha256':sha256_file(weight),'size':weight.stat().st_size}]}]}))
        hashes,_=_freeze_models(self.root,document,'formal')
        self.assertIn(str(weight),hashes)
        weight.write_bytes(b'changed weights')
        with self.assertRaisesRegex(ValueError,'weight differs'):
            _freeze_models(self.root,document,'formal')

    def test_partial_worker_time_is_not_a_complete_timeout_cost(self):
        from sdbench.formal_run import run_prepared
        directory=self.prepare()
        state,deps=self.dependencies({'swe-bench-verified:0':'timeout_once'})
        original=deps['agent_runner']
        def agent(*args,**kwargs):
            result=original(*args,**kwargs)
            if result['termination']=='model_error':result['model_worker_seconds']=2.0
            return result
        deps['agent_runner']=agent
        self.assertEqual(run_prepared(root=self.root,run_dir=directory,**deps),0)
        summary=json.loads((directory/'summary.json').read_text())
        self.assertIsNone(summary['all_attempts']['model_worker_seconds'])
        self.assertEqual(summary['all_attempts']['known_model_worker_seconds'],6.0)
        # This fake Agent supplies only summary costs, never validated responses.
        self.assertEqual(summary['all_attempts']['unknown_worker_time_attempts'],9)

    def test_failed_response_known_worker_time_is_retained(self):
        from sdbench.agent import run_agent
        from sdbench.client import WorkerResponseError
        from sdbench.formal_run import run_prepared
        directory=self.prepare()
        state,deps=self.dependencies()
        original=deps['client_factory'].send
        def send(client,request):
            if request['benchmark']=='synthetic-warmup':return original(client,request)
            record={'response':{'output_token_ids':[4,5],
                    'timings':{'worker_seconds':2.5},'error':{'type':'SyntheticError','message':'fixture'}},
                    'cycles':[]}
            raise WorkerResponseError('synthetic failed response',record=record)
        deps['client_factory'].send=send
        deps['agent_runner']=run_agent
        from sdbench.gemma_agent import tool_schemas
        original_start=deps['resources_factory'].start_attempt
        def start(resource,*args):
            handle=original_start(resource,*args)
            handle.schema_provider=lambda:tool_schemas(('finish',))
            return handle
        deps['resources_factory'].start_attempt=start
        self.assertEqual(run_prepared(root=self.root,run_dir=directory,**deps),1)
        summary=json.loads((directory/'summary.json').read_text())
        self.assertEqual(summary['all_attempts']['known_generated_tokens'],2)
        self.assertEqual(summary['all_attempts']['known_model_worker_seconds'],2.5)
        self.assertIsNone(summary['all_attempts']['model_worker_seconds'])

    def test_tool_cleanup_receives_archive_success_only_after_copy(self):
        from sdbench.formal_run import run_prepared
        directory=self.prepare()
        state,deps=self.dependencies()
        original=deps['resources_factory'].start_attempt
        marked=[]
        def start(resource,benchmark,metadata,workspace,logs):
            handle=original(resource,benchmark,metadata,workspace,logs)
            Path(workspace).mkdir(parents=True)
            artifact=Path(workspace)/'patch.diff';artifact.write_bytes(b'fixture patch')
            handle.finalize=lambda:{'artifacts':[{'path':str(artifact),'name':'patch.diff'}]}
            def mark():
                matches=list((directory/'results').glob('attempt-*/artifacts/patch.diff'))
                self.assertEqual(len(matches),len(marked)+1)
                self.assertEqual(matches[-1].read_bytes(),b'fixture patch')
                marked.append(str(workspace))
            handle.mark_archived=mark
            return handle
        deps['resources_factory'].start_attempt=start
        self.assertEqual(run_prepared(root=self.root,run_dir=directory,**deps),0)
        self.assertEqual(len(marked),9)

    def test_persistent_blocks_resume_and_warmup_are_separate(self):
        from sdbench.formal_run import run_prepared
        self.create_dataset('interlv-level2', 2)
        directory = self.prepare()
        state, deps = self.dependencies()
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        self.assertEqual(len(state["clients"]), 9)
        self.assertEqual(len(state["attempts"]), 12)
        self.assertEqual(len(set(state["prefixes"])), 12)
        self.assertEqual([c[1]["generation"]["max_new_tokens"] for c in state["calls"]], [0, 8] * 9)
        self.assertEqual([c[2] for c in state["calls"]], [600, 120] * 9)
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        self.assertEqual(len(state["attempts"]), 12)
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual(summary["counts"]["completed"], 12)
        self.assertEqual(summary["counts"]["planned"], 12)
        self.assertEqual(len(list((directory / "launches").glob("*.json"))), 2)

    def test_timeout_preserves_evidence_and_moves_on_without_retry(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        state, deps = self.dependencies({"swe-bench-verified:0": "timeout_once"})
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual(summary["attempt_counts"]["timeout"], 1)
        self.assertEqual(summary["counts"]["completed"], 8)
        self.assertEqual(summary["counts"]["timeout"], 1)
        self.assertEqual(len(set(state["attempts"])), 9)
        self.assertEqual(len(state["clients"]), 9)
        # No fake Agent sends model requests; summary-only token claims remain
        # separate from the zero persisted response measurements.
        self.assertEqual(summary["all_attempts"]["generated_tokens"], 0)
        self.assertEqual(summary["all_attempts"]["known_generated_tokens"], 16)

    def test_timeout_limit_and_exclusion_are_terminal_not_completed(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        state, deps = self.dependencies({"swe-bench-verified:0": "always_timeout", "interlv-level2:0": "excluded"})
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual(summary["counts"]["timeout"], 3)
        self.assertEqual(summary["attempt_counts"]["timeout"], 3)
        self.assertEqual(summary["counts"]["excluded"], 3)
        self.assertEqual(summary["counts"]["completed"], 3)
        self.assertEqual(summary["counts"]["pending"], 0)

    def test_protocol_failure_stops_without_retry(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        state, deps = self.dependencies({"swe-bench-verified:0": "protocol"})
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 1)
        self.assertEqual(len(state["attempts"]), 1)
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 1)
        self.assertEqual(len(state["attempts"]), 1)

    def test_run_claim_rejects_concurrent_launch(self):
        from sdbench.formal_run import claim_run, run_prepared
        directory = self.prepare()
        state, deps = self.dependencies()
        with claim_run(directory):
            with self.assertRaisesRegex(RuntimeError, "already active"):
                run_prepared(root=self.root, run_dir=directory, **deps)
        self.assertEqual(state["clients"], [])

    def test_aggregate_uses_summed_denominators(self):
        from sdbench.formal_run import aggregate_metrics
        value = aggregate_metrics([
            {"accepted_committed": 1, "proposed_path_token_count": 2, "verification_cycle_count": 1},
            {"accepted_committed": 9, "proposed_path_token_count": 10, "verification_cycle_count": 3}])
        self.assertEqual(value["acceptance_rate"], 10 / 12)
        self.assertEqual(value["mean_accepted_length"], 10 / 4)

    def test_validation_is_bound_to_exact_workers_and_evidence(self):
        from sdbench.formal_run import prepare_run, canonical_sha256, sha256_file
        self.create_dataset("swe-bench-verified", 200)
        self.create_dataset("interlv-level2", 200)
        doc = json.loads(self.workers.read_text())
        evidence = self.root / 'gate.json'
        evidence.write_text('{"status":"passed"}')
        doc['validation'] = {'status': 'passed', 'workers_sha256': canonical_sha256(doc['workers']),
                             'evidence': [{'path': str(evidence), 'sha256': sha256_file(evidence)}]}
        doc['workers'][0]['config']['attention'] = 'changed'
        self.workers.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            prepare_run(root=self.root, workers_file=self.workers, datasets=self.datasets,
                        run_tag='20261022-010000-validation', run_type='formal', total_seconds=180)
        doc['workers'][0]['config']['attention'] = 'eager'
        self.workers.write_text(json.dumps(doc))
        evidence.write_text('{"status":"changed"}')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            prepare_run(root=self.root, workers_file=self.workers, datasets=self.datasets,
                        run_tag='20261022-010000-validation', run_type='formal', total_seconds=180)

    def test_frozen_input_drift_is_rejected(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        (directory / 'inputs/requests.json').write_text('{}')
        state, deps = self.dependencies()
        with self.assertRaisesRegex(ValueError, 'changed'):
            run_prepared(root=self.root, run_dir=directory, **deps)
        self.assertEqual(state['clients'], [])

    def test_short_warmup_stops_before_any_task(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        state, deps = self.dependencies()
        original = deps['client_factory'].send
        def short(client, request):
            result = original(client, request)
            result['response']['output_token_ids'] = []
            return result
        deps['client_factory'].send = short
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 1)
        self.assertEqual(state['attempts'], [])
        self.assertTrue(state['resources_closed'])

    def test_cleanup_continues_after_worker_close_failure(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        state, deps = self.dependencies({'swe-bench-verified:0': 'protocol'})
        def broken_close(client, **kwargs):
            raise RuntimeError('fixture close failure')
        deps['client_factory'].close = broken_close
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 1)
        self.assertTrue(state['resources_closed'])

    def test_artifacts_are_archived_and_methods_reported_separately(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        state, deps = self.dependencies()
        resources = deps['resources_factory']
        original = resources.start_attempt
        def start(resource, benchmark, metadata, workspace, log_dir):
            handle = original(resource, benchmark, metadata, workspace, log_dir)
            artifact = Path(workspace).parent / 'patch.diff'
            artifact.write_text('fixture patch')
            handle.finalize = lambda: {'artifacts': [{'path': str(artifact), 'name': 'patch.diff'}]}
            return handle
        resources.start_attempt = start
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        summary = json.loads((directory / 'summary.json').read_text())
        group = summary['by_benchmark_method']['swe-bench-verified:ar']
        self.assertEqual(group['counts']['completed'], 2)
        chosen = directory / next(iter(summary['selection'].values()))
        attempt = json.loads((chosen / 'summary.json').read_text())
        archived = Path(attempt['tools']['artifacts'][0]['path'])
        self.assertTrue(archived.is_relative_to(directory))
        self.assertEqual(archived.read_text(), 'fixture patch')
        self.assertEqual(attempt['tools']['artifacts'][0]['sha256'], hashlib.sha256(b'fixture patch').hexdigest())

    def test_exhausted_budget_prevents_loading_workers(self):
        from sdbench.formal_run import run_prepared
        directory = self.prepare()
        (directory / 'launches/previous.json').write_text(json.dumps({'started_epoch': time.time(), 'wall_seconds': 180}))
        state, deps = self.dependencies()
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 75)
        self.assertEqual(state['clients'], [])

    def test_cli_prepare_is_create_only_and_launcher_parses(self):
        from scripts.stage1.run_stage1_formal import main
        import subprocess
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(['prepare', '--root', str(self.root), '--workers', str(self.workers),
                '--swe-data', str(self.datasets['swe-bench-verified']),
                '--interlv-data', str(self.datasets['interlv-level2']), '--run-type', 'smoke',
                '--run-tag', '20261022-010000-cli-fixture', '--total-seconds', '180']), 0)
        run_dir = Path(json.loads(output.getvalue())['run_directory'])
        self.assertEqual(json.loads((run_dir / 'summary.json').read_text())['counts']['started'], 0)
        checked = subprocess.run(['bash', '-n', str(run_dir / 'launch.sh')], capture_output=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_actual_agent_prefix_native_rendering_and_failed_attempt_retention(self):
        from sdbench.agent import run_agent
        from sdbench.formal_run import run_prepared
        from sdbench.gemma_agent import tool_schemas
        directory = self.prepare()
        state, deps = self.dependencies()
        resources, client_type = deps['resources_factory'], deps['client_factory']
        original_start, original_send = resources.start_attempt, client_type.send
        raw_records, requests_seen = [], []
        def start(resource, *args):
            handle = original_start(resource, *args)
            handle.schema_provider = lambda: tool_schemas(('finish',))
            return handle
        def send(client, request):
            if request['benchmark'] == 'synthetic-warmup':
                return original_send(client, request)
            requests_seen.append(deepcopy(request))
            if len(requests_seen) == 1:
                raise WorkerTimeoutError('synthetic model request timeout')
            response = {'request_id': request['request_id'],
                'output_token_ids': [4, 5], 'output_text': 'RAW-PRESERVED',
                'timings': {'worker_seconds': 0.02}, 'metadata': {'comparison': {
                    'assistant_generation_prefix': '', 'resolved_generation': {'eos_token_ids': [5]}}}}
            record = {'response': response, 'cycles': [
                {'cycle_index': i, 'proposal_count': 0, 'proposed_token_ids': [],
                 'accepted_token_ids': [], 'correction_token_id': token, 'committed_token_ids': [token]}
                for i, token in enumerate([4, 5])]}
            raw_records.append(record)
            return record
        class Tokenizer:
            def decode(tokenizer, tokens, skip_special_tokens):
                self.assertEqual(tokens, [4])
                self.assertFalse(skip_special_tokens)
                return '<|tool_call>call:finish{answer:<|"|>synthetic answer<|"|>}<tool_call|>'
        resources.start_attempt, client_type.send = start, send
        deps['tokenizer_loader'], deps['agent_runner'] = lambda _: Tokenizer(), run_agent
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)
        summary = json.loads((directory / 'summary.json').read_text())
        self.assertEqual(summary['counts']['completed'], 8)
        self.assertEqual(summary['attempt_counts']['timeout'], 1)
        self.assertEqual(len({req['request_id'] for req in requests_seen}), 9)
        self.assertEqual(summary['selected_attempts']['generated_tokens'], 16)
        self.assertEqual(summary['selected_attempts']['decoding']['committed_token_count'], 16)
        self.assertIsNone(summary['all_attempts']['generated_tokens'])
        self.assertTrue(all(record['response']['output_text'] == 'RAW-PRESERVED' for record in raw_records))
        self.assertTrue(all(req['messages'][1]['content'].startswith('synthetic fixture ') for req in requests_seen))

    def test_native_warmup_also_has_valid_tool_schemas(self):
        from sdbench.formal_run import run_prepared
        from sdbench.gemma_agent import validate_tool_schemas
        directory = self.prepare()
        state, deps = self.dependencies()
        original = deps['client_factory'].send
        def send(client, request):
            validate_tool_schemas(request.get('tools'))
            return original(client, request)
        deps['client_factory'].send = send
        self.assertEqual(run_prepared(root=self.root, run_dir=directory, **deps), 0)

    def test_prepare_rejects_disabled_thinking(self):
        document = json.loads(self.workers.read_text())
        for worker in document['workers']:
            worker['config']['enable_thinking'] = False
        self.workers.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, 'thinking'):
            self.prepare()

    def test_dependency_source_drift_blocks_resume(self):
        from sdbench.formal_run import run_prepared
        dependency = self.root / 'third_party/Qwen3-VL-Embedding/src/models/qwen3_vl_embedding.py'
        dependency.parent.mkdir(parents=True)
        dependency.write_text('# synthetic pinned dependency\n')
        directory = self.prepare()
        dependency.write_text('# changed dependency\n')
        state, deps = self.dependencies()
        with self.assertRaisesRegex(ValueError, 'changed'):
            run_prepared(root=self.root, run_dir=directory, **deps)
        self.assertEqual(state['clients'], [])


if __name__ == "__main__":
    unittest.main()
