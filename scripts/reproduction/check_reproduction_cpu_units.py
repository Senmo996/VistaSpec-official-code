#!/usr/bin/env python3
"""Archive finite standard-library regression checks before restoring models."""
import os
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from scripts.reproduction import bootstrap_reproduction as bootstrap


def operation():
    os.environ['BALROG_TEST_TMP'] = os.environ['TMPDIR']
    modules = tuple(sys.argv[1:]) or ('test_bootstrap_reproduction', 'test_reproduce_balrog', 'test_reproduction_decode',
               'test_reproduce_balrog_parallel', 'test_stream_worker', 'test_runner',
               'test_contracts', 'test_metrics', 'test_compare', 'test_reproduction_download')
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in modules)
    with redirect_stdout(bootstrap._OPERATION_LOG), redirect_stderr(bootstrap._OPERATION_LOG):
        result = unittest.TextTestRunner(stream=bootstrap._OPERATION_LOG, verbosity=2).run(suite)
    print(f'CPU unit checks: {result.testsRun}, failures={len(result.failures)}, errors={len(result.errors)}, skipped={len(result.skipped)}', flush=True)
    if not result.wasSuccessful():
        raise RuntimeError('CPU regression checks failed; inspect the archived launcher log')


if __name__ == '__main__':
    raise SystemExit(bootstrap.recorded_operation(ROOT, 'paired-cpu-unit-checks', operation))
