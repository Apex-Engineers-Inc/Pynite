"""
Regression tests for the threaded linear solve in `FEModel3D.analyze_linear`.

With the GIL off, `analyze_linear` solves load combinations on a thread pool that shares one
factorization of K11. Two scipy defects turned that into random process deaths (0xc0000374
heap corruption, or access violations):

1. Dense: scipy's `?getrs` wrapper edits the caller's pivot array in place, so threads sharing
   one `lu_factor` result corrupt each other's pivots. Fixed by `_lu_solve_shared`.
2. Sparse: concurrent `SuperLU.solve` corrupts the heap on scipy <= 1.17.1. Fixed by requiring
   scipy >= 1.18.1 (and solving sequentially on older scipy).

The stress tests run in a child process with PYTHON_GIL=0 so a crash fails one test with its
exit code instead of killing the test run, and so they still race when the runner itself runs with
PYTHON_GIL=1. They need a free-threaded build to race at all.
"""

import os
import subprocess
import sys
import sysconfig
import textwrap

import numpy as np
from rustest import mark

from Pynite import FEModel3D
from Pynite.ParallelUtils import superlu_solve_is_thread_safe

# `Pynite.FEModel3D` the attribute is the class, re-exported by the package; this is the module
fem_module = sys.modules['Pynite.FEModel3D']

STRESS_SECONDS = 10

free_threaded_build = mark.skipif(
    not sysconfig.get_config_var('Py_GIL_DISABLED'),
    reason='needs a free-threaded (3.13t+) build to run solves truly in parallel',
)


def _run_with_gil_off(code: str) -> None:
    """Runs `code` in a child interpreter with the GIL off and fails on any error or crash."""
    env = dict(os.environ, PYTHON_GIL='0', OPENBLAS_NUM_THREADS='1')
    prelude = textwrap.dedent('''
        import sys, threading, time
        import numpy as np
        import scipy
        assert not sys._is_gil_enabled(), 'an extension turned the GIL back on'
    ''')
    result = subprocess.run([sys.executable, '-c', prelude + textwrap.dedent(code)], env=env,
                            capture_output=True, text=True, timeout=STRESS_SECONDS * 6)
    assert result.returncode == 0, (
        f'child exited with {result.returncode:#x} (0xc0000374 = heap corruption)\n'
        f'{result.stdout[-2000:]}\n{result.stderr[-2000:]}')


@free_threaded_build
def test_shared_dense_lu_factor_is_thread_safe():
    """11 threads solve through one shared `lu_factor` result, as `analyze_linear` does."""
    _run_with_gil_off(f'''
        from scipy.linalg import lu_factor
        from Pynite.FEModel3D import _lu_solve_shared

        K = np.random.default_rng(0).random((21, 21)) + np.eye(21) * 21
        factored = lu_factor(K)
        stop = time.monotonic() + {STRESS_SECONDS}
        wrong = []

        def work(seed):
            rng = np.random.default_rng(seed)
            while time.monotonic() < stop:
                b = rng.random((21, 1))
                if not np.allclose(K @ _lu_solve_shared(factored, b), b):
                    wrong.append(seed)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(11)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert not wrong, f'{{len(wrong)}} wrong answers'
    ''')


@free_threaded_build
def test_shared_superlu_factor_is_thread_safe():
    """32 threads call `.solve` on one shared `splu` factor. Guards the scipy>=1.18.1 floor."""
    _run_with_gil_off(f'''
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu

        n = 200
        K = (sp.random(n, n, density=0.05, random_state=0) + sp.eye(n) * n).tocsc()
        factored = splu(K)
        stop = time.monotonic() + {STRESS_SECONDS}
        wrong = []

        def work(seed):
            rng = np.random.default_rng(seed)
            while time.monotonic() < stop:
                b = rng.random(n)
                if not np.allclose(K @ factored.solve(b), b):
                    wrong.append(seed)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(32)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert not wrong, f'{{len(wrong)}} wrong answers'
    ''')


def _frame_with_combos() -> FEModel3D:
    """A small braced frame with 6 load combinations, enough to take the parallel path."""
    m = FEModel3D()
    m.add_material('Steel', 29000, 11200, 0.3, 0.49)
    m.add_section('W', 10, 100, 150, 250)
    for i, (x, y) in enumerate([(0, 0), (0, 12), (20, 0), (20, 12), (40, 0), (40, 12)]):
        m.add_node(f'N{i}', x * 12, y * 12, 0)
    for name, i, j in [('C1', 'N0', 'N1'), ('C2', 'N2', 'N3'), ('C3', 'N4', 'N5'),
                       ('B1', 'N1', 'N3'), ('B2', 'N3', 'N5'), ('X1', 'N0', 'N3')]:
        m.add_member(name, i, j, 'Steel', 'W')
    for n in ('N0', 'N2', 'N4'):
        m.def_support(n, True, True, True, True, True, True)
    for n in ('N1', 'N3', 'N5'):
        m.def_support(n, False, False, True, False, False, False)
    m.add_member_dist_load('B1', 'FY', -0.1, -0.1, case='D')
    m.add_member_dist_load('B2', 'FY', -0.05, -0.15, case='L')
    m.add_node_load('N1', 'FX', 5.0, case='W')
    m.add_member_pt_load('B2', 'FY', -8.0, 120, case='L')
    for k in range(6):
        m.add_load_combo(f'Combo {k}', {'D': 1.0 + 0.1 * k, 'L': 0.5 * k, 'W': 1.0 - 0.3 * k})
    return m


def test_parallel_and_sequential_solves_match(monkeypatch):
    """Dense and sparse, parallel and sequential, all give the same displacements."""
    results = {}
    for sparse in (True, False):
        for parallel in (True, False):
            monkeypatch.setattr(fem_module, 'is_free_threaded', lambda p=parallel: p)
            m = _frame_with_combos()
            m.analyze_linear(sparse=sparse)
            results[sparse, parallel] = np.array([
                [getattr(node, attr)[combo] for attr in ('DX', 'DY', 'DZ', 'RX', 'RY', 'RZ')]
                for combo in m.load_combos for node in m.nodes.values()])

    # The same solver gives bit-identical answers on and off the thread pool
    assert np.array_equal(results[True, True], results[True, False])
    assert np.array_equal(results[False, True], results[False, False])
    # Sparse and dense agree to round-off
    assert np.allclose(results[True, False], results[False, False], rtol=1e-9, atol=1e-12)
    assert np.abs(results[True, False]).max() > 0


@mark.parametrize('version, safe', [
    ('1.17.1', False), ('1.18.0', False), ('1.18.1', True), ('1.19.0.dev0+abc', True),
    ('2.0.0rc1', True), ('nonsense', False),
])
def test_superlu_thread_safety_version_gate(version, safe):
    assert superlu_solve_is_thread_safe(version) is safe


def test_no_nested_pool_when_called_from_a_worker_thread(monkeypatch):
    """A caller analyzing models on its own threads gets sequential combos, not a pool per model."""
    import concurrent.futures
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(fem_module, 'is_free_threaded', lambda: True)
    with ThreadPoolExecutor(1) as outer:  # created before the patch below, so it still works
        def no_pool(*args, **kwargs):
            raise AssertionError('analyze_linear started a pool from a worker thread')
        monkeypatch.setattr(concurrent.futures, 'ThreadPoolExecutor', no_pool)
        m = _frame_with_combos()
        outer.submit(m.analyze_linear, sparse=False).result()  # dense pools on any scipy
    assert m.nodes['N1'].DX['Combo 0'] != 0
