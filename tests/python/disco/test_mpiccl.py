# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
# pylint: disable=missing-docstring
"""Collective (mpiccl) tests.

mpiccl needs every disco worker in its own MPI process, so each case runs as one
`mpirun` job: rank 0 runs this file as the *driver* (the SocketSession controller,
which also hosts worker 0) and ranks 1..N-1 run this file as *remote* nodes.
A job can host a single session, because remote nodes exit after shutdown and MPI
cannot be re-initialized in a process.

Manual run of one case:
    mpirun -np 1 python test_mpiccl.py --case allreduce --port P --nodes 2 : \
           -np 1 python test_mpiccl.py --remote 127.0.0.1 P
"""
import argparse
import gc
import os
import shutil
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

import tvm
import tvm.testing
from tvm.runtime import disco as di

_HOST = "127.0.0.1"
_THIS_FILE = os.path.abspath(__file__)


def _get_free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


# ---------------------------------------------------------------------------
# Cases run by the driver (rank 0). Each takes (port, nodes, groups).
# ---------------------------------------------------------------------------


def _socket_session(port, nodes, groups=1):
    return di.SocketSession(nodes, 1, groups, _HOST, port, False)


def _reuse_cpuccl(name, *args):
    """Run a test body of test_cpuccl.py with mpiccl over an mpirun-launched SocketSession."""

    def case(port, nodes, groups):
        sys.path.insert(0, os.path.dirname(_THIS_FILE))
        import test_cpuccl  # pylint: disable=import-outside-toplevel

        test_cpuccl._CCL = "mpiccl"  # pylint: disable=protected-access

        def factory(num_workers, build_ring=True):  # pylint: disable=unused-argument
            assert num_workers == nodes, (num_workers, nodes)
            return _socket_session(port, nodes, groups)

        getattr(test_cpuccl, name)(factory, *args)

    return case


def _with_session(body):
    def case(port, nodes, groups):
        sess = _socket_session(port, nodes, groups)
        try:
            sess.init_ccl("mpiccl", *range(nodes))
            body(sess, nodes, groups)
        finally:
            sess.shutdown()

    return case


def _allgather_order(sess, nodes, _groups):
    # MPI_COMM_WORLD rank order differs from worker_id; results must follow worker_id.
    per = 5
    d_src = sess.empty((per,), "float32")
    d_dst = sess.empty((nodes * per,), "float32")
    for w in range(nodes):
        d_src.debug_copy_from(w, np.full((per,), w, dtype="float32"))
    sess.allgather(d_src, d_dst)
    expected = np.repeat(np.arange(nodes, dtype="float32"), per)
    for w in range(nodes):
        np.testing.assert_equal(d_dst.debug_get_from_remote(w).numpy(), expected)


def _allreduce_ops(sess, nodes, _groups):
    # numel=7 is not divisible by the worker count (cpuccl requires that; mpiccl does not).
    arrays = [np.arange(7, dtype="float32") + w + 1 for w in range(nodes)]
    d_src = sess.empty((7,), "float32")
    for w in range(nodes):
        d_src.debug_copy_from(w, arrays[w])
    for op, expected in [
        ("sum", np.sum(arrays, axis=0)),
        ("prod", np.prod(arrays, axis=0)),
        ("min", np.min(arrays, axis=0)),
        ("max", np.max(arrays, axis=0)),
        ("avg", np.mean(arrays, axis=0)),
    ]:
        d_dst = sess.empty((7,), "float32")
        sess.allreduce(d_src, d_dst, op=op)
        for w in range(nodes):
            np.testing.assert_allclose(d_dst.debug_get_from_remote(w).numpy(), expected, rtol=1e-6)
    # in place: send and recv are the same buffer (MPI_IN_PLACE)
    d_inp = sess.empty((7,), "int64")
    for w in range(nodes):
        d_inp.debug_copy_from(w, np.full((7,), w + 1, dtype="int64"))
    sess.allreduce(d_inp, d_inp, op="sum")
    for w in range(nodes):
        np.testing.assert_equal(d_inp.debug_get_from_remote(w).numpy(), nodes * (nodes + 1) // 2)


def _groups(sess, nodes, groups):
    group_size = nodes // groups
    d_src = sess.empty((3,), "float32")
    for w in range(nodes):
        d_src.debug_copy_from(w, np.full((3,), w + 1, dtype="float32"))
    d_dst = sess.empty((3,), "float32")
    sess.allreduce(d_src, d_dst, op="sum", in_group=True)
    for w in range(nodes):
        g = w // group_size
        members = range(g * group_size, (g + 1) * group_size)
        np.testing.assert_equal(d_dst.debug_get_from_remote(w).numpy(), sum(m + 1 for m in members))
    sess.allreduce(d_src, d_dst, op="sum", in_group=False)
    for w in range(nodes):
        np.testing.assert_equal(d_dst.debug_get_from_remote(w).numpy(), nodes * (nodes + 1) / 2)
    # in-group broadcast: each group's root (worker g*group_size) provides its own source
    d_bsrc = sess.empty((4,), "float32")
    for g in range(groups):
        d_bsrc.debug_copy_from(g * group_size, np.full((4,), 10 * (g + 1), dtype="float32"))
    d_bdst = sess.empty((4,), "float32")
    sess.broadcast_from_worker0(d_bsrc, d_bdst, in_group=True)
    for w in range(nodes):
        np.testing.assert_equal(d_bdst.debug_get_from_remote(w).numpy(), 10 * (w // group_size + 1))


# name -> (case function, nodes, groups)
_CASES = {
    "init": (_reuse_cpuccl("test_init"), 2, 1),
    "allreduce": (_reuse_cpuccl("test_allreduce"), 2, 1),
    "allgather": (_reuse_cpuccl("test_allgather"), 2, 1),
    "broadcast_explicit": (_reuse_cpuccl("test_broadcast", True), 2, 1),
    "broadcast_implicit": (_reuse_cpuccl("test_broadcast", False), 2, 1),
    "scatter_explicit": (_reuse_cpuccl("test_scatter", True), 2, 1),
    "scatter_implicit": (_reuse_cpuccl("test_scatter", False), 2, 1),
    "scatter_with_implicit_reshape": (_reuse_cpuccl("test_scatter_with_implicit_reshape"), 2, 1),
    "gather": (_reuse_cpuccl("test_gather"), 2, 1),
    "mlp": (_reuse_cpuccl("test_mlp"), 2, 1),
    "attention": (_reuse_cpuccl("test_attention"), 2, 1),
    "allgather_order_4": (_with_session(_allgather_order), 4, 1),
    "allgather_order_8": (_with_session(_allgather_order), 8, 1),
    "allreduce_ops_3": (_with_session(_allreduce_ops), 3, 1),
    "groups_4x2": (_with_session(_groups), 4, 2),
}


def _run_driver(case, port):
    func, nodes, groups = _CASES[case]
    func(port, nodes, groups)
    # Destroy every session so worker 0's thread is joined before MPI_Finalize runs at exit.
    gc.collect()
    print(f"[mpiccl driver] case={case} OK", flush=True)


def _run_remote(host, port, deadline_sec=120.0):
    """Connect to the controller, retrying while the driver is still busy (e.g. building)."""
    from tvm.exec import disco_worker as _  # pylint: disable=import-outside-toplevel,unused-import

    func = tvm.get_global_func("runtime.disco.RemoteSocketSession")
    deadline = time.monotonic() + deadline_sec
    while True:
        try:
            func(host, port, 1)
            return
        except Exception:  # pylint: disable=broad-except
            if time.monotonic() > deadline:
                raise
            time.sleep(1.0)


# ---------------------------------------------------------------------------
# pytest side: one mpirun job per case.
# ---------------------------------------------------------------------------

_MPIRUN = shutil.which("mpirun")


def _mpiccl_built():
    return tvm.get_global_func("runtime.disco.mpiccl.init_ccl", allow_missing=True) is not None


_requires_mpiccl = pytest.mark.skipif(
    _MPIRUN is None or not _mpiccl_built(), reason="needs mpirun and a build with USE_MPI_CCL=ON"
)


def _launch(case, timeout_sec=150):
    _, nodes, _ = _CASES[case]
    port = _get_free_port()
    env = dict(os.environ)
    env.setdefault("TVM_NUM_THREADS", "1")
    # `-x` only applies to the mpirun app context it appears in, so repeat it for both.
    xs = ["-x", "PYTHONPATH", "-x", "TVM_NUM_THREADS"]
    cmd = [_MPIRUN, "--timeout", str(timeout_sec), "--bind-to", "none"]
    cmd += xs + ["-np", "1", sys.executable, _THIS_FILE, "--case", case, "--port", str(port)]
    cmd += [":"] + xs + ["-np", str(nodes - 1), sys.executable, _THIS_FILE]
    cmd += ["--remote", _HOST, str(port)]
    return subprocess.run(
        cmd, env=env, capture_output=True, text=True, timeout=timeout_sec + 60, check=False
    )


@_requires_mpiccl
@pytest.mark.parametrize("case", list(_CASES))
def test_mpiccl(case):
    proc = _launch(case)
    output = f"exit={proc.returncode}\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    assert proc.returncode == 0, output
    assert f"[mpiccl driver] case={case} OK" in proc.stdout


@_requires_mpiccl
def test_mpiccl_rejects_non_mpirun_launch():
    """Without mpirun, init_ccl must fail (before MPI_Init) and point to the required launch."""
    code = (
        "from tvm.runtime import disco as di\n"
        "sess = di.ProcessSession(2)\n"
        "sess.init_ccl('mpiccl', 0, 1)\n"
        "sess._sync_all()\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_"))}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode != 0
    assert "mpirun" in proc.stderr


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=list(_CASES))
    parser.add_argument("--port", type=int)
    parser.add_argument("--remote", nargs=2, metavar=("HOST", "PORT"))
    args = parser.parse_args()
    if args.remote:
        _run_remote(args.remote[0], int(args.remote[1]))
    elif args.case:
        _run_driver(args.case, args.port)
    else:
        tvm.testing.main()
