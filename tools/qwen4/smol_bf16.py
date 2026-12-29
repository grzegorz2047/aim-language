"""Experimental OpenCL tied table for the pinned SmolLM2 on a single GPU.

Only for a matrix whose discarded low bits were verified to be zero. Do not
change reduction order or enable relaxed math. Host transfers are intentional
and included in the greedy generation measurements.
"""

from hashlib import sha256

import numpy as np


WIDTH, VOCAB = 576, 49152
MAX_ROWS = 256
SOURCE = r"""
#pragma OPENCL FP_CONTRACT OFF

__kernel void lookup(__global const ushort *table, __global const int *ids,
                     __global float *out) {
    const int k = get_global_id(0);
    const int row = get_global_id(1);
    out[row * 576 + k] = as_float(((uint)table[k * 49152 + ids[row]]) << 16);
}

// Parallelize independent columns, never the reduction within a column.
__kernel void project(__global const ushort *table, __global const float *x,
                      __global float *out) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    float acc = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < 576; ++k) {
        float w = as_float(((uint)table[k * 49152 + col]) << 16);
        acc = fma(x[row * 576 + k], w, acc);
    }
    out[row * 49152 + col] = acc;
}
"""


def _ids(ids):
    if (not isinstance(ids, np.ndarray) or ids.dtype != np.int64 or ids.ndim != 2
            or ids.shape[0] != 1 or not 1 <= ids.size <= MAX_ROWS
            or ids.min() < 0 or ids.max() >= VOCAB):
        raise ValueError("Expected bounded SmolLM2 input IDs for one sequence")
    return np.ascontiguousarray(ids, dtype=np.int32)


def _hidden(x):
    if (not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 3
            or x.shape[0] != 1 or x.shape[2] != WIDTH or not 1 <= x.shape[1] <= MAX_ROWS
            or not np.isfinite(x).all()):
        raise ValueError("Invalid SmolLM2 final hidden state")
    return np.ascontiguousarray(x)


class Head:
    """Reuse the same device allocation for lookup and output projection."""

    def __init__(self, table, device):
        if (not isinstance(table, np.ndarray) or table.dtype != np.uint16
                or table.shape != (WIDTH, VOCAB) or not table.flags.c_contiguous):
            raise ValueError("Invalid packed SmolLM2 table")
        import pyopencl as cl
        devices = [d for p in cl.get_platforms() for d in p.get_devices(device_type=cl.device_type.GPU)]
        # OpenCL indices are not DXGI indices. Only use the single-GPU test setup.
        if device != 0 or len(devices) != 1:
            raise RuntimeError("Requires device 0 with one visible OpenCL GPU")
        gpu = devices[0]
        self.info = dict(device=gpu.name, driver=gpu.driver_version, platform=gpu.platform.name,
                         device_type="GPU", pyopencl=cl.VERSION_TEXT,
                         kernel_sha256=sha256(SOURCE.encode("ascii")).hexdigest())
        ctx = cl.Context([gpu])
        self.queue = cl.CommandQueue(ctx)
        self.cl = cl
        flags = cl.mem_flags
        self.table = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=table)
        program = cl.Program(ctx, SOURCE).build(options=["-cl-std=CL1.2"])
        self.gather, self.linear = program.lookup, program.project
        self.calls = dict(lookup=0, project=0)
        self.capacity = 0
        self._reserve(1)

    def _reserve(self, rows):
        if rows > self.capacity:
            ctx = self.queue.context
            buf, flags = self.cl.Buffer, self.cl.mem_flags
            self.tokens = buf(ctx, flags.READ_ONLY, rows * 4)
            self.state = buf(ctx, flags.READ_WRITE, rows * WIDTH * 4)
            self.scores = buf(ctx, flags.WRITE_ONLY, rows * VOCAB * 4)
            self.capacity = rows

    def _run(self, kernel, x, src, dest, kind, cols, rows):
        result = np.empty((1, rows, cols), dtype=np.float32)
        # One in-order queue. The blocking read also waits for the input transfer.
        upload = self.cl.enqueue_copy(self.queue, src, x, is_blocking=False)
        kernel(self.queue, (cols, rows), (64, 1), self.table, src, dest)
        self.cl.enqueue_copy(self.queue, result, dest, is_blocking=True)
        del upload
        self.calls[kind] += 1
        return result

    def lookup(self, ids):
        data = _ids(ids)
        self._reserve(data.size)
        return self._run(self.gather, data, self.tokens, self.state, "lookup", WIDTH, data.size)

    def project(self, hidden):
        x = _hidden(hidden)
        self._reserve(x.shape[1])
        return self._run(self.linear, x, self.state, self.scores, "project", VOCAB, x.shape[1])
