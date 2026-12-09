# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.

"""
Fused Softmax (baseline variant for load-mask pass testing)
============================================================
Board entry, tail-effect replica (num_programs=33):
  - Same kernel body / data / config as board_softmax.py, EXCEPT
    num_programs = 33 instead of 32: on the 950DT's 32 AI cores this makes
    one core run TWO persistent programs back-to-back (~110 rows on the
    busiest core), reproducing the colleague's tail effect (his machine:
    32 programs squeezed onto 28 cores -> 4 double-loaded cores -> 80-90us).
  - Expected Task Duration: ~81us (110-112 rows x ~0.73us/row).
  - Fork-only launch kwargs are absent from baseline triton (dropped).
  - Data prepared on CPU / loaded from cache, then .npu() copies only.
  - torch.npu.synchronize() after the launch.
"""
import os

import torch
import torch_npu  # Register the NPU backend.
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(deps_ptr, output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)

    for row_idx in tl.range(row_start, n_rows, row_step):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # Subtract maximum for numerical stability
        row_minus_max = row - tl.max(row, axis=0)

        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


kernels = {}


def softmax(x, core_num):
    n_rows, n_cols = x.shape

    # The block size is the smallest power of two greater than n_cols
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # Allocate output
    y = torch.empty_like(x)

    # pre-compile kernel to get register usage and compute thread occupancy.
    kernel, num_programs = kernels.get(BLOCK_SIZE, (None, 0))
    if kernel is None:
        # Tail-effect replica: 33 programs on the 950DT's 32 AI cores ->
        # one core runs two persistent programs back-to-back, mirroring the
        # colleague's 32-programs-on-28-cores squeeze (4 double-loaded cores).
        num_programs = 33
        kernel = softmax_kernel
        kernels[BLOCK_SIZE] = (kernel, num_programs)

    num_programs = min(num_programs, n_rows)

    # deps: keep the original kernel signature; feed zeros.
    if os.path.exists(zero_file):
        deps = torch.load(zero_file, map_location='cpu').npu()
        print('Loaded cached deps', flush=True)
    else:
        deps = torch.zeros(1024 * num_programs, dtype=torch.int32, device='cpu').npu()
        torch.save(deps.cpu(), zero_file)
        print('Generated and cached deps', flush=True)

    print(f"num_programs {num_programs} BLOCK_SIZE {BLOCK_SIZE} grid ({num_programs},1,1)", flush=True)

    # Tail-effect replica launch: grid=(33,1,1); kernel body unchanged.
    kernel[(num_programs, 1, 1)](
        deps,
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE,
    )
    return y


# Unit Test
# ---------
# We make sure that we test our kernel on a matrix with an irregular number
# of rows and columns.  This will allow us to verify that our padding
# mechanism works.
device = torch.npu.current_device()
# Debug variant reads num_aicore (their machine: 28); fall back to
# num_vectorcore if the board's property set lacks the key.
_props = triton.runtime.driver.active.utils.get_device_properties("npu")
try:
    core_num = _props["num_aicore"]
    print(f"core_num = {core_num} (num_aicore)", flush=True)
except (KeyError, TypeError):
    core_num = _props["num_vectorcore"]
    print(f"core_num = {core_num} (num_vectorcore; num_aicore absent)", flush=True)

# Colleague's working size (ta-dynamic-schedule / dynamic-runtime-softmax-debug.py).
NUM_ROWS, NUM_COLS = (1823, 781)

cache_dir = './cache_data'
os.makedirs(cache_dir, exist_ok=True)
cache_file = os.path.join(cache_dir, f'softmax_{NUM_ROWS}_{NUM_COLS}.bin')
zero_file = os.path.join(cache_dir, f'zero_{NUM_ROWS}_{NUM_COLS}.bin')

# Data: CPU-side cache, then .npu() copies only (same as sim standard).
if os.path.exists(cache_file):
    x = torch.load(cache_file, map_location='cpu').npu()
    print('Loaded cached data', flush=True)
else:
    cpu_rng = torch.Generator(device='cpu').manual_seed(0)
    x = torch.randn(NUM_ROWS, NUM_COLS, generator=cpu_rng)
    torch.save(x, cache_file)
    x = x.npu()
    print('Generated and cached data', flush=True)

y_triton = softmax(x, core_num)
torch.npu.synchronize()
print("softmax kernel done (board run N=33 tail-effect replica)", flush=True)
