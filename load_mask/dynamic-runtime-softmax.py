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
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""
Fused Softmax
=============
"""
import argparse
import torch
import torch_npu
import triton
import triton.language as tl
from triton.runtime import driver

from dynamic_runtime_common import args

ENABLE_PROFILE = False

# experimental_config = torch_npu.profiler._ExperimentalConfig(
#     export_type=torch_npu.profiler.ExportType.Text,
#     profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
#     aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
# )
# prof = torch_npu.profiler.profile(
#     activities=[
#         torch_npu.profiler.ProfilerActivity.CPU,
#         torch_npu.profiler.ProfilerActivity.NPU
#     ],
#     schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=3, repeat=1, skip_first=0),
#     on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./profiler"),
#     record_shapes=True,
#     profile_memory=True,
#     experimental_config=experimental_config)


def naive_softmax(x):
    """Compute row-wise softmax of X using native pytorch

    We subtract the maximum element in order to avoid overflows. Softmax is invariant to
    this shift.
    """
    # read  MN elements ; write M  elements
    x_max = x.max(dim=1)[0]
    # read MN + M elements ; write MN elements
    z = x - x_max[:, None]
    # read  MN elements ; write MN elements
    numerator = torch.exp(z)
    # read  MN elements ; write M  elements
    denominator = numerator.sum(dim=1)
    # read MN + M elements ; write MN elements
    ret = numerator / denominator[:, None]
    # in total: read 5MN + 2M elements ; wrote 3MN + 2M elements
    return ret

@triton.jit
def softmax_kernel(deps_ptr, output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)

    for row_idx in tl.range(row_start, n_rows, row_step):
        # offsets = tl.arange(0, 32)
        # deps_ptrs = deps_ptr + 1024*row_start + offsets
        # deps = tl.load(deps_ptrs)
        # tl.device_print("deps value:", deps)
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # tl.device_print("row value:", row)
        #===================================================
        # Subtract maximum for numerical stability
        row_minus_max = row - tl.max(row, axis=0)

        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


target = triton.runtime.driver.active.get_current_target()
kernels = {}

def softmax(x, core_num):
    n_rows, n_cols = x.shape

    # The block size of each loop iteration is the smallest power of two greater than the number of columns in `x`
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # Allocate output
    y = torch.empty_like(x)

    # pre-compile kernel to get register usage and compute thread occupancy.
    kernel, num_programs = kernels.get(BLOCK_SIZE, (None, 0))
    if kernel is None:
        num_programs = core_num
        kernel = softmax_kernel
        kernels[BLOCK_SIZE] = (kernel, num_programs)

    num_programs = min(num_programs, n_rows)
    if os.path.exists(zero_file):
        deps = torch.load(zero_file, map_location='npu')
        print(f'Loaded cached data from {zero_file}')
    else:
        deps = torch.zeros(1024*num_programs, dtype=torch.int32, device=x.device)
        torch.save(deps.cpu(), zero_file)
        print(f'Generated and cached data to {zero_file}')
    deps = deps.to(device='npu')
    # deps = torch.zeros(1024*num_programs, dtype=torch.int32, device=x.device)
    print(f"num_programs {num_programs} BLOCK_SIZE {BLOCK_SIZE}")
    
    import numpy as np
    def save_tensor_csv(tensor, path="tensor.csv"):
        arr = tensor.detach().cpu().numpy()
        np.savetxt(path, arr, fmt="%.6f", delimiter=",")

    # save_tensor_csv(deps.reshape(num_programs, 1024), "depsin.csv")

    # Create a number of persistent programs.
    kernel[(num_programs, 1, 1)](
        deps,
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE,
        # multibuffer=True,
        # num_stages=2,
        # enable_auto_bind_sub_block=False,
        # inject_barrier_all=args.enable_dynamic_runtime,
        dep_window=2,
        enable_vf_fusion=False,
        # sync_solver=True,
        enable_dynamic_runtime=args.enable_dynamic_runtime,
    )
    return y


# %%
# Unit Test
# ---------

# %%
# We make sure that we test our kernel on a matrix with an irregular number of rows and columns.
# This will allow us to verify that our padding mechanism works.
device = torch.npu.current_device()
stream = torch.npu.current_stream(device).npu_stream
import os
core_num = triton.runtime.driver.active.utils.get_device_properties("npu")["num_vectorcore"]   # full-core program count (real value, do not change)
print(f"core_num = {core_num}")

# NUM_ROWS, NUM_COLS = (1823, 781)
NUM_ROWS, NUM_COLS = (5, 5)

cache_dir = './cache_data'
os.makedirs(cache_dir, exist_ok=True)
cache_file = os.path.join(cache_dir, f'softmax_{NUM_ROWS}_{NUM_COLS}.bin')
zero_file = os.path.join(cache_dir, f'zero_{NUM_ROWS}_{NUM_COLS}.bin')

if os.path.exists(cache_file):
    x = torch.load(cache_file, map_location='npu')
    print(f'Loaded cached data from {cache_file} \n{x}')
else:
    torch.manual_seed(0)
    x = torch.randn(NUM_ROWS, NUM_COLS, device='npu')
    torch.save(x.cpu(), cache_file)
    print(f'Generated and cached data to {cache_file}')
x = x.to(device='npu')
# print(f"input_x:\n{x}")

if ENABLE_PROFILE:
    prof.start()

y_triton = softmax(x, core_num)
if ENABLE_PROFILE:
    prof.step()

if args.enable_acc_test:
    y_torch = torch.softmax(x, axis=1)

if ENABLE_PROFILE:
    prof.step()

if args.enable_acc_test:
    print(f"y_triton:\n{y_triton}")
    print(f"y_torch:\n{y_torch}")
    print(f'The maximum difference between torch and triton is '
        f'{torch.max(torch.abs(y_triton-y_torch))}')

if ENABLE_PROFILE:
    prof.stop()
#assert torch.allclose(y_triton, y_torch), (y_triton, y_torch)