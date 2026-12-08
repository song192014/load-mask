import argparse

parser = argparse.ArgumentParser(description='Softmax with dynamic runtime support')
parser.add_argument('--enable_dynamic_runtime', type=lambda x: x.lower() in ('true', '1', 'yes'), default=True,
                    help='Enable dynamic runtime for softmax kernel (default: True)')
parser.add_argument('--enable_scheduler_lib', type=lambda x: x.lower() in ('true', '1', 'yes'), default=True,
                    help='Enable scheduler v3.1 lib call path (default: True, '
                         'uses ta pass manual deps_buffer path when False)')
parser.add_argument('--sync_solver', type=lambda x: x.lower() in ('true', '1', 'yes'), default=True,
                    help='Enable GraphSyncSolver (static sync insertion). Default True for alloc-sched config.')
parser.add_argument('--enable_dynamic_alloc', type=lambda x: x.lower() in ('true', '1', 'yes'), default=True,
                    help='Enable dynamic allocator. Default True.')
parser.add_argument('--dep_window', type=int, default=2,
                    help='Dep window size (default: 2 for alloc-sched config; standalone scheduler uses 4)')
parser.add_argument('--scheduler_batch', type=int, default=1,
                    help='Batch dispatch: how many ready blocks next_batch_v3 returns per round. '
                         '1 = single dispatch (default, zero regression); >1 enables batch path')
parser.add_argument('--ignore_dynamic_rt_cross_case_sync', type=lambda x: x.lower() in ('true', '1', 'yes'), default=True,
                    help='Skip set/wait flag insertion between ops in different dynamic-runtime dispatch cases '
                         '(scheduler guarantees inter-case deps). Default True. '
                         'Set False to fall back to original GSS behavior (set/wait between all cases).')
parser.add_argument('--enable_acc_test', type=lambda x: x.lower() in ('true', '1', 'yes'), default=True,
                    help='Enable accuracy test(default: True)')
args = parser.parse_args()