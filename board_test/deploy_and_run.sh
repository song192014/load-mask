#!/bin/bash
# =============================================================================
# softmax baseline 部署测试包 (跨机自包含)
# 用法:
#   把 board_softmax.py / board_softmax_33.py / 本脚本放同一目录, 然后:
#     bash deploy_and_run.sh
#   可选环境变量:
#     DEVICE=N    指定卡号 (默认不设, 运行时用默认卡; 跑前看 [0] 段 npu-smi 输出选空闲卡)
#     PY=python   指定解释器 (默认 python3; 若机器用 venv/conda, 先 activate 再跑)
# 产出:
#   result_bundle_<日期>.tar.gz  -- 传回这个文件即可
#
# !! 注意: 若目标机有卡池/租约管理 (如 npu-run), 请先按其规则取得卡权限再跑 !!
# =============================================================================
set +e
cd "$(dirname "$0")"
PY=${PY:-python3}
mkdir -p cache_data out32 out33

if [ -n "$DEVICE" ]; then
    export ASCEND_RT_VISIBLE_DEVICES=$DEVICE
    echo "using device: $DEVICE"
fi

echo "##### [0] 机器信息 #####"
date "+time: %F %T"
npu-smi info | head -30

echo ""
echo "##### [1] CANN 环境 #####"
for f in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann-*/set_env.sh /usr/local/Ascend/*/set_env.sh; do
    [ -f "$f" ] && { source "$f"; echo "sourced: $f"; break; }
done
command -v msprof >/dev/null 2>&1 || echo "**FATAL: msprof 不在 PATH, 先 source CANN 环境**"

echo ""
echo "##### [2] Python / triton 版本 #####"
command -v $PY
$PY -c "import torch, torch_npu; print('torch', torch.__version__, '| torch_npu', torch_npu.__version__)" || { echo "**FATAL: torch/torch_npu 不可用**"; exit 1; }
$PY -c "import triton; print('triton', triton.__version__)" || { echo "**FATAL: triton 不可用**"; exit 1; }
$PY -m pip show triton-ascend 2>/dev/null | head -3

echo ""
echo "##### [3] 设备属性全量打印 (核结构判别的关键) #####"
$PY - <<'EOF' 2>&1 | tee device_props.txt
import torch, torch_npu, triton
props = None
try:
    props = triton.runtime.driver.active.utils.get_device_properties("npu")
except Exception as e:
    print(f'(get_device_properties("npu") failed: {e})')
if props is None:
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(0)
    except Exception as e:
        print(f'(get_device_properties(0) failed: {e})')
if props is not None:
    for k in sorted(props):
        print(f"{k} = {props[k]}")
EOF

echo ""
echo "##### [4] msprof 上板 N=32 (主轮) #####"
export TRITON_ENABLE_VF_FUSION=False
export TRITON_CACHE_DIR=$PWD/triton_cache
msprof op --kernel-name=softmax_kernel --aic-metrics=PipeTimeline --warm-up=1 \
    --output=$PWD/out32 --application="$PY $PWD/board_softmax.py" 2>&1 | tee msprof_n32.log

echo ""
echo "##### [5] msprof 上板 N=33 (挤压判别轮) #####"
rm -f cache_data/zero_1823_781.bin
msprof op --kernel-name=softmax_kernel --aic-metrics=PipeTimeline --warm-up=1 \
    --output=$PWD/out33 --application="$PY $PWD/board_softmax_33.py" 2>&1 | tee msprof_n33.log

echo ""
echo "##### [5b] 可选: 同事原命令 GSS 对照轮 (目录里有他的脚本时自动跑) #####"
if [ -f dynamic-runtime-softmax-debug.py ] && [ -f dynamic_runtime_common.py ]; then
    mkdir -p out_gss
    msprof op --kernel-name=softmax_kernel --aic-metrics=PipeTimeline --warm-up=1 \
        --output=$PWD/out_gss --application="$PY $PWD/dynamic-runtime-softmax-debug.py --enable_dynamic_runtime false --enable_dynamic_alloc false --enable_scheduler_lib false --sync_solver true --dep_window 2" 2>&1 | tee msprof_gss.log
    for f in out_gss/OPPROF_*/OpBasicInfo.csv; do [ -f "$f" ] && { echo "--- $f"; cat "$f"; }; done
else
    echo "(当前目录无同事 debug 脚本, 跳过 GSS 对照轮)"
fi

echo ""
echo "##### [6] 汇总 #####"
for f in out32/OPPROF_*/OpBasicInfo.csv; do [ -f "$f" ] && { echo "--- $f"; cat "$f"; }; done
for f in out33/OPPROF_*/OpBasicInfo.csv; do [ -f "$f" ] && { echo "--- $f"; cat "$f"; }; done
for f in out_gss/OPPROF_*/OpBasicInfo.csv; do [ -f "$f" ] && { echo "--- $f"; cat "$f"; }; done

echo ""
echo "##### [7] 打包回传 #####"
BUNDLE=result_bundle_$(date +%m%d_%H%M).tar.gz
tar czf $BUNDLE device_props.txt msprof_n32.log msprof_n33.log msprof_gss.log \
    out32/OPPROF_*/OpBasicInfo.csv out33/OPPROF_*/OpBasicInfo.csv out_gss/OPPROF_*/OpBasicInfo.csv 2>/dev/null
ls -la $BUNDLE
echo ""
echo ">> 传回这个文件: $BUNDLE"
