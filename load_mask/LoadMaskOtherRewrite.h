/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

#ifndef DYNAMICRUNTIME_GENDAGANDSPLIT_LOADMASKOTHERREWRITE_H
#define DYNAMICRUNTIME_GENDAGANDSPLIT_LOADMASKOTHERREWRITE_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace triton {

// LoadMaskOtherRewritePass: recognize the MLIR pattern lowered from
//   tl.load(input, mask=mask, other=other)
// which is emitted by TritonToLinalg::LoadConverter as
//   %alloc = memref.alloc() : memref<NxT>
//   %validSize = ...                              // clamped valid prefix length
//   %fillFlag = arith.cmpi slt %validSize, %cN
//   scf.if %fillFlag { linalg.fill %other, %alloc } {hivm.unlikely_condition}
//   %srcSv = memref.subview %ptr[0][%validSize][1]   // valid source region
//   %dstSv = memref.subview %alloc[0][%validSize][1] // valid dest region
//   memref.copy %srcSv, %dstSv                       // copy ONLY valid region
//   %tensor = bufferization.to_tensor %alloc
// and rewrite it into the equivalent copy + tensor-space fill(padding) form
//   memref.copy %srcSv, %dstSv                       // 1. copy valid region first
//   %in = bufferization.to_tensor %alloc             // 2. alloc -> tensor (now holds valid)
//   %out = scf.if %fillFlag -> tensor<NxT> {         // 3. fill padding in TENSOR space
//     %tail = arith.subi %cN, %validSize
//     %slice = tensor.extract_slice %in[%validSize][%tail][1]
//     %filled = linalg.fill %other, %slice           // fill the slice tensor (no memref write)
//     %r = tensor.insert_slice %filled into %in[%validSize][%tail][1]
//     scf.yield %r
//   } {hivm.unlikely_condition} {
//     scf.yield %in
//   }
//   // %out replaces %tensor downstream
//
// The fill is done in tensor space (extract_slice -> linalg.fill -> insert_slice)
// rather than directly on a memref subview at a dynamic offset, because the VEC
// core requires 32B-aligned UB accesses for fixpipe; a dynamic-offset memref
// fill is unaligned (Ascend AI-core error 340). The tensor-space fill
// materializes through the bufferizer's copy/materialize path, which handles
// dynamic regions like the existing masked store does.
//
// Scope:
//   - Only the mask+other variant (not the block-pointer boundary_check+padding
//     variant, whose dst subview may use shifted offsets).
//   - Only single-rectangular padding: exactly one dim has a dynamic prefix
//     size with static offset 0 (tail mask). Head/middle masks (non-zero
//     offset) and L-shaped padding (more than one padding dim) are skipped.
class LoadMaskOtherRewritePass
    : public PassWrapper<LoadMaskOtherRewritePass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LoadMaskOtherRewritePass)

    void runOnOperation() override;

    static constexpr ::llvm::StringRef getArgumentName() {
        return "load-mask-other-rewrite";
    }
    ::llvm::StringRef getArgument() const override {
        return "load-mask-other-rewrite";
    }
    ::llvm::StringRef getDescription() const override {
        return "Rewrite masked-load fill+copy into copy+fill(padding-only)";
    }
    ::llvm::StringRef getName() const override {
        return "LoadMaskOtherRewritePass";
    }
};

// 工厂函数
std::unique_ptr<OperationPass<ModuleOp>> createLoadMaskOtherRewritePass();

} // namespace triton
} // namespace mlir

#endif // DYNAMICRUNTIME_GENDAGANDSPLIT_LOADMASKOTHERREWRITE_H
