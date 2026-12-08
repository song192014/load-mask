/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "DynamicRuntime/GenDAGAndSplit/LoadMaskOtherRewrite.h"
#include "DynamicRuntime/Common/DebugUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"

using namespace mlir;
using namespace triton;

namespace {

// Hivm unlikely-condition marker stamped by TritonToLinalg::LoadConverter on the
// scf.if that guards the whole-buffer fill for a masked load.
static constexpr const char *kHivmUnlikelyCondition = "hivm.unlikely_condition";
static constexpr const char *kCoreTypeAttr = "dynamic_rt.core_type";
static constexpr const char *kBlockIdAttr = "dynamic_rt.block_id";

// Captured fill+copy pattern anchored at a memref::CopyOp.
struct FillCopyPattern {
    memref::CopyOp copyOp;
    memref::SubViewOp dstSubview;               // dst of copy (cast peeled), source == alloc
    memref::AllocOp allocOp;                    // whole-buffer alloc filled by the scf.if
    scf::IfOp ifOp;                             // unlikely if guarding the whole-buffer fill
    linalg::FillOp fillOp;                      // fill inside if, outs == alloc (whole buffer)
    bufferization::ToTensorOp toTensorOp;       // alloc -> tensor, result used downstream
    unsigned padDim;                            // dim along which the tail padding lives
    Value validSize;                            // dynamic prefix size on padDim
};

// Peel a transparent memref::CastOp (memref.cast has a single operand) to reach
// the underlying value. The mask+other lowering may wrap the dst subview in a
// memref::CastOp before handing it to memref::CopyOp.
static Value peelCast(Value v) {
    if (auto castOp = v.getDefiningOp<memref::CastOp>())
        return castOp->getOperand(0);
    return v;
}

// Verify that `sv` is a tail-prefix subview of `allocOp`:
//   - its source is allocOp
//   - allocOp has a static shape
//   - every offset is constant 0
//   - every size is constant == full, except exactly one dim (padDim) whose
//     size is a dynamic Value (the runtime valid prefix length)
// Returns true and fills padDim/validSize on success.
static bool matchTailPrefixSubview(memref::SubViewOp sv, memref::AllocOp allocOp,
                                   unsigned &padDim, Value &validSize) {
    // memref.subview operand(0) is the source memref.
    if (sv->getOperand(0).getDefiningOp() != allocOp.getOperation())
        return false;

    auto fullType = dyn_cast<MemRefType>(allocOp.getType());
    if (!fullType || !fullType.hasStaticShape())
        return false;

    unsigned rank = fullType.getRank();
    auto offsets = sv.getMixedOffsets();
    auto sizes = sv.getMixedSizes();
    if (offsets.size() != rank || sizes.size() != rank)
        return false;

    padDim = (unsigned)-1;
    validSize = nullptr;
    for (unsigned d = 0; d < rank; ++d) {
        int64_t fullDim = fullType.getDimSize(d);

        auto offC = getConstantIntValue(offsets[d]);
        if (!offC || *offC != 0)
            return false; // non-zero offset -> head/middle mask, skip

        auto sizeC = getConstantIntValue(sizes[d]);
        if (sizeC && *sizeC == fullDim)
            continue; // dim fully covered, no padding here

        // This dim has padding (size != full).
        if (padDim != (unsigned)-1)
            return false; // more than one padding dim -> L-shape, skip

        padDim = d;
        if (sizeC)
            return false; // static padding size (rare) not handled, skip
        if (auto v = sizes[d].dyn_cast<Value>())
            validSize = v;
        else
            return false;
    }

    if (padDim == (unsigned)-1 || !validSize)
        return false; // no padding dim at all -> degenerate, skip
    return true;
}

// Locate the scf::IfOp (carrying hivm.unlikely_condition) whose then-region
// contains a linalg::FillOp that writes `allocResult` as its whole-buffer outs.
// FillOp operands are [ins(value), outs(dest)]; dest is operand(1).
static bool findUnlikelyFillIf(Value allocResult, scf::IfOp &ifOut,
                               linalg::FillOp &fillOut) {
    for (Operation *user : allocResult.getUsers()) {
        auto fill = dyn_cast<linalg::FillOp>(user);
        if (!fill)
            continue;
        if (fill->getNumOperands() < 2 || fill->getOperand(1) != allocResult)
            continue; // alloc not used as the fill dest

        auto parentIf = fill->getParentOfType<scf::IfOp>();
        if (!parentIf || !parentIf->hasAttr(kHivmUnlikelyCondition))
            continue;
        if (fill->getParentRegion() != &parentIf.getThenRegion())
            continue; // fill must sit in the then-region
        if (parentIf.getNumResults() != 0)
            continue; // the if writes in place (no results), as emitted by the converter

        ifOut = parentIf;
        fillOut = fill;
        return true;
    }
    return false;
}

// Locate the bufferization::ToTensorOp that materializes `allocResult` into the
// tensor used downstream. Returns null if there is not exactly one such op in
// `block` (ambiguous patterns are skipped).
static bufferization::ToTensorOp findToTensor(Value allocResult, Block *block) {
    bufferization::ToTensorOp found = nullptr;
    for (Operation *user : allocResult.getUsers()) {
        auto toTensor = dyn_cast<bufferization::ToTensorOp>(user);
        if (!toTensor || toTensor->getBlock() != block)
            continue;
        if (found)
            return nullptr; // more than one to_tensor of this alloc -> ambiguous
        found = toTensor;
    }
    return found;
}

// Apply the copy + tensor-space fill(padding) rewrite:
//   1. reuse/keep the copy (valid region copied first) and the to_tensor
//   2. create a result-yielding scf.if after the to_tensor; preserve the
//      unlikely-condition marker
//   3. then-branch: extract the padding slice, linalg.fill it (tensor space),
//      insert back, yield
//   4. else-branch: yield the tensor unchanged
//   5. the if result replaces the original to_tensor result downstream
//   6. erase the original in-place fill-if
static void rewritePattern(FillCopyPattern &p) {
    Location loc = p.copyOp.getLoc();
    auto fullMemRefType = cast<MemRefType>(p.allocOp.getType());
    unsigned rank = fullMemRefType.getRank();
    int64_t fullPadDim = fullMemRefType.getDimSize(p.padDim);

    Value allocTensor = p.toTensorOp->getResult(0); // tensor<NxT> view of alloc
    Type tensorType = allocTensor.getType();        // tensor<NxT>
    Value flag = p.ifOp.getCondition();
    Value other = p.fillOp->getOperand(0);          // fill value (scalar ins)

    OpBuilder builder(p.copyOp.getContext());
    builder.setInsertionPointAfter(p.toTensorOp);

    // Full-size constant on the pad dim. Prefer the flag's RHS when the flag is
    // a direct `cmpi slt valid, cN` (the common lowering), else materialize one.
    Value fullConst;
    if (auto cmp = flag.getDefiningOp<arith::CmpIOp>())
        fullConst = cmp.getRhs();
    else
        fullConst = builder.create<arith::ConstantOp>(loc,
            builder.getIndexAttr(fullPadDim));

    // Result-yielding scf.if (empty then/else blocks); carry over the
    // unlikely-condition marker. scf ops carry no core_type (OpClassifier skips
    // the scf dialect), so only the marker is transferred.
    auto newIf = builder.create<scf::IfOp>(loc, TypeRange{tensorType}, flag,
                                           /*withElseRegion=*/true, true);
    newIf->setAttrs(p.ifOp->getAttrs());

    // ---- then-branch: fill the padding slice in tensor space ----
    Block *thenBlock = &newIf.getThenRegion().front();
    builder.setInsertionPointToStart(thenBlock);

    Value tailSz = builder.create<arith::SubIOp>(loc, fullConst, p.validSize);

    // Padding region: offset = validSize on padDim (0 elsewhere); size =
    // tailSz on padDim (full elsewhere); unit strides (contiguous alloc).
    SmallVector<OpFoldResult> padOffsets(rank, builder.getIndexAttr(0));
    SmallVector<OpFoldResult> padSizes;
    SmallVector<OpFoldResult> padStrides(rank, builder.getIndexAttr(1));
    for (unsigned d = 0; d < rank; ++d) {
        if (d == p.padDim)
            padSizes.push_back(tailSz);
        else
            padSizes.push_back(builder.getIndexAttr(fullMemRefType.getDimSize(d)));
    }
    padOffsets[p.padDim] = p.validSize;

    // Type sliceType = tensor::ExtractSliceOp::inferResultType(
    //     cast<RankedTensorType>(tensorType), padOffsets, padSizes, padStrides);
    // auto extractOp = builder.create<tensor::ExtractSliceOp>(loc, sliceType,
    //     allocTensor, padOffsets, padSizes, padStrides);
    auto extractOp = builder.create<tensor::ExtractSliceOp>(loc, allocTensor,
        padOffsets, padSizes, padStrides);
    auto newFillOp = builder.create<linalg::FillOp>(loc, ValueRange{other},
        ValueRange{extractOp->getResult(0)});
    auto insertOp = builder.create<tensor::InsertSliceOp>(loc,
        newFillOp->getResult(0), allocTensor, padOffsets, padSizes, padStrides);
    builder.create<scf::YieldOp>(loc, ValueRange{insertOp->getResult(0)});

    // ---- else-branch: no padding, yield the tensor unchanged ----
    Block *elseBlock = &newIf.getElseRegion().front();
    builder.setInsertionPointToStart(elseBlock);
    builder.create<scf::YieldOp>(loc, ValueRange{allocTensor});

    // Preserve C/V classification. The new fill replaces the original fill, and
    // the extract/insert scaffold operate on the same load buffer, so they
    // inherit the original fill's core_type. (SeparateCVScope errors on
    // non-region ops missing core_type, and it descends into scf.if regions.)
    if (Attribute coreType = p.fillOp->getAttr(kCoreTypeAttr)) {
        newFillOp->setAttr(kCoreTypeAttr, coreType);
        extractOp->setAttr(kCoreTypeAttr, coreType);
        insertOp->setAttr(kCoreTypeAttr, coreType);
    }

    // The new if result replaces the original to_tensor result for all
    // downstream users; uses INSIDE the new if (extract/insert/else-yield) must
    // keep referring to the original tensor.
    Value newResult = newIf->getResult(0);
    SmallVector<OpOperand *> outsideUses;
    for (OpOperand &use : allocTensor.getUses())
        if (!newIf->isAncestor(use.getOwner()))
            outsideUses.push_back(&use);
    for (OpOperand *use : outsideUses)
        use->set(newResult);

    // Drop the original in-place fill-if (no results, nothing depends on it).
    p.ifOp->erase();
    // auto next = newIf->getNextNode();
    // if (next) {
    //     newIf->setAttr(kBlockIdAttr, next->getAttr(kBlockIdAttr));
    //     extractOp->setAttr(kBlockIdAttr, next->getAttr(kBlockIdAttr));
    // }    

    debug() << "[load-mask-other-rewrite] rewrote fill+copy -> "
            << "copy+tensor-fill(padding) at " << loc << "\n";
}

} // anonymous namespace

// ============================================================================
// Pass 主流程
// ============================================================================

void LoadMaskOtherRewritePass::runOnOperation() {
    ModuleOp module = getOperation();
    SmallVector<FillCopyPattern> candidates;

    debug() << "== LoadMaskOtherRewrite Pass Start ==\n";

    module.walk([&](memref::CopyOp copyOp) {
        FillCopyPattern p;
        p.copyOp = copyOp;

        // memref.copy %src, %dst : operand(1) is the dest.
        Value dst = peelCast(copyOp->getOperand(1));
        auto dstSv = dst.getDefiningOp<memref::SubViewOp>();
        if (!dstSv)
            return;
        p.dstSubview = dstSv;

        auto allocOp = dstSv->getOperand(0).getDefiningOp<memref::AllocOp>();
        if (!allocOp)
            return;
        p.allocOp = allocOp;

        unsigned padDim;
        Value validSize;
        if (!matchTailPrefixSubview(dstSv, allocOp, padDim, validSize))
            return;
        p.padDim = padDim;
        p.validSize = validSize;

        if (!findUnlikelyFillIf(allocOp->getResult(0), p.ifOp, p.fillOp))
            return;

        p.toTensorOp = findToTensor(allocOp->getResult(0), copyOp->getBlock());
        if (!p.toTensorOp)
            return;

        // All pattern ops must be siblings in one block, in canonical order:
        // fill-if < copy < to_tensor.
        Block *block = copyOp->getBlock();
        if (p.ifOp->getBlock() != block || allocOp->getBlock() != block ||
            p.toTensorOp->getBlock() != block)
            return;
        if (!p.ifOp->isBeforeInBlock(copyOp))
            return;
        if (!copyOp->isBeforeInBlock(p.toTensorOp))
            return;

        candidates.push_back(p);
    });

    debug() << "== LoadMaskOtherRewrite: " << candidates.size()
            << " fill+copy patterns to rewrite ==\n";
    for (auto &p : candidates)
        rewritePattern(p);
}

// 工厂函数
std::unique_ptr<OperationPass<ModuleOp>> triton::createLoadMaskOtherRewritePass() {
    return std::make_unique<LoadMaskOtherRewritePass>();
}
