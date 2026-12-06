# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Emit the LoopModel prologue, steady body, and drain stages."""

from rocisa.code import Module

from ...Lowering.gir.nodes import (
    BlockRoleKind, block_for_role, blocks_for_role, prefetch_guard)
from ...Lowering.gir_to_rocisa import GirToRocisa

from .Program import loopModelGirProgram


def _girEmitter(writer, kernel, tPA, tPB, prog):
  """The ONE emitter for this program, as its docstring says it is built to be.

  Construction settles the frame contract, the act plan and the leaf contexts -- all facts of
  the finalized program, so a per-stage rebuild re-derives them for every stage.
  """
  cache = getattr(writer, "_loopModelEmitterCache", None)
  if not (cache and cache[0] is prog and cache[1] == prog.version
          and cache[2] is tPA and cache[3] is tPB):
    cache = (prog, prog.version, tPA, tPB, GirToRocisa(writer, kernel, tPA, tPB, prog))
    writer._loopModelEmitterCache = cache
  return cache[4]


def girEmitStage(writer, kernel, tPA, tPB, phase, *, internalPointerSwap=False, kinds=None):
  """Emit one GIR stage from the cached program."""
  prog = loopModelGirProgram(writer, kernel)
  return _girEmitter(writer, kernel, tPA, tPB, prog).emit_block(
      prog, phase, internalPointerSwap=internalPointerSwap, kinds=kinds)


def loopModelSteadyBlocks(writer, kernel) -> list:
  """GIR's steady chain for this kernel, in program order."""
  return [
      block.label
      for block in blocks_for_role(
          loopModelGirProgram(writer, kernel),
          BlockRoleKind.STEADY_COPY,
      )
  ]


def _rolePhase(writer, kernel, kind, index=0) -> str:
  """Resolve one scaffold stage from GIR's structural role."""
  return block_for_role(
      loopModelGirProgram(writer, kernel),
      kind,
      index,
  ).label


def _roleCount(writer, kernel, kind) -> int:
  """Number encoded by the unique structural role."""
  return int(block_for_role(
      loopModelGirProgram(writer, kernel),
      kind,
  ).block_role.count)


def loopModelSteadyPhase(writer, kernel, loopCopy) -> str:
  """The chain block this unrolled copy emits.

  ONE block serves every scaffold copy: the copies then differ only in scaffold-owned state,
  which is what ExpandPointerSwap's pair has always done.  A longer chain is GIR's own unroll --
  the copies hold different buffers -- so there the copy index selects the block.
  """
  chain = loopModelSteadyBlocks(writer, kernel)
  if len(chain) <= 1:
    if not chain:
      raise RuntimeError("UseLoopModel: GIR has no STEADY_COPY block")
    return chain[0]
  if not 0 <= int(loopCopy) < len(chain):
    raise RuntimeError(
        "UseLoopModel: unrolled loop copy %s has no GIR steady block -- the chain is %r.  The "
        "scaffold copy count must match LoopIR's derived steady ring period."
        % (loopCopy, chain))
  return chain[int(loopCopy)]


def _prologueGuardLadder(writer, kernel, tensorParametersA, tensorParametersB, module):
  """The single-trip skipPGR ladder; it brackets the COPIES, so it follows them to their site."""
  guard = prefetch_guard(loopModelGirProgram(writer, kernel))
  if not guard:
    return
  module.add(writer.openPrefetchGlobalRead2orMore(
      kernel, tensorParametersA, tensorParametersB, guard["gen"]))
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB, guard["block"]))
  for idxPgr in range(
      0, _roleCount(writer, kernel, BlockRoleKind.PROLOGUE) + 1):
    module.add(writer.closePrefetchGlobalRead2orMore(
        kernel, tensorParametersA, tensorParametersB, idxPgr))
    if idxPgr == 1 and guard.get("skip"):
      module.add(girEmitStage(
          writer, kernel, tensorParametersA, tensorParametersB, guard["skip"]))
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB, guard["join"]))


def loopModelPrologue(writer, kernel, tensorParametersA, tensorParametersB, module, pack, packPre):
  """Emit the role-selected prologue at its single scaffold site."""
  # Keep empty pack modules for the steady loop; the drain no longer consumes
  # localReadDo's offset state.
  for plrIdx in range(0, writer.states.numItersPLR):
    packPre[plrIdx] = Module()
    pack[plrIdx] = Module()
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB,
      _rolePhase(writer, kernel, BlockRoleKind.PROLOGUE)))
  _prologueGuardLadder(writer, kernel, tensorParametersA, tensorParametersB, module)
  writer.states.SubTileIdx = (writer.states.SubTileIdx + 1) % kernel["numSubTiles"]


def loopModelSteadyIter(writer, kernel, tensorParametersA, tensorParametersB, module,
                        LoopModelScaffold, u, waitLWCode, syncCode, loopCopy=0):
  """One steady substep.

  The walker unrolls the whole inner loop, so the order-independent scaffold accumulates across
  u and is emitted once, after the unroll, at the last substep.  `loopCopy` selects this copy's
  block in GIR's steady chain: with one copy that is the only block, and nothing changes.
  """
  LoopModelScaffold.add(waitLWCode)
  LoopModelScaffold.add(syncCode)
  _perLW = writer.codes.perIterLocalWrite[u][1] if u < len(writer.codes.perIterLocalWrite) else None
  if _perLW is not None and _perLW.count():
    LoopModelScaffold.add(_perLW)
  if u == kernel["LoopIters"] - 1:
    # Copies, swaps, and GR increments are GIR leaves, just like reads and
    # WMMA operations.
    module.add(girEmitStage(
        writer, kernel, tensorParametersA, tensorParametersB,
        loopModelSteadyPhase(writer, kernel, loopCopy),
        internalPointerSwap=kernel["ExpandPointerSwap"]))
    module.add(LoopModelScaffold)


def loopModelDrainIter(writer, kernel, tensorParametersA, tensorParametersB, module,
                       LoopModelDrainScaffold, u, waitLWCode, syncCode, remainPgr):
  """Emit one drain substep."""
  drains = blocks_for_role(
      loopModelGirProgram(writer, kernel), BlockRoleKind.DRAIN)
  _lmDrainStep = len(drains) - 1 - int(remainPgr)
  if not 0 <= _lmDrainStep < len(drains):
    raise RuntimeError(
        "UseLoopModel: drain scaffold step %s has no GIR DRAIN role "
        "(remainPgr=%s, drains=%d)"
        % (_lmDrainStep, remainPgr, len(drains)))
  LoopModelDrainScaffold.add(waitLWCode)
  LoopModelDrainScaffold.add(syncCode)
  # The drain block already carries the copies issued by the peel.
  _perLW = writer.codes.perIterLocalWrite[u][1] \
      if (writer.codes.perIterLocalWrite and u < len(writer.codes.perIterLocalWrite)) else None
  if _perLW is not None and _perLW.count():
    LoopModelDrainScaffold.add(_perLW)
  if u == kernel["LoopIters"] - 1:
    # GIR places the swap and global-read increment for the drain.
    module.add(girEmitStage(
        writer, kernel, tensorParametersA, tensorParametersB,
        _rolePhase(writer, kernel, BlockRoleKind.DRAIN, _lmDrainStep),
        internalPointerSwap=False))
    module.add(LoopModelDrainScaffold)
