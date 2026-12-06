# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LoopIR-projected edge semantics and derived per-Gen edge transfers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, MutableMapping, Optional


@dataclass(frozen=True)
class Absolute:
    """Phase bind: absolute generation expression / constant."""

    expr: Any


@dataclass(frozen=True)
class Relative:
    """Phase bind: loop-carried advance along an axis (e.g. ``_steady_copy``)."""

    axis: Any
    delta: int = 1


@dataclass(frozen=True)
class Identity:
    """Phase bind: no transfer on this gen for this edge."""


@dataclass
class EdgeSemantics:
    """LoopIR projection carried on a CFG edge before :func:`derive_edge_attrs`.

    ``phase_bind`` is **per-Gen** (or per operand key) so decoupled PGRA/B need
    not stay in lockstep on the same structural edge.
    """

    pred: Any = None
    carried_axes: tuple = ()
    phase_bind: MutableMapping = field(default_factory=dict)
    latch: bool = False
    exit: bool = False


@dataclass(frozen=True)
class Assign:
    value: Any


@dataclass(frozen=True)
class Advance:
    delta: int = 1


@dataclass
class EdgeAttr:
    """Derived per-Gen transfers on one CFG edge: Gen → Assign|Advance|Identity."""

    transfers: Mapping = field(default_factory=dict)

    def get(self, gen, default=None):
        return self.transfers.get(gen, default)


def allocate_gens(program, profile) -> dict:
    """Allocate one Gen per (operand, region) with a shared ring from profile.

    Pattern-independent; A and B may differ in ``ring`` (decoupled PGR / LDSBuffer).
    """
    gens = {}
    next_id = 0
    operands = getattr(program, "operands", ()) or ()
    metadata = (
        profile.as_meta()
        if profile is not None and hasattr(profile, "as_meta")
        else {}
    )
    region_counts = metadata.get("operand_regions", {}) or {}
    for op in operands:
        name = getattr(op, "name", op)
        if getattr(op, "is_output", False):
            continue
        ring = 0
        if profile is not None and hasattr(profile, "shared_ring"):
            try:
                ring = int(profile.shared_ring(name) or 0)
            except Exception:
                ring = 0
        elif profile is not None and hasattr(profile, "depths"):
            shared = getattr(profile.depths, "shared", None)
            if callable(shared):
                try:
                    val = shared(name)
                    if val is not None:
                        ring = int(val)
                except Exception:
                    pass
        if ring <= 0:
            continue
        regions = max(1, int(region_counts.get(name, 1)))
        for region in range(regions):
            from .nodes import Gen

            gens[(name, region)] = Gen(id=next_id, ring=ring)
            next_id += 1
    return gens


def derive_edge_attrs(edge_semantics: Mapping, gens: Mapping) -> dict:
    """Pure: EdgeSemantics × gens → EdgeAttr per edge key."""
    out = {}
    for edge, sem in edge_semantics.items():
        transfers = {}
        binds = getattr(sem, "phase_bind", {}) or {}
        for key, gen in gens.items():
            bind = binds.get(gen, binds.get(key))
            if bind is None or isinstance(bind, Identity):
                transfers[gen] = Identity()
            elif isinstance(bind, Absolute):
                transfers[gen] = Assign(bind.expr)
            elif isinstance(bind, Relative):
                transfers[gen] = Advance(int(bind.delta))
            else:
                transfers[gen] = Identity()
        out[edge] = EdgeAttr(transfers=transfers)
    return out


def rederive_edge_state(prog, edge_semantics: Optional[Mapping] = None):
    """Rebuild complete per-edge transfers and explicit join phis.

    A CFG editor must state semantics for every new edge before calling this
    function. Missing or stale keys are a structural error, never an identity
    default.
    """
    from .analysis import AnalysisManager
    from .analyses.cfg import predecessors
    from .analyses.frame_map import FrameMap
    from .nodes import GenPhi, terminator_targets

    gens = getattr(prog, "gens", None) or {}
    if not isinstance(gens, dict):
        gens = {}
    semantics = edge_semantics
    if semantics is None:
        semantics = getattr(prog, "edge_semantics", None) or {}
    semantics = dict(semantics)
    actual = {
        (source, target)
        for source, block in prog.blocks.items()
        for target in terminator_targets(block.term)
    }
    missing = actual - set(semantics)
    stale = set(semantics) - actual
    if missing or stale:
        raise RuntimeError(
            "rederive_edge_state: EdgeSemantics/CFG mismatch "
            f"(missing={sorted(missing)}, stale={sorted(stale)})"
        )
    prog.edge_semantics = semantics
    attrs = derive_edge_attrs(semantics, gens)
    prog.edge_attrs = attrs

    preds = predecessors(prog)
    latch_headers = {
        target
        for (_source, target), meaning in semantics.items()
        if meaning.latch
    }
    for label, block in prog.blocks.items():
        incoming_labels = tuple(preds.get(label, ()))
        if len(incoming_labels) < 2 and label not in latch_headers:
            block.phis = []
            continue
        phis = []
        for gen in gens.values():
            incoming = []
            for source in incoming_labels:
                transfer = attrs[(source, label)].get(gen)
                incoming.append((
                    source,
                    transfer.value if isinstance(transfer, Assign) else None,
                ))
            phis.append(GenPhi(gen=gen, incomings=tuple(incoming)))
        block.phis = phis

    # Force the canonical transfer graph through the same fixpoint the
    # contract/analyses consume; this catches non-affine or incomplete edges
    # at the mutation boundary.
    AnalysisManager().get(FrameMap(), prog)
    prog.bump()
    return attrs
