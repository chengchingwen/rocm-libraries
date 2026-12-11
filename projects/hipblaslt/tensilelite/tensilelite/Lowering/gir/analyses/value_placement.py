# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
ValuePlacement -- where the defs of a single-register resource go.

A def is a STATIC marker: one program point in one block, executed by every path through that
point.  So the question is not "what value does this block hold" -- a block entered several ways
holds several -- but "which boundary can carry this move without putting a second marker on some
path".  The solver states the move each EDGE owes, then covers those edges with the fewest
boundaries that each carry one move and no path two; an edge no boundary can carry is reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from ..nodes import BLOCK_ENTRY, BLOCK_EXIT


BOTTOM = "bottom"      # nothing reaches / demands here yet
TOP    = "top"         # a genuine conflict -- reported, never silently resolved


def meet(a, b):
    """Lattice meet: BOTTOM is the identity, equal values agree, disagreement is TOP."""
    if a is BOTTOM:
        return b
    if b is BOTTOM:
        return a
    if a is TOP or b is TOP:
        return TOP
    return a if a == b else TOP


@dataclass(frozen=True)
class RequiredValue:
    """One required value at a program point, in that block's own frame."""
    block: str
    node:  object
    value: int


@dataclass(frozen=True)
class Placement:
    """A def that must happen, and the window it may occupy inside ONE block.

    `after`/`before` are opaque anchors (a body node, or BLOCK_ENTRY / BLOCK_EXIT).  Choosing the
    point inside the window is POLICY and belongs to PlacementPass, not here.
    """
    block:      str
    after:      object
    before:     object
    from_value: int
    to_value:   int
    at_exit:    bool = False       # True: sits at the block's EXIT, so it is on EVERY edge leaving
                                   # that block (one register, branch comes after).  False: an
                                   # in-block window between two accesses.


class ValuePlacementSolver:
    """Solve def placement for one register.

    `accesses`   -- {node: [RequiredValue]} in program order.
    `preds`/`succs` -- the graph to solve over, ALREADY filtered (back edges included, unmodeled
                   paths excluded).  Back edges must appear in both, or the loop-carried def is
                   lost.
    `block_of`   -- node -> the BLOCK that emits it, when a caller expands one block into several
                   nodes (one per frame it runs under).  A marker is static, so it is on every
                   node of its block at once, and the cover groups by block for exactly that
                   reason.  Identity by default, which is one node per block.
    """

    def __init__(self, accesses, preds, succs, edge_delta, entry, entry_value, modulus=None,
                 block_of=None):
        self._acc = accesses
        self._preds = preds
        self._succs = succs
        self._delta = edge_delta
        self._entry = entry
        self._entry_value = entry_value
        self._mod = modulus
        self._block_of = block_of or (lambda node: node)
        self._nodes_of = {}
        for node in sorted(accesses, key=repr):
            self._nodes_of.setdefault(self._block_of(node), []).append(node)

    # ------------------------------------------------------------------ domain
    def _norm(self, v):
        if v is BOTTOM or v is TOP or self._mod is None:
            return v
        return v % self._mod

    def _fwd(self, v, p, b):
        """Re-express a value crossing p->b in b's frame."""
        return v if (v is BOTTOM or v is TOP) else self._norm(v - self._delta(p, b))

    def _bwd(self, v, b, s):
        """Re-express a successor's demand back into b's frame."""
        return v if (v is BOTTOM or v is TOP) else self._norm(v + self._delta(b, s))

    @staticmethod
    def _live(value):
        return value is not BOTTOM and value is not TOP

    # ------------------------------------------------------------------ fixpoints
    def antic(self):
        """antic_in[b] -- the value demanded ENTERING b.  Independent of placement: a block's own
        first access fixes it, and an accessless block inherits the meet of its successors."""
        inn = {b: BOTTOM for b in self._acc}
        for b, acc in self._acc.items():
            if acc:
                inn[b] = self._norm(acc[0].value)
        changed = True
        while changed:
            changed = False
            for b in self._acc:
                if self._acc[b]:
                    continue
                cur = BOTTOM
                for s in self._succs.get(b, ()):
                    cur = meet(cur, self._bwd(inn[s], b, s))
                if cur != inn[b]:
                    inn[b] = cur
                    changed = True
        return inn

    def reaching(self, antic):
        """reach[b] -- the values that arrive at b, as a SET, one per reaching predecessor.

        A SET, because a block entered several ways arrives at several: collapsing them to one
        scalar is what turns an edge that owes a move into a block that cannot hold a value.
        """
        reach = {b: set() for b in self._acc}
        hold = self.holds(reach, antic)
        for _ in range(len(self._acc) + 2):
            reach = {b: set() for b in self._acc}
            if self._entry in reach:
                reach[self._entry].add(self._norm(self._entry_value))
            for p in self._acc:
                if not self._live(hold[p]):
                    continue
                for s in self._succs.get(p, ()):
                    if s in reach:
                        reach[s].add(self._fwd(hold[p], p, s))
            nxt = self.holds(reach, antic)
            if nxt == hold:
                break
            hold = nxt
        return reach, hold

    def holds(self, reach, antic):
        """hold[b] -- the value the register holds at b's EXIT.

        A block with accesses ends on its last one.  One without neither consumes nor produces, so
        it holds what passes through: the demand its successors share when they share one (which
        hoists the def to the earliest point the old value is still live), else the single value
        that reaches it, else nothing -- an unreached block supplies no value and constrains no
        boundary.
        """
        out = {}
        for b in self._acc:
            if self._acc[b]:
                out[b] = self._norm(self._acc[b][-1].value)
                continue
            arrivals = reach.get(b, set())
            if not arrivals:
                out[b] = BOTTOM
            elif self._live(antic[b]):
                out[b] = antic[b]
            elif len(arrivals) == 1:
                out[b] = next(iter(arrivals))
            else:
                out[b] = TOP
        return out

    # ------------------------------------------------------------------ the edge each move is on
    def _edge_moves(self, hold, antic):
        """{(src, dst): step} for every edge whose two ends disagree.

        An edge whose source holds nothing carries no value, so it owes no move and blocks no
        boundary; one whose target demands nothing is already satisfied by anything.
        """
        moves, vacuous = {}, set()
        for u in sorted(self._acc):
            for v in self._succs.get(u, ()):
                if v not in self._acc or not self._live(hold[u]):
                    vacuous.add((u, v))
                    continue
                want = antic[v]
                if not self._live(want):
                    vacuous.add((u, v))
                    continue
                step = self._norm(want - self._fwd(hold[u], u, v))
                if step:
                    moves[(u, v)] = step
        return moves, vacuous

    @staticmethod
    def _carries(edges, moves, vacuous, covered):
        """The one step this boundary may carry, or None when it may carry nothing.

        A boundary is ON every edge of its group at once.  So it can carry a step only if every
        live edge of the group owes that same step, and none of them already carries a marker --
        either would leave some path with two markers, or one it must not have at all.
        """
        live = [edge for edge in edges if edge not in vacuous]
        if not live or any(edge in covered for edge in live):
            return None
        steps = {moves.get(edge, 0) for edge in live}
        if len(steps) != 1:
            return None
        step = steps.pop()
        return step or None

    def _cover(self, moves, vacuous, hold, antic, on_conflict):
        """Fewest boundaries carrying every move, by repeatedly taking the one that carries most.

        Taking the widest admissible boundary each round is what makes the marker count minimal
        here: the groups are a block's whole out-edge or in-edge set, so two admissible boundaries
        either cover disjoint edges or one contains the other.
        """
        out, covered = [], set()
        while True:
            best = None
            for block, nodes in sorted(self._nodes_of.items(), key=repr):
                head = nodes[0]                   # the frame the from/to values are named in
                # A block's EXIT, on every edge leaving any frame of it.
                edges = [(u, v) for u in nodes for v in self._succs.get(u, ())]
                step = self._carries(edges, moves, vacuous, covered)
                take = [e for e in edges if e in moves]
                if step is not None and take and (best is None or len(take) > len(best[0])):
                    last = self._acc[head][-1].node if self._acc.get(head) else BLOCK_ENTRY
                    best = (take, Placement(block, last, BLOCK_EXIT, hold[head],
                                            self._norm(hold[head] + step), at_exit=True))
            for block, nodes in sorted(self._nodes_of.items(), key=repr):
                head = nodes[0]
                # A block's ENTRY, on every edge arriving at any frame of it.
                edges = [(u, v) for v in nodes for u in self._preds.get(v, ())]
                step = self._carries(edges, moves, vacuous, covered)
                take = [e for e in edges if e in moves]
                if step is not None and take and (best is None or len(take) > len(best[0])):
                    first = self._acc[head][0].node if self._acc.get(head) else BLOCK_EXIT
                    best = (take, Placement(block, BLOCK_ENTRY, first,
                                            self._norm(antic[head] - step), antic[head]))
            if best is None:
                break
            covered.update(best[0])
            out.append(best[1])
        for (u, v), step in sorted(moves.items()):
            if (u, v) in covered:
                continue
            src, dst = self._block_of(u), self._block_of(v)
            kind = "join" if len(self._preds.get(v, ())) > 1 else "edge"
            on_conflict(kind, (dst if kind == "join" else src, src if kind == "join" else dst,
                               self._fwd(hold[u], u, v), antic[v]))
        return out

    # ------------------------------------------------------------------ placement
    def solve(self, on_conflict):
        """[Placement], deterministically ordered.  `on_conflict(kind, detail)` reports a move no
        static boundary can carry; it is expected to raise.

        Two def kinds fall out, and they are disjoint by construction:
          intra-block -- between consecutive accesses in b whose requirements differ;
          boundary    -- a block's ENTRY or EXIT, carrying the move every edge of that side owes.
        """
        antic = self.antic()
        _reach, hold = self.reaching(antic)
        out = []

        # ONE representative node per block: the frames of a block share its instructions, so
        # every frame states the same in-block move and emitting it per frame would double it.
        for block, nodes in sorted(self._nodes_of.items(), key=repr):
            acc = self._acc[nodes[0]]
            for prev, nxt in zip(acc, acc[1:]):
                if self._norm(prev.value) != self._norm(nxt.value):
                    out.append(Placement(block, prev.node, nxt.node,
                                         self._norm(prev.value), self._norm(nxt.value)))

        moves, vacuous = self._edge_moves(hold, antic)
        # The entry is reached by no edge, so its own arrival is a boundary of its own: the
        # scaffold established the value before the program runs.
        start = self._acc.get(self._entry)
        if self._entry in antic and self._live(antic[self._entry]):
            arrive = self._norm(self._entry_value)
            if arrive != antic[self._entry] and not self._preds.get(self._entry):
                first = start[0].node if start else BLOCK_EXIT
                out.append(Placement(self._block_of(self._entry), BLOCK_ENTRY, first,
                                     arrive, antic[self._entry]))
        return out + self._cover(moves, vacuous, hold, antic, on_conflict)
