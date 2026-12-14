# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
ValuePlacement -- where the defs of a single-register resource go.

A def is a STATIC marker: one program point, run by every path that reaches it, as many times as
that path reaches it.  So nothing read off the boundary it sits on can say whether it is right --
a block ENTRY looks like one marker and IS one per trip when that block is a loop header.  Only
walking the paths can tell the two apart, so that is what this does.

The solver walks every path from the entry carrying the value, takes the first access that is
entered with the wrong one, and tries each site that failing path crossed.  A site is kept only
when a re-walk shows that access fixed and no other access entered with a value it was not already
entered with.  A site that MOVES a still-wrong access has not placed the move, it has displaced it:
that path now needs a second marker for one transition, and a path carrying two markers for one
move is exactly the placement being rejected.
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


@dataclass(frozen=True)
class _Site:
    """One static program point: the window before access `index` of `node`.

    `index == len(accesses)` is the window after the last access, which is the node's EXIT; a
    node with no access has exactly one window, and it is both.

    KEYED ON THE NODE, NOT ITS BLOCK.  A caller that expands one block into a node per frame has
    written out that many distinct program points, and the windows between them are places a
    marker can stand.  Collapsing them onto the block makes the window before frame 0's access
    and the window before frame 1's the same site, so a move BETWEEN two accesses of one block
    cannot be expressed at all -- it is reported as a self-edge no end can host.
    """
    node:  object
    index: int


class ValuePlacementSolver:
    """Solve def placement for one register.

    `accesses`   -- {node: [RequiredValue]} in program order.
    `preds`/`succs` -- the graph to solve over, ALREADY filtered (back edges included, unmodeled
                   paths excluded).  Back edges must appear in both, or the loop-carried def is
                   lost -- and the walk takes them, which is how a marker that fires once per trip
                   is told from one that fires once.
    `block_of`   -- node -> the BLOCK that emits it, when a caller expands one block into several
                   nodes (one per frame it runs under).  A marker is static, so it is on every
                   node of its block at once.  Identity by default, which is one node per block.
    `pins`       -- {node: step}.  An access this graph cannot see: a consumer runs PAST `node`
                   and reads `step` further on than WHAT THAT PATH LAST PRODUCED.  No constant
                   would be right -- the node is reached in more than one frame -- so the walk
                   carries the producer and checks the pin against it, like any other access.
    `edge_trips` -- `(src, dst) -> trips`, the frame graph: which trip counts an edge admits.
                   Two arms written by different passes can be mutually exclusive, and the CFG
                   alone cannot say so -- it offers the walk paths no trip count takes, and a
                   marker placed for one of those is placed for nothing.  The walk carries the
                   trips still possible and drops an edge that leaves none.
    """

    def __init__(self, accesses, preds, succs, edge_delta, entry, entry_value, modulus=None,
                 block_of=None, pins=None, edge_trips=None):
        self._acc = accesses
        self._preds = preds
        self._succs = succs
        self._delta = edge_delta
        self._entry = entry
        self._entry_value = entry_value
        self._mod = modulus
        self._trips = edge_trips
        self._block_of = block_of or (lambda node: node)
        self._pins = {node: int(step) for node, step in (pins or {}).items()
                      if node in accesses and int(step)}
        self._memo = {}
        self._head = {}
        for node in sorted(accesses, key=repr):
            self._head.setdefault(self._block_of(node), node)

    # ------------------------------------------------------------------ domain
    def _norm(self, v):
        return v if self._mod is None else v % self._mod

    def _fwd(self, v, p, b):
        """Re-express a value crossing p->b in b's frame."""
        return self._norm(v - self._delta(p, b))

    def _reqs(self, node):
        return [self._norm(a.value) for a in (self._acc.get(node) or ())]

    def _anchors(self, node):
        """The window boundaries of `node`: ENTRY, each access, EXIT."""
        return [BLOCK_ENTRY] + [a.node for a in (self._acc.get(node) or ())] + [BLOCK_EXIT]

    # ------------------------------------------------------------------ the walk
    def _step(self, steps, node, index, value, crossed):
        """Cross one window, applying the marker standing in it."""
        site = _Site(node, index)
        crossed.setdefault(site, set()).add(value)
        step = steps.get(site)
        return value if step is None else self._norm(value + step)

    def _walk(self, steps):
        """Memoized `_walk_paths`: the walk is a function of the sites alone, and the search asks
        for the same sites many times over -- once per candidate it scores, again when it takes
        one."""
        key = frozenset(steps.items())
        hit = self._memo.get(key)
        if hit is None:
            hit = self._walk_paths(steps)
            self._memo[key] = hit
        return hit

    def _walk_paths(self, steps):
        """Carry the value along every path from the entry.

        Returns `(wrong, order, crossed)`.  `wrong[(node, index)]` is every value that access
        was entered with and should not have been; a wrong access CONTINUES with what it
        required, so one missing def is reported where it is missing instead of colouring every
        access behind it.  `order` carries each failure's own CHAIN -- the path that reached it,
        and the only sites that can change what it is entered with.

        A pin is checked here, like every other access.  It requires `step` past WHAT THIS PATH
        LAST PRODUCED, so the walk carries that producer alongside the value: two paths into one
        pinned node owe different amounts when they produced different amounts, and a marker
        standing where both cross cannot settle both.
        """
        work = [((self._entry,), self._norm(self._entry_value), None, None,
                 {self._block_of(self._entry): 1})]
        wrong, order, crossed, logged = {}, [], {}, set()
        while work:
            chain, value, produced, trips, seen_blocks = work.pop()
            node = chain[-1]
            value = self._step(steps, node, 0, value, crossed)
            for index, req in enumerate(self._reqs(node)):
                if value != req:
                    # ONE ENTRY PER PATH, not per value.  Two arms can reach the same access with
                    # the same wrong value, and each is fixed by a site on ITS OWN arm.  Keeping
                    # only the first chain hides the other arm's sites from `_candidates`, so the
                    # placement that arm needs is never offered and the search exhausts.
                    key = (node, index)
                    wrong.setdefault(key, set()).add(value)
                    if (key, value, chain) not in logged:
                        logged.add((key, value, chain))
                        order.append((key, chain, index))
                    value = req
                produced = req
                value = self._step(steps, node, index + 1, value, crossed)
            pin = self._pins.get(node)
            if pin is not None and produced is not None:
                want = self._norm(produced + pin)
                if value != want:
                    key = (node, len(self._reqs(node)))
                    wrong.setdefault(key, set()).add(value)
                    if (key, value, chain) not in logged:
                        logged.add((key, value, chain))
                        order.append((key, chain, key[1]))
                    value = want
            # A BLOCK MAY BE RE-ENTERED ONCE.  The second trip is what tells a marker that fires
            # once per trip from one that fires once -- cut the path at the first re-entry and the
            # loop-carried def is lost, so the body rotates nothing.  A third trip repeats what
            # the second already showed, so twice is both enough and finite.
            for succ in self._succs.get(node, ()):
                if succ not in self._acc or seen_blocks.get(self._block_of(succ), 0) >= 2:
                    continue
                ahead = trips
                if self._trips is not None:
                    admits = self._trips(self._block_of(node), self._block_of(succ))
                    if admits is not None:
                        ahead = admits if trips is None else (trips & admits)
                        if not ahead:
                            continue      # no trip count takes this edge after this path
                nxt = dict(seen_blocks)
                nxt[self._block_of(succ)] = nxt.get(self._block_of(succ), 0) + 1
                # The producer crosses the edge in the same frame as the value it is compared to.
                carried = None if produced is None else self._fwd(produced, node, succ)
                work.append((chain + (succ,), self._fwd(value, node, succ), carried, ahead, nxt))
        return wrong, order, crossed

    def _want(self, node, index):
        """The value access `index` of `node` requires. The pin's index is past the last one."""
        reqs = self._reqs(node)
        return reqs[index] if index < len(reqs) else None

    def _path_sites(self, chain, index):
        """The sites the path to this failing access crossed BEFORE it, earliest first.

        Reading the candidates off the walk is the point: a site the path never runs through
        cannot change what the access at its end is entered with.

        Only phase boundaries are sites: a marker between two accesses wanting the same value
        leaves one of them wrong, so no placement ever uses one.
        """
        out, seen = [], set()
        for position, node in enumerate(chain):
            if node in self._pins:
                continue          # a sealed sink emits nothing, so it can host no marker
            reqs = self._reqs(node)
            last = index if position == len(chain) - 1 else len(reqs)
            for window in range(last + 1):
                if 0 < window < len(reqs) and reqs[window - 1] == reqs[window]:
                    continue
                site = _Site(node, window)
                if site not in seen:
                    seen.add(site)
                    out.append(site)
        return out

    @staticmethod
    def _settles(before, after, key):
        """Keep a candidate that CHANGES what the program leaves wrong.

        NOTHING ELSE IS A REASON TO DROP ONE.  Settling one access moves what the ones behind it
        see, so a rule admitting only harmless trials admits only the ones needing no further
        work; and on a two-generation ring a target reached by two predecessors can never have
        its wrong set emptied by a single marker, so a subset test refuses every trial there and
        a placeable program reports as unplaceable.  Which trials lead anywhere is the SEARCH's
        question -- `_search` backtracks over both the site and which access to settle, and the
        site memo is what keeps that finite.
        """
        return after != before

    # ------------------------------------------------------------------ placement
    def solve(self, on_conflict):
        """[Placement], deterministically ordered.  `on_conflict(kind, detail)` reports a move no
        static site can carry; it is expected to raise.

        A SEARCH, not one greedy walk down a branch.  Each round takes the first access still
        entered with the wrong value and tries the sites its failing path crossed, best first --
        fewest left wrong, then the EARLIEST on the path, which is where the old value stops
        being live.  A choice that strands a later access is abandoned and the next site tried
        in its place; only when every site of every choice is spent is the move uncarryable.

        A pin is one of those accesses -- nothing seeds it and nothing resolves it afterwards.
        It is checked in the walk against what its path last produced, so a site only the
        longer path crosses is the only one that can settle it, and the shorter path, which
        already stands where its consumer reads, asks for nothing.
        """
        stuck = []
        _sn = set()
        found = self._search({}, _sn, stuck, 0)
        import os as _o
        if _o.environ.get('VPC') and found is None:
            with open(_o.environ['VPC'],'a') as _f:
                _f.write('EXHAUST states=%d stuck=%d mod=%r pins=%d acc=%d\n' % (
                    len(_sn), len(stuck), self._mod, len(self._pins), len(self._acc)))
        if found is None:
            if not stuck:
                wrong, order, _crossed = self._walk({})
                target = next((item for item in order), None)
                if target is not None:
                    stuck = [(0, wrong, target, {})]
            if not stuck:
                return []
            _depth, wrong, target, _at = max(stuck, key=lambda item: item[0])
            (node, index), chain, _idx = target
            source = chain[-2] if len(chain) > 1 else node
            self._report(on_conflict, node, source,
                         sorted(wrong[(node, index)])[0], self._pin_want(node, index, chain))
            return []
        return self._emit(found)

    def _pin_want(self, node, index, chain):
        """What this access requires, read off THIS path -- never a number of its own.

        A plain access states its value.  A pin states a STEP, so what it requires is whatever
        this path last produced, that much further on; a path that produced nothing is a path
        the pin asks nothing of, and saying "zero" there would invent the producer it lacks.
        """
        want = self._want(node, index)
        if want is not None:
            return want
        produced = None
        for position, walked in enumerate(chain):
            if position and produced is not None:
                produced = self._fwd(produced, chain[position - 1], walked)
            reqs = self._reqs(walked)
            if reqs:
                produced = reqs[-1]
        if produced is None:
            return None
        return self._norm(produced + self._pins.get(node, 0))

    def _candidates(self, steps, wrong, target):
        """Every placement that settles `target`, best first.

        One that unsettles another access is kept: whether the program can be placed at all is
        the SEARCH's answer, and refusing them here refuses placements that exist.
        """
        (node, index), chain, _idx = target
        want = self._pin_want(node, index, chain)
        if want is None:
            return []                      # a pin with no producer on this path asks nothing
        out = []
        for rank, site in enumerate(self._path_sites(chain, index)):
            for got in sorted(wrong[(node, index)]):
                trial = dict(steps)
                move = self._norm(trial.pop(site, 0) + want - got)
                if move:
                    trial[site] = move
                after = self._walk(trial)[0]
                if not self._settles(wrong, after, (node, index)):
                    continue
                out.append(((sum(len(v) for v in after.values()), rank), trial))
        out.sort(key=lambda item: item[0])
        return [trial for _score, trial in out]

    def _search(self, steps, seen, stuck, depth):
        """Settle every access, backtracking over the choice made for each.

        The memo is THE CHOSEN SITES, not what they leave wrong.  The walk is a function of the
        sites alone, so meeting the same sites twice is pure repetition -- but two different site
        sets that happen to leave the same accesses wrong are NOT interchangeable, and memoising
        on the wrongness throws away every branch whose first move merely looked alike.  That is
        the pruning that made a placeable program report as unplaceable.
        """
        work = [(steps, depth)]
        while work:
            steps, depth = work.pop()
            key = frozenset(steps.items())
            if key in seen:
                continue
            seen.add(key)
            wrong, order, _crossed = self._walk(steps)
            targets = list(order)
            if not targets:
                return steps
            # WHICH ACCESS TO SETTLE IS ALSO A CHOICE.  Settling the earliest one first is only a
            # preference: the site it needs can be the very site a later access needs left alone,
            # and a search that never reconsiders the order has no way back out of that.  So every
            # still-wrong access is a branch, earliest first, and the memo keeps repetition out.
            branches = []
            for target in targets:
                branches.extend(self._candidates(steps, wrong, target))
            if not branches:
                stuck.append((depth, wrong, targets[0], steps))
            # Explicit stack, not recursion: the frame memo is what bounds this walk, and a
            # call stack would bound it first -- at Python's limit, on a graph it had not
            # finished searching, which reads as "no placement exists".
            for trial in reversed(branches):
                work.append((trial, depth + 1))
        return None

    def _report(self, on_conflict, node, source, got, want):
        """A move no site on its path can carry.  A JOIN names the block and the predecessor that
        delivered the wrong value; anything else names the edge."""
        kind = "join" if len(self._preds.get(node, ())) > 1 else "edge"
        block, other = self._block_of(node), self._block_of(source)
        on_conflict(kind, (block, other, got, want) if kind == "join"
                    else (other, block, got, want))

    def _emit(self, steps):
        """The chosen sites as Placements, with the value each is entered with read off a final
        walk -- the one place that value is a fact rather than a fixpoint's opinion."""
        crossed = self._walk(steps)[2]
        out = []
        for site in sorted(steps, key=lambda s: (repr(s.node), s.index)):
            anchors = self._anchors(site.node)
            arrive = sorted(crossed.get(site) or (0,))[0]
            out.append(Placement(self._block_of(site.node),
                                 anchors[site.index], anchors[site.index + 1],
                                 arrive, self._norm(arrive + steps[site]),
                                 at_exit=(site.index == len(anchors) - 2)))
        return out
