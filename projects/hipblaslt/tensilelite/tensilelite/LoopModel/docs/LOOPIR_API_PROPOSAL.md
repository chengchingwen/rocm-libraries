# LoopIR API: second design

Status: LoopIR and the authority transfer are implemented. Quantity policy,
shape construction, structural lowering, canonical GIR edge state, frame
contracts, and L3 planning each have one owning layer. Production parity is a
separate build-only gate, not a second source of IR authority.

This design keeps the useful part of the first attempt: a small mutable
schedule tree and immutable logical expressions, tiles, effects, and
operations. It removes the parts that turned into a second scheduler beside
LoopIR.

## Contract

LoopIR is the schedule. Theta generation constructs a simple logical program and derives the final
program by applying named `Program -> Program` functions. Lowering does not choose an order,
prefetch distance, split, fuse, guard, or dependency. It only:

1. translates the finalized tree to existing GIR;
2. builds the CFG, generation phis, and generation transfers implied by that tree;
3. projects target-owned physical register/LDS rings through `ThetaTargetProfile`; and
4. converts derived logical dependences to the existing GIR dependency payload.

Addresses, vector widths, instruction widths, and wave-tile address arithmetic are not LoopIR
values.

## Schema

```text
Program(
    params: tuple[Param, ...],
    axes: tuple[Axis, ...],
    operands: tuple[Operand, ...],
    body: tuple[LoopIR, ...],
    agents: tuple[tuple[Axis, Scope], ...],
)

LoopIR :=
    Movement | Compute | Loop | Cond | Let | Switch | Region

Movement(
    op: MovementOp,  # TENSOR_LOAD | DS_LOAD | GLOBAL_LOAD | STORE
    effect: Effect | absent,  # common semantic effect, when shared
    transfers: tuple[Transfer, ...],
    completion: CompletionClass | IMMEDIATE,
)

Transfer(
    local_tile: Tile,
    effect: Effect | absent,  # member-specific semantic effect
    source: GLOBAL | SHARED | REGISTER,
    destination: GLOBAL | SHARED | REGISTER,
)

Effect(tile: Tile, where: Pred = TRUE)

Compute(
    op: ComputeOp,  # WMMA
    reads: tuple[Tile, ...],
    writes: tuple[Tile, ...],
    completion: CompletionClass | IMMEDIATE,
)

Tile(operand: Operand, indices: tuple[Expr, ...])
Operand(name, axes: tuple[Axis, ...], role: INPUT | OUTPUT)

Loop(axis, lo, hi, body)
Cond(pred, then_body, else_body)
Let(axis, value, body)
Switch(expression, cases, otherwise)
Region(tag)
```

`Region` is a zero-runtime marker in a body sequence. It is not a body wrapper. There is no
`Body`, `Inst`, `ScheduleIR`, `Peel`, `Wait`, `Sync`, authored dependency edge, or special
`LoopCopy` node in LoopIR.

Each concrete `MovementOp` registers its legal source/destination pair and endpoint semantics.
`Movement` runs that checker immediately, so `Movement(DS_LOAD, ...)` cannot contain a
global-to-shared transfer. `ComputeOp` is the
corresponding extension point for compute instructions; `WMMA` is currently its only concrete
operation.

Every Transfer has an explicit wave-local `local_tile` and resolves exactly one semantic `Effect`,
either from its Movement or from the Transfer itself.  A wave-sensitive effect tile
explicitly adds wave while its local tile does not.  For example, WT8/WG2 has eight local tiles and
sixteen `(wave, local tile)` effect locations.

Movement endpoint semantics are checked by the operation:

```text
TENSOR_LOAD:  GLOBAL effect tile -> SHARED effect tile
DS_LOAD:      SHARED effect tile -> REGISTER local tile
GLOBAL_LOAD:  GLOBAL effect tile -> REGISTER local tile
STORE:        REGISTER local tile -> GLOBAL effect tile
```

This is how TensorLoad-to-DS_LOAD dependences retain full wave identity while WMMA consumes only
the eight wave-local register tiles.

## Logical axes and tiles

There is one `Axis` type. Meaning comes from use:

- a serial `Loop` binds operation instances;
- `Program.agents` binds axes that identify cooperating agents;
- an axis in an operand index identifies a logical tile;
- a Program agent appears in an effect tile only when explicitly requested.

One movement covering several logical tiles lists several `Transfer` values. Coverage is local to
that operation; it does not introduce another Program axis.

For example:

```python
copy_a = Movement(
    TENSOR_LOAD,
    transfers=(
        Transfer(
            local_tile=A[iteration, m],
            source=GLOBAL,
            destination=SHARED,
        ),
    ),
    completion=copy_completion,
    effect=Effect(A[iteration, wave, m]),
)
```

does not say where bytes live or how an address is formed. It says that this issue moves the
logical `A[iteration, m]` tile from global to shared.

Wave is declared in `Program.agents` when available. It is not a `Loop` and is not encoded as a
tile size or read width. Declaring it does not add it to every effect; the generator must name it
in an effect tile/predicate or specialize control with `Cond`/`Switch`.

## Scheduling by typed transformation

Manipulation keys are operation values and functions, never strings. Public transformations are
ordinary typed functions:

```python
Program -> Program
```

The core set includes:

- `rewrite`
- `replace`
- `insert`
- `append`
- `partition_movement`
- `fuse_movements`
- `substitute_operation`
- `rewrite_operation`

Scheduling operations are named as scheduling actions:

- `pipeline`
- `defer`
- `hoist`
- `unroll`

`compose(*transforms)` combines them left to right. Transformations mutate and
return the same `Program`; semantic operation values remain immutable and
preserve hidden logical identity where one operation gains multiple structural
occurrences.

Theta emission selects concrete operations and a phase-free nest. Registered
`LoopShape` plugins own Region choice, drain/SHORT construction, steady-copy
closure, residue switches, and refill ordering. These remain producer policy
rather than public LoopIR node kinds; lowering does not reinterpret them or
make additional scheduling decisions.

## Named quantities (geometry / QuantityTable)

Schedule scalars live behind a unit-named API; **current code is authority**, not
prose formulas that may have gone stale:

| Module | Role |
| --- | --- |
| `LoopModel/geometry.py` | Pure structural coverage, strides, presence, carrier merge, and ring-address expressions |
| `LoopModel/quantities.py` | Authority for L/D/X/C/VA/S/P/N_copy, refusal and register-timeline policy, `Schedule`, depth derivation, and `QuantityTable` |
| `LoopModel/traversal.py` | Compatibility re-export of the structural `geometry` API |
| `LoopModel/schedule.py` | Identity compatibility façade over `quantities` |

`Schedule.want()` is the selected operand-level lead before depth realization.
`Schedule.steps(operand, group, want)` is the capped per-group realized lead;
`OperandLead` and `GroupLead` expose both values without conflating them.

Closed forms such as `X = floor((Span - 1 + D) / Span)` and
`D = L · U · W` must match the helpers. Prefer fixing a docstring over changing
numeric behavior unless there is a proven defect.

## Layer stack (experimental suite)

```text
θ / params  →  LoopSkeleton + LoopShape  →  LoopIR Program
            →  CfgPattern (Linear / Pipeline / Nested)  →  GIR
            →  EdgeSemantics → EdgeAttr → frame contract / Emit
```

| Module | Role |
| --- | --- |
| `LoopModel/decoder.py` | `ThetaEmitter`, operation bundle, target profile factory |
| `LoopModel/skeleton.py` | `LoopSkeleton`, shape-owned `RefillOrder`, and ordered `StandardPipelineShape` / `CopyLoopShape` / `NestedPapShape` plugins that directly own prologue/steady/drain/SHORT and copy-residue construction |
| `Lowering/cfg_patterns.py` | Pattern dispatch for `lower_to_gir` |
| `Lowering/gir/edge_state.py` | `EdgeSemantics` / `EdgeAttr` / `rederive_edge_state` |
| `Lowering/gir/nodes.py` | Canonical `Program`, `BlockRole`, terminators, phis, and `RelativePhase` / `AbsolutePhase` references |

Hand-authored LoopIR (or a hijacked decoded Program) must lower and emit without
decoder-named special cases in contract/scaffold. Scaffold CFG edits call
`rederive_edge_state` rather than inventing a parallel `path_*` patch language.

Target projection facts are finalized against that exact Program. A later rewrite that changes a
read tile while preserving its operation identity must re-finalize the decoded schedule; lowering
rejects a stale profile rather than consulting Theta again.

### Suite injection contract

The production producer remains `decode_theta(theta)`. Experimental cases may
instead:

1. build a `ThetaOperationBundle` with `ThetaEmitter`, optionally select an
   explicit shape hint, and pass it to `LoopSkeleton`;
2. hand-author or rewrite a LoopIR `Program`, then call
   `profile_for_program(theta, program)` for physical rings/placements; or
3. hand-author a well-formed GIR `Program`.

`Components.LoopModel.Program.finalizeLoopModelProgram` accepts either
LoopIR+profile or GIR and runs the production structural scaffold and
verification. `exerciseLoopModelProgram` continues through frame-contract
construction and the L3 emit plan, which is the suite entry for a layer
substitution case; its result exposes `program`, `contract`, and `emit_plan`.
Internal emitters, bundles, shapes, and edge classes live in their owning
modules rather than being re-exported from package roots.

## Logical read retiming

Read-ahead is represented by changing the read's logical tile expression and issue position in the
tree.

For a mixed-radix logical walk, let:

```text
position = Σ(axis_i / coverage_i) * stride_i
shifted  = position + logical_advance
```

The retimed tile coordinates are mixed-radix digits of `shifted`; carry beyond the logical span
increments `iteration`. A final drain guard is:

```text
position + logical_advance < logical_span
```

This handles the TDMSplit cases without address data. For example, with
`Mo=2, Mi=1`, a one-tile advance maps:

```text
(iter, Mo=0, Mi=0) -> (iter,   Mo=1, Mi=0)
(iter, Mo=1, Mi=0) -> (iter+1, Mo=0, Mi=0)
```

An operand invariant over an enclosing axis may need two first-touch placements around a wrap.
That choice is represented as an ordinary `Cond` in LoopIR. The semantic tile relation remains
independent of the eventual LDS/register address.

## TensorLoad split and fuse

TDMSplit and TDMFuse are represented only on the TensorLoad side:

- each actual split TensorLoad instruction is one `Movement`;
- a fused TensorLoad is one `Movement` with multiple `Transfer` values;
- disjoint domain partitions use transfer predicates;
- local reads and computes continue to name their own logical tiles.

The `_split` axis remains a serial schedule axis and a logical tile coordinate where applicable,
so split compute partitions can be reordered. TensorLoad/DS_LOAD semantic effects explicitly
relate split, optional wave, and wave-local tiles. Thus `by_coord`,
`by_wave`, mixed, and cross-region reads are derived intersections of effect domains rather than
stored modes.

Dependency analysis has no TDMSplit/TDMFuse special case. It compares the effects of the resulting
tiles and predicates.

Each fused movement unit owns an identity-valued `CompletionClass`; per-region completion creates
a distinct class per region. A target may map multiple logical classes to the same hardware
counter spelling. `required_dependences` derives dominating completion waits from Program
structure without authored wait nodes or lowering-time drain repair.

## Effects and dependences

Semantic effect tiles are explicit Movement/Transfer semantics. Occurrence-bound effects and
dependencies are analyses, not authored edge authority:

```text
EffectInstance(
    occurrence: Occurrence,
    endpoint:
        MovementSource | MovementDestination |
        ComputeRead | ComputeWrite,
)

Dependence(
    complete: EffectInstance,
    issue: EffectInstance,
    domain: SymbolicRelation,
)
```

The endpoint determines read/write role, so RAW and WAR are derived properties. Physical
write-after-write reuse belongs to GIR's target-level buffer analysis; LoopIR does not derive a
logical WAW edge. A dependence has no authored kind, edge ID, fence, distance, or scheduling label.

The relation equates semantic tile expressions under both effects' loop, binding, predicate, local
bulk, and agent domains. Consequently split regions, fused issues, and per-wave partitions produce
per-tile dependencies rather than a unioned operand-wide wait.

When affine analysis cannot prove a loop-carried distance, the relation is retained as
conservative and consumers must wait. Only proven-empty relations are omitted.

`dependences(program)` is the exhaustive symbolic oracle for hand-authored and
test Programs. A target-decoded Program lowers through a bounded ledger derived
directly from scheduled TensorLoad, DSLoad, and Compute roles; production does
not materialize every occurrence pair.

All ordering is completion-to-issue:

```text
complete(effect A) -> issue(effect B)
```

Physical aliases and storage reuse are target projection facts. They remain outside LoopIR and are
handled by the existing GIR analyses and FrameContract.

## Validation and diagnostics

- Constructors enforce typed nodes, declared axes, and exactly one Effect owner.
- `validate_loopir` checks phase structure, effect domains, derived dependences,
  and the finalized target projection.
- GIR `check_plan` checks lowered dataflow, register/LDS use, and synchronization.
- The cached LoopIR dump retains the target geometry header, including each
  operand's prefetch, register/VGPR, and shared-buffer sizes.

## Lowering boundary

The lowerer may inspect only:

- finalized LoopIR structure;
- derived effects/dependences; and
- target projection methods supplied by `ThetaTargetProfile`.

It must not import Theta traversal or scheduling policy. Runtime `iter` expressions are preserved
and projected into GIR `RelativePhase` / `AbsolutePhase` references; they are
never discarded.

Physical register-ring phase can require several existing GIR steady blocks. The frontend derives
the closure period from target projection facts and materializes `_steady_copy` Lets in Program
before lowering; lowering reads that explicit structure and receives no loop-copy count.

## Required invariants

1. The core `loopir` package imports no Theta, GIR, datatype, or target implementation.
2. Dependency edges are always derived.
3. No address quantity enters `Program`, `Tile`, `Effect`, or `Dependence`.
4. Every scheduling choice is visible as ordinary LoopIR structure or tile expressions before
   lowering.
5. Hand-authored and decoded Programs use the same lowering, scaffold, contract,
   and Emit pipeline.
6. Accepted-solution manifests and ELF `.text` are byte-identical to the pinned
   executable baseline for each gate input and SIA.
