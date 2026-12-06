# The GIR frame contract

The CFG-free frame facts GIR hands StinkyTofu. Produced by
`tensilelite/Lowering/gir/frame_contract.py`, consumed by
`stinkytofu/src/analysis/asm/GirFrameAnalysis.cpp`, and carried out of band as module plugin data
under the key `gir.frame_contract` — it never appears in the emitted assembly.

## Layer boundary (LoopIR → GIR → contract)

Frame facts should derive from CFG + per-Gen `EdgeAttr` + TripDomains + shared
accesses (`Lowering/gir/edge_state.py`). The GIR is LoopIR-free: lowering
(`Lowering/loopir_to_gir.py`) projects each edge's per-Gen phase bind from
the LoopIR bindings the pattern lowered its blocks under, and that projection is
the only LoopIR fact the GIR keeps. Scaffold passes edit the CFG only through
`Lowering/gir/cfg_edit.py` (`CfgEdit`), which moves or inherits the binds
structurally; `rederive_edge_state` derives the rest of every `EdgeSemantics`
(arm predicate, dominance latch, loop exit) and all `EdgeAttr` from the CFG
and those binds. No pattern or pass writes edge state.
`BlockRole`, ordinary terminators, `EdgeSemantics`, and `EdgeAttr` are the sole
authority; no label
taxonomy, path table, or synthetic steady-copy generation enters the contract.
GIR keeps complete edge state, while the scheduling contract projects only
generations live to a shared access, propagating liveness through control-only
forwarding blocks. The StinkyTofu install ABI
(`GirFrameContract{generations, incomings, requires}`) stays unchanged.

## Projection

`build_contract` derives:

- generation rings, entry phases, and latch advances from `Program.gens`,
  `EdgeAttr`, and latch-marked `EdgeSemantics`;
- action identities and anchors from the emit plan;
- shared accesses from `RelativePhase` / `AbsolutePhase` references and the
  physical storage analysis;
- live incoming assignments/advances from canonical edge transfers; and
- branch guards from `TripDomains`.

The Python `Contract` is a diagnostic view of those facts. Production calls
`install_frame_contract`, which installs the module-scoped generations,
incomings, and guards through the structured `rocisa.GirFrameContract` binding.
Actions and shared accesses remain attached to the instructions emitted for
each GIR action.

TensileLite has no contract text encoder or parser. StinkyTofu owns both the
structured consumer and the optional textual form used by hand-authored
`.stir` tests. Its canonical format and lifecycle are documented in
[`shared/stinkytofu/docs/developer/gir-frame-contract.md`](../../../../../../../shared/stinkytofu/docs/developer/gir-frame-contract.md).

## Verification

`render_gir` prints the authoritative GIR edge state followed by this projected
contract. For executable parity, compare accepted-solution manifests and ELF
`.text`; contract dumps are diagnostics, not a serialized production ABI.
