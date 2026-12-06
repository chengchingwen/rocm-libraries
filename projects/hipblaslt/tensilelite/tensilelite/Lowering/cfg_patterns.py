# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Structural LoopIR-to-GIR CFG patterns.

Patterns own CFG topology.  Operation projection remains in
``loopir_to_gir``; edge meaning is projected from the authored
``Cond``/``Loop``/``Let`` structure into the canonical GIR edge model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import itertools

from ..LoopModel.loopir import (
    DRAIN,
    PROLOGUE,
    SHORT,
    STEADY,
    Cond,
    Let,
    Loop,
    Movement,
    Not,
    Region,
    TENSOR_LOAD,
    occurrences,
)
from .gir.edge_state import (
    Absolute as _Absolute,
    EdgeSemantics as _EdgeSemantics,
    Relative as _Relative,
    allocate_gens as _allocate_gens,
    rederive_edge_state as _rederive_edge_state,
)
from .gir.nodes import (
    Block,
    BlockRole,
    BlockRoleKind,
    Bound,
    CondGoto,
    Goto,
    Mark,
    Pred,
    Program,
    Return,
    Trips,
    counted_back_edge,
    terminator_targets,
)


def _marked_segments(body):
    result = {}
    current = None
    nodes = []
    for node in body:
        if isinstance(node, Region):
            if current is not None:
                result[current] = tuple(nodes)
            current = node.tag
            nodes = []
        else:
            nodes.append(node)
    if current is not None:
        result[current] = tuple(nodes)
    return result


@dataclass(frozen=True)
class PipelineParts:
    guard: object
    regions: dict
    short_regions: dict


def _pipeline_parts(program):
    body = program.body
    if len(body) == 1 and isinstance(body[0], Cond):
        guard = body[0]
        regions = _marked_segments(guard.then_body)
        short = _marked_segments(guard.else_body)
    else:
        guard = None
        regions = _marked_segments(body)
        short = {}
    if not {PROLOGUE, STEADY} <= set(regions):
        return None
    return PipelineParts(guard, regions, short)


def _nested_parts(body):
    for node in body:
        if not isinstance(node, Cond):
            continue
        regions = _marked_segments(node.then_body)
        short = _marked_segments(node.else_body)
        if {PROLOGUE, STEADY, DRAIN} <= set(regions):
            return PipelineParts(node, regions, short)
    return None


def _region_bodies(program):
    regions = []
    current_tag = None
    current = []
    for node in program.body:
        if isinstance(node, Region):
            if current_tag is not None:
                regions.append((current_tag, tuple(current)))
            current_tag = node.tag
            current = []
        else:
            current.append(node)
    if current_tag is None:
        return (("entry", tuple(current)),)
    regions.append((current_tag, tuple(current)))
    return tuple(regions)


def _role(tag, index=0, count=1):
    if tag is PROLOGUE:
        return BlockRole.prologue()
    if tag is STEADY:
        return BlockRole.steady_copy(index, count)
    if tag is DRAIN:
        return BlockRole.drain(index)
    if tag is SHORT:
        return BlockRole.short(index)
    return BlockRole(BlockRoleKind.OTHER)


def _bind_all(gens, binding):
    return {gen: binding for gen in gens.values()}


def _constant_difference(left, right):
    difference = left - right
    environment = {
        parameter: 0 for parameter in difference.free_params()
    }
    value = difference.evaluate(environment)
    if not isinstance(value, int):
        raise RuntimeError(
            f"non-integral LoopIR phase difference: {difference.render()}"
        )
    return int(value)


class CfgBuilder:
    """Build blocks and complete canonical edge state."""

    def __init__(self, gens):
        self.program = Program()
        self.program.gens = dict(gens)
        self.gens = gens
        self._semantics = {}

    def add(self, block):
        if block.block_role is None:
            block.block_role = BlockRole()
        self.program.add_block(block)
        return block

    def edge(self, source, target, semantics=None):
        key = (source, target)
        if key in self._semantics:
            raise RuntimeError(f"duplicate edge semantics for {source}->{target}")
        self._semantics[key] = semantics or _EdgeSemantics()

    def finish(self):
        # Body projection may discover profile-less or dynamically indexed
        # regions through Ref construction.
        self.program.gens = dict(self.gens)
        actual = set()
        for label, block in self.program.blocks.items():
            targets = tuple(terminator_targets(block.term))
            for target in targets:
                actual.add((label, target))
                self._semantics.setdefault((label, target), _EdgeSemantics())
        stale = set(self._semantics) - actual
        if stale:
            raise RuntimeError(f"edge semantics name non-CFG edges: {sorted(stale)}")
        self.program.edge_semantics = dict(self._semantics)
        _rederive_edge_state(self.program)

        return self.program


_PATTERN_REGISTRY = []
_REGISTRATION_ORDER = itertools.count()


class CfgPattern(ABC):
    """Priority-ordered structural pattern with a separate linear fallback."""

    @abstractmethod
    def match(self, fragment) -> bool:
        ...

    @abstractmethod
    def emit(self, fragment, profile, *, include_dependencies=True):
        ...

    @classmethod
    def register(cls, pattern_cls=None, *, priority=0):
        def install(registered):
            token = object()
            _PATTERN_REGISTRY.append(
                (-int(priority), next(_REGISTRATION_ORDER), token, registered())
            )
            registered._cfg_pattern_token = token
            return registered

        return install if pattern_cls is None else install(pattern_cls)

    @classmethod
    def unregister(cls, token):
        before = len(_PATTERN_REGISTRY)
        _PATTERN_REGISTRY[:] = [
            item for item in _PATTERN_REGISTRY if item[2] is not token
        ]
        if len(_PATTERN_REGISTRY) == before:
            raise KeyError("unknown CfgPattern registration")

    @staticmethod
    def match_root(fragment):
        for _priority, _order, _token, pattern in sorted(_PATTERN_REGISTRY):
            if pattern.match(fragment):
                return pattern
        return LinearPhase()


def _projection_inputs(program, profile, include_dependencies):
    from .loopir_to_gir import (
        _dependency_map,
        _read_issue_axes,
    )

    deps = _dependency_map(program, profile) if include_dependencies else {}
    issue_axes, source_issue_axes = _read_issue_axes(program, profile)
    environment = {
        key: 0
        for axis, _scope in program.agents
        for key in (axis, axis.name)
    }
    return deps, issue_axes, source_issue_axes, environment


def _convert_body(
    body,
    gens,
    deps,
    environment,
    *,
    source_delta=0,
    destination_delta=0,
    absolute=None,
    profile=None,
    role_kind=BlockRoleKind.OTHER,
    issue_axes=None,
    source_issue_axes=None,
):
    from .loopir_to_gir import _convert_body as convert

    return convert(
        body,
        gens,
        deps,
        environment,
        source_delta=source_delta,
        destination_delta=destination_delta,
        absolute=absolute,
        profile=profile,
        role_kind=role_kind,
        issue_axes=issue_axes,
        source_issue_axes=source_issue_axes,
    )


def _parameter_minus_constant(expression):
    from .loopir_to_gir import _parameter_minus_constant as split

    return split(expression)


def _explicit_pipeline_depth(program):
    from .loopir_to_gir import _explicit_pipeline_depth as derive

    return derive(program)


def _term_predicate(parts, variable, sub):
    # EdgeSemantics retains the authored outer Cond exactly.  The physical
    # scaffold branch is the counted-loop entrance: equality enters drain
    # directly, so the taken edge is strictly greater than the peel depth.
    return Pred(variable or "T", ">", Bound(const=int(sub)))


@CfgPattern.register(priority=100)
class PipelinePhases(CfgPattern):
    """Standard PROLOGUE/STEADY/DRAIN/SHORT topology."""

    def match(self, fragment):
        return _pipeline_parts(fragment) is not None

    def emit(self, fragment, profile, *, include_dependencies=True):
        parts = _pipeline_parts(fragment)
        if parts is None:
            raise RuntimeError("PipelinePhases requires pipeline Regions")
        return self._emit_parts(
            fragment,
            parts,
            profile,
            include_dependencies,
        )

    def _emit_parts(self, program, parts, profile, include_dependencies):
        regions = parts.regions
        has_drain = DRAIN in regions
        gens = _allocate_gens(program, profile)
        builder = CfgBuilder(gens)
        builder.program.entry = "prologue"
        deps, issue_axes, source_issue_axes, agent_environment = (
            _projection_inputs(program, profile, include_dependencies)
        )

        prologue, _ = _convert_body(
            regions[PROLOGUE],
            gens,
            deps,
            agent_environment,
            absolute=True,
            profile=profile,
            role_kind=BlockRoleKind.PROLOGUE,
            issue_axes=issue_axes,
            source_issue_axes=source_issue_axes,
        )
        steady_loops = [
            node for node in regions[STEADY] if isinstance(node, Loop)
        ]
        if len(steady_loops) != 1:
            raise RuntimeError("steady region requires one runtime Loop")
        steady_loop = steady_loops[0]
        copy_steps = tuple(
            node
            for node in steady_loop.body
            if isinstance(node, Let) and node.axis.name == "_steady_copy"
        )
        if copy_steps:
            if len(copy_steps) != len(steady_loop.body):
                raise RuntimeError(
                    "materialized steady copies must cover the whole steady body"
                )
            copy_axis = copy_steps[0].axis
            steady_variants = tuple(step.body for step in copy_steps)
            copy_bindings = tuple(
                {copy_axis: step.value.evaluate({})}
                for step in copy_steps
            )
        else:
            copy_axis = steady_loop.axis
            steady_variants = (steady_loop.body,)
            copy_bindings = ({},)
        copy_count = len(steady_variants)
        nested = _nested_parts(steady_variants[0])

        def convert_steady(index):
            environment = {
                **agent_environment,
                steady_loop.axis: index,
                **copy_bindings[index],
            }
            body = steady_variants[index]
            nested_here = _nested_parts(body)
            if nested_here is None:
                converted, symbolic = _convert_body(
                    body,
                    gens,
                    deps,
                    environment,
                    source_delta=0,
                    destination_delta=0,
                    profile=profile,
                    role_kind=BlockRoleKind.STEADY_COPY,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                if symbolic:
                    raise RuntimeError(
                        "steady body contains a second symbolic Loop"
                    )
                return converted
            nested_steady = next(
                node
                for node in nested_here.regions[STEADY]
                if isinstance(node, Loop)
            )
            remainder_nodes = tuple(
                node for node in body if node is not nested_here.guard
            )
            core, _ = _convert_body(
                (
                    nested_steady,
                    *nested_here.regions[DRAIN],
                ),
                gens,
                deps,
                environment,
                source_delta=0,
                destination_delta=0,
                profile=profile,
                role_kind=BlockRoleKind.STEADY_COPY,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            next_prefetch, _ = _convert_body(
                nested_here.regions[PROLOGUE],
                gens,
                deps,
                {**environment, steady_loop.axis: index + 1},
                source_delta=1,
                destination_delta=1,
                profile=profile,
                role_kind=BlockRoleKind.STEADY_COPY,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            remainder, symbolic = _convert_body(
                remainder_nodes,
                gens,
                deps,
                environment,
                source_delta=0,
                destination_delta=0,
                profile=profile,
                role_kind=BlockRoleKind.STEADY_COPY,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            if symbolic:
                raise RuntimeError(
                    "steady remainder contains a symbolic Loop"
                )
            return core + next_prefetch + remainder

        steady_bodies = [
            convert_steady(index) for index in range(copy_count)
        ]
        if nested is not None:
            initial, _ = _convert_body(
                nested.regions[PROLOGUE],
                gens,
                deps,
                {
                    **agent_environment,
                    steady_loop.axis: 0,
                    **copy_bindings[0],
                },
                absolute=True,
                profile=profile,
                role_kind=BlockRoleKind.PROLOGUE,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            prologue += initial

        variable, sub = _parameter_minus_constant(
            steady_loop.hi - steady_loop.lo
        )
        drain_steps = tuple(
            node
            for node in regions.get(DRAIN, ())
            if isinstance(node, Let)
        )
        drain_bodies = []
        for index, step in enumerate(drain_steps):
            relative = -len(drain_steps) + index
            register_phase = index + 1 if copy_count > 1 else 0
            if nested is None:
                converted, _ = _convert_body(
                    step.body,
                    gens,
                    deps,
                    {**agent_environment, step.axis: register_phase},
                    source_delta=0,
                    destination_delta=0,
                    profile=profile,
                    role_kind=BlockRoleKind.DRAIN,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
            else:
                nested_step = _nested_parts(step.body)
                if nested_step is None:
                    raise RuntimeError(
                        "drain lost the nested LoopIR pipeline"
                    )
                nested_steady = next(
                    node
                    for node in nested_step.regions[STEADY]
                    if isinstance(node, Loop)
                )
                core, _ = _convert_body(
                    (
                        nested_steady,
                        *nested_step.regions[DRAIN],
                    ),
                    gens,
                    deps,
                    {**agent_environment, step.axis: register_phase},
                    source_delta=0,
                    profile=profile,
                    role_kind=BlockRoleKind.DRAIN,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                next_prefetch = []
                if index + 1 < len(drain_steps):
                    next_prefetch, _ = _convert_body(
                        nested_step.regions[PROLOGUE],
                        gens,
                        deps,
                        {**agent_environment, step.axis: register_phase},
                        source_delta=1,
                        profile=profile,
                        role_kind=BlockRoleKind.DRAIN,
                        issue_axes=issue_axes,
                        source_issue_axes=source_issue_axes,
                    )
                remainder, _ = _convert_body(
                    tuple(
                        node
                        for node in step.body
                        if node is not nested_step.guard
                    ),
                    gens,
                    deps,
                    {**agent_environment, step.axis: register_phase},
                    source_delta=0,
                    profile=profile,
                    role_kind=BlockRoleKind.DRAIN,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                converted = core + next_prefetch + remainder
            drain_bodies.append(converted)
        if has_drain and not drain_bodies:
            drain_bodies = [[]]

        short_bodies = []
        short_body = parts.short_regions.get(SHORT, ())
        short_loops = [
            node for node in short_body if isinstance(node, Loop)
        ]
        if short_loops:
            for index in range(len(drain_bodies)):
                converted, _ = _convert_body(
                    short_loops[0].body,
                    gens,
                    deps,
                    {
                        **agent_environment,
                        short_loops[0].axis: index,
                    },
                    absolute=True,
                    profile=profile,
                    role_kind=BlockRoleKind.SHORT,
                    issue_axes=issue_axes,
                    source_issue_axes=source_issue_axes,
                )
                short_bodies.append(converted)

        drain_labels = [
            f"drain{index}" for index in range(len(drain_bodies))
        ]
        short_labels = [
            f"short{index}" for index in range(len(short_bodies))
        ]
        steady_labels = [
            "steady",
            *(
                f"steady{index}"
                for index in range(1, copy_count)
            ),
        ]
        exit_target = drain_labels[0] if drain_labels else "end"
        false_target = short_labels[0] if short_labels else exit_target
        guard_pred = _term_predicate(parts, variable, sub)
        peel_depth = (
            len(drain_bodies)
            if has_drain
            else _explicit_pipeline_depth(program)
        )
        if parts.guard is None:
            prologue_term = Goto(
                steady_labels[0] if variable else false_target
            )
        elif variable:
            prologue_term = CondGoto(
                guard_pred,
                steady_labels[0],
                false_target,
            )
        else:
            prologue_term = Goto(false_target)
        builder.add(Block(
            phase="prologue",
            block_role=BlockRole.prologue(peel_depth),
            body=[
                Mark("phase_boundary", {"phase": "prologue"}),
                *prologue,
            ],
            term=prologue_term,
        ))
        if isinstance(prologue_term, CondGoto):
            builder.edge(
                "prologue",
                prologue_term.t_target,
                _EdgeSemantics(
                    pred=parts.guard.pred,
                    phase_bind=_bind_all(gens, _Absolute(0)),
                ),
            )
            builder.edge(
                "prologue",
                prologue_term.f_target,
                _EdgeSemantics(
                    pred=Not(parts.guard.pred),
                    phase_bind=_bind_all(gens, _Absolute(0)),
                    exit=True,
                ),
            )
        else:
            builder.edge(
                "prologue",
                prologue_term.target,
                _EdgeSemantics(
                    phase_bind=_bind_all(gens, _Absolute(0))
                ),
            )

        for index, (label, body) in enumerate(
            zip(steady_labels, steady_bodies)
        ):
            last = index == copy_count - 1
            if last:
                term = counted_back_edge(
                    Trips(variable, sub),
                    steady_labels[0],
                    exit_target,
                )
            else:
                term = Goto(steady_labels[index + 1])
            builder.add(Block(
                phase=label,
                block_role=BlockRole.steady_copy(index, copy_count),
                body=[
                    Mark("phase_boundary", {"phase": label}),
                    *body,
                ],
                term=term,
            ))
            if last:
                latch_bind = _bind_all(
                    gens,
                    _Relative(steady_loop.axis, copy_count),
                )
                builder.edge(
                    label,
                    steady_labels[0],
                    _EdgeSemantics(
                        pred=steady_loop.hi - steady_loop.lo,
                        carried_axes=(steady_loop.axis,),
                        phase_bind=latch_bind,
                        latch=True,
                    ),
                )
                exit_bind = _bind_all(
                    gens,
                    _Relative(
                        steady_loop.axis,
                        copy_count,
                    ),
                )
                builder.edge(
                    label,
                    exit_target,
                    _EdgeSemantics(
                        pred=Not(steady_loop.hi - steady_loop.lo > 0),
                        carried_axes=(steady_loop.axis,),
                        phase_bind=exit_bind,
                        exit=True,
                    ),
                )
            else:
                builder.edge(
                    label,
                    steady_labels[index + 1],
                    _EdgeSemantics(
                        carried_axes=(copy_axis,),
                        phase_bind=_bind_all(
                            gens,
                            _Relative(copy_axis, 1),
                        ),
                    ),
                )

        for index, (label, body) in enumerate(
            zip(drain_labels, drain_bodies)
        ):
            target = (
                drain_labels[index + 1]
                if index + 1 < len(drain_labels)
                else "end"
            )
            builder.add(Block(
                phase=label,
                block_role=BlockRole.drain(index),
                body=[
                    Mark("phase_boundary", {"phase": label}),
                    *body,
                ],
                term=Goto(target),
            ))
            if index + 1 < len(drain_steps):
                axis = drain_steps[index].axis
                builder.edge(
                    label,
                    target,
                    _EdgeSemantics(
                        carried_axes=(axis,),
                        phase_bind=_bind_all(
                            gens,
                            _Relative(
                                axis,
                                _constant_difference(
                                    drain_steps[index + 1].value,
                                    drain_steps[index].value,
                                ),
                            ),
                        ),
                    ),
                )
            else:
                builder.edge(label, target, _EdgeSemantics())

        for index, (label, body) in enumerate(
            zip(short_labels, short_bodies)
        ):
            target = (
                short_labels[index + 1]
                if index + 1 < len(short_labels)
                else "end"
            )
            builder.add(Block(
                phase=label,
                block_role=BlockRole.short(index),
                body=[
                    Mark("phase_boundary", {"phase": label}),
                    *body,
                ],
                term=Goto(target),
                model_only=True,
            ))
            builder.edge(
                label,
                target,
                _EdgeSemantics(
                    phase_bind=_bind_all(
                        gens,
                        _Absolute(index + 1),
                    ),
                ),
            )

        gir = builder.finish()
        if profile is not None:
            gir.meta.update(profile.as_meta())
        return gir


@CfgPattern.register(priority=200)
class NestedPipeline(PipelinePhases):
    """Pipeline with an inner structural pipeline inside steady."""

    def match(self, fragment):
        parts = _pipeline_parts(fragment)
        if parts is None:
            return False
        steady = [
            node
            for node in parts.regions.get(STEADY, ())
            if isinstance(node, Loop)
        ]
        return bool(steady and _nested_parts(steady[0].body))


class LinearPhase(CfgPattern):
    """Fallback: one ordinary block for each Region."""

    def match(self, fragment):
        return True

    def emit(self, fragment, profile, *, include_dependencies=True):
        gens = _allocate_gens(fragment, profile)
        builder = CfgBuilder(gens)
        regions = _region_bodies(fragment)
        labels = [
            tag if isinstance(tag, str) else tag.name.lower()
            for tag, _body in regions
        ]
        builder.program.entry = labels[0]
        deps, issue_axes, source_issue_axes, environment = (
            _projection_inputs(fragment, profile, include_dependencies)
        )
        for index, ((tag, body), label) in enumerate(zip(regions, labels)):
            converted, symbolic = _convert_body(
                body,
                gens,
                deps,
                environment,
                profile=profile,
                role_kind=_role(tag).kind,
                issue_axes=issue_axes,
                source_issue_axes=source_issue_axes,
            )
            next_label = (
                labels[index + 1]
                if index + 1 < len(labels)
                else None
            )
            if symbolic:
                if len(symbolic) != 1:
                    raise RuntimeError(
                        "lowering supports one symbolic loop per block"
                    )
                loop = symbolic[0]
                variable, sub = _parameter_minus_constant(
                    loop.hi - loop.lo
                )
                exit_label = next_label or f"{label}_exit"
                term = counted_back_edge(
                    Trips(variable, sub),
                    label,
                    exit_label,
                )
            else:
                term = Goto(next_label) if next_label else Return()
            builder.add(Block(
                phase=label,
                block_role=_role(tag),
                body=converted,
                term=term,
            ))
            if isinstance(term, CondGoto):
                bind = _bind_all(
                    gens,
                    _Relative(symbolic[0].axis, 1),
                )
                builder.edge(
                    label,
                    term.t_target,
                    _EdgeSemantics(
                        pred=symbolic[0].hi - symbolic[0].lo,
                        carried_axes=(symbolic[0].axis,),
                        phase_bind=bind,
                        latch=True,
                    ),
                )
                builder.edge(
                    label,
                    term.f_target,
                    _EdgeSemantics(
                        carried_axes=(symbolic[0].axis,),
                        phase_bind=bind,
                        exit=True,
                    ),
                )
                if next_label is None:
                    builder.add(Block(
                        phase=exit_label,
                        block_role=BlockRole(),
                        body=[],
                        term=Return(),
                    ))
            elif isinstance(term, Goto):
                builder.edge(label, term.target, _EdgeSemantics())
        gir = builder.finish()
        if profile is not None:
            gir.meta.update(profile.as_meta())
        return gir


__all__ = [
    "CfgBuilder",
    "CfgPattern",
    "LinearPhase",
    "PipelinePhases",
    "NestedPipeline",
]
