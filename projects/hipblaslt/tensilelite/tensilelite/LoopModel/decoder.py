# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Theta frontend for the address-agnostic LoopIR."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import itertools

from . import geometry
from .loopir import (
    DS_LOAD,
    GLOBAL,
    IMMEDIATE,
    INPUT,
    OUTPUT,
    REGISTER,
    SHARED,
    TENSOR_LOAD,
    WAVE,
    Axis,
    CompletionClass,
    Compute,
    Cond,
    Effect,
    Expr,
    Loop,
    Movement,
    Operand,
    Param,
    Program,
    Transfer,
    WMMA,
    operations,
    substitute_operation,
)
from .quantities import (
    QuantityTable,
    _read_placement,
    _readahead_shift,
    group_ring_depth,
    loads_in_place,
    prefetch_distance_for,
    preloaded_tiles,
    reload_anchor,
    ring_positions,
)


READ_COMPLETION = CompletionClass("ds", WAVE)
LOAD_COMPLETION = CompletionClass("load", WAVE)


@dataclass(frozen=True)
class ThetaTargetProfile:
    """Target/lowering context deliberately kept outside LoopIR."""

    theta: object
    depths: object
    schedule: object
    read_prefetch: object
    read_advances: object
    read_issue_bindings: object
    read_signatures: object
    register_inplace: frozenset
    shared_inplace: frozenset
    copy_first: frozenset

    def shared_ring(self, operand: str) -> int:
        if self.theta.op(operand).trajectory.shared is None:
            return 0
        return max(1, int(self.depths.shared(operand, 1) or 1))

    def register_refill_in_place(self, operand: str) -> bool:
        """Whether the finalized read schedule reuses its physical register slot."""

        return operand in self.register_inplace

    def shared_refill_in_place(self, operand: str) -> bool:
        """Whether the finalized copy schedule overwrites its LDS generation."""

        return operand in self.shared_inplace

    def read_prefetch_steps(self, operation):
        return int(self.read_prefetch.get(operation._identity, 0))

    def read_advance(self, operation):
        return int(self.read_advances.get(operation._identity, 0))

    def read_issue(self, operation, environment):
        return tuple(
            (axis.name, int(value.evaluate(environment)))
            for axis, value in self.read_issue_bindings.get(
                operation._identity,
                (),
            )
        )

    def read_issue_axes(self, operation):
        return tuple(
            axis.name
            for axis, _value in self.read_issue_bindings.get(
                operation._identity,
                (),
            )
        )

    @staticmethod
    def read_signature(operation):
        return tuple(
            (
                transfer.local_tile.operand.name,
                tuple(
                    expression.render()
                    for expression in transfer.local_tile.indices
                ),
                tuple(
                    expression.render()
                    for expression in operation.effect_for(index).tile.indices
                ),
                operation.effect_for(index).where.render(),
            )
            for index, transfer in enumerate(operation.transfers)
        )

    def validate(self, program):
        for operation in operations(program):
            if not isinstance(operation, Movement) \
                    or operation.op is not DS_LOAD:
                continue
            if self.read_signature(operation) not in self.read_signatures.get(
                operation._identity,
                (),
            ):
                raise RuntimeError(
                    "LoopIR read was changed after target facts were finalized; "
                    "re-finalize the decoded schedule before lowering"
                )

    def register_location(
        self,
        operand: str,
        coordinate,
        prefetch_steps=0,
        copy_phase=0,
        placement_environment=None,
        issue_axes=(),
    ):
        descriptor = self.theta.op(operand)
        if descriptor.fragment is None:
            return 0, 0, 1
        environment = dict(coordinate)
        labels = tuple(descriptor.fragment.groups()) or ("g0",)
        try:
            group = int(geometry.group_index(self.theta, descriptor, environment))
        except Exception:
            group = 0
        group = min(max(0, group), len(labels) - 1)
        label = labels[group]
        template_key = (
            operand,
            label,
            int(prefetch_steps),
            tuple(issue_axes),
        )
        template = self._register_placement_templates.get(template_key)
        if template is None:
            slots, _source = _read_placement(
                self.theta,
                descriptor,
                self.depths,
                prefetch_steps=int(prefetch_steps),
                groups=(label,),
                plans=self.schedule,
                split_axes=tuple(issue_axes),
            )
            expression = slots[0][1]
            width = (
                int(expression.args[1])
                if expression.op == "mod" else 1
            )
            carries = geometry.vgpr_ring_carries(
                self.theta,
                descriptor,
                label,
                width,
                issue_axes,
            )
            positions = (
                ring_positions(
                    self.theta,
                    descriptor,
                    label,
                    width,
                    issue_axes,
                )
                if carries else 0
            )
            template = expression, width, carries, positions
            self._register_placement_templates[template_key] = template
        expression, width, carries, positions = template
        bindings = dict(placement_environment or environment)
        axes = tuple(sorted(
            expression.free_axes(),
            key=lambda axis: (axis.name, id(axis)),
        ))
        axis_values = []
        for axis in axes:
            value = bindings.get(axis.name, bindings.get(axis, 0))
            bindings[axis] = value
            bindings[axis.name] = value
            axis_values.append(int(value))
        key = (
            group,
            template_key,
            tuple(axis_values),
            int(copy_phase or 0) if carries else 0,
        )
        cached = self._register_locations.get(key)
        if cached is not None:
            return cached
        try:
            slot = int(expression.evaluate(bindings))
        except Exception:
            slot = 0
        if carries:
            phase = int(copy_phase or 0)
            slot = (
                slot
                + phase * positions
            ) % width
        result = group, slot, width
        self._register_locations[key] = result
        return result

    @cached_property
    def _register_locations(self):
        return {}

    @cached_property
    def _register_placement_templates(self):
        return {}

    def unit_index(self, operand: str, coordinate) -> int:
        coordinate_key = tuple(sorted(
            (getattr(key, "name", key), value)
            for key, value in dict(coordinate).items()
        ))
        key = operand, coordinate_key
        if key in self._unit_indices:
            return self._unit_indices[key]
        try:
            result = int(geometry.unit_tile_index(
                self.theta,
                self.theta.op(operand),
                dict(coordinate),
            ))
        except Exception:
            result = 0
        self._unit_indices[key] = result
        return result

    @cached_property
    def _unit_indices(self):
        return {}

    def bulk_bytes(self, operand: str) -> int:
        return self._bulk_bytes[operand]

    def fragment_regs(self, operand: str) -> int:
        return self._fragment_regs[operand]

    @cached_property
    def _bulk_bytes(self):
        return {
            descriptor.name: (
                int(geometry.operand_tile_bytes(self.theta, descriptor))
                // max(1, int(descriptor.split))
            )
            for descriptor in self.theta.operands
        }

    @cached_property
    def _fragment_regs(self):
        return {
            descriptor.name: (
                int(geometry.frag_regs(self.theta, descriptor))
                if descriptor.fragment is not None else 0
            )
            for descriptor in self.theta.operands
        }

    def region_index(self, operand: str, coordinate) -> int:
        coordinate_key = tuple(sorted(dict(coordinate).items()))
        key = operand, coordinate_key
        if key in self._region_indices:
            return self._region_indices[key]
        values = tuple(self.theta.op(operand).region_of(coordinate))
        if not values:
            self._region_indices[key] = 0
            return 0
        result = 0
        extents = {
            axis.name: max(1, int(axis.extent.constant_value))
            for axis in self.theta.inner_axes()
        }
        descriptor = self.theta.op(operand)
        for axis_name, value in zip(descriptor.region_axes, values):
            span = max(1, int(descriptor.region_span.get(axis_name, 1)))
            radix = max(1, extents.get(axis_name, 1) // span)
            result = result * radix + int(value)
        self._region_indices[key] = result
        return result

    @cached_property
    def _region_indices(self):
        return {}

    @cached_property
    def metadata(self) -> dict:
        inner = tuple(self.theta.inner_axes())
        reads = [
            (operand, operand.trajectory.fragment_fill)
            for operand in self.theta.operands
            if operand.trajectory.fragment_fill is not None
        ]
        coverage_factors = {
            operand.name: geometry.coverage_factors(
                self.theta,
                operand,
                movement.coverage,
            )
            for operand, movement in reads
            if movement.coverage is not None
        }
        axis_extents = {
            axis.name: int(axis.extent.constant_value)
            for axis in self.theta.inner_axes()
        }
        coverage_axes = {
            name: tuple(
                (axis, int(factor))
                for axis, factor in factors.items()
                if axis_extents.get(axis) == int(factor)
            )
            for name, factors in coverage_factors.items()
        }
        read_fold = {
            name: {
                axis: int(factor)
                for axis, factor in factors.items()
                if axis_extents.get(axis) != int(factor)
            }
            for name, factors in coverage_factors.items()
        }
        read_fold = {
            name: factors for name, factors in read_fold.items() if factors
        }
        metadata = {
            "buffer_depths": self.depths,
            "vgpr_subdivided": any(
                operand.fragment is not None
                and geometry.vgpr_group_axis(self.theta, operand) is not None
                for operand in self.theta.operands
            ),
            "inner_axis_order": [axis.name for axis in inner],
            "axis_extents": {
                axis.name: int(axis.extent.constant_value)
                for axis in inner
            },
            "summation_axes": sorted(geometry.summation_names(self.theta)),
            "free_axes": {
                operand.name: geometry.free_names(self.theta, operand)
                for operand in self.theta.operands
            },
            "register_layout": geometry.register_layout(
                self.theta,
                self.depths,
            ),
            "region_axes": {
                operand.name: tuple(operand.region_axes)
                for operand in self.theta.operands
            },
            "operand_regions": {
                operand.name: max(1, operand.split)
                for operand in self.theta.operands
            },
            "region_span": {
                operand.name: dict(operand.region_span)
                for operand in self.theta.operands
            },
            "fused_copy_groups": [
                tuple(group) for group in self.theta.fused_copy_groups
            ],
            "unit_regions": {
                key: regions
                for key, _members, regions in self.theta.movement_units()
            },
            "unit_member_regions": {
                key: {
                    member.name: max(1, member.split)
                    for member in members
                }
                for key, members, _regions in self.theta.movement_units()
            },
            "agent_distributed": {
                operand.name: self.theta.agent_distributed(operand.name)
                for operand in self.theta.operands
            },
            "wave_relative_regions": {
                operand.name
                for operand in self.theta.operands
                if operand.trajectory.shared is not None
                and operand.trajectory.shared.regions.wave_relative
            },
            "read_coverage": {
                operand.name: movement.coverage
                for operand, movement in reads
                if movement.coverage is not None
            },
            "coverage_axes": coverage_axes,
            "read_fold": read_fold,
            "mma_inputs": [
                operand.name
                for operand in self.theta.operands
                if operand.is_input and operand.fragment is not None
            ][:2],
            "mma_scales": [
                operand.name
                for operand in self.theta.operands
                if operand.is_input and operand.fragment is not None
            ][2:],
            "per_region_completion": bool(self.theta.per_region_completion),
            # What a ring must ADVANCE by each trip, which the emitted slots alone cannot say:
            # `verify_dataflow.check_ring_rotation` compares the realized shift against it.
            # Keyed by the group's INDEX, which is what a plan action carries.
            "ring_rotation": {
                operand.name: {
                    index: (
                        group_ring_depth(self.theta, operand, group, self.depths),
                        ring_positions(
                            self.theta, operand, group,
                            group_ring_depth(
                                self.theta, operand, group, self.depths)),
                    )
                    for index, group in enumerate(operand.fragment.groups())
                }
                for operand in self.theta.operands
                if operand.fragment is not None and not operand.is_output
                and operand.movements
            },
        }
        return metadata

    def as_meta(self) -> dict:
        return self.metadata


@dataclass(frozen=True)
class DecodedSchedule:
    program: Program
    profile: ThetaTargetProfile


@dataclass(frozen=True)
class ThetaOperationBundle:
    """Decoder-independent theta operations and target facts.

    ``body`` is the emitted iteration nest before phase Regions are created.
    Loop-shape assembly consumes only this value; it never reaches back into
    ``ThetaEmitter``.
    """

    theta: object
    quantities: QuantityTable
    params: tuple
    axes: tuple
    operands: tuple
    agents: tuple
    body: tuple
    axis_by_name: object
    operation_offsets: object
    operation_descriptors: object
    operation_groups: object
    read_operations: tuple
    read_operands: tuple
    copy_rank: object
    operand_order: object
    copy_first: frozenset
    needs_refill_schedule: bool
    read_retiming: object
    fill_reads: tuple
    suppressed_reads: object
    register_inplace: frozenset
    shared_inplace: frozenset
    shape_hint: str = ""

    @property
    def depths(self):
        return self.quantities.depths

    @property
    def schedule(self):
        return self.quantities.schedule

    def seed_program(self) -> Program:
        """Create a phase-free Program containing the emitted iteration nest."""

        return Program(
            self.params,
            self.axes,
            self.operands,
            self.body,
            self.agents,
        )


class ThetaProfileFactory:
    """Finalize target facts for an assembled or hand-authored LoopIR Program."""

    def __init__(self, bundle: ThetaOperationBundle):
        if not isinstance(bundle, ThetaOperationBundle):
            raise TypeError("profile factory requires a ThetaOperationBundle")
        self.bundle = bundle

    def profile(self, program: Program) -> ThetaTargetProfile:
        bundle = self.bundle
        final_reads = tuple(
            operation
            for operation in operations(program)
            if isinstance(operation, Movement) and operation.op is DS_LOAD
        )
        read_prefetch = {
            operation._identity: int(
                bundle.schedule.want(
                    bundle.operation_descriptors[operation._identity]
                )
                or 0
            )
            for operation in final_reads
        }
        read_advances = {
            operation._identity: int(
                bundle.read_retiming[operation._identity][0]
            )
            for operation in final_reads
        }
        read_issue_bindings = {
            operation._identity: ()
            for operation in final_reads
        }
        read_signatures = {}
        for operation in final_reads:
            read_signatures.setdefault(operation._identity, set()).add(
                ThetaTargetProfile.read_signature(operation)
            )
        return ThetaTargetProfile(
            bundle.theta,
            bundle.depths,
            bundle.schedule,
            read_prefetch,
            read_advances,
            read_issue_bindings,
            {
                identity: frozenset(signatures)
                for identity, signatures in read_signatures.items()
            },
            bundle.register_inplace,
            bundle.shared_inplace,
            bundle.copy_first,
        )

    def finalize(self, program: Program, *, verify=True) -> DecodedSchedule:
        if not isinstance(verify, bool):
            raise TypeError("decode verification flag must be a bool")
        if verify:
            program.check()
        return DecodedSchedule(program, self.profile(program))





def profile_for_program(theta, program: Program, quantities=None):
    """Build target facts for hand-authored LoopIR without invoking a shape."""

    if not isinstance(program, Program):
        raise TypeError("profile_for_program expects a LoopIR Program")
    quantities = quantities or QuantityTable(theta)
    depths = quantities.depths
    schedule = quantities.schedule
    final_reads = tuple(
        operation
        for operation in operations(program)
        if isinstance(operation, Movement) and operation.op is DS_LOAD
    )
    descriptors = {}
    for operation in final_reads:
        names = {
            transfer.local_tile.operand.name
            for transfer in operation.transfers
        }
        if len(names) != 1:
            raise RuntimeError(
                "one hand-authored DS_LOAD must name exactly one operand"
            )
        descriptors[operation._identity] = theta.op(next(iter(names)))

    read_prefetch = {}
    read_advances = {}
    read_signatures = {}
    for operation in final_reads:
        descriptor = descriptors[operation._identity]
        selected = schedule.want(descriptor)
        groups = tuple(descriptor.fragment.groups()) or ("g0",)
        realized = min(
            schedule.steps(descriptor, group, selected)
            for group in groups
        )
        read_prefetch[operation._identity] = int(selected)
        read_advances[operation._identity] = int(
            prefetch_distance_for(theta, descriptor, realized)
        )
        read_signatures[operation._identity] = frozenset(
            (ThetaTargetProfile.read_signature(operation),)
        )

    requested_steps = schedule.read_ahead_steps
    register_inplace = frozenset(
        operand.name
        for operand in theta.operands
        if operand.trajectory.fragment_fill is not None
        and any(
            depth < 2
            or loads_in_place(
                theta,
                operand,
                requested_steps,
                depths,
                groups=(group,),
                plans=schedule,
            )
            for group, depth in depths.groups_of(operand.name).items()
        )
    )
    chunk = theta.summation_chunk_name()
    shared_inplace = frozenset(
        operand.name
        for operand in theta.operands
        if operand.trajectory.shared is not None
        and (
            operand.trajectory.shared.ring_depth < 2
            or operand.trajectory.shared.ring_depth
            <= (
                theta.off_at(operand, TENSOR_LOAD, chunk)
                if chunk is not None else 0
            )
        )
    )
    copy_first = frozenset(
        operand.name
        for operand in theta.operands
        if operand.trajectory.shared is not None
        and quantities.copy_must_lead(operand)
    )
    return ThetaTargetProfile(
        theta,
        depths,
        schedule,
        read_prefetch,
        read_advances,
        {operation._identity: () for operation in final_reads},
        read_signatures,
        register_inplace,
        shared_inplace,
        copy_first,
    )


def _coverage_anchor(guard_axes, anchor, advance):
    """Where in its own coverage group a read fires: the leader, or the LAST member."""
    if not advance:
        return anchor
    return {**{name: step - 1 for name, step in guard_axes
               if step > 1 and name not in anchor},
            **anchor}


class ThetaEmitter:
    """Emit theta's phase-free operation and iteration nest."""

    def __init__(self, theta, quantities=None):
        self.theta = theta
        self.quantities = quantities or QuantityTable(theta)
        self.depths = self.quantities.depths
        self.schedule = self.quantities.schedule
        self._needs_refill_schedule = any(
            self.schedule.want(operand) > 0
            for operand in theta.operands
            if operand.trajectory.fragment_fill is not None
            and not operand.is_output
        )
        requested_steps = self.schedule.read_ahead_steps
        self._register_inplace = {
            (operand.name, group)
            for operand in theta.operands
            if operand.trajectory.fragment_fill is not None
            for group, depth in self.depths.groups_of(operand.name).items()
            if depth < 2 or loads_in_place(
                theta,
                operand,
                requested_steps,
                self.depths,
                groups=(group,),
                plans=self.schedule,
            )
        }
        chunk = theta.summation_chunk_name()
        self._shared_inplace = frozenset(
            operand.name
            for operand in theta.operands
            if operand.trajectory.shared is not None
            and (
                operand.trajectory.shared.ring_depth < 2
                or operand.trajectory.shared.ring_depth
                <= (
                    theta.off_at(operand, TENSOR_LOAD, chunk)
                    if chunk is not None else 0
                )
            )
        )
        self.copy_first = frozenset(
            operand.name
            for operand in theta.operands
            if operand.trajectory.shared is not None
            and self.quantities.copy_must_lead(operand)
        )
        self.params = []
        self.axes = []
        self.axis_by_name = {}
        self._declare_axes()
        self.wave_axis = None
        self.agents = ()
        if int(getattr(theta, "wave_count", 1) or 1) > 1:
            self.wave_axis = Axis("wave", int(theta.wave_count))
            self.agents = ((self.wave_axis, WAVE),)
        self.operands = {}
        self._declare_operands()
        self.operation_offsets = {}
        self.operation_operand = {}
        self.operation_groups = {}
        self.copy_completions = {}
        self._operand_order = {
            operand.name: index for index, operand in enumerate(theta.operands)
        }
        levels = [
            axis.name for axis in theta.inner_axes()
            if axis.name not in theta.wave_served_axes()
        ]
        self._level_positions = {name: index for index, name in enumerate(levels)}
        copy_operands = [
            operand for operand in theta.operands
            if operand.trajectory.shared_fill is not None
        ]

        def copy_priority(operand):
            unit = next(
                (
                    members for _key, members, _regions in theta.movement_units()
                    if operand in members
                ),
                [operand],
            )
            return (
                min(self._read_site(member) for member in unit),
                sum(
                    geometry.operand_tile_bytes(theta, member)
                    // max(1, member.split)
                    for member in unit
                ),
                self._operand_order[operand.name],
            )

        self.copy_operands = tuple(sorted(copy_operands, key=copy_priority))
        self.copy_rank = {}
        for rank, operand in enumerate(self.copy_operands):
            key = next(
                (
                    key for key, members, _regions in theta.movement_units()
                    if operand in members
                ),
                (operand.name,),
            )
            for name in key:
                self.copy_rank.setdefault(name, rank)
        self.read_operands = tuple(
            operand for operand in theta.operands
            if operand.trajectory.fragment_fill is not None
            and not operand.is_output
        )
        self.read_level = {
            operand.name: geometry.operand_level(theta, operand, DS_LOAD)
            for operand in self.read_operands
        }
        self.inner_levels = tuple(
            descriptor for descriptor in theta.inner_axes()
            if descriptor.name not in theta.wave_served_axes()
        )
        self.read_operands = tuple(sorted(
            self.read_operands,
            key=self._read_issue_priority_descriptor,
        ))
        wmma_axes = (
            {
                axis
                for operand in theta.output_operands()
                for axis in geometry.presence(theta, operand)
            }
            | set(geometry.summation_names(theta))
        )
        self.leaf_axis = next(
            (
                descriptor.name
                for descriptor in reversed(self.inner_levels)
                if descriptor.name in wmma_axes
            ),
            self.inner_levels[-1].name if self.inner_levels else None,
        )
        self._read_cache = {}
        self._compute_cache = None
        self._emission = None

    def _declare_axes(self):
        runtime = 0
        for descriptor in self.theta.ord:
            static_extent = descriptor.extent.constant_value
            if static_extent is not None and int(static_extent) > 0:
                extent = int(static_extent)
            else:
                name = "T" if runtime == 0 else f"{descriptor.name}_extent"
                extent = Param(name)
                self.params.append(extent)
                runtime += 1
            axis = Axis(descriptor.name, extent)
            self.axes.append(axis)
            self.axis_by_name[descriptor.name] = axis

    def _operand_axis_names(self, descriptor):
        names = []
        if descriptor.is_input:
            names.extend(axis.name for axis in self.theta.outer_axes())
        names.extend(geometry.presence(self.theta, descriptor))
        return tuple(dict.fromkeys(name for name in names if name in self.axis_by_name))

    def _declare_operands(self):
        for descriptor in self.theta.operands:
            self.operands[descriptor.name] = Operand(
                descriptor.name,
                tuple(
                    self.axis_by_name[name]
                    for name in self._operand_axis_names(descriptor)
                ),
                OUTPUT if descriptor.is_output else INPUT,
            )

    def _tile(self, descriptor, offsets=None, replacements=None):
        offsets = dict(offsets or ())
        replacements = dict(replacements or ())
        operand = self.operands[descriptor.name]
        return operand[tuple(
            (axis + int(offsets.get(axis.name, 0) or 0)).substitute(replacements)
            for axis in operand.axes
        )]

    def _effect(
        self,
        descriptor,
        local_tile,
        *,
        semantic_tile=None,
        region=None,
    ):
        """Ask the frontend wiring for this explicit semantic effect."""

        tile = semantic_tile or local_tile
        if descriptor.effect is not None:
            return descriptor.effect(tile, self.wave_axis, region)
        return Effect(tile)

    def _read_tiles(self, descriptor):
        """The tiles ONE read of `descriptor` fills -- theta's merge, as the expression it is."""
        tile = self._tile(descriptor)
        movement = descriptor.trajectory.fragment_fill
        coverage = movement.coverage if movement is not None else None
        return tuple(
            tile.operand[indices]
            for indices in geometry.coverage_tile_group(
                self.theta, descriptor, coverage, tile
            )
        )

    def _movement(self, descriptor, movement):
        op = movement.op
        tiles = (
            (self._tile(descriptor),)
            if movement.op is TENSOR_LOAD
            else self._read_tiles(descriptor)
        )
        operation = Movement(
            op,
            tuple(
                Transfer(
                    tile,
                    movement.source.space,
                    movement.destination.space,
                    effect=self._effect(descriptor, tile),
                )
                for tile in tiles
            ),
            (
                self._copy_completion((descriptor.name,), 0)
                if movement.op is TENSOR_LOAD
                else READ_COMPLETION
                if movement.src is SHARED
                else LOAD_COMPLETION
            ),
        )
        self.operation_offsets[operation._identity] = dict(movement.offsets or {})
        self.operation_operand[operation._identity] = descriptor
        return operation

    def copy_steps(self, key, members, region_count):
        """`(region, members moving together)` in issue order, one entry per tensor_load.

        ONE fuse group for this unit fuses the whole walk: every region carries every member that
        owns it, so a member with fewer regions drops off the end.  SEVERAL groups name the steps
        instead -- the first cooperative, each later one its own movement for the backend to
        bracket -- issued earlier-read operand first, and a member's region is how many earlier
        steps already moved it.
        """
        by_name = {member.name: member for member in members}
        groups = [g for g in self.theta.fused_copy_groups if set(g) <= set(key)]
        if len(groups) < 2:
            return [(region, [m for m in members if region < max(1, int(m.split))])
                    for region in range(max(1, int(region_count)))]
        steps, moved = [], {}
        for group in groups[:1] + sorted(groups[1:], key=lambda g: min(
                (self._read_site(by_name[n]), self._operand_order[n])
                for n in g if n in by_name)):
            moving = [by_name[n] for n in group
                      if n in by_name and moved.get(n, 0) < max(1, int(by_name[n].split))]
            if not moving:
                continue
            region = max(moved.get(member.name, 0) for member in moving)
            steps.append((region, moving))
            for member in moving:
                moved[member.name] = region + 1
        return steps

    def _read_site(self, descriptor):
        """Where this operand's LDS read sits in the nest; -1 is outside every level.

        Smaller is earlier: an operand read at an outer level is reached before one read inside it.
        """
        return self._level_positions.get(
            geometry.operand_level(self.theta, descriptor, DS_LOAD), -1)

    def _copy_completion(self, unit, region):
        key = (
            tuple(unit),
            int(region) if self.theta.per_region_completion else None,
        )
        return self.copy_completions.setdefault(
            key,
            CompletionClass("tensor", WAVE),
        )

    def _nested(self, node, axis_names):
        body = (node,)
        for descriptor in reversed(self.theta.inner_axes()):
            if descriptor.name not in axis_names:
                continue
            axis = self.axis_by_name[descriptor.name]
            body = (Loop(axis, 0, axis.extent, body),)
        return body

    def _movement_axes(self, descriptor, movement):
        if movement.op is TENSOR_LOAD:
            return set(descriptor.region_axes)
        try:
            return {
                axis.name
                for axis in geometry.presence_axes(
                    self.theta,
                    descriptor,
                    hop=movement,
                )
            }
        except Exception:
            return set(self._operand_axis_names(descriptor))

    def _copy_nodes(self):
        by_name = {operand.name: operand for operand in self.theta.operands}
        output = []
        handled = set()
        units = list(self.theta.movement_units())
        units.sort(key=lambda unit: min(
            self.copy_rank.get(member.name, len(self.copy_rank))
            for member in unit[1]
        ))

        def region_values(member, region):
            result = {}
            value = int(region)
            for name in reversed(tuple(member.region_axes)):
                axis = self.axis_by_name[name]
                span = max(1, int(member.region_span.get(name, 1)))
                radix = max(
                    1,
                    int(axis.extent.constant_value) // span,
                )
                result[axis] = (value % radix) * span
                value //= radix
            return result

        for _key, members, region_count in units:
            members = [
                member for member in members
                if member.name in by_name
                and member.trajectory.shared_fill is not None
            ]
            if not members:
                continue
            driver = max(members, key=lambda member: max(1, member.split))
            active = set(driver.region_axes)
            for region, moving in self.copy_steps(_key, members, region_count):
                transfers = []
                for member in moving:
                    movement = member.trajectory.shared_fill
                    local_tile = self._tile(
                        member,
                        replacements=region_values(member, region),
                    )
                    semantic_tile = self._tile(member)
                    covered_axes = tuple(
                        axis for axis in local_tile.operand.axes
                        if axis.name in active
                        and axis.name not in member.region_axes
                        and axis.extent.constant_value is not None
                        and int(axis.extent.constant_value) > 1
                    )
                    covered_values = tuple(
                        range(int(axis.extent.constant_value))
                        for axis in covered_axes
                    )
                    for values in (
                        itertools.product(*covered_values)
                        if covered_values else ((),)
                    ):
                        covered_by_id = {
                            id(axis): value
                            for axis, value in zip(covered_axes, values)
                        }
                        member_tile = (
                            local_tile.operand[tuple(
                                (
                                    Expr.constant(covered_by_id[id(operand_axis)])
                                    if id(operand_axis) in covered_by_id
                                    else expression
                                )
                                for operand_axis, expression in zip(
                                    local_tile.operand.axes,
                                    local_tile.indices,
                                )
                            )]
                            if covered_axes else local_tile
                        )
                        semantic_member = (
                            semantic_tile.operand[tuple(
                                (
                                    Expr.constant(covered_by_id[id(operand_axis)])
                                    if id(operand_axis) in covered_by_id
                                    else expression
                                )
                                for operand_axis, expression in zip(
                                    semantic_tile.operand.axes,
                                    semantic_tile.indices,
                                )
                            )]
                            if covered_axes else semantic_tile
                        )
                        transfers.append(Transfer(
                            member_tile,
                            movement.source.space,
                            movement.destination.space,
                            effect=self._effect(
                                member,
                                member_tile,
                                semantic_tile=semantic_member,
                                region=region,
                            ),
                        ))
                    handled.add(member.name)
                if transfers:
                    operation = Movement(
                        TENSOR_LOAD,
                        tuple(transfers),
                        self._copy_completion(
                            tuple(member.name for member in members),
                            region,
                        ),
                    )
                    offsets = {}
                    for member in members:
                        offsets.update(dict(
                            member.trajectory.shared_fill.offsets or {}
                        ))
                    self.operation_offsets[operation._identity] = offsets
                    output.append(operation)
        for descriptor in self.copy_operands:
            movement = descriptor.trajectory.shared_fill
            if movement is None or descriptor.name in handled:
                continue
            operation = self._movement(descriptor, movement)
            output.extend(self._nested(
                operation,
                self._movement_axes(descriptor, movement),
            ))
        return tuple(output)

    def _reads_for_operand(self, descriptor):
        cached = self._read_cache.get(descriptor.name)
        if cached is not None:
            return cached
        movement = descriptor.trajectory.fragment_fill
        groups = tuple(descriptor.fragment.groups()) or ("g0",)
        values = []
        for group in groups:
            operation = self._movement(descriptor, movement)
            self.operation_groups[operation._identity] = (group,)
            values.append(operation)
        values = tuple(values)
        self._read_cache[descriptor.name] = values
        return values

    def _compute_node(self):
        if self._compute_cache is not None:
            return self._compute_cache
        reads = []
        writes = []
        read_names = {descriptor.name for descriptor in self.read_operands}
        for descriptor in self.theta.operands:
            if descriptor.name not in read_names:
                continue
            access = self._tile(descriptor)
            reads.extend(
                access for _group in (
                    tuple(descriptor.fragment.groups()) or ("g0",)
                )
            )
        for descriptor in self.theta.output_operands():
            if descriptor.fragment is not None:
                writes.append(self._tile(descriptor))
        self._compute_cache = Compute(
            WMMA,
            tuple(reads),
            tuple(writes),
            IMMEDIATE,
        )
        return self._compute_cache

    def _refill_split_axes(self, descriptor):
        """Issue-axis duplication is not a refill schedule."""
        return ()

    def _read_issue_priority_descriptor(self, descriptor):
        groups = tuple(descriptor.fragment.groups()) or ("g0",)
        wanted = self.schedule.want(descriptor)
        depth = min(
            self.schedule.steps(descriptor, group, wanted)
            for group in groups
        )
        advance, strides, span, extents = _readahead_shift(
            self.theta,
            descriptor,
            depth,
            self.depths,
            plans=self.schedule,
            split_axes=self._refill_split_axes(descriptor),
        )
        coverage = geometry.read_coverage(self.theta, descriptor)
        varying = set(geometry.varying_axes(self.theta, descriptor))
        environment = {
            axis.name: 0 for axis in self.theta.inner_axes()
        }
        coordinate = tuple(
            int(geometry._shifted_coord(
                self.theta,
                axis,
                advance,
                strides,
                span,
                extents,
                coverage,
            ).evaluate(environment))
            if axis.name in varying else 0
            for axis in self.theta.inner_axes()
        )
        width = min(
            max(1, int(self.depths.get(descriptor.name, group)))
            for group in groups
        )
        return (
            coordinate,
            self.copy_rank.get(descriptor.name, len(self.copy_rank)),
            geometry.frag_regs(self.theta, descriptor),
            depth,
            width,
            self._operand_order[descriptor.name],
        )

    def _read_guard_axes(self, descriptor, depth):
        varying = set(geometry.varying_axes(self.theta, descriptor))
        split = set(self._refill_split_axes(descriptor))
        values = [
            (axis.name, 0)
            for axis in self.inner_levels[:depth]
            if axis.name not in varying and axis.name not in split
        ]
        coverage = geometry.read_coverage(self.theta, descriptor)
        values.extend(
            (axis.name, int(coverage[axis.name]))
            for axis in self.inner_levels
            if axis.name in coverage
        )
        return tuple(dict(values).items())

    def _read_coverage_guard(self, descriptor):
        """The leader condition the per-axis factors could not state, or None."""
        movement = descriptor.trajectory.fragment_fill
        coverage = movement.coverage if movement is not None else None
        named = 1
        for factor in geometry.coverage_factors(self.theta, descriptor, coverage).values():
            named *= int(factor)
        return geometry.coverage_leader_expr(
            self.theta, descriptor, coverage, self.axis_by_name, named
        )

    def _guard_read(self, node, guard_axes, values, leader=None):
        body = (node,)
        if leader is not None:
            body = (Cond(leader == 0, body, ()),)
        for name, step in reversed(guard_axes):
            axis = self.axis_by_name[name]
            expression = axis % step if step > 1 else axis
            body = (Cond(expression == int(values.get(name, 0)), body, ()),)
        return body[0]

    def _reload_cycle(self, descriptor, groups):
        selected = tuple(groups or descriptor.fragment.groups())
        width = min(
            group_ring_depth(
                self.theta, descriptor, group, self.depths
            )
            for group in selected
        )
        # The cycle is compared against `advance`, which `_readahead_shift` states in the frame
        # the ring rotates in: CARRIERS once reads are merged, tile positions otherwise.
        unit = (geometry.carrier_capacity(self.theta, descriptor)
                if geometry.carrier_ring(self.theta, descriptor)
                else geometry.group_register_positions(self.theta, descriptor))
        return max(1, width * unit)

    def _read_anchor(self, descriptor, groups, depth, invariant):
        if not invariant:
            return {}
        wanted = {}
        for group in (groups or descriptor.fragment.groups()):
            positions = reload_anchor(
                self.theta,
                descriptor,
                group,
                max(1, self.depths.get(descriptor.name, group)),
                depth,
            )
            if positions is None:
                return {}
            for coordinate in positions.values():
                for name, value in coordinate.items():
                    if name in invariant and value:
                        wanted.setdefault(name, value)
        return wanted

    def _place_read(self, operation, depth):
        descriptor = self.operation_operand[operation._identity]
        groups = self.operation_groups.get(operation._identity)
        advance, span, position, _replacements = self._retime_read(operation)
        guard_axes = self._read_guard_axes(descriptor, depth)
        leader = self._read_coverage_guard(descriptor)
        invariant = {name for name, step in guard_axes if step == 0}
        reload_cycle = self._reload_cycle(descriptor, groups)
        remainder = advance % reload_cycle if advance else 0
        # Only the INNERMOST broadcast axis may defer: deferring across an outer one moves the
        # read past the consumers of every inner iteration, so the refill lands after the use it
        # feeds whenever the read runs less than a full ring ahead.
        innermost = next((name for name, _step in reversed(guard_axes) if name in invariant), None)
        late_values = {
            name: (max(0, int(self.axis_by_name[name].extent.constant_value) - 1)
                   if name == innermost else 0)
            for name in invariant
        }
        if remainder and invariant:
            selected = tuple(groups or descriptor.fragment.groups())
            carries = any(
                geometry.vgpr_ring_carries(
                    self.theta,
                    descriptor,
                    group,
                    group_ring_depth(
                        self.theta, descriptor, group, self.depths
                    ),
                )
                for group in selected
            )
            guard_cycle = (
                max(reload_cycle, span)
                if carries and not self._refill_split_axes(descriptor)
                else reload_cycle
            )
            nowrap = position % guard_cycle < reload_cycle - remainder
            return (
                Cond(
                    nowrap,
                    (Cond(
                        position + advance < span,
                        # The SHORT arm collapses this to its THEN body, which is the warm-up
                        # it needs: no earlier generation exists there, so the group's leader
                        # must write before the first member is read.
                        (self._guard_read(operation, guard_axes, {}, leader),),
                        (self._guard_read(
                            operation, guard_axes,
                            _coverage_anchor(guard_axes, {}, advance), leader),),
                    ),),
                    (self._guard_read(operation, guard_axes, late_values, leader),),
                ),
                True,
            )
        if advance >= reload_cycle and not remainder and invariant:
            anchor = late_values
        else:
            anchor = self._read_anchor(
                descriptor, groups, advance, invariant
            )
        late = _coverage_anchor(guard_axes, anchor, advance)
        if late == anchor:
            return (
                self._guard_read(operation, guard_axes, anchor, leader),
                bool(advance),
            )
        return (
            Cond(
                position + advance < span,
                (self._guard_read(operation, guard_axes, anchor, leader),),
                (self._guard_read(operation, guard_axes, late, leader),),
            ),
            bool(advance),
        )

    def _emit_suppressed_read(self, operation):
        descriptor = self.operation_operand[operation._identity]
        groups = self.operation_groups.get(operation._identity)
        advance, span, position, replacements = self._retime_read(operation)
        # The legacy recipe built this guard after the common retiming pass, so
        # the replacement inserted into the final drain must carry the shifted
        # tile expressions too.  Keeping the original operation here silently
        # restored an unretimed read only on the suppressed final-drain path.
        operation = substitute_operation(operation, replacements)
        depth = next(
            (
                index for index, axis in enumerate(self.inner_levels)
                if axis.name == self.read_level[descriptor.name]
            ),
            None,
        )
        if depth is None:
            return operation
        guard_axes = self._read_guard_axes(descriptor, depth)
        leader = self._read_coverage_guard(descriptor)
        invariant = {name for name, step in guard_axes if step == 0}
        anchor = self._read_anchor(
            descriptor,
            groups,
            advance,
            invariant,
        )
        node = self._guard_read(operation, guard_axes, anchor, leader)
        return Cond(
            position + advance < span,
            (node,),
            (),
        )

    def _inner_nest(self):
        if not self.inner_levels:
            return (self._compute_node(),)

        by_level = {descriptor.name: [] for descriptor in self.inner_levels}
        head = []
        for descriptor in self.read_operands:
            target = by_level.get(self.read_level[descriptor.name], head)
            target.extend(self._reads_for_operand(descriptor))

        def build(depth):
            descriptor = self.inner_levels[depth]
            candidates = by_level[descriptor.name]
            leading = []
            trailing = []
            for operation in candidates:
                node, runs_ahead = self._place_read(operation, depth)
                (trailing if runs_ahead else leading).append(node)
            body = list(leading)
            if descriptor.name == self.leaf_axis:
                body.append(self._compute_node())
            if depth + 1 < len(self.inner_levels):
                body.append(build(depth + 1))
            body.extend(trailing)
            axis = self.axis_by_name[descriptor.name]
            return Loop(axis, 0, axis.extent, tuple(body))

        return tuple(head) + (build(0),)

    def _store_nodes(self):
        output = []
        for descriptor in self.theta.operands:
            if not descriptor.is_output:
                continue
            for movement in descriptor.movements:
                operation = self._movement(descriptor, movement)
                output.extend(self._nested(
                    operation,
                    set(self._operand_axis_names(descriptor)),
                ))
        return tuple(output)

    def _emit_iteration_tree(self):
        body = self._copy_nodes() + self._inner_nest() + self._store_nodes()
        for descriptor in reversed(self.theta.outer_axes()):
            axis = self.axis_by_name[descriptor.name]
            body = (Loop(axis, 0, axis.extent, body),)
        return body

    def _runs_ahead(self, operation):
        descriptor = self.operation_operand.get(operation._identity)
        return (
            isinstance(operation, Movement)
            and operation.op is DS_LOAD
            and descriptor is not None
            and int(self.schedule.want(descriptor) or 0) > 0
        )

    def _retime_read(self, operation):
        identity = operation._identity
        cached = self._retimed_reads.get(identity)
        if cached is not None:
            return cached
        descriptor = self.operation_operand.get(operation._identity)
        if descriptor is None or not self._runs_ahead(operation):
            result = 0, 1, 0, {}
            self._retimed_reads[identity] = result
            return result
        groups = self.operation_groups.get(operation._identity)
        wanted = self.schedule.want(descriptor)
        depth = min(
            self.schedule.steps(descriptor, group, wanted)
            for group in (groups or descriptor.fragment.groups())
        )
        advance, strides, span, extents = _readahead_shift(
            self.theta,
            descriptor,
            depth,
            self.depths,
            groups=groups,
            plans=self.schedule,
            split_axes=self._refill_split_axes(descriptor),
        )
        coverage = geometry.read_coverage(self.theta, descriptor)
        position = Expr.constant(0)
        for name, coefficient in strides.items():
            axis = self.axis_by_name[name]
            position = position + coefficient * (
                axis // max(1, int(coverage.get(name, 1)))
            )
        shifted = position + int(advance)
        replacements = {}
        for name, stride in strides.items():
            axis = self.axis_by_name[name]
            extent = max(1, int(extents.get(name, 1)))
            fold = max(1, int(coverage.get(name, 1)))
            digit = (shifted // max(1, int(stride))) % extent
            replacements[axis] = fold * digit if fold > 1 else digit
        outer = self.theta.reduction_chunk_mode()
        if outer is not None and outer.name in self.axis_by_name:
            axis = self.axis_by_name[outer.name]
            replacements[axis] = axis + shifted // max(1, int(span))
        result = int(advance), max(1, int(span)), position, replacements
        self._retimed_reads[identity] = result
        return result

    @cached_property
    def _retimed_reads(self):
        return {}

    def _emit_fill_reads(self):
        events = []
        axis_names = tuple(axis.name for axis in self.theta.inner_axes())
        for descriptor in self.read_operands:
            hop_coverage = descriptor.trajectory.fragment_fill.coverage
            coverage = (
                geometry.coverage_factors(
                    self.theta, descriptor, hop_coverage
                )
                if hop_coverage is not None else {}
            )
            seen_carriers = set()
            coordinates = preloaded_tiles(
                self.theta,
                descriptor,
                self.schedule.want(descriptor),
                self.depths,
                self.schedule,
            )
            operations_for_operand = self._reads_for_operand(descriptor)
            for ordinal, coordinate in enumerate(coordinates):
                carrier = tuple(
                    (
                        name,
                        int(coordinate.get(name, 0))
                        // max(1, int(coverage.get(name, 1))),
                    )
                    for name in axis_names
                )
                # The per-axis divisors only name the merge while a group lines up with one
                # axis; the expression answers whatever digits the nest is cut into.
                merged = geometry.coverage_carrier_of(
                    self.theta, descriptor, hop_coverage, coordinate
                )
                if merged is not None:
                    carrier = tuple(
                        (name, value) for name, value in carrier
                        if name not in dict(
                            geometry.coverage_candidate_axes(self.theta, descriptor)
                        )
                    ) + (("<merge>", merged),)
                if carrier in seen_carriers:
                    continue
                seen_carriers.add(carrier)
                try:
                    group = geometry.group_index(
                        self.theta,
                        descriptor,
                        coordinate,
                    )
                except Exception:
                    group = 0
                group = min(max(0, int(group)), len(operations_for_operand) - 1)
                operation = substitute_operation(
                    operations_for_operand[group],
                    {
                        self.axis_by_name[name]: value
                        for name, value in coordinate.items()
                        if name in self.axis_by_name
                    },
                )
                use = tuple(int(coordinate.get(name, 0)) for name in axis_names)
                groups = tuple(descriptor.fragment.groups()) or ("g0",)
                width = min(
                    max(1, int(self.depths.get(descriptor.name, group)))
                    for group in groups
                )
                events.append((
                    use,
                    self.copy_rank.get(descriptor.name, len(self.copy_rank)),
                    geometry.frag_regs(self.theta, descriptor),
                    0,
                    width,
                    self._operand_order[descriptor.name],
                    ordinal,
                    operation,
                ))
        events.sort(key=lambda event: event[:-1])
        return tuple(event[-1] for event in events)

    def emit_copy_nest(self):
        """Emit only the global-to-shared movement nest."""

        return self._copy_nodes()

    def emit(self) -> ThetaOperationBundle:
        """Emit the phase-free iteration nest and immutable assembly facts."""

        if self._emission is not None:
            return self._emission
        body = self._emit_iteration_tree()
        read_operations = tuple(
            operation
            for descriptor in self.read_operands
            for operation in self._reads_for_operand(descriptor)
        )
        retiming = {
            operation._identity: self._retime_read(operation)
            for operation in read_operations
        }
        suppressed = {
            operation._identity: self._emit_suppressed_read(operation)
            for operation in read_operations
            if self._runs_ahead(operation)
        }
        self._emission = ThetaOperationBundle(
            theta=self.theta,
            quantities=self.quantities,
            params=tuple(self.params),
            axes=tuple(self.axes),
            operands=tuple(self.operands.values()),
            agents=self.agents,
            body=body,
            axis_by_name=dict(self.axis_by_name),
            operation_offsets={
                identity: dict(offsets)
                for identity, offsets in self.operation_offsets.items()
            },
            operation_descriptors=dict(self.operation_operand),
            operation_groups=dict(self.operation_groups),
            read_operations=read_operations,
            read_operands=tuple(self.read_operands),
            copy_rank=dict(self.copy_rank),
            operand_order=dict(self._operand_order),
            copy_first=self.copy_first,
            needs_refill_schedule=self._needs_refill_schedule,
            read_retiming=retiming,
            fill_reads=self._emit_fill_reads(),
            suppressed_reads=suppressed,
            register_inplace=frozenset(
                operand for operand, _group in self._register_inplace
            ),
            shared_inplace=self._shared_inplace,
        )
        return self._emission

def decode_theta(theta, *, verify=True) -> DecodedSchedule:
    """Build a schedule, checking its Program unless the caller already did."""

    from .skeleton import LoopSkeleton

    return LoopSkeleton(theta).build(verify=verify)
