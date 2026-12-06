# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Authoritative LoopModel quantities, schedule decisions, and timeline policy."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product as cartesian_product
from math import gcd
from typing import Any, Mapping, Optional

from . import geometry
from .loopir import DS_LOAD, SHARED, TENSOR_LOAD


# --- named scalar policy -------------------------------------------------------------------


def concurrent_regions(theta, operand) -> int:
    """C — storage regions simultaneously live for this operand."""
    order = [axis.name for axis in theta.inner_axes()]
    extents = {
        axis.name: int(axis.extent.constant_value)
        for axis in theta.inner_axes()
    }
    varying = set(geometry.varying_axes(theta, operand))
    invariant = [
        index
        for index, name in enumerate(order)
        if name not in varying and max(1, extents.get(name, 1)) > 1
    ]
    if not invariant:
        return 1
    outermost = min(invariant)
    span = getattr(operand, "region_span", {}) or {}
    live = 1
    for name in (getattr(operand, "region_axes", ()) or ()):
        if name in order and order.index(name) > outermost:
            live *= max(
                1,
                max(1, int(extents.get(name, 1)))
                // max(1, int(span.get(name, 1))),
            )
    return max(1, live)


def group_live_peak(theta, operand, group, post_war=True, off=None) -> int:
    """Live PU-sized slots for one group under the current refill policy."""
    if off is None:
        if post_war:
            return concurrent_regions(theta, operand)
        off = prefetch_distance_for(
            theta,
            operand,
            requested_read_ahead(theta, operand),
            (group,),
        )
    if off <= 0:
        return 1
    stride = geometry.group_register_positions(theta, operand)
    return (
        1 + -(-int(off) // max(1, stride))
    ) * concurrent_regions(theta, operand)


def derived_group_reuse_floor(theta, operand, group) -> int:
    """Reuse floor derived from the operand's unprefetched lifetime windows."""
    cache = getattr(theta, "_derived_group_reuse_floor_cache", None)
    if cache is None:
        cache = {}
        setattr(theta, "_derived_group_reuse_floor_cache", cache)
    cache_key = (
        operand.name,
        tuple(operand.fragment.groups()),
        getattr(operand.fragment, "grouping_mode", None),
        group,
    )
    if cache_key in cache:
        return cache[cache_key]
    labels = operand.fragment.groups()
    group_number = labels.index(group) if group in labels else 0
    axes = [axis.name for axis in geometry.presence_axes(theta, operand)]
    intervals = {}
    for time, step in enumerate(geometry._inner_steps(theta)):
        coord = {name: step.get(name, 0) for name in axes}
        if geometry.group_index(theta, operand, coord) != group_number:
            continue
        source = tuple(coord[name] for name in axes)
        first, _last = intervals.get(source, (time, time))
        intervals[source] = (first, time)

    maximum = geometry._ring_period(theta, operand)
    for width in range(1, maximum + 1):
        slot = geometry.ring_slot(theta, operand, group, width)
        by_register = {}
        for source, live in intervals.items():
            coord = dict(zip(axes, source))
            register_key = (
                slot.evaluate(coord),
                geometry.unit_tile_index(theta, operand, coord),
            )
            by_register.setdefault(register_key, []).append(live)
        if all(
            previous[1] < current[0]
            for lives in by_register.values()
            for previous, current in zip(
                sorted(lives),
                sorted(lives)[1:],
            )
        ):
            cache[cache_key] = width
            return width
    cache[cache_key] = maximum
    return maximum


def group_reuse_floor(
    theta,
    operand,
    group,
    charge_lead=True,
    lead=None,
) -> int:
    """Smallest ring retaining one read across every consumer pass."""
    if geometry.vgpr_group_axis(theta, operand) is None:
        return derived_group_reuse_floor(theta, operand, group)
    cache = getattr(theta, "_group_reuse_floor_cache", None)
    if cache is None:
        cache = {}
        setattr(theta, "_group_reuse_floor_cache", cache)
    cache_key = (
        operand.name,
        tuple(operand.fragment.groups()),
        getattr(operand.fragment, "grouping_mode", None),
        group,
        charge_lead,
        lead,
    )
    if cache_key in cache:
        return cache[cache_key]
    labels = operand.fragment.groups()
    group_number = labels.index(group) if group in labels else 0
    axes = [axis.name for axis in geometry.presence_axes(theta, operand)]
    intervals = {}
    for time, step in enumerate(geometry._inner_steps(theta)):
        coord = {name: step.get(name, 0) for name in axes}
        if geometry.group_index(theta, operand, coord) != group_number:
            continue
        source = tuple(coord[name] for name in axes)
        first, _last = intervals.get(source, (time, time))
        intervals[source] = (first, time)

    maximum = geometry._ring_period(theta, operand)
    read_order = sorted(intervals, key=lambda source: intervals[source][0])
    at = {source: index for index, source in enumerate(read_order)}
    if lead is None:
        lead = prefetch_distance_for(
            theta,
            operand,
            requested_read_ahead(theta, operand),
            (group,),
        )
    in_flight = max(1, int(lead) + 1)
    for width in range(1, maximum + 1):
        slot = geometry.ring_slot(theta, operand, group, width)
        by_register = {}
        for source, live in intervals.items():
            coord = dict(zip(axes, source))
            register_key = (
                slot.evaluate(coord),
                geometry.unit_tile_index(theta, operand, coord),
            )
            refill = (
                intervals[read_order[max(0, at[source] - lead)]][0]
                if charge_lead
                else live[0]
            )
            by_register.setdefault(register_key, []).append(
                (live[0], live[1], refill)
            )
        if all(
            previous[1] < current[2]
            for lives in by_register.values()
            for previous, current in zip(
                sorted(lives),
                sorted(lives)[1:],
            )
        ):
            cache[cache_key] = max(width, in_flight)
            return cache[cache_key]
    cache[cache_key] = max(maximum, in_flight)
    return cache[cache_key]


def _raw_read_ahead(theta, operand) -> int:
    """Operand PLR request in grouped-prefetch units."""
    if not operand.movements:
        return 0
    axis = geometry.prefetch_axis_name(theta, operand)
    if axis is None:
        return 0
    return max(
        0,
        int(theta.off_at(operand.name, DS_LOAD, axis) or 0),
    )


def requested_read_ahead(theta, operand, depths=None) -> int:
    """Selected operand lead, optionally capped by register and staging capacity."""
    want = _raw_read_ahead(theta, operand)
    if not want:
        return 0

    if geometry.reloads_whole_set(theta, operand):
        outer = theta.summation_chunk_name()
        staged = (
            theta.off_at(operand.name, TENSOR_LOAD, outer)
            if outer is not None
            else 0
        )
        per_chunk = Fraction(
            geometry.rotation_unit_tiles(theta, operand),
            geometry.group_prefetch_unit_tiles(theta, operand),
        )
        staged_units = max(0, staged - 1) * per_chunk
        want = min(
            want,
            staged_units.numerator // staged_units.denominator,
        )

    if depths is None:
        return want
    want = min(want, prefetch_capacity(theta, operand, depths))
    return _staged_prefetch_cap(theta, operand, want)


def prefetch_capacity(theta, operand, depths) -> int:
    """Register capacity in grouped-prefetch units."""
    return sum(
        max(1, int(depths.get(operand.name, group)))
        for group in operand.fragment.groups()
    )


def _staged_prefetch_cap(theta, operand, want) -> int:
    """Deepest local-read lead whose source chunk has reached LDS."""
    outer = theta.summation_chunk_name()
    if outer is None or not any(
        hop.dst is SHARED for hop in operand.movements
    ):
        return max(0, int(want))
    copy_offset = theta.off_at(operand.name, TENSOR_LOAD, outer)
    shared = lds_buffers(theta, operand)
    for steps in range(max(0, int(want)), -1, -1):
        crossed = chunks_crossed(theta, operand, steps)
        if crossed <= 0:
            return steps
        can_lead = copy_offset == crossed and shared > copy_offset
        need = crossed if can_lead else crossed + 1
        if copy_offset >= need:
            return steps
    return 0


def _free_tile_index_seq(theta, operand, steps):
    free = set(geometry.free_names(theta, operand))
    free_axes = [
        axis for axis in theta.inner_axes() if axis.name in free
    ]
    sequence = []
    for step in steps:
        index = 0
        for position, axis in enumerate(free_axes):
            inner = 1
            for nested in free_axes[position + 1 :]:
                inner *= int(nested.extent.constant_value)
            index += step.get(axis.name, 0) * inner
        sequence.append(index)
    return sequence


def resident_free_tiles(theta, operand) -> int:
    """Peak free tiles resident under the selected operand lead."""
    steps = geometry._inner_steps(theta)
    steps_per_trip = len(steps)
    if steps_per_trip == 0:
        return 1
    offset = requested_read_ahead(theta, operand)
    sequence = _free_tile_index_seq(theta, operand, steps)
    if not any(sequence):
        return 1
    generations = {}
    for trip in range(3):
        for index, value in enumerate(sequence):
            step = trip * steps_per_trip + index
            generations.setdefault((trip, value), [step, step])[1] = step
    intervals = [
        (first - offset, second)
        for first, second in generations.values()
    ]
    peak = 0
    for point in range(steps_per_trip, 2 * steps_per_trip):
        peak = max(
            peak,
            sum(
                1
                for first, second in intervals
                if first <= point <= second
            ),
        )
    return max(1, peak)


def lds_buffers(theta, operand) -> int:
    """S — LDS ring depth in reduction-chunk buffers."""
    if not any(hop.dst is SHARED for hop in operand.movements):
        raise RuntimeError(
            f"{operand.name} has no shared placement "
            f"(hops={[f'{hop.src}->{hop.dst}' for hop in operand.movements]}), "
            "so S_shared is undefined for it -- the caller should have guarded "
            "on the operand touching SHARED before asking for a shared-ring depth."
        )
    outer = theta.summation_chunk_name()
    offset = (
        theta.off_at(operand, TENSOR_LOAD, outer)
        if outer is not None
        else 0
    )
    if operand.lds_buffers:
        return max(1, int(operand.lds_buffers))
    return max(1, max(0, offset))


def group_ring_depth(theta, operand, group, depths) -> int:
    """VA — physical PU-sized slots in one register group."""
    return max(1, int(depths.get(operand.name, group)))


def ring_positions(theta, operand, group, buffers, extra_axes=()) -> int:
    """P — ring positions traversed by one trip."""
    return geometry._ring_period(theta, operand, extra_axes)


def ring_trip_copies(theta, depths) -> int:
    """N_copy — trips required for every register ring to close."""
    copies = 1
    for operand in theta.operands:
        if operand.is_output or not (
            operand.movements and operand.fragment
        ):
            continue
        for group in operand.fragment.groups():
            buffers = group_ring_depth(
                theta,
                operand,
                group,
                depths,
            )
            period = ring_positions(
                theta,
                operand,
                group,
                buffers,
            )
            turns = max(
                1,
                buffers // gcd(buffers, max(1, period)),
            )
            copies = copies * turns // gcd(copies, turns)
    return max(1, copies)


def chunks_crossed(theta, operand, prefetch_steps):
    """X = floor((Span - 1 + D) / Span)."""
    if prefetch_steps <= 0:
        return 0
    distance = prefetch_distance_for(
        theta,
        operand,
        prefetch_steps,
    )
    if distance <= 0:
        return 0
    _strides, span = geometry.axis_strides(
        theta,
        geometry.reload_modes(theta, operand),
        geometry.transfer_extents(theta, operand),
    )
    span = max(1, span)
    return (span - 1 + distance) // span


def prefetch_distance_for(
    theta,
    operand,
    prefetch_steps,
    groups=None,
) -> int:
    """D = L * U * W in walk positions."""
    if not prefetch_steps:
        return 0
    return (
        int(prefetch_steps)
        * geometry.group_prefetch_unit_positions(theta, operand)
        * geometry.carrier_walk_step(theta, operand)
    )


# --- register timeline policy ---------------------------------------------------------------


SAFE = "safe"
IN_PLACE = "inplace"
CLOBBER = "clobber"
TRIPS_WALKED = 3


@dataclass(frozen=True, order=True)
class Generation:
    """Load generation and coordinates that the load did not move."""

    trip: int
    position: int
    pinned: tuple


@dataclass(frozen=True, order=True)
class Event:
    """One register load or read."""

    time: int
    is_load: bool
    generation: Generation


@dataclass(frozen=True)
class RegisterTimeline:
    """Per-register events over the policy's three-trip horizon."""

    events: dict
    steps: tuple
    steps_per_trip: int

    def is_steady(self, time) -> bool:
        return self.steps_per_trip <= time < 2 * self.steps_per_trip


@dataclass(frozen=True)
class _RingWalk:
    varying: tuple
    varying_strides: dict
    reload_strides: dict
    reload_span: int
    extents: dict
    fan_axes: tuple
    pinned_axes: tuple
    ring: tuple
    buffers: int

    def register_of(self, coord, trip=0):
        slot, place = 0, 1
        for name, extent in reversed(self.ring):
            slot += coord.get(name, 0) * place
            place *= extent
        return (
            tuple(coord.get(name, 0) for name in self.fan_axes),
            (slot + trip * place) % max(1, self.buffers),
        )

    def position(self, coord):
        return sum(
            self.varying_strides[name] * coord[name]
            for name in self.varying
        )

    def reload_position(self, coord):
        return sum(
            self.reload_strides[name] * coord[name]
            for name in self.reload_strides
        )

    def advanced(self, coord, position):
        result = dict(coord)
        result.update(
            {
                name: (
                    position // self.reload_strides[name]
                )
                % max(1, self.extents.get(name, 1))
                for name in self.reload_strides
            }
        )
        return result


def _ring_walk(theta, operand, group, buffers, varying):
    reload_axes = geometry.reload_modes(theta, operand) or varying
    varying_strides, _ = geometry.axis_strides(theta, varying)
    reload_strides, reload_span = geometry.axis_strides(
        theta,
        reload_axes,
    )
    summation = set(geometry.summation_names(theta))
    ring = tuple(geometry.ring_axes(theta, operand, group))
    ring_names = {name for name, _extent in ring}
    return _RingWalk(
        varying=tuple(varying),
        varying_strides=varying_strides,
        reload_strides=reload_strides,
        reload_span=reload_span,
        extents={
            axis.name: int(axis.extent.constant_value)
            for axis in theta.inner_axes()
        },
        fan_axes=tuple(
            name
            for name in varying
            if name not in summation and name not in ring_names
        ),
        pinned_axes=tuple(
            name for name in varying if name not in reload_strides
        ),
        ring=ring,
        buffers=buffers,
    )


def _build_register_timeline(
    theta,
    operand,
    group,
    buffers,
    distance,
    at,
):
    varying = geometry.varying_axes(theta, operand)
    if not varying or not distance:
        return None
    walk = _ring_walk(theta, operand, group, buffers, varying)
    steps = geometry._inner_steps(theta)
    per_trip = len(steps)
    labels = operand.fragment.groups()
    group_number = labels.index(group) if group in labels else 0
    loaded_positions = set()
    static_steps = []
    for index, step in enumerate(steps):
        coord = {name: step.get(name, 0) for name in walk.varying}
        pinned = tuple(coord[name] for name in walk.pinned_axes)
        reload_position = walk.reload_position(coord)
        read = (
            (coord, reload_position, pinned)
            if geometry.group_index(theta, operand, coord) == group_number
            else None
        )
        load = None
        if not at or all(
            step.get(name, 0) == value
            for name, value in at.items()
        ):
            position = walk.position(coord)
            if position not in loaded_positions:
                loaded_positions.add(position)
                reached = reload_position + distance
                target = walk.advanced(coord, reached)
                if (
                    geometry.group_index(theta, operand, target)
                    == group_number
                ):
                    load = target, reached, pinned
        static_steps.append((index, read, load))

    events = {}
    reload_span = max(1, walk.reload_span)
    for trip in range(TRIPS_WALKED):
        for index, read, load in static_steps:
            time = trip * per_trip + index
            if read is not None:
                coord, position, pinned = read
                events.setdefault(
                    walk.register_of(coord, trip),
                    [],
                ).append(
                    Event(
                        time,
                        False,
                        Generation(trip, position, pinned),
                    )
                )
            if load is not None:
                target, reached, pinned = load
                reached_trip = trip + reached // reload_span
                events.setdefault(
                    walk.register_of(target, reached_trip),
                    [],
                ).append(
                    Event(
                        time,
                        True,
                        Generation(
                            reached_trip,
                            reached % reload_span,
                            pinned,
                        ),
                    )
                )
    return RegisterTimeline(
        {
            register: tuple(register_events)
            for register, register_events in events.items()
        },
        tuple(steps),
        per_trip,
    )


def _register_timeline(
    theta,
    operand,
    group,
    buffers,
    distance,
    at=None,
):
    """Return the cached timeline for one placement request."""
    key = (
        operand.name,
        group,
        int(buffers),
        int(distance),
        tuple(sorted((at or {}).items())),
    )
    if key not in theta._register_timeline_cache:
        theta._register_timeline_cache[key] = _build_register_timeline(
            theta,
            operand,
            group,
            buffers,
            distance,
            at,
        )
    return theta._register_timeline_cache[key]


def _uses_before_load(timeline):
    stale = {}
    for register, events in timeline.events.items():
        loaded = None
        for event in sorted(events):
            if event.is_load:
                loaded = event.generation
            elif (
                loaded is not None
                and timeline.is_steady(event.time)
                and loaded != event.generation
            ):
                stale.setdefault(register, []).append(
                    (event.time, event.generation, loaded)
                )
    return stale


def _overwrites_live_register(timeline):
    conflicts = {}
    for register, events in timeline.events.items():
        loads = sorted(event for event in events if event.is_load)
        reads = [event for event in events if not event.is_load]
        for order, load in enumerate(loads):
            if not order or not timeline.is_steady(load.time):
                continue
            overwritten = loads[order - 1].generation
            if overwritten == load.generation:
                continue
            still_read = sorted(
                read.time
                for read in reads
                if read.generation == overwritten
                and read.time >= load.time
            )
            if still_read:
                conflicts.setdefault(register, []).append(
                    (load.time, still_read)
                )
    return conflicts


def register_reuse_verdict(
    theta,
    operand,
    group,
    buffers,
    distance,
    at=None,
) -> str:
    """Return SAFE, IN_PLACE, or CLOBBER for one register timeline."""
    timeline = _register_timeline(
        theta,
        operand,
        group,
        buffers,
        distance,
        at=at,
    )
    if timeline is None:
        return SAFE
    if _uses_before_load(timeline):
        return CLOBBER
    verdict = SAFE
    for _register, conflicts in _overwrites_live_register(
        timeline
    ).items():
        for load_time, still_read in conflicts:
            if any(
                read_time > load_time for read_time in still_read
            ):
                return CLOBBER
            verdict = IN_PLACE
    return verdict


def reload_anchor(theta, operand, group, buffers, distance):
    """Earliest legal reload position, or the end of an invariant pass."""
    found = reload_positions(
        theta,
        operand,
        group,
        buffers,
        distance,
    )
    if found is not None:
        return found
    extents = {
        axis.name: int(axis.extent.constant_value)
        for axis in theta.inner_axes()
    }
    invariant = {
        axis.name for axis in theta.inner_axes()
    } - set(geometry.varying_axes(theta, operand))
    at = {
        name: extents[name] - 1
        for name in invariant
        if max(1, extents.get(name, 1)) > 1
    }
    if not at or register_reuse_verdict(
        theta,
        operand,
        group,
        buffers,
        distance,
        at=at,
    ) == CLOBBER:
        return None
    return {None: at}


def ring_turns(theta, operand, group, buffers) -> int:
    """Trips before this register ring returns to its entry phase."""
    period = max(
        1,
        ring_positions(theta, operand, group, buffers),
    )
    return max(
        1,
        int(buffers) // gcd(int(buffers), period),
    )


def reload_positions(theta, operand, group, buffers, distance):
    """Reload anchors following the last read of each overwritten value."""
    timeline = _register_timeline(
        theta,
        operand,
        group,
        buffers,
        distance,
    )
    if timeline is None:
        return {}
    steps = timeline.steps
    steps_per_trip = timeline.steps_per_trip
    horizon = (
        min(
            TRIPS_WALKED,
            ring_turns(theta, operand, group, buffers) + 1,
        )
        * steps_per_trip
    )

    after = {}
    for register, conflicts in _overwrites_live_register(
        timeline
    ).items():
        for _load_time, still_read in conflicts:
            last_read = still_read[-1]
            if last_read >= horizon:
                return None
            after[register] = dict(steps[last_read % steps_per_trip])

    invariant_axes = (
        {
            axis.name for axis in theta.inner_axes()
        }
        - set(geometry.varying_axes(theta, operand))
    ) | set(geometry.read_coverage(theta, operand) or {})
    at = {}
    for name in invariant_axes:
        values = {
            coord[name] for coord in after.values() if name in coord
        }
        if len(values) > 1:
            return None
        if values:
            at[name] = next(iter(values))

    if at and register_reuse_verdict(
        theta,
        operand,
        group,
        buffers,
        distance,
        at=at,
    ) == CLOBBER:
        return None
    return after


# --- schedule decisions --------------------------------------------------------------------


def _placeable_read_ahead(theta, operand, _depths) -> int:
    """Operand-level selected lead before register/staging realization."""
    return requested_read_ahead(theta, operand)


def copy_must_be_first(theta, operand, depths, plans=None):
    plans = Schedule(theta, depths) if plans is None else plans
    outer = theta.summation_chunk_name()
    if outer is None:
        return False
    selected = plans.want(operand)
    crossed = max(
        (
            chunks_crossed(
                theta,
                operand,
                plans.steps(operand, group, selected),
            )
            for group in operand.fragment.groups()
        ),
        default=0,
    )
    copy_offset = theta.off_at(
        operand.name,
        TENSOR_LOAD,
        outer,
    )
    distinct_slot = lds_buffers(theta, operand) > copy_offset
    return (
        crossed >= 1
        and copy_offset == crossed
        and distinct_slot
    )


def copy_first_operands(theta, depths, plans=None):
    """Operands whose shared copy must precede this trip's reads."""
    plans = Schedule(theta, depths) if plans is None else plans
    return frozenset(
        operand.name
        for operand in theta.operands
        if operand.trajectory.shared is not None
        and copy_must_be_first(theta, operand, depths, plans)
    )


def _all_varying_coords(theta, operand, varying):
    axes = [
        axis for axis in theta.inner_axes() if axis.name in varying
    ]
    names = [axis.name for axis in axes]
    return [
        dict(zip(names, values))
        for values in cartesian_product(
            *[
                range(max(1, int(axis.extent.constant_value)))
                for axis in axes
            ]
        )
    ]


def preloaded_tiles(
    theta,
    operand,
    prefetch_steps,
    depths=None,
    plans=None,
):
    """Leading physical tiles covered by the selected operand prefetch."""
    if not prefetch_steps:
        return []
    varying = set(geometry.presence(theta, operand))
    if not varying:
        return []
    if depths is not None and plans is None:
        plans = Schedule(theta, depths)
    steps = (
        plans.want(operand)
        if plans is not None
        else requested_read_ahead(theta, operand)
    )
    if steps < 1:
        return []
    coords = _all_varying_coords(theta, operand, varying)
    read = operand.trajectory.fragment_fill
    coverage = (
        getattr(read, "coverage", None)
        if read is not None
        else None
    )
    factors = geometry.coverage_factors(
        theta,
        operand,
        coverage,
    )
    merged = {
        name
        for name, _extent in geometry.coverage_candidate_axes(
            theta,
            operand,
        )
    }
    leaders, seen = [], set()
    for coord in coords:
        if not all(
            int(coord.get(axis, 0))
            % max(1, int(factor))
            == 0
            for axis, factor in factors.items()
        ):
            continue
        carrier = geometry.coverage_carrier_of(
            theta,
            operand,
            coverage,
            coord,
        )
        if carrier is not None:
            key = (carrier,) + tuple(
                sorted(
                    (name, int(value))
                    for name, value in coord.items()
                    if name not in merged
                )
            )
            if key in seen:
                continue
            seen.add(key)
        leaders.append(coord)
    count = (
        steps
        * geometry.group_prefetch_unit_positions(theta, operand)
    )
    return leaders[: min(len(leaders), count)]


def _prefetching_groups(operand):
    return tuple(
        group
        for group in operand.fragment.groups()
        if operand.fragment.policy_of(group) != "inplace"
    )


def prefetch_steps_for(
    theta,
    operand,
    group,
    requested,
    depths,
) -> int:
    """Realized lead for one group after capacity and staging caps."""
    return min(
        max(0, int(requested)),
        requested_read_ahead(theta, operand, depths),
    )


BAND_EMPTY = "band-empty"
CAPACITY = "capacity"
ASSIGNMENT = "assignment"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class PrefetchRefusal:
    """Why one group could not realize the selected operand lead."""

    operand: str
    group: str
    requested: int
    derived: int
    reason: str
    values: dict

    def __getitem__(self, index):
        return (
            self.operand,
            self.group,
            self.requested,
            self.derived,
            self.reason,
            self.values,
        )[index]


def prefetch_refusal(
    theta,
    operand,
    group,
    prefetch_steps,
    depths,
):
    """Describe the first selected depth this group did not realize."""
    if not prefetch_steps:
        return None
    derived = prefetch_steps_for(
        theta,
        operand,
        group,
        prefetch_steps,
        depths,
    )
    if derived >= prefetch_steps:
        return None
    buffers = max(1, depths.get(operand.name, group))
    refused = derived + 1

    def refusal(reason, **values):
        return PrefetchRefusal(
            operand.name,
            group,
            prefetch_steps,
            derived,
            reason,
            values,
        )

    if refused > min(
        prefetch_steps,
        max(1, buffers - 1),
    ):
        return refusal(
            BAND_EMPTY,
            depth=refused,
            buffers=buffers,
            rate=geometry.group_ring_size(theta, operand, group),
            fan=geometry.broadcast_width(theta, operand),
        )
    peak = group_live_peak(
        theta,
        operand,
        group,
        off=refused,
    )
    if peak > buffers:
        return refusal(
            CAPACITY,
            depth=refused,
            buffers=buffers,
            peak=peak,
        )
    distance = prefetch_distance_for(
        theta,
        operand,
        refused,
    )
    clobbered = [
        other
        for other in operand.fragment.groups()
        if register_reuse_verdict(
            theta,
            operand,
            other,
            max(1, depths.get(operand.name, other)),
            distance,
        )
        == CLOBBER
    ]
    if clobbered:
        return refusal(
            ASSIGNMENT,
            depth=refused,
            buffers=buffers,
            distance=distance,
            groups=clobbered,
            fan=geometry.broadcast_width(theta, operand),
        )
    return refusal(
        UNKNOWN,
        depth=refused,
        buffers=buffers,
    )


def prefetch_refusals(theta, depths, prefetch_steps=None):
    """All groups that did not realize the requested diagnostic depth."""
    output = []
    for operand in theta.operands:
        if getattr(operand, "is_output", False):
            continue
        requested = requested_read_ahead(theta, operand, depths)
        operand_steps = (
            requested
            if prefetch_steps is None
            else min(max(0, int(prefetch_steps)), requested)
        )
        for group in operand.fragment.groups():
            refusal = prefetch_refusal(
                theta,
                operand,
                group,
                operand_steps,
                depths,
            )
            if refusal is not None:
                output.append(refusal)
    return tuple(output)


def _readahead_depth(
    theta,
    operand,
    prefetch_steps,
    depths,
    groups=None,
    plans=None,
) -> int:
    selected = (
        operand.fragment.groups()
        if groups is None
        else tuple(groups)
    )
    if not selected:
        return 0
    plans = Schedule(theta, depths) if plans is None else plans
    return min(
        plans.steps(operand, group, prefetch_steps)
        for group in selected
    )


def _readahead_shift(
    theta,
    operand,
    prefetch_steps,
    depths,
    groups=None,
    plans=None,
    split_axes=(),
):
    extents = geometry.transfer_extents(theta, operand)
    modes = set(geometry.reload_modes(theta, operand)) | set(
        split_axes or ()
    )
    strides, reload_span = geometry.axis_strides(
        theta,
        modes,
        extents,
    )
    steps = _readahead_depth(
        theta,
        operand,
        prefetch_steps,
        depths,
        groups,
        plans,
    )
    serves = (
        tuple(groups)
        if groups
        else tuple(operand.fragment.groups())
    )
    distance = (
        prefetch_distance_for(theta, operand, steps, serves)
        if steps
        else 0
    )
    return distance, strides, reload_span, extents


def loads_in_place(
    theta,
    operand,
    prefetch_steps,
    depths,
    groups=None,
    plans=None,
) -> bool:
    """Whether the realized refill returns to its source register slot."""
    shift, _strides, _reload_span, _extents = _readahead_shift(
        theta,
        operand,
        prefetch_steps,
        depths,
        groups,
        plans,
    )
    selected = tuple(groups or operand.fragment.groups())
    unit = geometry.group_register_positions(theta, operand)
    return bool(shift) and all(
        shift
        % max(
            1,
            unit
            * group_ring_depth(
                theta,
                operand,
                group,
                depths,
            ),
        )
        == 0
        for group in selected
    )


def _read_placement(
    theta,
    operand,
    depths,
    prefetch_steps=0,
    groups=None,
    plans=None,
    split_axes=(),
):
    shift, strides, reload_span, extents = _readahead_shift(
        theta,
        operand,
        prefetch_steps,
        depths,
        groups,
        plans,
        split_axes,
    )
    slots = []
    all_groups = operand.fragment.groups()
    selected = (
        all_groups
        if groups is None
        else tuple(group for group in all_groups if group in groups)
    )
    for group in selected:
        buffers = group_ring_depth(
            theta,
            operand,
            group,
            depths,
        )
        label = group if len(all_groups) > 1 else ""
        slot = geometry.ring_slot(
            theta,
            operand,
            group,
            buffers,
            advance=shift,
            strides=strides,
        )
        slots.append((label, slot))
    src_slot = None
    if operand.trajectory.shared_read is not None:
        lds_depth = depths.shared(operand.name)
        outer = theta.summation_chunk_name()
        carried = geometry.position_terms(
            strides,
            geometry.read_coverage(theta, operand),
        )
        outer_axis = next(
            axis for axis in theta.ord if axis.name == outer
        )
        src_slot = (
            outer_axis
            + geometry._position(theta, carried, shift)
            // reload_span
        ) % max(1, lds_depth)
    return tuple(slots), src_slot


@dataclass(frozen=True)
class OperandPlan:
    """Selected schedule for one operand group."""

    register_buffers: int
    prefetch_axis: str
    prefetch_steps: int
    prefetch_distance: int
    reload_after: dict
    lds_buffers: int
    prefetch_refused: object


class Schedule:
    """Cached schedule decisions for one theta and depth map."""

    def __init__(self, theta, depths):
        self.theta = theta
        self.depths = depths
        self._plans = {}
        self._steps = {}
        self._want = {
            operand.name: _placeable_read_ahead(
                theta,
                operand,
                depths,
            )
            for operand in theta.operands
        }

    def want(self, operand) -> int:
        """Selected operand-level lead before per-group realization."""
        return self._want[operand.name]

    @property
    def read_ahead_steps(self) -> int:
        return max(
            (
                self.want(operand)
                for operand in self.theta.operands
                if operand.trajectory.shared_read is not None
            ),
            default=0,
        )

    def steps(self, operand, group, want) -> int:
        """Per-group realized lead at the selected depth."""
        key = (operand.name, group, want)
        if key not in self._steps:
            self._steps[key] = prefetch_steps_for(
                self.theta,
                operand,
                group,
                want,
                self.depths,
            )
        return self._steps[key]

    def plan(self, operand, group) -> OperandPlan:
        key = (operand.name, group)
        if key not in self._plans:
            self._plans[key] = self._derive(
                operand,
                group,
                self.want(operand),
            )
        return self._plans[key]

    def _derive(self, operand, group, want) -> OperandPlan:
        theta, depths = self.theta, self.depths
        width = max(1, depths.get(operand.name, group))
        steps = self.steps(operand, group, want)
        distance = prefetch_distance_for(
            theta,
            operand,
            steps,
        )
        anchors = reload_positions(
            theta,
            operand,
            group,
            width,
            distance,
        ) or {}
        reload_after = {}
        for coord in anchors.values():
            reload_after.update(coord)
        level = geometry.readahead_level(theta)
        return OperandPlan(
            register_buffers=width,
            prefetch_axis=level[0] if level else None,
            prefetch_steps=steps,
            prefetch_distance=distance,
            reload_after=reload_after,
            lds_buffers=lds_buffers(theta, operand),
            prefetch_refused=prefetch_refusal(
                theta,
                operand,
                group,
                want,
                depths,
            ),
        )

    def operands(self):
        for operand in self.theta.operands:
            if (
                getattr(operand, "is_output", False)
                or not getattr(operand, "fragment", None)
            ):
                continue
            for group in operand.fragment.groups():
                yield operand, group


def group_width(theta, operand, group) -> int:
    """VA selected for one fragment group."""
    read = operand.trajectory.fragment_fill
    if read is not None and not geometry.presence_axes(
        theta,
        operand,
        hop=read,
    ):
        return 1
    rate = geometry.group_ring_size(theta, operand, group)
    serves = _prefetching_groups(operand)
    distance = prefetch_distance_for(
        theta,
        operand,
        requested_read_ahead(theta, operand),
        serves if group in serves else (group,),
    )
    covered = read is not None and read.coverage is not None
    floor = max(
        group_live_peak(theta, operand, group),
        (
            1
            if covered and not distance
            else group_reuse_floor(theta, operand, group)
        ),
    )
    prefetch = group_live_peak(
        theta,
        operand,
        group,
        off=distance,
    )
    choice = operand.fragment.policy_of(group)
    if choice == "inplace":
        return floor
    if isinstance(choice, int):
        return max(floor, choice)
    if choice == "unroll":
        return max(floor, prefetch, rate)
    if choice == "pipeline":
        need = max(floor, prefetch)
        if geometry.reloads_whole_set(theta, operand):
            return need
        return next(
            (
                width
                for width in range(need, rate + 1)
                if rate % width == 0
            ),
            rate,
        )
    return max(floor, prefetch)


@dataclass(frozen=True)
class BufferDepths:
    """Read-only view of placement-owned ring depths."""

    theta: object
    include_shared: bool = True

    def get(self, operand, group, default=1):
        try:
            fragment = self.theta.op(operand).fragment
        except RuntimeError:
            return default
        return int(
            (fragment.ring_depths or {}).get(group, default)
        )

    def groups_of(self, operand):
        try:
            fragment = self.theta.op(operand).fragment
        except RuntimeError:
            return {}
        return dict(fragment.ring_depths or {})

    def shared(self, operand, default=None):
        try:
            placement = self.theta.op(operand).trajectory.shared
        except RuntimeError:
            return default
        if placement is None:
            return default
        return int(placement.ring_depth)

    def __repr__(self):
        rows = []
        for operand in self.theta.operands:
            groups = self.groups_of(operand.name)
            if groups:
                rows.append(
                    "%s=[%s]"
                    % (
                        operand.name,
                        ", ".join(
                            "%s:%s" % item
                            for item in sorted(groups.items())
                        ),
                    )
                )
        return " | ".join(rows)


def derive_S(theta) -> BufferDepths:
    """Derive each fragment group's VA depth."""
    for operand in theta.operands:
        if operand.is_output:
            continue
        operand.fragment.ring_depths = {
            group: group_width(theta, operand, group)
            for group in operand.fragment.groups()
        }
    return BufferDepths(theta, include_shared=False)


def build_S(theta):
    """Resolve placement-owned register and shared ring depths."""
    needs_depths = any(
        not operand.is_output
        and operand.fragment.ring_depths is None
        for operand in theta.operands
    )
    floor = (
        derive_S(theta)
        if needs_depths
        else BufferDepths(theta, include_shared=False)
    )
    for operand in theta.operands:
        shared = operand.trajectory.shared
        if shared is not None and shared.ring_depth <= 0:
            shared.ring_depth = lds_buffers(theta, operand)
    return BufferDepths(theta), floor


# --- named views ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperandGeometry:
    """Structural facts for one operand (walk geometry, not a schedule choice)."""

    prefetch_unit_positions: int  # U — walk-positions per prefetch-unit
    carrier_walk_step: int  # W — walk-positions per carrier (1 when M≤1)
    reload_span: int  # Span — walk-positions per reduction chunk
    concurrent_regions: int  # C — concurrent region multiplicity
    presence_axes: tuple
    coverage_factors: dict


@dataclass(frozen=True)
class GroupLead:
    """Per-group realization of one selected operand lead."""

    realized: int
    distance: int
    chunks_crossed: int
    refused: Optional[PrefetchRefusal]


@dataclass(frozen=True)
class OperandLead:
    """Requested, selected, and per-group realized local-read leads."""

    requested: int
    selected: int
    selected_distance: int
    selected_chunks_crossed: int
    groups: Mapping[str, GroupLead]

    def realized_for(self, group) -> int:
        return self.groups[group].realized

    def distance_for(self, group) -> int:
        return self.groups[group].distance

    def chunks_crossed_for(self, group) -> int:
        return self.groups[group].chunks_crossed


@dataclass(frozen=True)
class OperandRing:
    """Ring / buffer facts for one (operand, group)."""

    va: int  # VA — register ring slots (buffers)
    shared: Optional[int]  # S — LDS ring depth
    period: int  # P — walk-positions per trip
    live_peak: int  # f(C, D) under today's group_live_peak defaults
    prefetch_live_peak: int
    reuse_floor: int
    width: int
    trip_copies: int  # VA / gcd(VA, P) for this group


class QuantityTable:
    """Named quantity API over one fixed ``(theta, depths)`` pair."""

    def __init__(self, theta, depths=None, plans=None):
        self.theta = theta
        if depths is None:
            depths, _floor = build_S(theta)
        self.depths = depths
        self.schedule = (
            plans if plans is not None else Schedule(theta, depths)
        )
        self.plans = self.schedule

    def geometry(self, op) -> OperandGeometry:
        coverage = None
        read = op.trajectory.fragment_fill
        if read is not None:
            coverage = getattr(read, "coverage", None)
        modes = geometry.reload_modes(self.theta, op)
        _strides, span = geometry.axis_strides(self.theta, modes)
        return OperandGeometry(
            prefetch_unit_positions=geometry.group_prefetch_unit_positions(self.theta, op),
            carrier_walk_step=geometry.carrier_walk_step(self.theta, op),
            reload_span=int(span),
            concurrent_regions=concurrent_regions(self.theta, op),
            presence_axes=tuple(m.name for m in geometry.presence_axes(self.theta, op)),
            coverage_factors=dict(geometry.coverage_factors(self.theta, op, coverage)),
        )

    def lead(self, op) -> OperandLead:
        requested = _raw_read_ahead(self.theta, op)
        selected = self.schedule.want(op)
        groups = (
            tuple(op.fragment.groups())
            if op.fragment is not None
            else ()
        )
        realized = {}
        for group in groups:
            steps = self.schedule.steps(op, group, selected)
            distance = prefetch_distance_for(self.theta, op, steps)
            realized[group] = GroupLead(
                realized=int(steps),
                distance=int(distance),
                chunks_crossed=int(
                    chunks_crossed(self.theta, op, steps)
                ),
                refused=prefetch_refusal(
                    self.theta,
                    op,
                    group,
                    selected,
                    self.depths,
                ),
            )
        return OperandLead(
            requested=int(requested),
            selected=int(selected),
            selected_distance=int(
                prefetch_distance_for(self.theta, op, selected)
            ),
            selected_chunks_crossed=int(
                chunks_crossed(self.theta, op, selected)
            ),
            groups=realized,
        )

    def ring(self, op, group) -> OperandRing:
        va = group_ring_depth(
            self.theta,
            op,
            group,
            self.depths,
        )
        shared = None
        if op.trajectory.shared is not None:
            shared = lds_buffers(self.theta, op)
        period = ring_positions(self.theta, op, group, va)
        lead = self.lead(op).groups[group]
        return OperandRing(
            va=va,
            shared=shared,
            period=int(period),
            live_peak=group_live_peak(self.theta, op, group),
            prefetch_live_peak=group_live_peak(
                self.theta,
                op,
                group,
                post_war=False,
                off=lead.distance,
            ),
            reuse_floor=group_reuse_floor(self.theta, op, group),
            width=group_width(self.theta, op, group),
            trip_copies=ring_turns(self.theta, op, group, va),
        )

    def steady_copy_count(self) -> int:
        """N_copy — lcm over groups of VA/gcd(VA,P)."""
        return int(ring_trip_copies(self.theta, self.depths))

    def copy_must_lead(self, op) -> bool:
        return bool(
            copy_must_be_first(
                self.theta,
                op,
                self.depths,
                self.schedule,
            )
        )

    def loads_in_place(self, op, group=None) -> bool:
        selected = self.schedule.want(op)
        return bool(
            loads_in_place(
                self.theta,
                op,
                selected,
                self.depths,
                groups=(group,) if group is not None else None,
                plans=self.schedule,
            )
        )

    def as_mapping(self, op) -> Mapping[str, Any]:
        """Flat diagnostic mapping with selected and realized leads kept distinct."""
        g = self.geometry(op)
        lead = self.lead(op)
        groups = (
            tuple(op.fragment.groups())
            if op.fragment is not None
            else ()
        )
        rings = {group: self.ring(op, group) for group in groups}
        return {
            "L_requested": lead.requested,
            "L_selected": lead.selected,
            "L_realized": {
                group: value.realized
                for group, value in lead.groups.items()
            },
            "U": g.prefetch_unit_positions,
            "W": g.carrier_walk_step,
            "D_selected": lead.selected_distance,
            "D_realized": {
                group: value.distance
                for group, value in lead.groups.items()
            },
            "Span": g.reload_span,
            "X_selected": lead.selected_chunks_crossed,
            "X_realized": {
                group: value.chunks_crossed
                for group, value in lead.groups.items()
            },
            "C": g.concurrent_regions,
            "S": next((r.shared for r in rings.values()), None),
            "VA": {group: r.va for group, r in rings.items()},
            "P": {group: r.period for group, r in rings.items()},
            "live_peak": {group: r.live_peak for group, r in rings.items()},
            "live_peak_prefetch": {
                group: r.prefetch_live_peak
                for group, r in rings.items()
            },
            "reuse_floor": {group: r.reuse_floor for group, r in rings.items()},
            "width": {group: r.width for group, r in rings.items()},
            "refusal": {
                group: value.refused
                for group, value in lead.groups.items()
            },
            "N_copy": self.steady_copy_count(),
            "copy_first": self.copy_must_lead(op),
            "inplace": self.loads_in_place(op),
            "inplace_by_group": {
                group: self.loads_in_place(op, group)
                for group in groups
            },
        }


def quantity_table(theta, depths=None, plans=None):
    """Construct the authoritative named quantity view."""
    return QuantityTable(theta, depths=depths, plans=plans)
