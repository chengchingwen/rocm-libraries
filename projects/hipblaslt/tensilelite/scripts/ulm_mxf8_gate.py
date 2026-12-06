#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Materialize one exact runtime shard of the exhaustive gfx1250 MXF8 LoopModel gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from math import prod
from pathlib import Path

import yaml


SOURCE = (
    Path(__file__).resolve().parents[1]
    / "tensilelite"
    / "Tests"
    / "common"
    / "gemm"
    / "gfx12"
    / "ulm_mxf8_tn_gfx1250.yaml"
)
PLRA_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10))
SPLIT_AXES = (
    "ScheduleIterAlg",
    "PrefetchLocalReadB",
    "VgprAllocA",
    "VgprAllocB",
    "WmmaInnerOrder",
    "WmmaOuterOrder",
)


@dataclass(frozen=True)
class RuntimeShard:
    index: int
    plra: tuple
    values: tuple

    @property
    def key(self):
        return (self.plra,) + self.values

    @property
    def assignments(self):
        return {
            "PrefetchLocalReadA": self.plra,
            **dict(zip(SPLIT_AXES, self.values)),
        }

    @property
    def name(self):
        values = "_".join(
            f"{axis}-{value}"
            for axis, value in zip(SPLIT_AXES, self.values)
        )
        return f"plra-{self.plra[0]}-{self.plra[1]}_{values}"


def fork_parameters(document):
    return {
        name: values
        for problem in document["BenchmarkProblems"]
        for item in problem[1]["ForkParameters"]
        for name, values in item.items()
    }


def raw_candidate_count(document):
    return prod(len(values) for values in fork_parameters(document).values())


def runtime_shards(document):
    forks = fork_parameters(document)
    if tuple(forks["PrefetchLocalReadA"]) != tuple(range(1, 11)):
        raise ValueError("PrefetchLocalReadA must be the exhaustive range 1..10")
    pools = [tuple(forks[axis]) for axis in SPLIT_AXES]
    for index, (plra, *values) in enumerate(product(PLRA_PAIRS, *pools)):
        yield RuntimeShard(index, tuple(plra), tuple(values))


def runtime_shard_count(document):
    forks = fork_parameters(document)
    return len(PLRA_PAIRS) * prod(len(forks[axis]) for axis in SPLIT_AXES)


def materialize_runtime_shard(document, shard):
    output = deepcopy(document)
    forks = fork_parameters(output)
    for axis, value in shard.assignments.items():
        selected = tuple(value) if axis == "PrefetchLocalReadA" else (value,)
        if not set(selected) <= set(forks[axis]):
            raise ValueError(f"{axis}={selected!r} is outside {forks[axis]!r}")
        forks[axis][:] = list(selected)
    globals_ = output.setdefault("GlobalParameters", {})
    globals_["LoopModelIRVerify"] = True
    globals_["KeepBuildTmp"] = False
    globals_["PrintSolutionRejectionReason"] = False
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)

    document = yaml.safe_load(args.source.read_text(encoding="utf-8"))
    count = runtime_shard_count(document)
    if args.index < 0 or args.index >= count:
        parser.error(f"--index must be in [0, {count})")
    shard = next(item for item in runtime_shards(document) if item.index == args.index)
    materialized = materialize_runtime_shard(document, shard)
    text = yaml.safe_dump(materialized, sort_keys=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    summary = {
        "index": shard.index,
        "name": shard.name,
        "assignments": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in shard.assignments.items()
        },
        "raw_candidates": raw_candidate_count(materialized),
        "yaml_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    rendered = json.dumps(summary, sort_keys=True)
    print(rendered)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
