# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Fast IR companion to the sharded ULM build-only ELF parity gate."""

from __future__ import annotations

from copy import deepcopy
from math import prod
from pathlib import Path

import pytest
import yaml

from tensilelite.Lowering.gir import check_plan
from tensilelite.Tests.unit.test_loopmodel import BF16_NT_KMN, build_gir, theta


_GFX12 = (
    Path(__file__).resolve().parents[3]
    / "common"
    / "gemm"
    / "gfx12"
)


def _fork(data, name):
    for problem in data["BenchmarkProblems"]:
        parameters = problem[1]["ForkParameters"]
        for item in parameters:
            if name in item:
                return item[name]
    raise KeyError(name)


def _raw_fork_count(data):
    return prod(
        len(values)
        for problem in data["BenchmarkProblems"]
        for item in problem[1]["ForkParameters"]
        for values in item.values()
    )


@pytest.mark.parametrize("pgr,plr", [(1, 0), (1, 1), (2, 0), (2, 1)])
def test_ulm_like_bf16_decode_lower_check_plan(pgr, plr):
    gir = build_gir(theta(dict(BF16_NT_KMN, PrefetchGlobalRead=pgr, PrefetchLocalRead=plr)))
    assert not check_plan(gir)


def test_ulm_mxf8_plra_shards_are_exact_disjoint_partitions():
    source = yaml.safe_load(
        (_GFX12 / "ulm_mxf8_tn_gfx1250.yaml").read_text()
    )
    assert _raw_fork_count(source) == 11_664_000_000
    expected = tuple(_fork(source, "PrefetchLocalReadA"))
    covered = []
    for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)):
        shard = yaml.safe_load(
            (
                _GFX12
                / f"ulm_mxf8_tn_gfx1250_shard_plra_{lo}_{hi}.yaml"
            ).read_text()
        )
        values = tuple(_fork(shard, "PrefetchLocalReadA"))
        assert values == (lo, hi)
        assert _raw_fork_count(shard) == 2_332_800_000
        covered.extend(values)
        normalized = deepcopy(shard)
        _fork(normalized, "PrefetchLocalReadA")[:] = expected
        assert normalized == source
        assert normalized["GlobalParameters"]["LoopModelIRVerify"] is True
    assert tuple(covered) == expected
    assert len(set(covered)) == len(covered)


def test_ulm_mxf8_runtime_shards_are_exact_and_preflight_sized():
    """The gate driver fixes crossed dials until one build stays below 40k candidates."""
    from scripts.ulm_mxf8_gate import (
        materialize_runtime_shard,
        raw_candidate_count,
        runtime_shard_count,
        runtime_shards,
    )

    source = yaml.safe_load(
        (_GFX12 / "ulm_mxf8_tn_gfx1250.yaml").read_text()
    )
    shards = tuple(runtime_shards(source))
    assert runtime_shard_count(source) == len(shards) == 300_000
    assert len({shard.key for shard in shards}) == len(shards)

    for shard in (shards[0], shards[len(shards) // 2], shards[-1]):
        materialized = materialize_runtime_shard(source, shard)
        assert raw_candidate_count(materialized) == 38_880
        assert materialized["GlobalParameters"]["LoopModelIRVerify"] is True
        assert materialized["GlobalParameters"]["KeepBuildTmp"] is False
    assert 38_880 * len(shards) == _raw_fork_count(source)
