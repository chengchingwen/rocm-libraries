# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The tail's TDM descriptor owes corrections the main loop left on it.

A wrong-result-on-the-tail defect whose aligned-K siblings pass, so an asserted instruction
is the only cheap evidence: the GPU arm is the expensive one.
"""
from pathlib import Path

import pytest

from config_harness import assert_assembles, emit_kernels_from_config

pytestmark = pytest.mark.unit

_HERE = Path(__file__).resolve().parent
_NT_FUSE = _HERE / "tdm_tail_nt_fuse_gfx1250.yaml"


def _by_fuse(results):
    """`{TDMFuse: source}` -- the kernel name carries `_TDMF1_` only when it is set."""
    return {1 if "_TDMF1_" in source else 0: source for _, source, _ in results}


@pytest.fixture(scope="module")
def nt_fuse_kernels():
    results = emit_kernels_from_config(_NT_FUSE, limit=4, arch="gfx1250", canonical=False)
    for name, _source, error in results:
        assert error == 0, (name, error)
    return results


class TestTailWaveKOffset:
    """A tlu member whose waves cut K must subtract its own K offset from the tail extent.

    `TDMFuse=1` with no MX scale to pair gives A and B a ONE-member set each
    (`tdmPairOnEveryWave`), and `tdmFusedGroups` reports only sets with a member to select
    between -- so the tail dispatch used to call the plain reset, which takes no wave offset.
    The descriptor init still starts each wave at `wId * DepthU/numComp` along K, so every wave
    claimed the whole remainder from its own base and read past the tail. Unroll-major (TN) is
    unaffected, which is why the TN suite never caught it.
    """

    def test_fused_and_unfused_both_subtract_the_wave_offset(self, nt_fuse_kernels):
        sources = _by_fuse(nt_fuse_kernels)
        assert set(sources) == {0, 1}, "need both TDMFuse arms to compare"
        for fuse, source in sources.items():
            assert source.count("consider multiple waves") == 2, (
                "TDMFuse=%d: each of A and B owes one tail K-offset subtract" % fuse)

    def test_the_unfused_arm_is_the_control(self, nt_fuse_kernels):
        # TDMFuse=0 keeps A and B in one parity set, which always took the wave-separated arm;
        # it is here so a change that silenced BOTH arms cannot pass the test above.
        source = _by_fuse(nt_fuse_kernels)[0]
        assert "TDMResetTailABEnd" in source

    def test_kernels_assemble(self, nt_fuse_kernels):
        for name, source, _error in nt_fuse_kernels:
            assert_assembles(source, name)
