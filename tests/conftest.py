from __future__ import annotations

import pytest

from radbot.sim.rig import build_sim


@pytest.fixture
def rig():
    return build_sim
