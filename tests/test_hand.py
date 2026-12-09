import importlib
import sys

import numpy as np
import pytest

from whatslab.core.types import HandPose, InputSample
from whatslab.retarget.retargeter import HandRetargeter, engine_of


def test_engine_prefix():
    assert engine_of("dex:orca") == "dex:"


@pytest.mark.parametrize("name", ["orca_hand", "dex:", "geort:orca_right", "", None, "uni:orca"])
def test_unknown_engine_rejected(name):
    with pytest.raises(ValueError):
        engine_of(name)


def _retarget_modules():
    return [m for m in sys.modules if m.startswith("whatslab.retarget")]


@pytest.fixture
def fresh_retarget():
    saved = {m: sys.modules.pop(m) for m in _retarget_modules()}
    yield importlib.import_module("whatslab.retarget")
    for m in _retarget_modules():
        del sys.modules[m]
    sys.modules.update(saved)


def test_retarget_package_import_is_light(fresh_retarget):
    assert "whatslab.retarget.dex" not in sys.modules


def _hand():
    j = np.zeros((26, 8))
    j[:, 3] = 1.0
    for root, x in {2: -0.03, 6: -0.02, 11: 0.0, 16: 0.02, 21: 0.04}.items():
        for k in range(4 if root == 2 else 5):
            j[root + k, 4:7] = [x, 0.0, -0.03 - 0.025 * k]
    j[1, 4:7] = 0.0
    return j


def test_dex_preprocess_import_is_light(fresh_retarget):
    assert callable(fresh_retarget.xr_to_mano) and callable(fresh_retarget.mirror_xr_joints)
    assert "whatslab.retarget.dex.preprocess" in sys.modules
    assert "whatslab.retarget.dex.engine" not in sys.modules


class _Source:
    def __init__(self):
        self.tracked = True

    def start(self):
        pass

    def stop(self):
        pass

    def get(self, side):
        if not self.tracked:
            return InputSample(hand=HandPose(tracked=False))
        return InputSample(hand=HandPose(xr_joints=_hand(), tracked=True), tracked=True)


def test_safety_does_not_hide_tracking_loss():
    from whatslab.hand import HandModel
    from whatslab.safety import JointLimit, SafetyFilter

    src = _Source()
    m = HandModel("dex:orca", side="right", hand_source=src)
    lim = m.retarget.engine.joint_limits
    m.safety = SafetyFilter({n: JointLimit(lo, hi, float("inf"))
                             for n, (lo, hi) in zip(m.retarget.joint_names, lim)}, dt=0.01)
    assert len(m.get_q()["right"]) == len(m.retarget.joint_names)
    src.tracked = False
    assert m.get_q() == {"right": {}}


class _FlakyEngine:
    joint_names = ["j"]
    joint_limits = np.array([[-1.0, 1.0]])

    def __init__(self):
        self.fail = False
        self.last_failure = None
        self.resets = 0

    def solve(self, xr_joints):
        self.last_failure = "못 풂" if self.fail else None
        return None if self.fail else np.array([0.5])

    def reset(self):
        self.resets += 1
        self.last_failure = None


def test_engine_none_holds_last_command(caplog):
    from whatslab.retarget import Engine

    engine = _FlakyEngine()
    assert isinstance(engine, Engine)
    ctrl = HandRetargeter.__new__(HandRetargeter)
    ctrl._engine = engine
    ctrl.engine_name = "dex:"
    ctrl._last = np.zeros(1)
    ctrl._tracking = False
    ctrl.last_failure = None
    sample = InputSample(hand=HandPose(xr_joints=_hand(), tracked=True), tracked=True)
    assert ctrl.compute(sample).joint_angles[0] == 0.5
    engine.fail = True
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert ctrl.compute(sample).joint_angles[0] == 0.5
            assert ctrl.last_failure == "못 풂"
    assert sum("직전 명령을 유지" in r.message for r in caplog.records) == 1
    assert engine.resets == 3
    engine.fail = False
    ctrl.compute(sample)
    assert ctrl.last_failure is None
