import json
import pickle
import shlex
import sys
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from totalsegmentator.nifti_ext_header import save_multilabel_nifti

ORGANS_TOTAL = [
    "liver", "pancreas", "urinary_bladder", "gallbladder",
    "heart", "aorta", "inferior_vena_cava", "portal_vein_and_splenic_vein",
    "iliac_vena_left", "iliac_vena_right", "iliac_artery_left", "iliac_artery_right",
    "pulmonary_vein", "brain", "colon", "small_bowel",
]
ORGANS_HN = [
    "internal_carotid_artery_right", "internal_carotid_artery_left",
    "internal_jugular_vein_right", "internal_jugular_vein_left",
]


class _ConstantRegressor:
    def __init__(self, value: float):
        self.value = value

    def predict(self, features):
        assert len(features) == 1
        assert len(features[0]) == len(ORGANS_TOTAL) + len(ORGANS_HN)
        return np.array([self.value], dtype=np.float32)


def _make_stats(brain_volume: float = 1200.0) -> dict:
    stats = {organ: {"intensity": 50.0, "volume": 500.0} for organ in ORGANS_TOTAL}
    stats["brain"]["volume"] = brain_volume
    return stats


def _make_hn_stats() -> dict:
    return {organ: {"intensity": 180.0, "volume": 200.0} for organ in ORGANS_HN}


def _write_dummy_model(tmp_path: Path, pi_time: float = 75.0) -> Path:
    model_path = tmp_path / "dummy_phase_clf.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({0: _ConstantRegressor(pi_time), 1: _ConstantRegressor(pi_time)}, f)
    return model_path


def _import_get_phase(monkeypatch):
    if "xgboost" not in sys.modules:
        try:
            __import__("xgboost")
        except ImportError:
            monkeypatch.setitem(sys.modules, "xgboost", types.ModuleType("xgboost"))
    from totalsegmentator.bin import totalseg_get_phase
    return totalseg_get_phase


@pytest.mark.parametrize("device", ["cpu", "mps", "gpu:1"])
def test_headneck_model_forwards_device(monkeypatch, tmp_path, device):
    mod = _import_get_phase(monkeypatch)
    ct_img = nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.eye(4))
    model_path = _write_dummy_model(tmp_path, pi_time=75.0)

    recorded_calls = []

    def fake_totalsegmentator(*args, **kwargs):
        recorded_calls.append(kwargs)
        if kwargs.get("task") == "headneck_bones_vessels":
            return ct_img, _make_hn_stats()
        return ct_img, _make_stats(brain_volume=1200.0)

    monkeypatch.setattr(mod, "totalsegmentator", fake_totalsegmentator)

    events = list(
        mod.get_ct_contrast_phase(
            ct_img,
            model_file=model_path,
            quiet=True,
            device=device,
            call_via_subprocess=False,
        )
    )

    assert len(recorded_calls) == 2
    assert recorded_calls[0]["device"] == device
    assert recorded_calls[1]["task"] == "headneck_bones_vessels"
    assert recorded_calls[1]["device"] == device
    assert events[-1]["result"]["phase"] == "portal_venous"


def test_subprocess_existing_stats_runs_headneck_not_total(monkeypatch, tmp_path):
    mod = _import_get_phase(monkeypatch)
    ct_img = nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.eye(4))
    model_path = _write_dummy_model(tmp_path, pi_time=25.0)
    existing_stats = _make_stats(brain_volume=1200.0)

    cmds = []

    def fake_subprocess_call(cmd, shell=False):
        cmds.append(cmd)
        tokens = shlex.split(cmd)
        seg_out = Path(tokens[tokens.index("-o") + 1])
        stats_out = Path(tokens[tokens.index("-s") + 1])
        seg_img = nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.uint8), np.eye(4))
        save_multilabel_nifti(seg_img, seg_out, {1: "brain"})
        if "-ta" in tokens and tokens[tokens.index("-ta") + 1] == "headneck_bones_vessels":
            stats_out.write_text(json.dumps(_make_hn_stats()))
        else:
            stats_out.write_text(json.dumps(_make_stats(brain_volume=1200.0)))
        return 0

    monkeypatch.setattr(mod.subprocess, "call", fake_subprocess_call)

    events = list(
        mod.get_ct_contrast_phase(
            ct_img,
            model_file=model_path,
            quiet=True,
            device="cpu",
            existing_stats=existing_stats,
            call_via_subprocess=True,
        )
    )

    assert len(cmds) == 1
    assert "-ta headneck_bones_vessels" in cmds[0]
    assert "-d cpu" in cmds[0]
    assert events[-1]["result"]["phase"] == "arterial_early"


def test_subprocess_existing_stats_without_brain_runs_no_subprocess(monkeypatch, tmp_path):
    mod = _import_get_phase(monkeypatch)
    ct_img = nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.eye(4))
    model_path = _write_dummy_model(tmp_path, pi_time=2.0)
    existing_stats = _make_stats(brain_volume=0.0)

    def fail_subprocess_call(*args, **kwargs):
        raise AssertionError("subprocess.call should not be invoked when brain volume <= 100")

    monkeypatch.setattr(mod.subprocess, "call", fail_subprocess_call)

    events = list(
        mod.get_ct_contrast_phase(
            ct_img,
            model_file=model_path,
            quiet=True,
            device="cpu",
            existing_stats=existing_stats,
            call_via_subprocess=True,
        )
    )

    assert events[-1]["result"]["phase"] == "native"


def test_subprocess_full_run_with_brain_runs_total_then_headneck(monkeypatch, tmp_path):
    mod = _import_get_phase(monkeypatch)
    ct_img = nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.eye(4))
    model_path = _write_dummy_model(tmp_path, pi_time=75.0)

    cmds = []

    def fake_subprocess_call(cmd, shell=False):
        cmds.append(cmd)
        tokens = shlex.split(cmd)
        seg_out = Path(tokens[tokens.index("-o") + 1])
        stats_out = Path(tokens[tokens.index("-s") + 1])
        seg_img = nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.uint8), np.eye(4))
        save_multilabel_nifti(seg_img, seg_out, {1: "brain"})
        if "-ta" in tokens and tokens[tokens.index("-ta") + 1] == "headneck_bones_vessels":
            stats_out.write_text(json.dumps(_make_hn_stats()))
        else:
            stats_out.write_text(json.dumps(_make_stats(brain_volume=1200.0)))
        return 0

    monkeypatch.setattr(mod.subprocess, "call", fake_subprocess_call)

    events = list(
        mod.get_ct_contrast_phase(
            ct_img,
            model_file=model_path,
            quiet=True,
            device="mps",
            existing_stats=None,
            call_via_subprocess=True,
        )
    )

    assert len(cmds) == 2
    assert "-ta headneck_bones_vessels" not in cmds[0]
    assert "-ta headneck_bones_vessels" in cmds[1]
    assert all("-d mps" in c for c in cmds)
    assert events[-1]["result"]["phase"] == "portal_venous"

