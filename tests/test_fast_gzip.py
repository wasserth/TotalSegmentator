import gzip
import os
import sys
from types import MappingProxyType
from unittest import mock

import nibabel as nib
import numpy as np
import pytest
from nibabel import openers

from totalsegmentator import fast_gzip

igzip = pytest.importorskip("isal.igzip")

MAPS = (openers.Opener.compress_ext_map, openers.ImageOpener.compress_ext_map)


@pytest.fixture
def stock_nibabel(monkeypatch):
    """nibabel as it is without totalsegmentator (which patched it on import); whatever a test changes, including
    the environment variable that a fallback sets, is undone afterwards."""
    monkeypatch.setattr("nibabel._compression.HAVE_INDEXED_GZIP", False, raising=False)
    for m in MAPS:
        monkeypatch.setitem(m, ".gz", openers.Opener.gz_def)   # fast_gzip leaves gz_def itself alone
    with mock.patch.dict(os.environ):
        os.environ.pop(fast_gzip._ENV_DISABLE, None)
        yield {id(m): m[".gz"] for m in MAPS}


def _image():
    data = np.random.default_rng(0).integers(0, 118, (40, 50, 30)).astype(np.int16)
    return nib.Nifti1Image(data, np.diag([1.5, 1.5, 3.0, 1.0]))


def _fobj(path, mode="rb"):
    return openers.ImageOpener(str(path), mode).fobj


def test_isal_reads_and_writes_the_same_data(stock_nibabel, tmp_path):
    img = _image()
    nib.save(img, tmp_path / "zlib.nii.gz")
    assert fast_gzip.enable_isal_for_nibabel()
    assert isinstance(_fobj(tmp_path / "zlib.nii.gz"), igzip.IGzipFile)

    nib.save(img, tmp_path / "isal.nii.gz")
    nib.save(img, tmp_path / "isal_2.nii.gz")
    assert (tmp_path / "isal.nii.gz").read_bytes() == (tmp_path / "isal_2.nii.gz").read_bytes()   # deterministic
    assert gzip.decompress((tmp_path / "isal.nii.gz").read_bytes()) == gzip.decompress(
        (tmp_path / "zlib.nii.gz").read_bytes())
    for name in ("zlib.nii.gz", "isal.nii.gz"):
        loaded = nib.load(tmp_path / name)
        np.testing.assert_array_equal(np.asanyarray(loaded.dataobj), np.asanyarray(img.dataobj))
        np.testing.assert_array_equal(loaded.dataobj[:, :, 7], np.asanyarray(img.dataobj)[:, :, 7])
        np.testing.assert_array_equal(loaded.affine, img.affine)


def test_enable_twice_and_high_compresslevel(stock_nibabel, tmp_path, monkeypatch):
    assert fast_gzip.enable_isal_for_nibabel()
    once = [m[".gz"] for m in MAPS]
    assert fast_gzip.enable_isal_for_nibabel()
    assert all(a is b for a, b in zip(once, [m[".gz"] for m in MAPS]))
    monkeypatch.setattr(openers.Opener, "default_compresslevel", 9)   # isal only has 0-3
    nib.save(_image(), tmp_path / "l9.nii.gz")
    np.testing.assert_array_equal(np.asanyarray(nib.load(tmp_path / "l9.nii.gz").dataobj),
                                  np.asanyarray(_image().dataobj))


def test_disabled_by_environment_variable(stock_nibabel, monkeypatch, capsys):
    monkeypatch.setenv(fast_gzip._ENV_DISABLE, "1")
    assert not fast_gzip.enable_isal_for_nibabel()
    assert {id(m): m[".gz"] for m in MAPS} == stock_nibabel
    assert capsys.readouterr().err == ""


def test_missing_isal_warns_and_keeps_nibabel_untouched(stock_nibabel, monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "isal", None)
    assert not fast_gzip.enable_isal_for_nibabel()
    assert {id(m): m[".gz"] for m in MAPS} == stock_nibabel
    err = capsys.readouterr().err
    assert "WARNING" in err and "pip install isal" in err
    assert os.environ[fast_gzip._ENV_DISABLE] == "1"   # child processes do not warn again
    nib.save(_image(), tmp_path / "a.nii.gz")
    np.testing.assert_array_equal(np.asanyarray(nib.load(tmp_path / "a.nii.gz").dataobj),
                                  np.asanyarray(_image().dataobj))


def test_partial_patch_is_rolled_back(stock_nibabel, monkeypatch, capsys):
    monkeypatch.setattr(openers.ImageOpener, "compress_ext_map", MappingProxyType(openers.ImageOpener.compress_ext_map))
    assert not fast_gzip.enable_isal_for_nibabel()
    assert openers.Opener.compress_ext_map[".gz"] == stock_nibabel[id(openers.Opener.compress_ext_map)]
    assert "WARNING" in capsys.readouterr().err


def test_unknown_opener_signature_is_not_patched(stock_nibabel, monkeypatch, capsys):
    nibabel_open = openers.ImageOpener.compress_ext_map[".gz"][0]
    monkeypatch.setitem(openers.ImageOpener.compress_ext_map, ".gz", (nibabel_open, ("mode", "something_new")))
    assert not fast_gzip.enable_isal_for_nibabel()
    assert openers.Opener.compress_ext_map[".gz"] == stock_nibabel[id(openers.Opener.compress_ext_map)]
    assert "WARNING" in capsys.readouterr().err


def test_error_when_opening_falls_back_and_warns_once(stock_nibabel, tmp_path, capsys):
    img = _image()
    nib.save(img, tmp_path / "a.nii.gz")
    assert fast_gzip.enable_isal_for_nibabel()
    with mock.patch.object(igzip.IGzipFile, "__init__", side_effect=RuntimeError("broken isal")):
        for name in ("a.nii.gz", "a.nii.gz"):
            np.testing.assert_array_equal(np.asanyarray(nib.load(tmp_path / name).dataobj), np.asanyarray(img.dataobj))
        nib.save(img, tmp_path / "b.nii.gz")
    assert capsys.readouterr().err.count("WARNING") == 1
    assert not isinstance(_fobj(tmp_path / "b.nii.gz"), igzip.IGzipFile)   # stays off afterwards
    np.testing.assert_array_equal(np.asanyarray(nib.load(tmp_path / "b.nii.gz").dataobj), np.asanyarray(img.dataobj))


def test_missing_file_raises_the_usual_error_without_warning(stock_nibabel, tmp_path, capsys):
    assert fast_gzip.enable_isal_for_nibabel()
    with pytest.raises(FileNotFoundError):
        nib.load(tmp_path / "missing.nii.gz")
    with pytest.raises(FileNotFoundError):
        _fobj(tmp_path / "missing.nii.gz")
    assert capsys.readouterr().err == ""
    assert fast_gzip._ENV_DISABLE not in os.environ


def test_reading_is_left_to_nibabel_when_indexed_gzip_is_there(stock_nibabel, tmp_path, monkeypatch):
    assert fast_gzip.enable_isal_for_nibabel()
    nib.save(_image(), tmp_path / "a.nii.gz")
    calls = []
    monkeypatch.setattr("nibabel._compression.HAVE_INDEXED_GZIP", True)
    with mock.patch("nibabel._compression.IndexedGzipFile",
                    side_effect=lambda filename, **kwargs: calls.append(kwargs) or gzip.GzipFile(filename)):
        assert not isinstance(_fobj(tmp_path / "a.nii.gz"), igzip.IGzipFile)
        assert isinstance(_fobj(tmp_path / "w.nii.gz", "wb"), igzip.IGzipFile)   # writing still uses isal
    assert calls == [{"drop_handles": True}]
