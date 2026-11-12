import os
import sys

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from totalsegmentator import nnunet_runtime_patches


PLANS = {
    "dataset_name": "Dataset999_ExportHandOver",
    "plans_name": "nnUNetPlans",
    "original_median_spacing_after_transp": [1.5, 1.5, 1.5],
    "original_median_shape_after_transp": [8, 8, 8],
    "image_reader_writer": "SimpleITKIO",
    "transpose_forward": [0, 1, 2],
    "transpose_backward": [0, 1, 2],
    "label_manager": "LabelManager",
    "configurations": {
        "3d_fullres": {
            "spacing": [1.5, 1.5, 1.5],
            "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
            "resampling_fn_probabilities_kwargs": {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None},
            "architecture": {"network_class_name": "unused", "arch_kwargs": {}, "_kw_requires_import": []},
        }
    },
}


class StandInPredictor:
    """Just what predict_from_data_iterator uses of an nnUNetPredictor; it 'predicts' the given logits in turn."""
    predict_from_data_iterator = nnunet_runtime_patches.predict_from_data_iterator

    def __init__(self, logits_per_case):
        num_classes = logits_per_case[0].shape[0]
        self.plans_manager = PlansManager(PLANS)
        self.configuration_manager = self.plans_manager.get_configuration("3d_fullres")
        self.dataset_json = {"labels": {"background": 0, **{f"class_{i}": i for i in range(1, num_classes)}},
                             "file_ending": ".nii.gz"}
        self.label_manager = self.plans_manager.get_label_manager(self.dataset_json)
        self.perform_everything_on_device = False
        self.verbose = False
        self.device = torch.device("cpu")
        self.logits_per_case = list(logits_per_case)

    def predict_logits_from_preprocessed_data(self, data):
        return torch.from_numpy(self.logits_per_case.pop(0))


def _case(shape, ofile=None, **extra_properties):
    properties = {
        "spacing": [1.5, 1.5, 1.5],
        "shape_after_cropping_and_before_resampling": list(shape),
        "shape_before_cropping": list(shape),
        "bbox_used_for_cropping": [[0, s] for s in shape],
        "sitk_stuff": {"spacing": (1.5, 1.5, 1.5), "origin": (0.0, 0.0, 0.0),
                       "direction": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)},
        **extra_properties,
    }
    return {"data": torch.zeros(1), "ofile": ofile, "data_properties": properties}


def _die_when_unpickled():
    raise RuntimeError("stand-in for an export worker that dies when it receives its task")


class KillsTheExportWorker:
    """Unpickling this, as an export worker does with its task, raises and ends the worker."""

    def __reduce__(self):
        return _die_when_unpickled, ()


@pytest.mark.parametrize("with_output_file", [False, True])
def test_prediction_over_the_bound_is_exported_in_this_process(monkeypatch, tmp_path, with_output_file):
    monkeypatch.setattr(nnunet_runtime_patches, "MAX_PREDICTION_BYTES_THROUGH_PIPE", 1000)
    rng = np.random.default_rng(0)
    small = rng.standard_normal((3, 2, 2, 2)).astype(np.float16)  # 48 bytes: to an export worker
    large = rng.standard_normal((3, 8, 8, 8)).astype(np.float16)  # 3,072 bytes: exported here
    after = rng.standard_normal((3, 2, 2, 3)).astype(np.float16)  # 72 bytes: to an export worker again
    logits_per_case = [small, large, after]
    names = ["small", "large", "after"]
    ofiles = [str(tmp_path / name) for name in names] if with_output_file else [None] * len(names)
    # The large case would kill an export worker that received it.
    cases = [_case(small.shape[1:], ofiles[0]),
             _case(large.shape[1:], ofiles[1], kills_the_export_worker=KillsTheExportWorker()),
             _case(after.shape[1:], ofiles[2])]

    results = StandInPredictor(logits_per_case).predict_from_data_iterator(cases, num_processes_segmentation_export=1)

    assert len(results) == len(cases)
    for logits, ofile, result in zip(logits_per_case, ofiles, results):
        if with_output_file:
            assert result is None
            result = sitk.GetArrayFromImage(sitk.ReadImage(ofile + ".nii.gz"))
        np.testing.assert_array_equal(result, np.argmax(logits, axis=0))


@pytest.mark.parametrize("with_output_file", [False, True])
def test_probabilities_of_a_prediction_over_the_bound_exported_in_this_process(
        monkeypatch, tmp_path, with_output_file):
    monkeypatch.setattr(nnunet_runtime_patches, "MAX_PREDICTION_BYTES_THROUGH_PIPE", 1000)
    large = np.random.default_rng(1).standard_normal((3, 8, 8, 8)).astype(np.float16)
    ofile = str(tmp_path / "large") if with_output_file else None

    results = StandInPredictor([large]).predict_from_data_iterator(
        [_case(large.shape[1:], ofile, kills_the_export_worker=KillsTheExportWorker())],
        save_probabilities=True, num_processes_segmentation_export=1)

    if with_output_file:
        assert results == [None]
        segmentation = sitk.GetArrayFromImage(sitk.ReadImage(ofile + ".nii.gz"))
        with np.load(ofile + ".npz") as archive:
            probabilities = archive["probabilities"]
        assert os.path.exists(ofile + ".pkl")
    else:
        assert len(results) == 1
        segmentation, probabilities = results[0]
    np.testing.assert_array_equal(segmentation, np.argmax(large, axis=0))
    np.testing.assert_allclose(probabilities, torch.softmax(torch.from_numpy(large).float(), 0).numpy(), rtol=1e-5)


@pytest.mark.parametrize("with_output_file", [False, True])
@pytest.mark.parametrize(("pipe_limit", "spatial_shape"), [
    pytest.param(1000, (2, 2, 2), id="within-bound"),
    pytest.param(None, (8, 8, 8), id="no-bound"),
])
def test_prediction_goes_to_an_export_worker(monkeypatch, tmp_path, with_output_file, pipe_limit, spatial_shape):
    monkeypatch.setattr(nnunet_runtime_patches, "MAX_PREDICTION_BYTES_THROUGH_PIPE", pipe_limit)
    logits = np.zeros((3, *spatial_shape), dtype=np.float16)
    ofile = str(tmp_path / "prediction") if with_output_file else None

    with pytest.raises(RuntimeError, match="export worker died"):
        StandInPredictor([logits]).predict_from_data_iterator(
            [_case(spatial_shape, ofile, kills_the_export_worker=KillsTheExportWorker())],
            num_processes_segmentation_export=1)


@pytest.mark.skipif(sys.platform != "win32", reason="the pipe limit is Windows-only")
@pytest.mark.skipif(os.environ.get("TOTALSEG_TEST_BIGMEM") != "1",
                    reason="needs about 11 GB of RAM; set TOTALSEG_TEST_BIGMEM=1")
def test_prediction_over_4_gib_is_exported_on_windows():
    # Task total, part 2 (26 classes and background) on a 324 x 323 x 798 grid: 4,509,663,984
    # bytes of float16 logits. Before this change the hand-over to the export worker failed with
    # OSError [WinError 87].
    # (use_cropped_logits_resampling: with no resampling to do, the export skips the full-size
    # buffer of nnU-Net's resampling and only takes the argmax, which keeps the test's memory low.)
    shape = (27, 324, 323, 798)
    logits = np.zeros(shape, dtype=np.float16)
    logits[5, 1, 2, 3] = 1
    assert logits.nbytes > 4_294_967_247
    predictor = StandInPredictor([logits])
    del logits  # so that only the predictor's loop holds it, as a real prediction

    results = predictor.predict_from_data_iterator(
        [_case(shape[1:])], num_processes_segmentation_export=1, use_cropped_logits_resampling=True)

    expected = np.zeros(shape[1:], dtype=np.uint8)
    expected[1, 2, 3] = 5
    np.testing.assert_array_equal(results[0], expected)
