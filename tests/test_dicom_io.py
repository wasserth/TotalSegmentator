import nibabel as nib
import numpy as np
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from totalsegmentator.dicom_io import dcm_to_nifti, save_mask_as_dicomseg, save_mask_as_rtstruct


ORIENTATIONS = {
    "axial": (1, 0, 0, 0, 1, 0),
    "axial_prone": (-1, 0, 0, 0, -1, 0),
    "axial_rows_flipped": (1, 0, 0, 0, -1, 0),
    "axial_columns_flipped": (-1, 0, 0, 0, 1, 0),
    "coronal": (1, 0, 0, 0, 0, -1),
    "coronal_columns_flipped": (-1, 0, 0, 0, 0, -1),
    "coronal_rows_flipped": (1, 0, 0, 0, 0, 1),
    "sagittal": (0, 1, 0, 0, 0, -1),
    "sagittal_columns_flipped": (0, -1, 0, 0, 0, -1),
    "sagittal_rows_flipped": (0, 1, 0, 0, 0, 1),
    "axial_transposed": (0, 1, 0, 1, 0, 0),
    "axial_transposed_columns_flipped": (0, -1, 0, 1, 0, 0),
    "coronal_transposed": (0, 0, -1, 1, 0, 0),
    "sagittal_transposed": (0, 0, -1, 0, 1, 0),
}


def _write_series(folder, orientation):
    """Write a CT series with an object that has no mirror symmetry. Returns the object per SOPInstanceUID."""
    slices, rows, cols = 12, 40, 32
    volume = np.zeros((slices, rows, cols), dtype=np.int16)
    volume[2:6, 5:15, 6:22] = 1000
    volume[2:4, 15:22, 6:12] = 1000
    normal = np.cross(orientation[:3], orientation[3:])
    study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    masks = {}
    for i in range(slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
        ds.Modality, ds.PatientID, ds.PatientName = "CT", "test", "test"
        ds.PatientBirthDate = ds.PatientSex = ds.AccessionNumber = ds.StudyID = ds.ReferringPhysicianName = ""
        ds.StudyDate, ds.StudyTime = "20200101", "000000"
        ds.SeriesNumber, ds.InstanceNumber = 1, i + 1
        ds.ImageOrientationPatient = [float(v) for v in orientation]
        ds.ImagePositionPatient = [float(v) for v in np.array([10, 20, 30]) + 2 * i * normal]
        ds.PixelSpacing, ds.SliceThickness = [1.0, 1.0], 2.0
        ds.Rows, ds.Columns, ds.SamplesPerPixel = rows, cols, 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = 1, 0
        ds.PixelData = volume[i].tobytes()
        ds.save_as(folder / f"{i:03d}.dcm")
        masks[ds.SOPInstanceUID] = volume[i] > 500
    return masks


@pytest.fixture(params=ORIENTATIONS.values(), ids=ORIENTATIONS.keys())
def series(request, tmp_path):
    dicom_dir = tmp_path / "dicom"
    dicom_dir.mkdir()
    masks = _write_series(dicom_dir, request.param)
    dcm_to_nifti(dicom_dir, tmp_path / "ct.nii.gz")
    img = nib.load(tmp_path / "ct.nii.gz")
    seg = (np.asanyarray(img.dataobj) > 500).astype(np.uint8)
    return dicom_dir, masks, seg, img.affine


def test_dicomseg_lies_on_the_source_pixels(series, tmp_path):
    hd = pytest.importorskip("highdicom")
    dicom_dir, masks, seg, affine = series
    save_mask_as_dicomseg(seg, {1: "liver"}, dicom_dir, tmp_path / "seg.dcm", affine)

    exported = hd.seg.segread(tmp_path / "seg.dcm").get_pixels_by_source_instance(
        list(masks), ignore_spatial_locations=True, assert_missing_frames_are_empty=True)[..., 0]
    np.testing.assert_array_equal(exported > 0, np.stack(list(masks.values())))


def test_rtstruct_lies_on_the_source_pixels(series, tmp_path):
    rt_utils = pytest.importorskip("rt_utils")
    dicom_dir, masks, seg, _ = series
    save_mask_as_rtstruct(seg, {1: "liver"}, dicom_dir, tmp_path / "rtstruct.dcm")

    rtstruct = rt_utils.RTStructBuilder.create_from(str(dicom_dir), str(tmp_path / "rtstruct.dcm"))
    exported = rtstruct.get_roi_mask_by_name("liver")
    expected = np.stack([masks[ds.SOPInstanceUID] for ds in rtstruct.series_data], axis=-1)
    np.testing.assert_array_equal(exported, expected)
