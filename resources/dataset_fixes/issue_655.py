"""Verify and optionally export the CT v3.0.0 label corrections in issue #655."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
from scipy import ndimage


LABEL = "lung_lower_lobe_left"
LOBES = (
    LABEL,
    "lung_upper_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
)
CONNECTIVITY_2D = np.ones((3, 3), dtype=bool)
CONNECTIVITY_3D = np.ones((3, 3, 3), dtype=bool)

# Seeds use zero-based voxel indices after NIfTI reorientation to RAS.
# Each record contains the exact released mask hash, reviewed seeds and component sizes,
# and the expected inferior boundary of the five-lobe union before and after repair.
REPAIRS = {
    "s1842": (
        "7ab0703438fb6e6a6f0901aaf6f34273c22c1426d1364bf9fec5c7adbe4de528",
        (((226, 294, 655), 3), ((228, 294, 657), 3), ((230, 294, 660), 9), ((232, 294, 663), 3)),
        (655, 820),
    ),
    "s0032": (
        "b57b619a55345be5d7cb0851ab78585d33488164b8faea4a5e4f4bd3d425b92d",
        (((54, 71, 25), 1872),),
        (18, 30),
    ),
    "s1102": (
        "bf19337a0b4d443927ea98cc8a3d6b6a1cd358c03bb1929436d030c937936f3f",
        (((48, 117, 131), 1),),
        (131, 143),
    ),
}
S1289_HASH = "0ee48b8bf0dd643ba8f846dd453c447c3bf887f42b107be36687cc299af0006d"


def read_mask(archive, study, label, expected_sha256=None):
    suffix = f"{study}/segmentations/{label}.nii.gz"
    matches = [name for name in archive.namelist() if name == suffix or name.endswith("/" + suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one archive member for {suffix}")
    payload = archive.read(matches[0])
    if expected_sha256 and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"Unexpected released mask checksum for {study}/{label}")
    return nib.Nifti1Image.from_bytes(gzip.decompress(payload))


def nonempty_axes(mask):
    return [np.flatnonzero(mask.any(axis=tuple(d for d in range(mask.ndim) if d != a)))
            for a in range(mask.ndim)]


def find_reviewed_components(mask, seeds):
    axes = nonempty_axes(mask)
    start = np.array([a[0] for a in axes])
    region = tuple(slice(a[0], a[-1] + 1) for a in axes)
    components, _ = ndimage.label(mask[region], structure=CONNECTIVITY_3D)
    counts = np.bincount(components.ravel())
    main = 1 + np.argmax(counts[1:])
    selected = set()
    for coord, expected in seeds:
        component = int(components[tuple(np.asarray(coord) - start)])
        if component in (0, main) or component in selected or counts[component] != expected:
            raise ValueError(f"Reviewed detached component changed at {coord}")
        selected.add(component)
    removed = np.zeros(mask.shape, dtype=bool)
    removed[region] = np.isin(components, sorted(selected))
    return removed


def inferior_bounds(archive, study, ras, original, corrected):
    other_lobes = np.zeros(original.shape[2], dtype=bool)
    for label in LOBES[1:]:
        image = nib.as_closest_canonical(read_mask(archive, study, label))
        if image.shape != ras.shape or not np.allclose(image.affine, ras.affine, atol=0.001, rtol=0):
            raise ValueError(f"Lobe geometry differs for {study}/{label}")
        other_lobes |= np.any(np.asarray(image.dataobj) != 0, axis=(0, 1))
    return tuple(int(np.flatnonzero(other_lobes | mask.any(axis=(0, 1)))[0])
                 for mask in (original, corrected))


def write_repaired_mask(outfile, native, ras, removed):
    reverse = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(ras.affine),
        nib.orientations.io_orientation(native.affine),
    )
    remove_native = nib.orientations.apply_orientation(removed, reverse)
    original = np.asarray(native.dataobj)
    if remove_native.shape != native.shape or not np.all(original[remove_native] != 0):
        raise ValueError(f"Invalid inverse mapping for {outfile.name}")
    corrected = original.copy()
    corrected[remove_native] = 0
    outfile.parent.mkdir(parents=True, exist_ok=True)
    if outfile.exists():
        raise FileExistsError(outfile)
    nib.save(nib.Nifti1Image(corrected, native.affine, header=native.header.copy()), outfile)
    reopened = nib.load(outfile)
    if not np.allclose(reopened.affine, native.affine, atol=1e-6, rtol=0) or not np.array_equal(
        np.asarray(reopened.dataobj), corrected
    ):
        raise ValueError(f"Reopened mask differs for {outfile.name}")


def verify_s1289(archive):
    def touched_ids(labels, section):
        expanded = ndimage.binary_dilation(section, structure=CONNECTIVITY_2D)
        return set(np.unique(labels[expanded])) - {0}

    native = read_mask(archive, "s1289", LABEL, S1289_HASH)
    mask = np.asarray(nib.as_closest_canonical(native).dataobj) != 0
    labels, _ = ndimage.label(mask[:, 107, :], structure=CONNECTIVITY_2D)
    counts = np.bincount(labels.ravel())
    main_id = 1 + np.argmax(counts[1:])
    reported_region = (slice(39, 88), slice(91, 112))
    matches = [i for i, bounds in enumerate(ndimage.find_objects(labels), start=1)
               if bounds == reported_region and counts[i] == 626 and i != main_id]
    if len(matches) != 1:
        raise ValueError("Expected the detached cross-section at s1289 y=107")
    adjacent, _ = ndimage.label(mask[:, 106, :], structure=CONNECTIVITY_2D)
    if not touched_ids(adjacent, labels == main_id) & touched_ids(adjacent, labels == matches[0]):
        raise ValueError("Expected a connection to the main lobe on s1289 y=106")
    return {
        "study": "s1289",
        "status": "boundary_needs_review",
        "ras_coronal_slice": 107,
        "region_voxels_on_slice": 626,
        "connected_on_ras_coronal_slice": 106,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to Totalsegmentator_dataset_v300.zip")
    parser.add_argument("--output", type=Path, help="Write the three repaired masks in this separate directory")
    args = parser.parse_args()

    with ZipFile(args.archive) as archive:
        report = [verify_s1289(archive)]
        for study, (sha256, seeds, expected_bounds) in REPAIRS.items():
            native = read_mask(archive, study, LABEL, sha256)
            ras = nib.as_closest_canonical(native)
            original = np.asarray(ras.dataobj) != 0
            removed = find_reviewed_components(original, seeds)
            observed = inferior_bounds(archive, study, ras, original, original & ~removed)
            if observed != expected_bounds:
                raise ValueError(f"Unexpected inferior bounds for {study}: {observed}")
            if args.output is not None:
                write_repaired_mask(args.output / study / "segmentations" / f"{LABEL}.nii.gz", native, ras, removed)
            report.append({
                "study": study,
                "status": "verified" if args.output is None else "exported",
                "removed_voxels": int(np.count_nonzero(removed)),
                "inferior_z_before_after": observed,
            })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
