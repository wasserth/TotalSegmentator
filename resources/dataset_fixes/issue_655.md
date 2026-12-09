# Review and repair of lung lobe annotations in CT dataset v3.0.0

This companion to [issue #655](https://github.com/wasserth/TotalSegmentator/issues/655) verifies four reported cases against the original masks in [TotalSegmentator CT dataset v3.0.0](https://doi.org/10.5281/zenodo.22688904).

| Study | Finding | Result |
| --- | --- | --- |
| `s1842` | Four detached components in the left lower lobe mask | Remove 18 voxels. Inferior union boundary moves from `z=655` to `z=820`. |
| `s0032` | One detached component in the left lower lobe mask | Remove 1,872 voxels. Inferior union boundary moves from `z=18` to `z=30`. |
| `s1102` | One detached voxel in the left lower lobe mask | Remove one voxel. Inferior union boundary moves from `z=131` to `z=143`. |
| `s1289` | A 626-voxel cross-section at coronal `y=107` joins the main component at `y=106` | Verify both planes. The anatomical boundary awaits review. |

The indices are zero-based after reorientation to RAS. Component selection uses 26-neighbor connectivity and pinned checksums of the released NIfTI masks. Only the listed components are selected for removal. The exports retain the source geometry.

Run the script with the original archive to verify the findings. It requires NumPy, SciPy, and NiBabel.

```bash
python resources/dataset_fixes/issue_655.py /path/to/Totalsegmentator_dataset_v300.zip
```

To write the three repaired NIfTI files under a separate directory, add `--output /path/to/repaired-masks`. This keeps the release archive available as the source of record.
