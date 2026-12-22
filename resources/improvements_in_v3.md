# Changes and improvements in TotalSegmentator v3

In v3 we did the following improvements:

* `total` and `appendicular_bones` tasks: We added 291 pediatric CT images to improve the segmentation performance on children. Moreover, we greatly improved the label quality: We fixed many small errors in the segmentations, we refined the labels especially for bones structures (e.g. femur segmentations a lot more precise now), for ribs we added the missing part close to the spine, and we fixed the vertebrae label mixups. This results in a more accurate segmentation model. Since the previous version was already quite good the changes might be noticeable only for very specific cases.  

* `total_mr` and `appendicular_bones_mr` tasks: We added 246 whole body MR images, 249 pediatric MR images, and 170 MR images where the model failed before. Moreover, we improved the label quality on all existing cases. This results in a greatly improved segmentation model.

* `total_highres` task: The `total` model is trained on images resampled to 1.5mm isotropic resolution which is a good trade-off between speed and accuracy for most use cases. However, for some cases a higher resolution is beneficial. For these cases you can use the `total_highres` model which is trained on images resampled to 0.75 x 0.75 x 1.0mm isotropic resolution. But be aware: This takes a lot more RAM, GPU memory and runtime! Do not run on big CT images.

* `appendicular_bones_highres` task: Same classes as `appendicular_bones`, trained at 0.75 x 0.75 x 1.0mm. Takes more RAM, GPU memory and runtime than the 1.5mm model.

If you need the same segmentation results as in v2, you can use the task `total_v2` and `total_v2_mr`. This runs the old models from v2.


## Breaking changes from v2 to v3
* `total` task: class 26 is vertebrae_L6 instead of vertebrae_S1. So most of the time vertebrae_L6 is empty since most people on have 5 lumbar vertebrae. `sacrum` contains the full sacrum now. In the past `vertebrae_S1` contained parts of the sacrum and contained L6 if present. The new behaviour is more intuitive.
* `total` task: new classes `rib_left_13` (104) and `rib_right_13` (117). The ids of the right ribs, `sternum` and `costal_cartilages` increase accordingly.
* `total_mr` task: `vertebrae` and `intervertebral_discs` are replaced by the individual vertebrae `vertebrae_C1` ... `vertebrae_L6` (ids 19-43). The ids of all following classes increase accordingly.


## Speed improvements
* Measured runtime, RAM and GPU memory (also for `total_highres`) are in [runtime_v3.0.1.md](runtime_v3.0.1.md).

* We improved inference runtime and peak RAM by keeping nnU-Net inputs and predictions in memory, overlapping the first model load with input resampling, merging multi-model and split-image outputs in memory, and avoiding unnecessary full-volume copies and float64 conversions. See [runtime_improvements.md](runtime_improvements.md) for improvement in numbers.


## Accuracy

Dice score and normalised surface distance (NSD, distance threshold 3 mm) for the `total` model in v3:

| Setting                                      | Dice  | NSD   |
| -------------------------------------------- | ----- | ----- |
| default (1.5 mm)                             | 0.924 | 0.96  |
| `--fast` (3 mm)                              | 0.846 | 0.933 |
| `--fastest` (6 mm)                           | 0.667 | 0.831 |

So basically `default` is best. If you need faster use `--fast`. Only use `--fastest` to find very rough positions of structures.


## Public dataset

The public training dataset for `total` and `total_mr` was updated to contain these new images and labels.

For v3 we did not use a `validation` set anymore. There is only `train` and `test` set.


## Still open problems

* for the pediatric dataset we did not manually correct the ribs and the small vessels (e.g. subclavian artery,...). Those are often hard to identify on these images. Fixing those should give a small improvement in the future.
* the GT segmentation of the colon/small_bowel is sometimes bad because the colon is so messy it is not possible to disentangle colon and small_bowel


## Acknowledgments

We want to thank Brian Derstine, Sven Holcombe, Murong Xu, Martin Segeroth, Michael Bach, Paul Hehenkamp and Andrew Nicoli for their help in improving the labels for the improved `total` and `total_mr` models.
