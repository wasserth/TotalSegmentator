## Master
* `aortic_dissection` (aorta true / false lumen) and `renal_arteries` (celiac trunk, superior mesenteric artery, renal arteries) are openly available tasks now.
* `-ml` / `--multilabel` (`--ml` still works) takes `auto|multilabel|binary`, default `auto`: multilabel output if `-o` is a file path (ending with `.nii`, `.nii.gz` or `.dcm`), one binary mask per class if it is a directory. For a folder of NIfTI images as `-i`, `-o` has to be a folder and `auto` is multilabel (`<name>.nii.gz` per image; `-ml binary` for `<name>/`). `-ml` without a value means `auto`. **Changed default**: `-o seg.nii.gz` without `-ml` now writes a multilabel file (before: a folder named `seg.nii.gz`); `-o seg --ml` now writes binary masks into `seg/` (use `-ml multilabel` for the old `seg.nii.gz`).
* every task runs through one pipeline on nnU-Net's streaming inference (`totalsegmentator/predictor.py`): the predicted logits are resampled exactly to the input grid, in constant memory, for every task and every image size. **The segmentations of all tasks change slightly** (smooth borders at the input resolution, as with `--higher_order_resampling` before).
* requires `nnunetv2>=2.9.0` (streaming inference).
* a multilabel output (`--ml`) without a `.nii` / `.nii.gz` ending is saved as `<output>.nii.gz` (before: nibabel wrote an uncompressed `<output>.nii`).
* `-i` (and the `input` of `totalsegmentator()`) also takes a folder of NIfTI images: all of them are segmented in one run, with the models loaded once and reading and saving overlapping the GPU. `-o` is then a folder (`<name>.nii.gz` per image with `--ml`, else `<name>/`). A folder without NIfTI images is still one DICOM series. When several images share an output folder, their statistics and previews are named `<name>_statistics.json` / `<name>_preview_<task>.png`.
* `total` is one new model (Dataset825) instead of five, with 119 classes: **breaking change**: `rib_left_13` (104) and `rib_right_13` (117) are new, the ids of the right ribs, `sternum` and `costal_cartilages` shift. `--fast` and `--fastest` are the 3 mm / 6 mm configurations of the same model, so all three modes have the same classes. The previous five-model `total` (117 classes, with its previous 3 mm / 6 mm models) is available as `total_5parts_LEGACY`.
* `total_mr` is one new model (Dataset865) instead of two, with 73 classes: **breaking change**: `vertebrae` and `intervertebral_discs` are replaced by the individual vertebrae `vertebrae_C1` ... `vertebrae_L6`, the ids of the following classes shift. `--fast` and `--fastest` are the 3 mm / 6 mm configurations of the same model. The previous classes remain available with `total_v2_mr`.
* nnU-Net resamples the input to 1.5 / 3 / 6 mm for the new `total` and `total_mr` models (as set in their plans).
* removed `--model_size` (`-ms`) and the `model_size` argument of `totalsegmentator()` / `TotalSegmentatorPredictor` (the smaller models are gone).
* removed the options that worked around the memory use of the old pipeline or tuned it: `--higher_order_resampling`, `--higher_order_resampling_LEGACY`, `--resampling_order`, `--nr_thr_resamp`, `--force_split`, `--body_seg`, `--save_lowres`, `--crop_path`. On the command line the first six are ignored with a note and the last two are an error (`crop_to_body` ignores its `--nr_thr_resamp` the same way). `--test` is gone as well.
* `totalsegmentator()` in the Python API: the same arguments are gone (plus `test` and `plans`), and all arguments but `input` and `output` are keyword arguments now. Positional calls with more than two arguments raise a `TypeError` instead of silently meaning something else.
* `--save_probabilities <file.b2nd>` is back (on nnU-Net's streaming probability export): the class probabilities as a blosc2 array (`uint16`), plus the image geometry in `<file>.pkl`. One image, tasks with one model. Read them with `totalsegmentator.probabilities` (see [probabilities](resources/probabilities.md)).
* `totalsegmentator.predictor.TotalSegmentatorPredictor` keeps the models of a task loaded and segments a list of images as a batch.
* statistics are always computed at the resolution of the input image.
* a task's `crop_addon` in `map_tasks_config.py` is now the margin around its crop. Before, every region found by the `total` / body model got 20 mm and `crop_addon` only applied to a task with its own `crop_model` (`teeth`). **The segmentations of the cropped tasks with a `crop_addon` other than 20 mm change.** Tasks without a `crop_addon`, and `--roi_subset`, keep the 20 mm (the default `crop_addon`; `total_highres`: 3 mm, its body crop).
* improved `tissue_types_mr` (Dataset935, 1003 subjects) and `tissue_4_types` (Dataset486) models.
* improved `face` model (Dataset840, 1830 subjects).
* `totalseg_get_body_stats`: removed the XGBoost model (`-mt xgboost`); the CNN is the only model. `-mt` / `--model_type` and `--call_via_subprocess` are gone, and so are the `get_body_stats()` arguments `model_type`, `call_via_subprocess`, `existing_stats`, `existing_seg_img` and `use_border`. The `body_stats_xgb` weights can no longer be downloaded.
* fix misplaced DICOM SEG and RT Struct exports for series with other than the standard direction cosines (e.g. prone scans), and the DICOM SEG export of sagittal series with non-square slices


## Release 3.0.1 (intermediate release, never released on pypi)
* make work with fury > v2. This does not used VTK anymore.
* `--save_lowres` now also works with the default (1.5mm) models, not only `--fast`/`--fastest`.
* pin `uharfbuzz<0.56.1` so FURY >=2 / pygfx does not crash on import with Cython 3.3 Limited API wheels (`TypeError: Shared Cython type cython_function_or_method has the wrong size`).
* removed `dipy` dependency
* update `total` to improved model. **breaking change**: class 26 is now `vertebrae_L6` instead of `vertebrae_S1`. The previous `total` models remain available as `total_v2`.
* update `total_mr` and `appendicular_bones_mr` to improved model. The previous `total_mr` models remain available as `total_v2_mr`.
* update `appendicular_bones` to Dataset838 (1830 subjects)
* introduce parameter `--model_size small` for task `total` to further introduce runtime on CPU
* improve inference runtime and peak RAM by keeping nnU-Net inputs and predictions in memory, overlapping the first model load with input resampling, merging model/split outputs in memory, and avoiding unnecessary full-volume float64 conversions. See [runtime improvements](resources/runtime_improvements.md).
* speed up forward image resampling by running it through torch on the inference device instead of scipy on one CPU (thanks to [@mhalle](https://github.com/mhalle), [#606](https://github.com/wasserth/TotalSegmentator/pull/606)). Especially faster for higher-order interpolation (`-ro 3`). See [improved resampling](resources/improved_resampling.md). Remove the unused cupy/cucim resampling path.
* change the default input image resampling order from 1 to 3 (cheap again with torch resampling).
* add `total_highres` task: same classes as `total` at 0.75x0.75x1.0mm. Always crops to the body region (`--body_seg`).
* add `appendicular_bones_highres` task: same classes as `appendicular_bones` at 0.75x0.75x1.0mm.
* make `thigh_shoulder_muscles` and `thigh_shoulder_muscles_mr` openly available (Apache-2.0).
* add `totalseg_crop_to_vertebrae_range`: crop a multilabel segmentation (e.g. `tissue_types`) to a vertebrae range and to `body_trunc`, with optional statistics (overall or `--per_vertebrae`) and sagittal preview.


## Release 2.18.0 (12.08.2026)
* fix anterior/posterior mirroring in DICOM SEG and RT Struct exports for axial series with a negated column direction cosine
* add MCP server
* add new models and more targets to `totalseg_get_body_stats`.


## Release 2.17.0 (29.07.2026)
* add `map_tasks_config.py`
* change category of `vertebrae_body`, `vertebrae_pp` and `vertebrae_pp_refined` tasks.
* speed up `totalseg_get_phase` by using `--save_lowres` for the fast total segmentation (stats are computed on the low-res image anyway).
* fix `totalseg_download_weights`: derive `--task` choices from the task→id map so downloadable tasks can no longer be rejected as invalid choices


## Release 2.16.0 (21.07.2026)
* add `totalseg_pulmonary_report` command to generate pulmonary artery landmark measurements, JSON results and an RGB NIfTI report.
* add `totalseg_aorta_report` command to generate an aorta report with landmark diameters, section lengths/volumes, optional CPR visualization, JSON results and an RGB NIfTI report.
* change the default input image resampling order from 3 to 1 for faster resampling with very similar segmentation accuracy.


## Release 2.15.0 (01.07.2026)
* add `--resampling_order` option to choose the spline interpolation order for input image resampling. Default remains 3; setting it to 1 can speed up resampling with very similar segmentation accuracy.
* add `--save_lowres` option to save `--fast` or `--fastest` segmentations in the low-resolution model space (3mm / 6mm) without the slow upsampling step.
* add `--statistics_extra` option to compute additional per-structure metrics (`n_voxels`, intensity std/min/max, and the morphometric `centroid_vox` and `bbox_vox`). Off by default so the normal statistics runtime is unchanged.
* add `totalseg_info` command to discover available tasks and their output classes (modality, license, class index -> name) as a human-readable table or JSON. Runs instantly without a GPU or model download. Useful for scripting and AI coding agents.
* add `--list-tasks` and `--list-classes [task]` flags to the main `TotalSegmentator` command for the same discovery directly on the CLI.
* add `--report <path.json>` option to write a machine-readable run manifest (software/model versions, device, task, classes, runtime, output files) for reproducible pipelines.
* add `AGENTS.md` with guidance for using TotalSegmentator from automation and AI coding agents.
* add improved higher order resampling to make segmentations smoother (use `--higher_order_resampling` argument) during upsampling with only slightly higher runtime and memory usage. This makes segmentations a lot better! (before higher order upsampling of many labels was very very slow and memory hungry)
* runtime improvements (e.g. improved combining of segmentation parts)
* added `totalseg_spine_report`: find osteoporotic spine fractures in CT images.


## Release 2.14.0 (10.06.2026)
* allow to pass minimum component size in mm3 to `--remove_small_blobs` argument (before was hard coded to 200mm3)
* add improved model for `totalseg_get_body_stats` script: use CNN model instead of XGBoost model.
* if `-l` is passed the backend license server will only be contacted if the license number is not already set in the config file or if you pass a different license number.


## Release 2.13.0 (17.03.2026)
* when saving DICOM SEG or RT Struct try to infer orientation from DICOM input and rotate segmentation to match
* Remove version pinning of `requests` package for python < 3.10. Connected openssl issue seems to be resolved in python >= 3.9
* `--statistics` now accepts an optional output path (e.g. `--statistics /path/to/stats.json`). If no path is given, behavior is unchanged.
* add `--stats_aggregation` argument to choose between `mean` or `median` for intensity statistics
* add `totalseg_get_body_stats` script to predict body weight, size, age and sex based on a CT or MR scan. More details can be found in `resources/body_stats_prediction.md`.
* update `lung_vessels` task: now can segment arteries, veins, airways and airways wall as separate classes. The previous version of lung_vessels tasks is now available as `lung_vessels_LEGACY`.
* update `coronary_arteries` task: new skeleton-recall model with slightly increased accuracy. The previous version is now available as `coronary_arteries_LEGACY`.
* add `liver_lesions` and `liver_lesions_mr` tasks


## Release 2.12.0 (12.12.2025)
* update `heartchambers_highres` task: add postprocessing to remove segmentations outside of heart (+10mm). This fixes the issue of sometimes wrong heart segmentations in the liver or spleen. Also use the `robust_crop` option per default now for the heart chambers task.
* add support for dicom_seg output type
* The option `--output_type dicom` is now `--output_type dicom_rtstruct` (backward compatibility: `dicom` is now the same as `dicom_rtstruct`)
* **BREAKING CHANGE**: If setting `--output_type dicom_seg` or `--output_type dicom_rtstruct` the output path (`-o`) is not treated as a directory anymore but as a file path. So if you did `-o dicom_rt_struct_output_dir` you now have to do `-o dicom_rt_struct_output_dir/segmentations.dcm`
* add `trunk_cavities` task
* add `brain_aneurysm` task
* improve runtime of `dicom_seg` output type by using GPU if available
* for DICOM output use consistent colors
* if DICOM input automatically detect modality and check if correct model for this modality is used. If not, warn the user and use the correct model.
* allow multiple output types to store segmentation as e.g. nifti and dicom_seg at the same time


## Release 2.11.0
* add multilabel input support to `totalseg_combine_masks`
* remove numpy < 2 requirement
* add `teeth` task
* **IMPORTANT**: increase nnunetv2 requirement from >=2.2.1 to >=2.3.1 to support model trained on the latest nnunetv2 version (2.6.2) (i.e. `teeth` task)


## Release 2.10.0
* add `abdominal_muscles` task


## Release 2.9.0
* use `--higher_order_resampling` argument
* add `--save_probabilities` argument: save softmax probabilities. Very experimental. Requires python skills.
* bugfix in task `brain_structures`: resampling was in different order than model, resulting in slower runtime and higher RAM usage and slightly reduced accuracy.
* add `craniofacial_structures` task: add skull, mandible, teeth, sinus, etc.


## Release 2.8.0
* make `totalseg_get_modality` work with normalized intensities (images which do not have original HU values anymore)
* replace pkg_resources for python 3.12 compatibility
* remove torch < 2.6.0 requirement (fixed in nnU-Net)
* add `--robust_crop`
* improved `tissue_types_mr` model
* add mode `nearest` to ndimage.zoom to fix resampling [bug](https://github.com/wasserth/TotalSegmentator/issues/458) (thanks to @baderstine for spotting this bug)


## Release 2.7.0
* add `liver_segments` and `liver_segments_mr` tasks


## Release 2.6.0
* add evans index calculation
* require torch < 2.6.0 to avoid weight loading error (waiting for nnU-Net to fix this issue)


## Release 2.5.0
* **major update to all MR models**: double the number of training subjects (this includes a retraining of these models. Therefore results can be different from previous versions.)
* **breaking change**: the `total_mr` task now contains 50 main classes instead of 56. Some classes moved to some other tasks and `total_mr` now contains also some classes which were not part of it previously. Please see the new `total_mr` class map in the readme or in `totalsegmentator/map_to_binary.py`.
* add `tissue_4_types` task: add intermuscular fat class
* add `vertebrae_mr` task: numbered single vertebrae segmentation in MR images (for CT this is already part of the `total` task)
* add `appendicular_bones_mr` task: add appendicular bones segmentation for MR images
* add `thigh_shoulder_muscles_mr` task: add thigh and shoulder muscles segmentation for CT and MR images
* add `vertebrae_body` with new class `intervertebral_discs`
* add `body_mr` task: add body segmentation for MR images
* add `kidney_cysts` task: greatly improved kidney cyst segmentation compared to the `kidney_cyst` class which is part of `total` task
* add `breasts` task: add breast segmentation
* add `oculomotor_muscles` task: add oculomotor muscles model (thanks to Philippe)
* add `lung_nodules` task (thanks to [BLUEMIND AI](https://bluemind.co/))
* update `coronary_arteries` task: increased number of training subjects, including non-contrast images
* add option to remove small connected components in postprocessing
* add `totalseg_get_modality`: estimate modality (CT or MR) from input image
* removed `rt_utils` and `p_tqdm` dependency
* change pi_time threshold for arterial late phase from 50s to 60s


## Release 2.4.0
* add brain structures
* add liver vessels
* greatly improved phase classification model


## Release 2.3.0
* Bugfixes
* add headneck structures


## Release 2.2.1
* also return statistics from python api
* add `totalseg_get_phase`
* major bugfix: rib labels were in wrong order
* hide nnunetv2 2.3.1 warning: `Detected old nnU-Net plans format. Attempting to reconstruct network architecture...`
* add mr models


## Release 2.1.0
* Bugfix: add flush to DummyFile
* Require python >= 3.9 in setup.py
* properly add `vertebrae_body` model
* add `--roi_subset_robust` argument
* add `--fastest` argument
* allow `mps` as device (but not supported by pytorch yet)
* add inline python version requirement for `requests` package
* if input spacing same as resampling spacing then skip resampling
* from python api also return nifti with label map in header
* input to python api can be a Nifti1Image object or a file path
* upgrade to `nnunetv2>=2.2.1`
* for `total` task use nnU-Net `step_size=0.8` instead of `0.5` for faster runtime while only decreasing dice by 0.001
* minor edits and bugfixes


## Release 2.0.5
* downgrade nnunet to 2.1 to fix bug in `fast` model


## Release 2.0.4
* temporary fix of critical bug in `fast` model. Proper fix in next release.


## LEGACY BUGFIX Release 1.5.7
* download all weights from github releases instead of zenodo


## Release 2.0.3
* fix critical bug in `body` task postprocessing: sometimes all foreground removed


## Release 2.0.2
* allow more than 10 classes in `--roi_subset`
* bugfix in `appendicular_bones` auxiliary mapping
* in multilabel output only show classes selected in `--roi_subset` if selected
* make statistics work with dicom input


## Release 2.0.1
* add option `--v1_order` to use the old class order from v1


## Release 2.0.0
* train models with nnU-Net v2 (nnunet_cust dependency no longer needed)
* roi_subset a lot faster, because cropping with 6mm low res model to roi first
* more classes and improved training dataset (for details see `resources/improvements_in_v2.md`)
* bugfix to make cli available on windows
* bugfixes in dicom io
* add `--skip_saving` argument
* automatic tests on windows, linux and mac
* statistics are not calculated anymore for ROIs which are cut off by the top or bottom of the image (use `stats_include_incomplete` to change this behaviour)
* add postprocessing for body segmentation: remove small blobs
* use dicom2nifti for dicom conversion instead of dcm2niix because easier to use across platforms


## Release 1.5.6
* remove verbose print outs not needed
* add helper script for manual setup
* add fast statistics
* download weights from different server for faster and more stable download
* fix `requests` version to avoid `urllib3` openssl error
* minor bugfixes


## Release 1.5.5
* add independent script to download weights
* bugfixes


## Release 1.5.4
* support dicom input
* support dicom rt struct output
* add usage stats


## Release 1.5.3
* Correct wording in error messages
* add `--roi_subset` argument
* Use newer nnunet-customized version to avoid sklearn import error
* add `totalseg_import_weights` function
* add python api


## Release 1.5.2
* bugfix in cucim resampling
* add 6mm body model
* multilabel files contain label names in extended header
* add body model
* add pleural effusion model
* remove SimpleITK version requirement


## Release 1.4.0
* bugfixes
* add lung_vessels model
* add intracerebral hemorrhage model
* add coronary artery model
* preview file was renamed from `preview.png` to `preview_total.png`
* Split very big images into 3 parts and process one by one to avoid memory problems
* fix: check if input is 4d and then truncate to 3d
* make it work with windows
* make it work with cpu


## Release 1.3
* make output spacing exactly match input spacing
* improve weights download


## Release 1.2
* fix SimpleITK version to 2.0.2 to avoid nifti loading error


## Release 1.1
* Optimize statistics runtime
* fix server bugs
* add radiomics feature calculation


## Release 1.0
* Initial release
