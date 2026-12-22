import os
import sys
import random
import json
import time
import string
import shutil
import zipfile
from pathlib import Path

from tqdm import tqdm
import requests
import numpy as np
import nibabel as nib

from totalsegmentator.map_to_binary import class_map, class_map_5_parts, commercial_models
from totalsegmentator.config import get_totalseg_dir, get_weights_dir, is_valid_license, has_valid_license, has_valid_license_offline, get_version
from totalsegmentator.nifti_ext_header import load_multilabel_nifti, add_label_map_to_nifti
from totalsegmentator.map_tasks_config import TASK_ID_WEIGHTS_CONFIGS

def robust_rmtree(path, max_retries=3, delay=0.5):
    """
    Robustly remove a directory tree, handling issues with NFS and network filesystems.
    
    Args:
        path: Path to directory to remove
        max_retries: Maximum number of retry attempts
        delay: Delay in seconds between retries
    """
    for attempt in range(max_retries):
        try:
            if os.path.exists(path):
                shutil.rmtree(path)
            return  # Success
        except OSError as e:
            if attempt < max_retries - 1:
                # Wait and retry
                time.sleep(delay)
                delay *= 2  # Exponential backoff
            else:
                # Last attempt failed, raise the error
                raise OSError(f"Failed to remove {path} after {max_retries} attempts: {e}")


def download_model_with_license_and_unpack(task_name, config_dir):
    # Get License Number
    totalseg_dir = get_totalseg_dir()
    totalseg_config_file = totalseg_dir / "config.json"
    if totalseg_config_file.exists():
        with open(totalseg_config_file) as f:
            config = json.load(f)
        license_number = config["license_number"]
    else:
        print(f"ERROR: Could not find config file: {totalseg_config_file}")
        return False

    tempfile = config_dir / "tmp_download_file.zip"
    url = "https://backend.totalsegmentator.com:443/"

    # Download
    try:
        st = time.time()
        r = requests.post(url + "download_weights",
                          json={"license_number": license_number,
                                "task": task_name,
                                "version": get_version()},
                          timeout=300,
                          stream=True)
        r.raise_for_status()  # Raise an exception for HTTP errors (4xx, 5xx)

        if r.ok:
            with open(tempfile, "wb") as f:
                # without progress bar
                # f.write(r.content)

                total_size = int(r.headers.get('content-length', 0))
                progress_bar = tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading")
                for chunk in r.iter_content(chunk_size=8192 * 16):
                    progress_bar.update(len(chunk))
                    f.write(chunk)
                progress_bar.close()

            print("Download finished. Extracting...")
            with zipfile.ZipFile(config_dir / "tmp_download_file.zip", 'r') as zip_f:
                zip_f.extractall(config_dir)
            # print(f"  downloaded in {time.time()-st:.2f}s")
        else:
            if r.json()['status'] == "invalid_license":
                print(f"ERROR: Invalid license number ({license_number}). Please check your license number or contact support.")
                sys.exit(1)

    except Exception as e:
        raise e
    finally:
        if tempfile.exists():
            os.remove(tempfile)


def download_url_and_unpack(url, config_dir):

    # Not needed anymore since downloading from github assets (actually results in an error)
    # if "TOTALSEG_DISABLE_HTTP1" in os.environ and os.environ["TOTALSEG_DISABLE_HTTP1"]:
    #     print("Disabling HTTP/1.0")
    # else:
    #     import http.client
    #     # helps to solve incomplete read errors
    #     # https://stackoverflow.com/questions/37816596/restrict-request-to-only-ask-for-http-1-0-to-prevent-chunking-error
    #     http.client.HTTPConnection._http_vsn = 10
    #     http.client.HTTPConnection._http_vsn_str = 'HTTP/1.0'

    tempfile = config_dir / "tmp_download_file.zip"

    try:
        st = time.time()
        with open(tempfile, 'wb') as f:
            # session = requests.Session()  # making it slower

            with requests.get(url, stream=True) as r:
                r.raise_for_status()

                # With progress bar
                total_size = int(r.headers.get('content-length', 0))
                progress_bar = tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading")
                for chunk in r.iter_content(chunk_size=8192 * 16):
                    progress_bar.update(len(chunk))
                    f.write(chunk)
                progress_bar.close()

        print("Download finished. Extracting...")
        # call(['unzip', '-o', '-d', network_training_output_dir, tempfile])
        with zipfile.ZipFile(config_dir / "tmp_download_file.zip", 'r') as zip_f:
            zip_f.extractall(config_dir)
        # print(f"  downloaded in {time.time()-st:.2f}s")
    except Exception as e:
        raise e
    finally:
        if tempfile.exists():
            os.remove(tempfile)


def download_pretrained_weights(task_id):

    config_dir = get_weights_dir()
    config_dir.mkdir(exist_ok=True, parents=True)

    old_weights = [
        "nnUNet/3d_fullres/Task251_TotalSegmentator_part1_organs_1139subj",
        "nnUNet/3d_fullres/Task252_TotalSegmentator_part2_vertebrae_1139subj",
        "nnUNet/3d_fullres/Task253_TotalSegmentator_part3_cardiac_1139subj",
        "nnUNet/3d_fullres/Task254_TotalSegmentator_part4_muscles_1139subj",
        "nnUNet/3d_fullres/Task255_TotalSegmentator_part5_ribs_1139subj",
        "nnUNet/3d_fullres/Task256_TotalSegmentator_3mm_1139subj",
        "nnUNet/3d_fullres/Task258_lung_vessels_248subj",
        "nnUNet/3d_fullres/Task200_covid_challenge",
        "nnUNet/3d_fullres/Task201_covid",
        "nnUNet/3d_fullres/Task150_icb_v0",
        "nnUNet/3d_fullres/Task260_hip_implant_71subj",
        "nnUNet/3d_fullres/Task269_Body_extrem_6mm_1200subj",
        "nnUNet/3d_fullres/Task503_cardiac_motion",
        "nnUNet/3d_fullres/Task273_Body_extrem_1259subj",
        "nnUNet/3d_fullres/Task315_thoraxCT",
        "nnUNet/3d_fullres/Task008_HepaticVessel",
        "nnUNet/3d_fullres/Task417_heart_mixed_317subj",
        "nnUNet/3d_fullres/Task278_TotalSegmentator_part6_bones_1259subj",
        "nnUNet/3d_fullres/Task435_Heart_vessels_118subj",
        # "Dataset297_TotalSegmentator_total_3mm_1559subj",  # for >= v2.0.4
        "Dataset297_TotalSegmentator_total_3mm_1559subj_v204",  # for >= v2.0.5
        # "Dataset298_TotalSegmentator_total_6mm_1559subj",  # for >= v2.0.5
        "Dataset302_vertebrae_body_1559subj",
        "body_stats_models_2026_02_11",
        "body_stats_models_2026_03_24"
    ]

    # url = "http://backend.totalsegmentator.com"
    url = "https://github.com/wasserth/TotalSegmentator/releases/download"

    if task_id not in TASK_ID_WEIGHTS_CONFIGS:
        raise ValueError(f"For task_id {task_id} no download path was found.")

    info = TASK_ID_WEIGHTS_CONFIGS[task_id]

    # Resolve Path
    folder_path = info.get("foldername")
    rel_path = info.get("rel_path")
    if rel_path is not None:
        folder_path = Path(rel_path) / Path(folder_path)
    weights_path = config_dir / Path(folder_path)

    # Resolve URL
    version = info.get("version")
    WEIGHTS_URL = None

    if version == "TODO":
        WEIGHTS_URL = "TODO"
    elif version is not None:
        filename = info.get("foldername")
        WEIGHTS_URL = f"{url}/{version}/{filename}.zip"

    for old_weight in old_weights:
        if (config_dir / old_weight).exists():
            robust_rmtree(config_dir / old_weight)

    if not weights_path.exists():

        print(f"Downloading model for Task {task_id} ...")

        commercial_models_inv = {v: k for k, v in commercial_models.items()}
        weights_path.parent.mkdir(exist_ok=True, parents=True)
        if info.get("commercial"):
            # String ids (e.g. body_stats_ct) are the license-server task name.
            # Numeric commercial datasets (e.g. total_highres parts) use the folder name.
            download_task_name = task_id if isinstance(task_id, str) else info.get("foldername", task_id)
            download_model_with_license_and_unpack(download_task_name, weights_path.parent)
        elif task_id in commercial_models_inv:
            download_task_name = commercial_models_inv[task_id]
            download_model_with_license_and_unpack(download_task_name, weights_path.parent)
        else:
            # r = requests.get(WEIGHTS_URL)
            # with zipfile.ZipFile(io.BytesIO(r.content)) as zip_f:
            #     zip_f.extractall(config_dir)
            #     print(f"Saving to: {config_dir}")

            # download_url(WEIGHTS_URL, config_dir / "tmp_download_file.zip")
            # with zipfile.ZipFile(config_dir / "tmp_download_file.zip", 'r') as zip_f:
            #     zip_f.extractall(config_dir)
            #     print(config_dir)
            # delete tmp file
            # (config_dir / "tmp_download_file.zip").unlink()

            if WEIGHTS_URL is None:
                raise FileNotFoundError(f"The weights of model {task_id} are not downloaded automatically. Place the model folder "
                                        f"at {weights_path} (from a zip: totalseg_import_weights -i <zip>).")
            download_url_and_unpack(WEIGHTS_URL, weights_path.parent)

        if not weights_path.exists():
            raise RuntimeError(
                f"Download of task {task_id} finished, but the expected weights folder "
                f"was not created: {weights_path}. The archive may contain a different dataset."
            )


def save_binary_niftis(data, affine, header, label_map, out_dir, nr_threads=6, nora_tag="None"):
    """
    Save one binary mask per class (out_dir / "<name>.nii.gz") from a multilabel array in memory.

    Threads, not processes: the comparison (numpy) and the gzip compression (zlib) release the GIL, so the classes are
    written in parallel without copying the label map to other processes or reading it back from disk per class.

    label_map: {label_id: name} of the classes to save.
    """
    from concurrent.futures import ThreadPoolExecutor
    import subprocess

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    def save(item):
        label_id, name = item
        output_path = str(out_dir / f"{name}.nii.gz")
        nib.save(nib.Nifti1Image((data == label_id).view(np.uint8), affine, header), output_path)
        if nora_tag != "None":
            subprocess.call(f"/opt/nora/src/node/nora -p {nora_tag} --add {output_path} --addtag mask", shell=True)

    with ThreadPoolExecutor(max(1, nr_threads)) as executor:
        list(executor.map(save, label_map.items()))


def combine_masks_to_multilabel_file(masks_dir, multilabel_file):
    """
    Generate one multilabel nifti file from a directory of single binary masks of each class.
    This multilabel file is needed to train a nnU-Net.

    masks_dir: path to directory containing all the masks for one subject
    multilabel_file: path of the output file (a nifti file)
    """
    masks_dir = Path(masks_dir)
    ref_img = nib.load(masks_dir / "liver.nii.gz")
    masks = class_map["total"].values()
    img_out = np.zeros(ref_img.shape).astype(np.uint8)

    for idx, mask in enumerate(masks):
        if os.path.exists(f"{masks_dir}/{mask}.nii.gz"):
            img = nib.load(f"{masks_dir}/{mask}.nii.gz").get_fdata()
        else:
            print(f"Mask {mask} is missing. Filling with zeros.")
            img = np.zeros(ref_img.shape)
        img_out[img > 0.5] = idx+1

    nib.save(nib.Nifti1Image(img_out, ref_img.affine), multilabel_file)


def combine_masks(mask_dir, class_type, multilabel=False):
    """
    Combine classes to masks

    mask_dir: directory of totalsegmetator masks or path to a multilabel nifti file
    class_type: ribs | vertebrae | vertebrae_ribs | lung | heart | list of custom class names
    multilabel: if True, the output mask is a multilabel nifti file

    returns: nibabel image
    """
    rib_classes = [f"rib_left_{idx}" for idx in range(1, 14)] + [f"rib_right_{idx}" for idx in range(1, 14)]  # + ["sternum",]
    optional = {"rib_left_13", "rib_right_13"}  # not in the output of total_5parts_LEGACY / total_v2
    if class_type == "ribs":
        masks = rib_classes
    elif class_type == "vertebrae":
        masks = list(class_map_5_parts["class_map_part_vertebrae"].values())
    elif class_type == "vertebrae_ribs":
        masks = list(class_map_5_parts["class_map_part_vertebrae"].values()) + rib_classes
    elif class_type == "lung":
        masks = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                 "lung_middle_lobe_right", "lung_lower_lobe_right"]
    elif class_type == "lung_left":
        masks = ["lung_upper_lobe_left", "lung_lower_lobe_left"]
    elif class_type == "lung_right":
        masks = ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
    elif class_type == "pelvis":
        masks = ["femur_left", "femur_right", "hip_left", "hip_right"]
    elif class_type == "body":
        masks = ["body_trunc", "body_extremities"]
    else:
        masks = class_type

    if mask_dir.is_file():
        img, label_map = load_multilabel_nifti(mask_dir)  # label_map: {id:name}
        label_map_inv = {name: id for id, name in label_map.items()}
        target_label_ids = [label_map_inv[mask_name] for mask_name in masks
                            if mask_name in label_map_inv or mask_name not in optional]
        img_data = img.get_fdata()
        combined = np.zeros(img_data.shape, dtype=np.uint8)
        for label_id in target_label_ids:
            combined[img_data == label_id] = 1
        combined_img = nib.Nifti1Image(combined, img.affine)
    else:
        ref_img = None
        masks = [mask for mask in masks if (mask_dir / f"{mask}.nii.gz").exists() or mask not in optional]
        for mask in masks:
            if (mask_dir / f"{mask}.nii.gz").exists():
                ref_img = nib.load(mask_dir / f"{masks[0]}.nii.gz")
            else:
                raise ValueError(f"Could not find {mask_dir / mask}.nii.gz. Did you run TotalSegmentator successfully?")

        combined = np.zeros(ref_img.shape, dtype=np.uint8)
        for idx, mask in enumerate(masks):
            if (mask_dir / f"{mask}.nii.gz").exists():
                img = nib.load(mask_dir / f"{mask}.nii.gz").get_fdata()
                combined[img > 0.5] = 1

        combined_img = nib.Nifti1Image(combined, ref_img.affine)

    if multilabel:
        combined_img = add_label_map_to_nifti(combined_img, {1: class_type})

    return combined_img


def reorder_multilabel_like_v1(data, label_map_v2, label_map_v1):
    """
    Reorder a multilabel image from v2 to v1
    """
    label_map_v2_inv = {v: k for k, v in label_map_v2.items()}
    lut = np.zeros(max(label_map_v2) + 1, dtype=np.uint8)       # v2 id -> v1 id, in one pass over the image
    for label_id, label_name in label_map_v1.items():
        if label_name in label_map_v2_inv:
            lut[label_map_v2_inv[label_name]] = label_id
        # heart chambers are not in v2 anymore. The results seg will be empty for these classes
    order = "F" if data.flags.f_contiguous else "C"             # keep the memory layout of data
    return lut[data.ravel(order=order)].reshape(data.shape, order=order)
