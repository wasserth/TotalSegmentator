# Every task runs through the same pipeline (predictor.py):
#   task_id                one nnU-Net model, or a list of models whose label maps are merged (a later one wins)
#   crop                   classes of a rough segmentation; the models only see their bounding box + crop_addon (mm)
#   crop_addon             the margin around that region (also around the region of roi_subset)
#   crop_model             the task that provides that rough segmentation (default: a low resolution total / body model)
#   robust_crop            use the 3 mm instead of the 6 mm model for it
#   remove_outside         classes of the rough segmentation; everything further than remove_outside_dilation (mm)
#                          away from them is removed
#   input_resampling       how the image gets to the model's spacing (which the model's plans define):
#                          "cubic": cubic spline on all three axes, on the inference device - for the models whose
#                                   training images were resampled to the model spacing this way before nnU-Net saw
#                                   them
#                          "plans": nnU-Net's resampling as configured in the model's plans
#   step_size              sliding window step (default: 0.8 for the total tasks, else 0.5)
DEFAULT_CONFIG = {
    "crop": None,
    "crop_model": None,
    "crop_addon": [20, 20, 20],
    "robust_crop": False,
    "remove_outside": None,
    "remove_outside_dilation": None,
    "input_resampling": "cubic",
    "plans": "nnUNetPlans",
    "model": "3d_fullres",
    "folds": [0],
    "disallow_fast": False,
    "commercial": False,
}

# Task custom parameters
TASK_CONFIGS = {
    # Tasks with sub-modes (fast / fastest / default)
    # One model at 1.5 / 3 / 6 mm: the configurations of one dataset, with nnU-Net's own input resampling
    "total": {
        "sub_modes": {
            "fast": {
                "task_id": 825,
                "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_5400epochs_SV",
                "plans": "nnUNetPlans_3mm",
                "model": "3d_fullres_192_res",
                "input_resampling": "plans",
            },
            "fastest": {
                "task_id": 825,
                "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_5400epochs_SV",
                "plans": "nnUNetPlans_6mm",
                "model": "3d_fullres_192_res",
                "input_resampling": "plans",
            },
            "default": {
                "task_id": 825,
                "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_5400epochs_SV",
                "plans": "nnUNetPlans_torchres",
                "model": "3d_fullres_192_res",
                "input_resampling": "plans",
            },
        }
    },
    # The previous `total`: the 117 classes in five models
    "total_5parts_LEGACY": {
        "sub_modes": {
            "fast": {
                "task_id": 836,
                "trainer": "nnUNetTrainer_4000epochs_NoMirroring",
            },
            "fastest": {
                "task_id": 837,
                "trainer": "nnUNetTrainer_4000epochs_NoMirroring",
            },
            "default": {
                "task_id": [831, 832, 833, 834, 835],
                "trainer": "nnUNetTrainerNoMirroring",
            },
        }
    },
    "total_v2": {
        "sub_modes": {
            "fast": {
                "task_id": 297,
                "trainer": "nnUNetTrainer_4000epochs_NoMirroring",
            },
            "fastest": {
                "task_id": 298,
                "trainer": "nnUNetTrainer_4000epochs_NoMirroring",
            },
            "default": {
                "task_id": [291, 292, 293, 294, 295],
                "trainer": "nnUNetTrainerNoMirroring",
            },
        }
    },
    "total_mr": {
        "sub_modes": {
            "fast": {
                "task_id": 865,
                "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_5400epochs_SV",
                "plans": "nnUNetPlans_3mm",
                "model": "3d_fullres_192_res",
                "input_resampling": "plans",
            },
            "fastest": {
                "task_id": 865,
                "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_5400epochs_SV",
                "plans": "nnUNetPlans_6mm",
                "model": "3d_fullres_192_res",
                "input_resampling": "plans",
            },
            "default": {
                "task_id": 865,
                "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring_PGPS_5400epochs_SV",
                "plans": "nnUNetPlans_torchres",
                "model": "3d_fullres_192_res",
                "input_resampling": "plans",
            },
        }
    },
    "total_v2_mr": {
        "sub_modes": {
            "fast": {
                "task_id": 852,
                "trainer": "nnUNetTrainer_2000epochs_NoMirroring",
            },
            "fastest": {
                "task_id": 853,
                "trainer": "nnUNetTrainer_2000epochs_NoMirroring",
            },
            "default": {
                "task_id": [850, 851],
                "trainer": "nnUNetTrainer_2000epochs_NoMirroring",
            },
        }
    },
    "body": {
        "sub_modes": {
            "fast": {"task_id": 307, "trainer": "nnUNetTrainer"},
            "default": {"task_id": 306, "trainer": "nnUNetTrainer"},
        }
    },
    "body_mr": {
        "sub_modes": {
            "fast": {
                "task_id": 623,
                "trainer": "nnUNetTrainer",
            },
            "default": {
                "task_id": 622,
                "trainer": "nnUNetTrainer",
            },
        }
    },

    # Direct task mappings
    "total_highres": {
        "task_id": [841, 842, 843, 844, 845],
        "crop": ["body_trunc", "body_extremities"],
        "crop_addon": [3, 3, 3],        # the body crop of TotalSegmentator v3 (--body_seg)
        "trainer": "nnUNetTrainerNoMirroring",
        "model": "3d_fullres_high",
        "plans": "nnUNetResEncUNetLPlans_16",
        "disallow_fast": True,
        "commercial": True,
    },
    "lung_vessels": {
        "task_id": 117,
        "trainer": "nnUNetTrainerSkeletonRecall",
        "crop": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                 "lung_middle_lobe_right", "lung_lower_lobe_right"],
        "robust_crop": True,
        # todo: adapt code to support removing outside of body (so far only "total" task classes supported)
        # "remove_outside": ["body_trunc"],
        # "remove_outside_dilation": 0,  # mm
    },
    "lung_vessels_LEGACY": {
        "task_id": 258,
        "input_resampling": "plans",
        "trainer": "nnUNetTrainer",
        "crop": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                 "lung_middle_lobe_right", "lung_lower_lobe_right"],
        "disallow_fast": True,
    },
    # "covid": {
    #     "task_id": 201,
    #     "trainer": "nnUNetTrainer",
    #     "crop": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
    #              "lung_middle_lobe_right", "lung_lower_lobe_right"],
    #     "model": "3d_fullres",
    #     "folds": [0],
    #     # print("WARNING: The COVID model finds many types of lung opacity not only COVID. Use with care!")
    #     "disallow_fast": True,
    # },
    "cerebral_bleed": {
        "task_id": 150,
        "input_resampling": "plans",
        "trainer": "nnUNetTrainer",
        "crop": ["brain"],
        "disallow_fast": True,
    },
    "hip_implant": {
        "task_id": 260,
        "input_resampling": "plans",
        "trainer": "nnUNetTrainer",
        "crop": ["femur_left", "femur_right", "hip_left", "hip_right"],
        "disallow_fast": True,
    },
    "vertebrae_mr": {
        "task_id": 756,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        # "disallow_fast": True # probably should have but does not for some reason.
    },
    "pleural_pericard_effusion": {
        "task_id": 315,
        "input_resampling": "plans",
        "trainer": "nnUNetTrainer",
        "crop": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                 "lung_middle_lobe_right", "lung_lower_lobe_right"],
        "crop_addon": [50, 50, 50],
        "folds": None,
        "disallow_fast": True,
    },
    "liver_vessels": {
        "task_id": 8,
        "input_resampling": "plans",
        "trainer": "nnUNetTrainer",
        "crop": ["liver"],
        "crop_addon": [20, 20, 20],
        "disallow_fast": True,
    },
    "head_glands_cavities": {
        "task_id": 775,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["skull"],
        "crop_addon": [10, 10, 10],
        "model": "3d_fullres_high",
        "disallow_fast": True,
    },
    "headneck_bones_vessels": {
        "task_id": 776,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        # "crop": ["skull", "clavicula_left", "clavicula_right", "vertebrae_C5", "vertebrae_T1", "vertebrae_T4"],
        # "crop_addon": [10, 10, 10],
        "crop": ["clavicula_left", "clavicula_right", "vertebrae_C1", "vertebrae_C5", "vertebrae_T1", "vertebrae_T4"],
        "crop_addon": [40, 40, 40],
        "model": "3d_fullres_high",
        "disallow_fast": True,
    },
    "head_muscles": {
        "task_id": 777,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["skull"],
        "crop_addon": [10, 10, 10],
        "model": "3d_fullres_high",
        "disallow_fast": True,
    },
    "headneck_muscles": {
        "task_id": [778, 779],
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        # "crop": ["skull", "clavicula_left", "clavicula_right", "vertebrae_C5", "vertebrae_T1", "vertebrae_T4"],
        # "crop_addon": [10, 10, 10],
        "crop": ["clavicula_left", "clavicula_right", "vertebrae_C1", "vertebrae_C5", "vertebrae_T1", "vertebrae_T4"],
        "crop_addon": [40, 40, 40],
        "model": "3d_fullres_high",
        "disallow_fast": True,
    },
    "oculomotor_muscles": {
        "task_id": 351,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["skull"],
        "crop_addon": [20, 20, 20],
        "disallow_fast": True,
    },
    "lung_nodules": {
        "task_id": 913,
        "trainer": "nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring",
        "crop": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                 "lung_middle_lobe_right", "lung_lower_lobe_right"],
        "crop_addon": [10, 10, 10],
        "disallow_fast": True,
    },
    "kidney_cysts": {
        "task_id": 789,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["kidney_left", "kidney_right", "liver", "spleen", "colon"],
        "crop_addon": [10, 10, 10],
        "disallow_fast": True,
    },
    "breasts": {
        "task_id": 527,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "disallow_fast": True,
    },
    "ventricle_parts": {
        "task_id": 552,
        "trainer": "nnUNetTrainerNoMirroring",
        "crop": ["brain"],
        "crop_addon": [5, 5, 5],
        "disallow_fast": True,
    },
    "liver_segments": {
        "task_id": 570,
        "trainer": "nnUNetTrainerNoMirroring",
        "crop": ["liver"],
        "crop_addon": [10, 10, 10],
        "disallow_fast": True,
    },
    "liver_segments_mr": {
        "task_id": 576,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["liver"],
        "crop_addon": [10, 10, 10],
        "disallow_fast": True,
    },
    "liver_lesions": {
        "task_id": 591,
        "trainer": "nnUNetTrainer",
        "crop": ["liver"],
        "crop_addon": [10, 10, 10],
        "robust_crop": True,
        "model": "3d_fullres_high",
        "disallow_fast": True,
    },
    "liver_lesions_mr": {
        "task_id": 589,
        "trainer": "nnUNetTrainer_DASegOrd0",
        "crop": ["liver"],
        "robust_crop": True,
        "disallow_fast": True,
    },
    "craniofacial_structures": {
        "task_id": 115,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["skull"],
        "crop_addon": [20, 20, 20],
        "disallow_fast": True,
    },
    # This model only segments within T4-L4. In training only labels in this region were annotated. Therefore,
    # I do not have to crop to this region, but model automatically only predicts in this region.
    "abdominal_muscles": {
        "task_id": 952,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["body_trunc"],
        "crop_addon": [5, 5, 5],
        "model": "3d_fullres_high",
        "disallow_fast": True,
    },
    "teeth": {
        "task_id": 113,  # trained with nnUNet v2.6.2; might not be compatible with older nnunet versions
        "trainer": "nnUNetTrainer_onlyMirror01",
        # mandible not included, because would increase FOV way too much -> many wrong segmentation in regions outside of teeth
        # (model was trained on pretty narrow FOV because of CBCT data)
        "crop": ["teeth_lower", "teeth_upper"],
        "crop_model": "craniofacial_structures",
        "crop_addon": [10, 10, 10],
        "model": "3d_lowres_high",
        "disallow_fast": True,
    },
    "trunk_cavities": {
        "task_id": 343,
        "trainer": "nnUNetTrainer",
        "disallow_fast": True,
    },
    "brain_aneurysm": {
        "task_id": 615,
        "trainer": "nnUNetTrainerDiceTopK10Loss_2000epochs",
        "folds": None,
        "info_msg": "INFO: This task only works with TOF MRI images.\n",
        "disallow_fast": True,
    },
    "vertebrae_body": {
        "task_id": 305,
        "trainer": "nnUNetTrainer_DASegOrd0",
        "disallow_fast": True,
    },
    "vertebrae_pp": {
        "task_id": 803,
        "trainer": "nnUNetTrainerNoMirroring",
        "disallow_fast": True,
    },
    "vertebrae_pp_refined": {
        "task_id": 803,
        "trainer": "nnUNetTrainerNoMirroring",
        "disallow_fast": True,
    },
    "thigh_shoulder_muscles": {
        "task_id": 857,  # at the moment only one mixed model for CT and MR; when annotated all CT samples -> train separate CT model
        "trainer": "nnUNetTrainer_2000epochs_NoMirroring",
        "disallow_fast": True,
    },
    "thigh_shoulder_muscles_mr": {
        "task_id": 857,
        "trainer": "nnUNetTrainer_2000epochs_NoMirroring",
        "disallow_fast": True,
    },
    # Trained on CTs cropped to aorta + heart (20 mm margin), as in the aorta report
    "aortic_dissection": {
        "task_id": 716,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["aorta", "heart"],
        "robust_crop": True,
        "model": "3d_fullres_high",
        "folds": [0, 1, 2, 3, 4],
        "disallow_fast": True,
    },
    # The kidneys are part of the crop, so that the renal arteries are not cut off laterally
    "renal_arteries": {
        "task_id": 710,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["aorta", "heart", "kidney_left", "kidney_right"],
        "robust_crop": True,
        "disallow_fast": True,
    },

    # Commercial models
    "heartchambers_highres": {
        "task_id": 301,
        "input_resampling": "plans",
        "trainer": "nnUNetTrainer",
        "crop": ["heart"],
        "crop_addon": [5, 5, 5],
        "remove_outside": ["heart", "aorta", "inferior_vena_cava"],
        "remove_outside_dilation": 10,  # mm
        "robust_crop": True,
        "disallow_fast": True,
        "commercial": True,
    },
    "appendicular_bones": {
        "task_id": 838,
        "trainer": "nnUNetTrainerNoMirroring",
        "disallow_fast": True,
        "commercial": True,
    },
    "appendicular_bones_highres": {
        "task_id": 848,
        "trainer": "nnUNetTrainerNoMirroring",
        "model": "3d_fullres_high",
        "plans": "nnUNetResEncUNetLPlans_16",
        "disallow_fast": True,
        "commercial": True,
    },
    "appendicular_bones_mr": {
        "task_id": 875,
        "trainer": "nnUNetTrainer_2000epochs_NoMirroring",
        "model": "3d_fullres_15mm",
        "disallow_fast": True,
        "commercial": True,
    },
    "tissue_types": {
        "task_id": 481,
        "trainer": "nnUNetTrainer",
        "disallow_fast": True,
        "commercial": True,
    },
    "tissue_types_mr": {
        "task_id": 935,
        "trainer": "nnUNetTrainer",
        "model": "3d_fullres_15mm",
        "disallow_fast": True,
        "commercial": True,
    },
    "tissue_4_types": {
        "task_id": 486,
        "trainer": "nnUNetTrainer",
        "disallow_fast": True,
        "commercial": True,
    },
    "face": {
        "task_id": 840,
        "trainer": "nnUNetTrainer",
        "plans": "nnUNetPlans_torchres",
        "disallow_fast": True,
        "commercial": True,
    },
    "face_mr": {
        "task_id": 856,
        "trainer": "nnUNetTrainer_2000epochs_NoMirroring",
        "disallow_fast": True,
        "commercial": True,
    },
    "brain_structures": {
        "task_id": 409,
        "trainer": "nnUNetTrainer_DASegOrd0",
        "crop": ["brain"],
        "crop_addon": [10, 10, 10],
        "model": "3d_fullres_high",
        "disallow_fast": True,
        "commercial": True,
    },
    "coronary_arteries": {
        "task_id": 509,
        "trainer": "nnUNetTrainerSkeletonRecall",
        "crop": ["heart"],
        "crop_addon": [20, 20, 20],
        "model": "3d_fullres_high",
        "disallow_fast": True,
        "commercial": True,
    },
    "coronary_arteries_LEGACY": {
        "task_id": 507,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["heart"],
        "crop_addon": [20, 20, 20],
        "model": "3d_fullres_high",
        "disallow_fast": True,
        "commercial": True,
    },
    "aortic_sinuses": {
        "task_id": 920,
        "trainer": "nnUNetTrainer_DASegOrd0_NoMirroring",
        "crop": ["heart"],
        "crop_addon": [5, 5, 5],
        "model": "3d_fullres_high",
        "disallow_fast": True,
        "commercial": True,
    },
    "aorta_annulus": {
        "task_id": 713,
        "trainer": "nnUNetTrainer_DASegOrd0",
        # Model only used for aorta_report and there only working on already cropped image
        "model": "3d_fullres_high",
        "folds": [0, 1, 2, 3, 4],
        "disallow_fast": True,
        "commercial": True,
    },
    "pulmonary_artery_landmarks": {
        "task_id": 514,
        "trainer": "nnUNetTrainer",
        "folds": [0, 1, 2, 3, 4],
        "disallow_fast": True,
        "commercial": True,
    },
}

TASK_ID_WEIGHTS_CONFIGS = {
    # Trying to keep original order and comments as much as possible

    # foldername = local and URL foldername
    # version = weights release URL version string
    # rel_path = (optional) extra local path prior to foldername
    # commercial = (optional) download from license server instead of GitHub
    # zenodo_weights_url = (optional) previously commented out zenodo url path
    # alt_weights_url = (optional) previously commented out static url path

    # Total CT v2
    291: {
        "foldername": "Dataset291_TotalSegmentator_part1_organs_1559subj",
        "version": "v2.0.0-weights"
    },
    292: {
        "foldername": "Dataset292_TotalSegmentator_part2_vertebrae_1532subj",
        "version": "v2.0.0-weights"
    },
    293: {
        "foldername": "Dataset293_TotalSegmentator_part3_cardiac_1559subj",
        "version": "v2.0.0-weights"
    },
    294: {
        "foldername": "Dataset294_TotalSegmentator_part4_muscles_1559subj",
        "version": "v2.0.0-weights"
    },
    295: {
        "foldername": "Dataset295_TotalSegmentator_part5_ribs_1559subj",
        "version": "v2.0.0-weights"
    },
    297: {
        "foldername": "Dataset297_TotalSegmentator_total_3mm_1559subj",
        "version": "v2.0.0-weights"
    },
    298: {
        "foldername": "Dataset298_TotalSegmentator_total_6mm_1559subj",
        "version": "v2.0.0-weights"
    },

    # Total CT v3
    831: {"foldername": "Dataset831_TotalSegmentator_part1_organs_1830subj", "version": "v3.0.0-weights"},
    832: {"foldername": "Dataset832_TotalSegmentator_part2_vertebrae_1559subj", "version": "v3.0.0-weights"},
    833: {"foldername": "Dataset833_TotalSegmentator_part3_cardiac_1830subj", "version": "v3.0.0-weights"},
    834: {"foldername": "Dataset834_TotalSegmentator_part4_muscles_1830subj", "version": "v3.0.0-weights"},
    835: {"foldername": "Dataset835_TotalSegmentator_part5_ribs_1559subj", "version": "v3.0.0-weights"},
    836: {"foldername": "Dataset836_TotalSegmentator_total_3mm_1559subj", "version": "v3.0.0-weights"},
    837: {"foldername": "Dataset837_TotalSegmentator_total_6mm_1559subj", "version": "v3.0.0-weights"},

    # Total CT, one model at 1.5 / 3 / 6 mm (three configurations)
    825: {"foldername": "Dataset825_TotalSegmentator_total_1830subj", "version": "v3.0.0-weights"},

    # Total CT highres (commercial)
    841: {"foldername": "Dataset841_TotalSeg_highres_part1_organs_1830subj", "commercial": True},
    842: {"foldername": "Dataset842_TotalSeg_highres_part2_vertebrae_1559subj", "commercial": True},
    843: {"foldername": "Dataset843_TotalSeg_highres_part3_cardiac_1830subj", "commercial": True},
    844: {"foldername": "Dataset844_TotalSeg_highres_part4_muscles_1830subj", "commercial": True},
    845: {"foldername": "Dataset845_TotalSeg_highres_part5_ribs_1559subj", "commercial": True},

    # Body, etc. CT v2
    299: {
        "foldername": "Dataset299_body_1559subj",
        "version": "v2.0.0-weights",
        # "alt_weights_url": "/static/totalseg_v2/Dataset299_body_1559subj.zip",
    },
    300: {
        "foldername": "Dataset300_body_6mm_1559subj",
        "version": "v2.0.0-weights",
        # "zenodo_weights_url": "https://zenodo.org/record/7334272/files/Task269_Body_extrem_6mm_1200subj.zip?download=1",
        # "alt_weights_url": "/static/totalseg_v2/Dataset300_body_6mm_1559subj.zip",
    },
    306: {"foldername": "Dataset306_body_1830subj", "version": "v3.0.0-weights"},
    307: {"foldername": "Dataset307_body_6mm_1830subj", "version": "v3.0.0-weights"},
    775: {"foldername": "Dataset775_head_glands_cavities_492subj", "version": "v2.3.0-weights"},
    776: {"foldername": "Dataset776_headneck_bones_vessels_492subj", "version": "v2.3.0-weights"},
    777: {"foldername": "Dataset777_head_muscles_492subj", "version": "v2.3.0-weights"},
    778: {"foldername": "Dataset778_headneck_muscles_part1_492subj", "version": "v2.3.0-weights"},
    779: {"foldername": "Dataset779_headneck_muscles_part2_492subj", "version": "v2.3.0-weights"},
    351: {"foldername": "Dataset351_oculomotor_muscles_18subj", "version": "v2.4.0-weights"},
    789: {"foldername": "Dataset789_kidney_cyst_501subj", "version": "v2.5.0-weights"},
    527: {"foldername": "Dataset527_breasts_1559subj", "version": "v2.5.0-weights"},
    552: {"foldername": "Dataset552_ventricle_parts_38subj", "version": "v2.5.0-weights"},

    955: {"foldername": "Dataset955_TotalSegmentator_highres_part1_organs_110subj", "version": "TODO"},
    956: {"foldername": "Dataset956_TotalSegmentator_highres_part1_organs_cascade_110subj", "version": "TODO"},
    957: {"foldername": "Dataset957_TotalSegmentator_highres_part1_organs_cropBody_127subj", "version": "TODO"},

    # MR models
    850: {"foldername": "Dataset850_TotalSegMRI_part1_organs_1088subj", "version": "v2.5.0-weights"},
    851: {"foldername": "Dataset851_TotalSegMRI_part2_muscles_1088subj", "version": "v2.5.0-weights"},
    852: {"foldername": "Dataset852_TotalSegMRI_total_3mm_1088subj", "version": "v2.5.0-weights"},
    853: {"foldername": "Dataset853_TotalSegMRI_total_6mm_1088subj", "version": "v2.5.0-weights"},
    872: {"foldername": "Dataset872_TotalSegMRI_total_3mm_1751subj", "version": "v3.0.0-weights"},
    873: {"foldername": "Dataset873_TotalSegMRI_total_6mm_1751subj", "version": "v3.0.0-weights"},
    865: {"foldername": "Dataset865_TotalSegMRI_total_1751subj", "version": "v3.0.0-weights"},
    597: {"foldername": "Dataset597_mri_body_139subj", "version": "v2.5.0-weights"},
    598: {"foldername": "Dataset598_mri_body_6mm_139subj", "version": "v2.5.0-weights"},
    622: {"foldername": "Dataset622_mri_body_1751subj", "version": "v3.0.0-weights"},
    623: {"foldername": "Dataset623_mri_body_6mm_1751subj", "version": "v3.0.0-weights"},
    756: {"foldername": "Dataset756_mri_vertebrae_1076subj", "version": "v2.5.0-weights"},
    857: {"foldername": "Dataset857_TotalSegMRI_thigh_shoulder_1088subj", "version": "v3.0.0-weights"},

    # Models from other projects
    117: {"foldername": "Dataset117_lung_airways_arteries_veins_282subj", "version": "v2.5.0-weights"},
    258: {
        "foldername": "Dataset258_lung_vessels_248subj",
        "version": "v2.0.0-weights",
        # "zenodo_weights_url": "https://zenodo.org/record/7064718/files/Task258_lung_vessels_248subj.zip?download=1",
        # "alt_weights_url": "/static/totalseg_v2/Dataset258_lung_vessels_248subj.zip",
    },
    200: {"foldername": "Task200_covid_challenge", "version": "TODO"},
    201: {"foldername": "Task201_covid", "version": "TODO"},
    # 152: {"foldername": Path("Task152_icbbig_TN"), "version": "TODO"},
    150: {
        "foldername": "Dataset150_icb_v0",
        "version": "v2.0.0-weights",
        # "zenodo_weights_url": "https://zenodo.org/record/7079161/files/Task150_icb_v0.zip?download=1",
        # "alt_weights_url": "/static/totalseg_v2/Dataset150_icb_v0.zip",
    },
    260: {
        "foldername": "Dataset260_hip_implant_71subj",
        "version": "v2.0.0-weights",
        # "zenodo_weights_url": "https://zenodo.org/record/7234263/files/Task260_hip_implant_71subj.zip?download=1",
        # "alt_weights_url": "/static/totalseg_v2/Dataset260_hip_implant_71subj.zip",
    },
    315: {
        "foldername": "Dataset315_thoraxCT",
        "version": "v2.0.0-weights",
        # "zenodo_weights_url": "https://zenodo.org/record/7510288/files/Task315_thoraxCT.zip?download=1",
        # "alt_weights_url": "/static/totalseg_v2/Dataset315_thoraxCT.zip",
    },
    8: {"foldername": "Dataset008_HepaticVessel", "version": "v2.4.0-weights"},

    913: {"foldername": "Dataset913_lung_nodules", "version": "v2.5.0-weights"},
    570: {"foldername": "Dataset570_ct_liver_segments", "version": "v2.5.0-weights"},
    576: {"foldername": "Dataset576_mri_liver_segments_120subj", "version": "v2.5.0-weights"},
    591: {"foldername": "Dataset591_ct_liver_lesions_842subj", "version": "v2.5.0-weights"},
    589: {"foldername": "Dataset589_ct_mri_liver_lesions_750subj", "version": "v2.5.0-weights"},
    115: {"foldername": "Dataset115_mandible", "version": "v2.5.0-weights"},
    952: {"foldername": "Dataset952_abdominal_muscles_167subj", "version": "v2.5.0-weights"},
    113: {"foldername": "Dataset113_ToothFairy3", "version": "v2.5.0-weights"},
    343: {"foldername": "Dataset343_mediastinum_1786subj", "version": "v2.5.0-weights"},
    615: {"foldername": "Dataset615_MAXIMUS", "version": "v2.5.0-weights"},
    305: {"foldername": "Dataset305_vertebrae_discs_1559subj", "version": "v2.5.0-weights"},
    803: {"foldername": "Dataset803_TotalSegmentator_vertebrae_inner_1559subj", "version": "v2.5.0-weights"},
    710: {"foldername": "Dataset710_renal_arteries_127subj", "version": "v3.0.0-weights"},
    716: {"foldername": "Dataset716_aorta_true_false_lumen_171subj", "version": "v3.0.0-weights"},

    # Commercial models
    304: {"foldername": "Dataset304_appendicular_bones_ext_1559subj"},
    838: {"foldername": "Dataset838_appendicular_bones_ext_1830subj"},
    848: {"foldername": "Dataset848_appendicular_bones_ext_1830subj"},
    855: {"foldername": "Dataset855_TotalSegMRI_appendicular_bones_1088subj"},
    875: {"foldername": "Dataset875_TotalSegMRI_appendicular_bones_1751subj", "version": "v3.0.0-weights"},
    301: {"foldername": "Dataset301_heart_highres_1559subj"},
    303: {"foldername": "Dataset303_face_1559subj"},
    840: {"foldername": "Dataset840_face_1830subj"},
    481: {"foldername": "Dataset481_tissue_1559subj"},
    485: {"foldername": "Dataset485_tissue_4types_1559subj"},
    486: {"foldername": "Dataset486_tissue_4types_1559subj"},
    925: {"foldername": "Dataset925_MRI_tissue_subset_903subj"},
    929: {"foldername": "Dataset929_MRI_tissue_subset_914subj"},
    935: {"foldername": "Dataset935_MRI_tissue_subset_1003subj"},
    856: {"foldername": "Dataset856_TotalSegMRI_face_1088subj"},
    409: {"foldername": "Dataset409_neuro_550subj"},
    507: {"foldername": "Dataset507_coronary_arteries_cm_nativ_400subj"},
    509: {"foldername": "Dataset509_coronary_arteries_cm_nativ_400subj_SKELETON"},
    920: {"foldername": "Dataset920_aortic_sinuses_cm_nativ_400subj"},
    713: {"foldername": "Dataset713_annulus_proper_48subj"},
    514: {"foldername": "Dataset514_annulus_pulmonary_70subj"},

    # CNN body stats: one multi-target model per modality (license server)
    "body_stats_mr": {
        "rel_path": "lightning_models",
        "foldername": "mr_all_ext_splitOrig_noise_can1_huber",
        "commercial": True,
    },
    "body_stats_ct": {
        "rel_path": "lightning_models",
        "foldername": "ct_all_ext_splitOrig_noise_can1_huber",
        "commercial": True,
    },
}