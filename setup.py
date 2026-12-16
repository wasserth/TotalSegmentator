from setuptools import setup, find_packages


setup(name='TotalSegmentator',
        version='3.1.0',
        description='Robust segmentation of 117 classes in CT images.',
        long_description="See Readme.md on github for more details.",
        url='https://github.com/wasserth/TotalSegmentator',
        author='Jakob Wasserthal',
        author_email='jakob.wasserthal@usb.ch',
        python_requires='>=3.11',
        license='Apache 2.0',
        packages=find_packages(),
        package_data={"totalsegmentator": 
            ["resources/totalsegmentator_snomed_mapping.csv",
             "resources/contrast_phase_classifiers_2024_07_19.pkl",
             "resources/modality_classifiers_2025_02_24.json.0",
             "resources/modality_classifiers_2025_02_24.json.1",
             "resources/modality_classifiers_2025_02_24.json.2",
             "resources/modality_classifiers_2025_02_24.json.3",
             "resources/modality_classifiers_2025_02_24.json.4",
             "resources/modality_classifiers_normalized_2025_02_24.json.0",
             "resources/modality_classifiers_normalized_2025_02_24.json.1",
             "resources/modality_classifiers_normalized_2025_02_24.json.2",
             "resources/modality_classifiers_normalized_2025_02_24.json.3",
             "resources/modality_classifiers_normalized_2025_02_24.json.4",
             "resources/ct_brain_atlas_1mm.nii.gz",
             "resources/spine_report/report_template_frontpage.html",
             "resources/spine_report/styles.css",
             "resources/spine_report/logo_black.svg",
             "resources/spine_report/usb_logo_white.svg",
             "resources/aorta_report/empty_bg.png",
             "resources/aorta_report/logo_black.png",
             "resources/aorta_report/logo_black.svg",
             "resources/aorta_report/report_template_frontpage.html",
             "resources/aorta_report/report_template_layout.html",
             "resources/aorta_report/styles.css",
             "resources/aorta_report/usb_logo_white.svg",
             "resources/pulmonary_report/empty_bg.png",
             "resources/pulmonary_report/logo_black.png",
             "resources/pulmonary_report/logo_black.svg",
             "resources/pulmonary_report/report_template_frontpage.html",
             "resources/pulmonary_report/styles.css",
             "resources/pulmonary_report/usb_logo_white.svg"]
            },
        install_requires=[
            'torch>=2.1.2',
            'numpy',
            'SimpleITK',
            'nibabel>=2.3.0',
            'isal',  # faster .nii.gz reading/writing (totalsegmentator/fast_gzip.py)
            'tqdm>=4.45.0',
            'xvfbwrapper',
            'nnunetv2>=2.9.0,<3',  # streaming inference (nnunetv2.inference.predict_streaming)
            'connected-components-3d',  # remove_small_blobs; nnU-Net brings it too (acvl-utils)
            'requests',
            'dicom2nifti',
            'pyarrow',
            'xmltodict',
            'blosc',
            'imgkit',
            'jinja2',
            'Pillow',
            'scikit-image',
            'scipy',
            'matplotlib',
            'networkx',
            'pandas',
            'scikit-learn',
            'fury',
            # FURY >=2 pulls pygfx -> uharfbuzz. uharfbuzz 0.56.1 wheels were built with
            # Cython 3.3.0 Limited API (abi3 targeting 3.10) and crash on import when another
            # Cython 3.3 Limited API module is already loaded:
            #   TypeError: Shared Cython type cython_function_or_method has the wrong size
            # See https://github.com/cython/cython/issues/7914. 0.56.0 is the last release
            # built before Cython 3.3.0.
            'uharfbuzz>=0.52,<0.56.1'
        ],
        extras_require={
            'mcp': [
                'mcp',
                'uvicorn',
                "xgboost",
            ],
        },
        zip_safe=False,
        classifiers=[
            'Intended Audience :: Science/Research',
            'Programming Language :: Python',
            'Topic :: Scientific/Engineering',
            'Operating System :: Unix',
            'Operating System :: MacOS'
        ],
        entry_points={
            'console_scripts': [
                'TotalSegmentator=totalsegmentator.bin.TotalSegmentator:main',
                'totalseg_combine_masks=totalsegmentator.bin.totalseg_combine_masks:main',
                'crop_to_body=totalsegmentator.bin.crop_to_body:main',
                'totalseg_import_weights=totalsegmentator.bin.totalseg_import_weights:main',
                'totalseg_download_weights=totalsegmentator.bin.totalseg_download_weights:main',
                'totalseg_setup_manually=totalsegmentator.bin.totalseg_setup_manually:main',
                'totalseg_set_license=totalsegmentator.bin.totalseg_set_license:main',
                'totalseg_get_phase=totalsegmentator.bin.totalseg_get_phase:main',
                'totalseg_get_modality=totalsegmentator.bin.totalseg_get_modality:main',
                'totalseg_evans_index=totalsegmentator.bin.totalseg_evans_index:main',
                'totalseg_spine_report=totalsegmentator.bin.totalseg_spine_report:main',
                'totalseg_aorta_report=totalsegmentator.bin.totalseg_aorta_report:main',
                'totalseg_pulmonary_report=totalsegmentator.bin.totalseg_pulmonary_report:main',
                'totalseg_get_body_stats=totalsegmentator.bin.totalseg_get_body_stats:main',
                'totalseg_crop_to_vertebrae_range=totalsegmentator.bin.totalseg_crop_to_vertebrae_range:main',
                'totalseg_info=totalsegmentator.bin.totalseg_info:main',
                'totalseg_mcp=totalsegmentator_mcp.mcp_server:main'
            ],
        },
    )
