# BSc (Hons) Computer Science Dissertation

## Skin Lesion Classification Pipeline with SDS-Based Hyperparameter Optimisation

This repository contains the source code, report, and supporting materials for my BSc (Hons) Computer Science dissertation.

The project presents a skin lesion analysis pipeline based on the ISIC 2024 Challenge dataset. The main aim is to prepare dermoscopic image data, curate the required metadata and image files, and implement a deep learning pipeline for skin lesion classification.

A key methodological contribution of this dissertation is the use of Stochastic Diffusion Search (SDS) for hyperparameter optimisation within the implementation pipeline. Rather than relying only on conventional tuning strategies, the project explores SDS as a population-based search method to guide model hyperparameter selection. This distinguishes the work from standard skin lesion classification pipelines and connects the project to nature-inspired optimisation methods.

The workflow is divided into two main stages:

1.Data Curation Pipeline:
This stage prepares the original ISIC 2024 Challenge dataset for downstream use.

Download the original ISIC 2024 Challenge dataset from: https://www.kaggle.com/competitions/isic-2024-challenge/data.
Save the downloaded dataset to your local machine.
Extract the dataset archive.
From the extracted contents, keep only:
the folder: train-image
the files: test-image, train-image, and train-metadata
Remove all other files and folders.
Open data_curation.ipynb.
Update all relevant paths in the notebook so they point to the local location of the original isic-2024-challenge dataset.
Run data_curation.ipynb.
After execution, a new folder named isic-2024-data-final will be created and saved locally. This folder contains the curated dataset used in the rest of the pipeline.
To use the saved manifests for the implementation pipeline, download them from:
https://drive.google.com/drive/folders/1ZaPfi1qvhrb2BU_xETD9qQcQaZof1DZe?usp=drive_link

2.Implementation Pipeline:
This stage uses the curated dataset to run the main modelling pipeline.

Upload the isic-2024-data-final folder to your OneDrive.
Open implementation_pipeline_final.ipynb in Google Colab.
In the notebook cells, update the dataset path so it points to the isic-2024-data-final folder in your OneDrive.
Set the runtime to use a Tesla T4 GPU.
Run implementation_pipeline_final.ipynb.



Toy SDS lesion-localisation demonstration.py:

This script contains a toy demonstration of Stochastic Diffusion Search (SDS) applied to a simple lesion-localisation problem in a grayscale skin image.

Each SDS agent represents a candidate image location. During the test phase, an agent evaluates a small local patch around its current position. Darker patches are treated as more lesion-like, so those agents become active. During the diffusion phase, inactive agents either copy the hypothesis of an active agent with local jitter or reinitialise randomly. Over repeated iterations, the population clusters around darker suspicious regions.

This script is included as a conceptual demonstration only and is not part of the final skin lesion classification pipeline. Its purpose is to provide an intuitive visual explanation of SDS behaviour, which was then mapped to the main project’s use of SDS for hyperparameter optimisation.

This script was adapted from an earlier SDS prototype by me and reused here for explanatory purposes.
