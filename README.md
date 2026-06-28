# Skin Lesion Classification with SDS-Based Hyperparameter Optimisation

## BSc (Hons) Computer Science Dissertation

This repository contains the source code, dissertation report, and supporting materials for my final-year BSc (Hons) Computer Science dissertation, which was awarded a **First-Class grade**.

## Project Overview

This project presents a multimodal deep-learning pipeline for binary skin-lesion classification using the ISIC 2024 Challenge dataset. The pipeline prepares skin-lesion image data and metadata, trains transfer-learning models, and evaluates classification performance on patient-disjoint data.

A key methodological contribution is the use of **Stochastic Diffusion Search (SDS) a swarm intelligence alrorithm** for hyperparameter optimisation. SDS is used as a transparent, population-based search method to guide model configuration within the skin-lesion classification pipeline.

The project addresses important medical machine-learning challenges, including extreme class imbalance, patient-level data leakage, metadata fusion, and clinically relevant evaluation.

## Key Contributions

- Reproducible data curation pipeline for ISIC 2024 image and metadata preparation.
- Patient-disjoint data splitting and StratifiedGroupKFold cross-validation.
- Comparison of EfficientNet-B0 with metadata fusion, EfficientNet-B0 image-only, and MobileNetV3-Small.
- SDS-based hyperparameter optimisation for model selection.
- Class-weighted training to address severe class imbalance.
- Held-out test evaluation using ROC AUC, sensitivity, and specificity.
- Grad-CAM analysis for visual interpretability.
- Toy SDS lesion-localisation demonstration to explain SDS behaviour conceptually.

## Results Summary

The selected SDS-tuned EfficientNet-B0 model with metadata fusion achieved:

- Mean cross-validated ROC AUC: **0.8577**
- Held-out test ROC AUC: **0.8568**
- Test specificity: **92.89%**
- Test sensitivity: **66.67%**

These results suggest that careful curation, patient-disjoint evaluation, class-weighted multimodal training, and SDS-based hyperparameter optimisation produced stable performance on unseen patient data.

## Repository Structure

```text
.
├── notebooks/
│   ├── Experiments.ipynb
│   ├── Implementation_pipeline_final.ipynb
│   ├── data_curation.ipynb
│   └── sample_images.png
├── report/
│   └── A multimodal deep learning pipeline for binary skin lesion classification - report.pdf
├── scripts/
│   ├── Toy SDS lesion-localisation demonstration.py
│   └── skin_example.jpg
├── LICENSE
└── README.md
```



## Workflow

The workflow is divided into two main stages:

**1.Data Curation Pipeline:**
This stage prepares the original ISIC 2024 Challenge dataset for downstream use.

Download the original ISIC 2024 Challenge dataset from: https://www.kaggle.com/competitions/isic-2024-challenge/data. Save the downloaded dataset to your local machine. Extract the dataset archive. From the extracted contents, keep only: the folder: train-image the files: test-image, train-image, and train-metadata Remove all other files and folders. Open data_curation.ipynb. Update all relevant paths in the notebook so they point to the local location of the original isic-2024-challenge dataset. Run data_curation.ipynb. After execution, a new folder named isic-2024-data-final will be created and saved locally. This folder contains the curated dataset used in the rest of the pipeline. To use the saved manifests for the implementation pipeline, download them from: https://drive.google.com/drive/folders/1ZaPfi1qvhrb2BU_xETD9qQcQaZof1DZe?usp=drive_link

**2.Implementation Pipeline:**
This stage uses the curated dataset to run the main modelling pipeline.

Upload the isic-2024-data-final folder to your OneDrive. Open implementation_pipeline_final.ipynb in Google Colab. In the notebook cells, update the dataset path so it points to the isic-2024-data-final folder in your OneDrive. Set the runtime to use a Tesla T4 GPU. Run implementation_pipeline_final.ipynb.

##Toy SDS lesion-localisation demonstration.py##

This script contains a toy demonstration of Stochastic Diffusion Search (SDS) applied to a simple lesion-localisation problem in a grayscale skin image.

Each SDS agent represents a candidate image location. During the test phase, an agent evaluates a small local patch around its current position. Darker patches are treated as more lesion-like, so those agents become active. During the diffusion phase, inactive agents either copy the hypothesis of an active agent with local jitter or reinitialise randomly. Over repeated iterations, the population clusters around darker suspicious regions.

This script is included as a conceptual demonstration only and is not part of the final skin lesion classification pipeline. Its purpose is to provide an intuitive visual explanation of SDS behaviour, which was then mapped to the main project’s use of SDS for hyperparameter optimisation.

This script was adapted from an earlier SDS prototype by me and reused here for explanatory purposes.


## Technologies Used

- Python
- PyTorch
- Torchvision
- Scikit-learn
- Pandas
- NumPy
- Google Colab
- EfficientNet-B0
- MobileNetV3-Small
- StratifiedGroupKFold cross-validation
- Stochastic Diffusion Search
- Grad-CAM
- ISIC 2024 Challenge dataset
