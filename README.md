# Hierarchical Deep Learning for Fine-Grained Image Recognition: A Coarse-to-Fine Framework Evaluated on a New Plant Leaf Dataset

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-FF6F00.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Official code repository for the research manuscript:**

_Hierarchical Deep Learning for Fine-Grained Image Recognition: A Coarse-to-Fine Framework Evaluated on a New Plant Leaf Dataset_

---

## 📌 Overview

Accurate plant species classification is a critical component of agricultural monitoring, biodiversity conservation, and botanical research. However, fine-grained visual recognition of morphologically overlapping leaf species presents severe challenges for conventional single-stage classification models due to non-linear decision boundary complexity and optimization gradient dilution.

This repository contains the official codebase for a research study proposing a **Two-Stage Coarse-to-Fine Hierarchical Deep Learning Framework** evaluated on a newly curated plant leaf dataset**, comprising 7,200 high-resolution images across 18 native species divided into 3 major botanical categories.

The proposed architecture factorizes the global decision space into a structured multi-stage routing pipeline:

1. **Stage 1: Categorical Gatekeeper Partitioning**  
   A lightweight yet highly discriminative **ConvNeXt-Small** model classifies incoming leaf images into one of three broad botanical categories (**Fruit**, **Flower**, or **Medicinal** flora), significantly reducing feature-space dimensionality.

2. **Dynamic Routing Controller**  
   Dispatches the image tensor exclusively to the specialized expert model assigned to the predicted botanical category.

3. **Stage 2: Category-Specific Hybrid Expert Routing**  
   Identifies the specific subordinate species using dedicated dual-backbone **Hybrid-1 (ConvNeXt-Small + DenseNet201)** expert models optimized for localized feature sub-spaces.

4. **Explainable AI (XAI) &amp; Multimodal Knowledge Enrichment**  
   Integrates **dual-stage Grad-CAM** visual heatmaps (verifying model focus on midribs, venation networks, and margin serrations) and the **Google Gemini API** (Gemini 2.5 Flash) to generate real-time, comprehensive botanical profiles.

---

## 🌟 Key Features

- **Coarse-to-Fine Hierarchical Routing:** Resolves single-stage inter-class decision boundary confusion by decoupling broad category partitioning from localized species identification.
- **Comprehensive Backbone Evaluation:** Evaluates 9 candidate architectures, including ConvNeXt-Small, DenseNet201, MobileNetV3-Large, EfficientNetV2-S, VGG-19, Xception, Hybrid configurations, and a 5-block Custom CNN baseline.
- **Dual-Backbone Hybrid Feature Fusion:** Introduces the **Hybrid-1 (ConvNeXt-Small + DenseNet201)** architecture, combining macro-level spatial context with micro-level feature-reuse connectivity.
- **Dual-Stage Explainable AI (Grad-CAM):** Provides visual feature attribution heatmaps at both the Stage 1 Gatekeeper and Stage 2 Expert levels to confirm model predictions align with true anatomical leaf structures. - **Interactive Streamlit Web Application:** A 3-phase user interface supporting unconstrained leaf image upload, hierarchical prediction outputs, Grad-CAM heatmaps, and multimodal Gemini LLM botanical profile generation.
- **Fine-Grained Species Coverage:** Benchmarked across 18 native Bangladeshi plant species (400 images per species) taxonomically balanced across Fruit, Flower, and Medicinal categories.

---

## 📁 Repository Structure

The repository contains the following files:

```text
Leaf-Classification-Codes/
└── LICENSE
└── README.md
└── aggregation.ipynb
└── app.py
└── cross-validation.ipynb
└── data-preparation.ipynb
└── final-prediction.ipynb
└── stage-1.ipynb
└── stage-2.ipynb
└── flat-classification.ipynb
```

### File Descriptions

- **`app.py`**: Implements the interactive Streamlit web application for real-time leaf image upload, two-stage hierarchical inference, dual-stage Grad-CAM feature attribution heatmaps, and Gemini API multimodal botanical profile generation.
- **`aggregation.ipynb`**: Combines stage-wise prediction outputs, calculates end-to-end cumulative routing error propagation ($\alpha_{\text{system}} = 98.90\%$), and generates consolidated confusion matrices and classification reports across all 18 target species.
- **`cross-validation.ipynb`**: Executes 5-fold cross-validation experiments across Stage 1 Gatekeeper routing and Stage 2 Expert models to validate generalization stability and report mean accuracies with confidence intervals.
- **`final-prediction.ipynb`**: Performs final prediction experiments and evaluates the classification results of the trained models.
- **`data-preparation.ipynb`**: Handles BPLD dataset preprocessing, spatial standardization ($224 \times 224 \times 3$), leakage-free Train/Validation/Test splitting (70%/10%/20%), and offline geometric data augmentation on the training set.
- **`stage-1.ipynb`**: Trains and evaluates the Stage 1 Categorical Gatekeeper (ConvNeXt-Small) for partitioning input leaf images into 3 broad botanical categories (Fruit, Flower, and Medicinal flora).
- **`stage-2.ipynb`**: Trains and evaluates the Stage 2 Category-Specific Expert models, including the proposed dual-backbone **Hybrid-1 (ConvNeXt-Small + DenseNet201)** architecture for fine-grained species identification within localized sub-spaces.
- **`flat-classification.ipynb`**: Implements single-stage ("flat") baseline classifiers across five candidate backbones and evaluates quantitative performance gains achieved by hierarchical decision-boundary decomposition.
- **`LICENSE`**: Contains the MIT License terms governing open-source use, modification, and distribution of the codebase.
- **`README.md`**: Provides a comprehensive project overview, repository structure, technical specifications, and setup guidelines.

---

## 📊 Dataset Information

The framework uses a dataset of 7,200 leaf images representing 18 target species across three major botanical groups.

**Dataset Access:** [Anonymized Zenodo Preview Link](https://zenodo.org/records/25573386?preview=1&amp;token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6Ijg2NDVkNTEwLTEwY2EtNDQzNS1iNDg2LWVlMTBlNjlmMDFhYSIsImRhdGEiOnt9LCJyYW5kb20iOiJlNTE1NWVmYTlkMDhiMGExZTYxZjhiZDNmZWNmODYwZCJ9.ibo78n8c8db5BrQfmP0LiaQIyuJmuDYE47RuXdLFdGRaZCwUVQ-ZDrdC3xRbISzr7I5e6nGRnoXMp9PErBSGvg)

### Taxonomic Distribution

| Botanical Group | Number of Species | Target Species                                          |
| --------------- | ----------------: | ------------------------------------------------------- |
| Fruit           |                 6 | Guava, Jackfruit, Lemon, Mango, Papaya, Wood Apple      |
| Flower          |                 6 | Hibiscus, Lotus, Marigold, Rose, Rose Periwinkle, Togor |
| Medicinal       |                 6 | Bitter Vine, Neem, Pathorkuci, Thankuni, Tulshi, Vasaka |
| **Total**       |            **18** | **7,200 images**                                        |

The dataset is available through its associated Zenodo record, which provides access to the archived dataset and its accompanying information.

---

## 🚀 Quick Start

### 1. Prerequisites

Ensure that Python and the required dependencies are installed.

The project uses Python, TensorFlow, and Streamlit, along with additional libraries for image processing, model inference, visualization, and API integration.

### 2. Clone the Repository

Open a terminal and execute:

```bash
git clone https://github.com/TinnyBiswas/Leaf-Classification-Codes.git
cd Leaf-Classification-Codes
```

### 3. Install Dependencies

Install the primary packages:

```bash
python -m pip install tensorflow streamlit pillow pillow numpy opencv-python
``` 

Install any additional dependencies required by `app.py`, including those used for image processing, Grad-CAM, and Google Gemini API integration.

### 4. Configure the Gemini API Key

The application can use the Google Gemini API to generate additional botanical information about predicted plant species.

First, obtain an API key and configure it as an environment variable.

**Windows Command Prompt:**

```cmd
set GEMINI_API_KEY=your_api_key_here
```

**Windows PowerShell:**

```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

**Linux or macOS:**

```bash
export GEMINI_API_KEY="your_api_key_here"
```

Replace `your_api_key_here` with your actual API key. Keep the key private and never commit it to the repository.

If the application uses a different environment variable name, follow the configuration specified in `app.py`.

### 5. Configure Trained Models

Ensure that all required trained model files are available at the paths specified in the application.

The hierarchical framework uses a Stage 1 classifier and specialized Stage 2 classifiers for the three botanical groups.

Update the model paths in `app.py` if your models are stored in different directories.

### 6. Run the Application

Launch the Streamlit application:

```bash
python -m streamlit run app.py
```

Once the application starts, open the local URL displayed in the terminal in your web browser.

---

## 🧠 Proposed Model Architecture

The proposed framework follows a hierarchical classification strategy consisting of two stages.

### Stage 1: Major Group Classification

The first stage classifies an input image into one of three major botanical groups:

- Fruit
- Flower
- Medicinal

The predicted group determines which specialized classifier processes the image in the second stage.

### Stage 2: Fine-Grained Species Classification

Each botanical group has a dedicated expert classifier trained to distinguish its six target species.

This hierarchical design reduces the number of candidate species considered by the second-stage classifier and allows specialized models to focus on the visual characteristics of their respective groups.

### Explainability and Botanical Metadata

The application incorporates two additional components:

- **Grad-CAM:** Generates visual heatmaps to help interpret which image regions contribute to a model's prediction.
- **Google Gemini API:** Supports the generation of additional botanical information about identified plant species.

---

## 📈 Model Performance Summary

The following table summarizes the reported best-performing models for the two-stage hierarchical classification framework.

| Classification Stage                | Best-Performing Backbone                | Reported Accuracy |
| ----------------------------------- | --------------------------------------- | ----------------: |
| Stage 1: Major Group Classification | ConvNeXt-Small                          |            99.10% |
| Stage 2: Fruit                      | Hybrid-1 (ConvNeXt-Small + DenseNet201) |            99.38% |
| Stage 2: Flower                     | Hybrid-1 (ConvNeXt-Small + DenseNet201) |           100.00% |
| Stage 2: Medicinal                  | Hybrid-1 (ConvNeXt-Small + DenseNet201) |           100.00% |

These values represent the reported results for the respective classification stages. They should not be interpreted as a guarantee of performance on unseen real-world leaf images.

For detailed experimental settings, evaluation procedures, and additional results, refer to the research manuscript and accompanying notebooks.

---

## 📝 Research Manuscript

**Title:** _Hierarchical Deep Learning for Fine-Grained Image Recognition: A Coarse-to-Fine Framework Evaluated on a New Plant Leaf Dataset_

**Target Journal:** Neural Computing and Applications (Springer Nature)

This repository contains the codebase associated with the research manuscript.

Formal publication information, including the paper DOI, volume, issue, and page numbers, will be added following publication.

For access to the dataset used in the study, visit the [associated Zenodo record](https://doi.org/10.5281/zenodo.25573386).

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for the complete license terms.

---

## 👤 Author

**Tinny Biswas**

B.Sc. in Computer Science and Engineering

Port City International University, Chattogram, Bangladesh

---
