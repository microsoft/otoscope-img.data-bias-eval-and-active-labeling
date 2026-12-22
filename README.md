# Towards reliable use of artificial intelligence to classify otitis media using otoscopic images: Addressing bias and improving data quality

# Introduction 
This README describes how to reproduce results for the paper "Towards reliable use of artificial intelligence to classify otitis media using otoscopic images: Addressing bias and improving data quality". 

# Data Preparation
1. Download all the three public datasets. 
    - The Chile dataset: https://figshare.com/articles/dataset/Ear_imagery_database/11886630
        - Viscaino, Michelle, et al. "Computer-aided diagnosis of external and middle ear conditions: A machine learning approach." Plos one 15.3 (2020): e0229226.
    - The Ohio dataset: https://zenodo.org/records/4558155#.YXYYyC8Ro6U
        - Camalan, Seda, et al. "OtoMatch: Content-based eardrum image retrieval using deep learning." Plos one 15.5 (2020): e0232776.
    - The Türkiye dataset: The original data link is currently inaccessible. For data access, please reach out to the author of the paper.
        - Zafer, Cömert. "Fusing fine-tuned deep features for recognizing different tympanic membranes." Biocybernetics and Biomedical Engineering 40.1 (2020): 40-51.
  
2. Rename their folder names as 'Chile',  'Ohio', and 'Turkey', respectively. 
3. Put all three datasets in folder DATA_MAIN_DIR=`../data/eardrum_public_data`. 
4. `data_bias_evaluation_framework/metadata/metadata.csv` is a dataframe including the relative path, source, class and binary class for each image. To reproduce this dataframe, run `data_bias_evaluation_framework/data_bias_evaluation_framework/prepare_dataset/generate_metadata.ipynb`.   
## Data Structure
```bash
DATA_MAIN_DIR
├── Chile
│   ├── Testing
│   │   ├── Chronic otitis media
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── Earwax plug
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── Myringosclerosis
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── Normal
│   │   │   ├── Image1
│   │   │   ├── ...
│   ├── Training-validation
│   │   ├── Chronic otitis media
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── Earwax plug
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── Myringosclerosis
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── Normal
│   │   │   ├── Image1
│   │   │   ├── ...
├── Ohio
│   ├── Tube_Effusion_Normal - 11_7_19
│   │   ├── Effusion
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── Normal
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── Tube
│   │   │   ├── Image1
│   │   │   ├── ...
├── Turkey
│   ├── abnormal
│   │   ├── aom
│   │   │   ├── Test_aom
│   │   │   │   ├── Image1
│   │   │   │   ├── ...
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── csom
│   │   │   ├── Test_cosm
│   │   │   │   ├── Image1
│   │   │   │   ├── ...
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── earVentilationTube
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── earwax
│   │   │   ├── Test_earwax
│   │   │   │   ├── Image1
│   │   │   │   ├── ...
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── foreignObjectEar
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── otitisexterna
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── pseudoMembranes
│   │   │   ├── Image1
│   │   │   ├── ...
│   │   ├── tympanoskleros
│   │   │   ├── Image1
│   │   │   ├── ...
│   ├── normal
│   │   ├── Test_normal
│   │   │   ├── Images1
│   │   │   ├── ...
│   │   ├── Image1
│   │   ├── ...
```

# Environment Setup
The portable environment uses Python 3.11.5 or later in the 3.11 series and
the dependencies in `uv.lock`.
Install [uv](https://docs.astral.sh/uv/), then run `uv sync --locked` from the
repository root. Run Python commands with `uv run`. Start Jupyter with
`uv run jupyter lab` and select the Python 3 kernel from this environment;
the notebooks may retain a kernel name from the original environment.
`requirements.txt` is generated from the lock.

This environment updates PyTorch and torchvision and removes unused packages
from the original snapshot, including PyTorch Lightning, aiohttp, and pyarrow.
The original snapshot remains in Git history. These dependency changes may
change numerical results, and are not a guarantee of paper reproducibility.
The CPU environment has been checked with synthetic data and one saved ViT
checkpoint; GPU/CUDA setup and training on the original datasets must be
validated separately. Only load checkpoints from sources you trust.
# Quantitative Data Bias Assessment
## Counterfactual Experiment I
To repropduce the Counterfactual Experiment I's results on the three public datasets, run the following commands to train a model on the Eclipsed Dataset. 
```bash
cd data_bias_evaluation_framework/train_model
uv run python run_binary_classification_gen.py --model_name 'vit_b_16_384' --num_epoch 100 --eclipse --eclipse_extent 1.0  --cudaID 0  --elastic_tf  --lr 0.01
```
Run the following commands to train a model on the original dataset (Eclipsed Extent = 0). 
```bash
cd data_bias_evaluation_framework/train_model
uv run python run_binary_classification_gen.py --model_name 'vit_b_16_384' --num_epoch 100 --cudaID 0  --elastic_tf  --lr 0.01
```
Run the notebook `data_bias_evaluation_framework/post_training/summarize_result.ipynb` to reproduce the visualization. 
## Counterfactual Experiment II
To repropduce Counterfactual Experiment II's results, run the notebook `data_bias_evaluation_framework/train_model/logistic_regression.ipynb`

# Qualitative Data Bias Assessment
## Detect near-duplicate images and images of similar style
Run the notebook `data_bias_evaluation_framework/post_training/qualitative_databias_assess.ipynb`
## Feature embeddings
Note that the feature embeddings were extracted from models stored in `data_bias_evaluation_framework/experiment/vit_b_16_384_False_0.0_False_32_1234_100_True_False_0.05_0.01_0_0.9`. To train your own models, run the following commands 
```bash
cd data_bias_evaluation_framework/train_model
uv run python run_binary_classification_cv.py  --model_name 'vit_b_16_384' --num_epoch 100  --cudaID 0  --elastic_tf --lr 0.01
```

