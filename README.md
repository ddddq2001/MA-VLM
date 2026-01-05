# MA-VLM

implementation of "Vision-Language Modeling for Few-Shot Cancer Survival Prediction with Metastasis Awareness" submitted to The Visual Computer.

# requirements setup

```
conda create -n mavlm python=3.8 -y
conda activate mavlm
pip install -r requirements.txt
```

# Data Preparation

## dataset downloading

- The TCGA dataset is obtained from the GDC official website, and data preprocessing is performed following the pipeline described in [CLAM](https://github.com/mahmoodlab/CLAM)。

## Dataset Preprocessing

- Patch-level features are extracted using the pretrained visual encoder from CLIP.
  ```
  python trainresnet18.py
  ```

# Train Models

```
python train.py
```
