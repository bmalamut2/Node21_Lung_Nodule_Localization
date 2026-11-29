# DINO-v2 Localization on NODE21

This repository contains code for training and evaluating DINO-v2 models for image localization tasks on the NODE21 dataset.

## Overview
DINO-v2 is a self-supervised learning method for visual representation learning. In this project, we adapt DINO-v2 for lung nodule localization using the NODE21 dataset, which consists of chest X-ray images with annotated nodules. Following the below instructions, we achieved the following performance after 25 epochs of training:
- **mAP@40**: 0.6280
- **mAP@50**: 0.5127
- **mAP@75**: 0.0968
- **mAP(0.5:0.95)**: 0.1859
- **FROC Sensitivity at 0.244 FPs/image**: 0.7903
- **FROC AUC (0 to 8 FPs/image)**: 0.7877

Training was performed on a single NVIDIA A100 GPU with 80GB memory.

## Instructions for Training
1. **Clone the Repository**:
   `git clone https://github.com/jliangclass/Project_Malamuth_2025Fall`

2. **Navigate to the Directory**:
    `cd Project_Malamuth_2025Fall`

3. **Install Dependencies**:
    Training was performed using Python 3.13.9, PyTorch 2.9.1, and CUDA 12.9.

    Please use one of the following methods to set up the environment:
    - Using environment.yml:
    ```
    conda env create -f environment.yml
    conda activate dinov2_node21
    ```
    - Or using requirements.txt:
    ```
    conda create -n dinov2_node21 python=3.13.9 pytorch -c conda-forge
    conda activate dinov2_node21
    pip install -r requirements.txt
    ```

4. **Dataset Format**:
    Please download the NODE21 dataset from the following link: [NODE21 Dataset](https://zenodo.org/records/5548363)

    Place the `node21` directory from the above archive into the root directory of this repository.
    This contains the images, bounding boxes, and train/test splits used for training and evaluation.
    
    The train/test splits are the same as used by [Foundation X](https://github.com/jlianglab/Foundation_X).

5. **Pre-Trained Weights**:
    For this project, we used the DINO-v2 ImageNet pre-trained weights available at: [DINO-v2 Weights](https://huggingface.co/facebook/dinov2-base/tree/main)
    - Please download the ``model.safetensors``, ``config.json``, and ``preprocessor_config.json`` files and place them in the provided `dinov2_base` directory.

6. **Hyperparameter Configuration**:
    The following default hyperparameters were used for training:
    - **Batch Size**: 32
    - **Backbone Learning Rate**: 1e-5
    - **Head Learning Rate**: 1e-4
    - **Warmup Steps**: 165
    - **Image Size**: 798x798
    - **Number of Epochs**: 30

    You can modify these hyperparameters in the `train_dino.py` script as needed.

7. **Training the Model**:
    To train the DINO-v2 model on the NODE21 dataset, run the following command:
    `python train_dino.py`
    
## Instructions for evaluation
You can download our trained model checkpoint (epoch 25) from the following link: [Trained Model Checkpoint](https://drive.google.com/file/d/1JKT3w9c1fVRZU_aplwH5T9xmRa4DJbIq/view?usp=sharing)

To evaluate the model on the provided test set, do the data preparation as described in step 4, then run:
`python test_dino.py --checkpoint <path_to_checkpoint>`

Make sure to replace `<path_to_checkpoint>` with the path to the downloaded trained model checkpoint or weights.

Here is an example output after evaluation:

```
--- Test Metrics ---
mAP(0.5:0.95): 0.1859 | mAP@40: 0.6280 | mAP@50: 0.5127 | mAP@75: 0.0968
FROC sens@avgFP (0.244 FP/img): 0.7903 | FROC AUC@0-8 FP/img: 0.7877 | GT nodules: 267
```

## Citations
Link to DINO-v2 paper: [DINO-v2](https://arxiv.org/abs/2304.07193)

Link to NODE21 paper: [NODE21](https://ieeexplore.ieee.org/document/10479589)

Link to Foundation X GitHub repository: [Foundation X](https://github.com/jlianglab/Foundation_X)
