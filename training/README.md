# Model Training

This folder contains the Jupyter notebooks used to train and evaluate our YOLO26n-seg clothing instance segmentation model for the ECS 174 final project.

## Files

- **`train.ipynb`**: Initial setup and 2-epoch smoke test using the COCO8 segmentation dataset to verify that the training environment worked.
- **`train_deepfashion2.ipynb`**: Main training notebook for fine-tuning YOLO26n-seg on DeepFashion2. Includes our 30-epoch training experiments at 320 px and 640 px.
- **`verify_dataset.ipynb`**: Verifies that the prepared DeepFashion2 dataset and segmentation annotations can be loaded correctly.

## Training Configuration

- **Model:** YOLO26n-seg
- **Pretrained weights:** COCO
- **Dataset:** DeepFashion2 (13 clothing categories)
- **Training images:** 2,000
- **Validation images:** 500
- **Epochs:** 30
- **Batch size:** 4
- **Training resolutions:** 320 px and 640 px
- **Hardware:** Google Colab with Tesla T4 GPU
- **Framework:** Ultralytics YOLO

## Experiments

We investigated the effects of training duration and image resolution on segmentation performance.

1. **Training duration:** Compared an initial 2-epoch smoke test with a 30-epoch training run.
2. **Image resolution:** Trained separate models at 320 px and 640 px, then evaluated both models at inference resolutions of 320 px and 640 px.

Our best model was trained and evaluated at 640 px, achieving a validation Mask mAP50 of 0.539.

## Notes

The notebooks were developed using Google Colab. Training requires access to the prepared DeepFashion2 dataset, and local Google Drive paths may need to be adjusted before running.