# Explainable AI for Diabetic Retinopathy Screening in Rural India

Major project MP-A18 (MLRS-PS ID MLRS24-164, SIH26038).
A health worker uploads a fundus photograph; the system grades diabetic
retinopathy on the 0 to 4 scale, shows a Grad-CAM heatmap of the regions behind
the decision, and prints a referral recommendation.

## How the code maps to the synopsis

| Synopsis section | File |
|---|---|
| Preprocessing module (crop, resize, CLAHE) | `drxai/preprocess.py` |
| Stratified 80/10/10 split, augmentation | `drxai/data.py`, `prepare_data.py` |
| CNN classification (EfficientNet-B0, ResNet50 optional) | `drxai/model.py`, `train.py` |
| Explainability module (Grad-CAM, last conv block) | `drxai/gradcam.py` |
| Report generation module (referral rules) | `drxai/referral.py` |
| Evaluation metrics (accuracy, P/R/F1, confusion matrix, QWK) | `drxai/metrics.py`, `evaluate.py` |
| Presentation layer (Flask) | `app/` |

## 1. Train on Kaggle

1. Kaggle → Create → Notebook → File → Import Notebook → `notebooks/dr_xai_kaggle.ipynb`.
2. Add Input → "APTOS 2019 Blindness Detection" (join the competition to accept its rules).
3. Settings: Accelerator = GPU T4, Internet = On.
4. Run All. Download `best_model.pt` and the figures from the Output panel.

Settings follow the synopsis: 224x224 input, batch 32, Adam, learning rate 1e-4,
up to 30 epochs, early stopping (patience 7) on validation quadratic weighted
kappa. Class imbalance is handled with inverse-frequency loss weights and
augmentation (flips, rotation, brightness/contrast).

To compare backbones for the review, run training a second time with
`--arch resnet50 --out /kaggle/working/run_resnet`.

## 2. Run the web app on a laptop

```
pip install -r requirements.txt
# copy best_model.pt into models/
python app/app.py
```

Open http://127.0.0.1:5000. No GPU and no internet connection are needed at this stage.

## 3. Command line

```
python prepare_data.py --csv train.csv --img-dir train_images --out data/aptos
python train.py --data data/aptos --out runs/effb0
python evaluate.py --data data/aptos --run runs/effb0
python predict.py some_image.png --model runs/effb0/best_model.pt
```

`prepare_data.py` also accepts the EyePACS label file (`image,level` columns, `.jpeg` images).

Smoke test without any dataset (fake images, only proves the code runs):

```
python tests/make_synthetic.py --out /tmp/synth
python prepare_data.py --csv /tmp/synth/train.csv --img-dir /tmp/synth/train_images --out /tmp/synth/cache
python train.py --data /tmp/synth/cache --out /tmp/synth/run --epochs 16 --warmup-epochs 0 --lr 2e-3 --no-pretrained
```

## Things to state honestly in the review

- Grad-CAM shows which regions affected the output. It is not validated against
  lesion annotations (the base paper makes the same statement about its maps).
- A model trained on one dataset can lose accuracy on photographs from another
  camera. Testing on a second dataset (for example IDRiD) would measure this.
- The referral intervals in `drxai/referral.py` and the image-quality thresholds
  in `drxai/preprocess.py` are placeholders and need an ophthalmologist's review.
- The tool is a screening aid, not a diagnostic device.
