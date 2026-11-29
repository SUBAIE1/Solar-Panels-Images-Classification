# Lightweight CNNs for Automated Dust and Fault Inspection of Solar Panels

Deep learning course project: classifying the condition of a solar panel from a single RGB photo into one of six
classes, **Bird-drop, Clean, Dusty, Electrical-damage, Physical-Damage, Snow-Covered**, using lightweight,
ImageNet-pretrained convolutional neural networks.

> **Paper:** *Lightweight CNNs for Automated Dust and Fault Inspection of Solar Panels: A Transfer-Learning Study on a Kaggle Image Dataset* (IEEE conference format).
> **Authors:** [Author Name 1], [Author Name 2], [Author Name 3] — Group [No.], [Course Code], [University Name]

---

## Key results

All models were trained on the same fixed split and evaluated on the same 131 held-out test images.
Values are the mean ± standard deviation over **5 random seeds**.

| Model (recipe C) | Params | File size | CPU time / image | Test macro-F1 | Test accuracy |
|---|---|---|---|---|---|
| MobileNetV3-Small | 1.5 M | 6.2 MB | 11.1 ms | 0.843 ± 0.020 | 0.852 ± 0.014 |
| **MobileNetV3-Large (final model)** | **4.2 M** | **17.1 MB** | **20.8 ms** | **0.877 ± 0.011** | **0.881 ± 0.009** |
| EfficientNet-B0 | 4.0 M | 16.4 MB | 28.6 ms | 0.875 ± 0.011 | 0.870 ± 0.008 |
| ResNet50 | 23.5 M | 94.4 MB | 73.8 ms | 0.867 ± 0.016 | 0.853 ± 0.018 |

**Main findings**

1. **Full fine-tuning** of MobileNetV3-Large reduced confusion between the soiling classes (Clean / Dusty / Bird-drop)
   by 34% compared with a frozen backbone.
2. A **class-weighted loss** did not help the minority class; **label smoothing** cut test log-loss by 33% and halved the
   variation between seeds.
3. **Bigger is not better:** ResNet50 has 5.6× more parameters and is 3.5× slower on a CPU, but is not more accurate.
   MobileNetV3-Large offers the best accuracy–efficiency trade-off.
4. Most of the remaining high-confidence errors are ambiguous or mislabelled web images: **data quality**, not model
   capacity, is the main limit.

![Accuracy vs CPU speed](figures/fig5_accuracy_vs_cpu.png)

---

## Dataset

**Solar Panel Images: Clean and Faulty Images**, Kaggle dataset by *pythonafroz*:
https://www.kaggle.com/datasets/pythonafroz/solar-panel-images

| Class | Images |
|---|---|
| Bird-drop | 191 |
| Clean | 193 |
| Dusty | 190 |
| Electrical-damage | 103 |
| Physical-Damage | 69 |
| Snow-Covered | 123 |
| **Total** | **869** |

Split: stratified 70 / 15 / 15 (607 train, 131 validation, 131 test), fixed seed 42.

---

## Method

| Step | Experiment | Question |
|---|---|---|
| 1 | MobileNetV3-Large, frozen backbone (baseline) | How well do pretrained features work as-is? |
| 2 | Full fine-tuning (recipe A) | Does adapting the whole network help? |
| 3 | + class-weighted loss (B), + label smoothing (C) | Can the loss fix the minority class and overconfidence? |
| 4 | MobileNetV3-Small, EfficientNet-B0, ResNet50 with recipe C | Does a bigger model do better? |

**Training recipe C (final):** ImageNet-pretrained weights, new 6-class head, full fine-tuning with Adam
(backbone lr 1e-4, head lr 1e-3), cosine schedule, 20 epochs, batch size 32, class-weighted cross-entropy with
label smoothing 0.1, augmentation (horizontal flip, ±10° rotation), best epoch selected by validation macro-F1.

**Evaluation:** accuracy, macro-F1, per-class F1, calibration (ECE, log-loss), model size and latency, and exact
McNemar tests between models on the same test images.

---

## Repository structure

```
├── solar_panel_final.ipynb     # MAIN NOTEBOOK: all experiments, tables and figures of the paper
├── requirements.txt            # Python dependencies
├── experiments/                # the original step-by-step notebooks, with their outputs
│   ├── step1_baseline.ipynb
│   ├── step2_finetuning.ipynb
│   ├── step3_class_imbalance.ipynb
│   └── step4_architectures.ipynb
├── results/                    # per-run test results of the original experiments (CSV)
└── figures/                    # figures used in the paper
```

---

## How to run

### Option 1: Kaggle (recommended, free GPU)

1. Open https://www.kaggle.com, click **Create → New Notebook**, then **File → Import Notebook** and upload `solar_panel_final.ipynb`.
2. In the right panel, click **Add Input**, search for **"Solar Panel Images Clean and Faulty"** and add the dataset.
3. Under **Settings**, set **Accelerator → GPU T4 x1** and **Internet → On** (the pretrained weights are downloaded once).
4. In Section 1 of the notebook, choose the run mode:
   - `RUN_MODE = "quick"`: 1 seed, about 7 minutes.
   - `RUN_MODE = "full"`: 5 seeds, about 35 minutes (as in the paper).
5. Click **Run All**. All tables (CSV), figures (PNG) and `results.json` are saved in `/kaggle/working`.

### Option 2: Local machine

```bash
pip install -r requirements.txt
# download the dataset (needs a Kaggle API token, see https://www.kaggle.com/docs/api)
kaggle datasets download -d pythonafroz/solar-panel-images -p data --unzip
jupyter notebook solar_panel_final.ipynb
```

Then, in Section 1 of the notebook, set `CONFIG["data_root"] = "data"` and `CONFIG["output_dir"] = "outputs"`.
A CUDA GPU is strongly recommended; training on a CPU is much slower.

---

## Reproducibility

- One fixed data split (seed 42) is used for every experiment, and the split is saved to `data_split.csv`.
- All random number generators are seeded and cuDNN runs in deterministic mode.
- The notebook checks its own results against the original runs (Section 5, "reproducibility check") and prints
  `OK` for each run that reproduces the original test macro-F1.
- Tested on Kaggle with Python 3.13, PyTorch 2.11.0 (CUDA) and an NVIDIA Tesla T4 GPU.

---

## Acknowledgments

Dataset: "Solar Panel Images: Clean and Faulty Images" by *pythonafroz* on Kaggle.
Pretrained weights: torchvision (PyTorch).
