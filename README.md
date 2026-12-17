# Cheque Amount Digit Recognizer for a Bank Branch (Case Study 148)

> **Submitted by:** **Sameer Mishra** | **Roll No.:** `150096725193`  
> **Course Module:** Machine Learning Fundamentals — Module V: Supervised Learning (Classification)  
> **UI Aesthetic:** Vintage Indian Bank Ledger & Cheque Book (`#FBF5E9` cream paper, `#8C2F39` maroon, `#D9A21B` mustard, `#5E7D4A` olive, `#4A2E22` coffee brown)

---
Streamlit Link https://mlchequedigitrecogniger-p9j6phwuxqdrvlfafqpnyj.streamlit.app/
## 1. Project Overview

Bank branch clerks read high volumes of handwritten cheques every day. This project implements an end-to-end **handwritten cheque digit recognizer** trained on scikit-learn's `load_digits()` dataset (enhanced with leak-free training-only handwriting augmentation) and deployed as a vintage-ledger **Streamlit** web application (`app/app.py`).

### Key Capabilities
1. **Cheque Digit Desk (Tab 1):** Upload a single-digit PNG/JPG scan or test with 5 one-click synthetic sample buttons. Displays the original image, the reconstructed $8 \times 8$ block-summed input, a rubber-stamp prediction badge, calibrated confidence across digits `0–9`, and a `"Low confidence: check manually"` alert below **80%**.
2. **Model Comparison & Ledger Analytics (Tab 2):** Presents the Old vs. New 5-fold cross-validation and held-out test metrics, confusion matrices for both SVC and KNN, confused digit pairs, and dataset specifications.
3. **Full Amount (Experimental) (Tab 3):** Upload an image containing clearly separated handwritten digits (`e.g., 4,250`). Splits digits left-to-right via 8-connected components (ignoring tiny noise such as commas and dots), runs each crop through the preprocessing & calibrated model, flags any digit below `80%`, and shows the combined number. *Touching digits are not supported.*

> **Mandatory Branch Policy:** *Cheque amounts must always be verified by a second clerk.*

---

## 2. UI Preview (`demo_evidence/`)

| Cheque Digit Desk (Prediction & Chart) | Analytics Tab (Old vs. New & Confusion Matrices) |
| :---: | :---: |
| ![Cheque Digit Desk](demo_evidence/04_sample_4.png) | ![Analytics Tab](demo_evidence/10_analytics_tab.png) |

---

## 3. Repository Structure

```text
cheque-digit-recognizer/
├── .streamlit/
│   └── config.toml             # Vintage cream, maroon & coffee Streamlit theme
├── app/
│   └── app.py                  # Three-tab Streamlit teller app & analytics
├── data/
│   ├── DATASET_NOTE.md         # Source, schema, split ratio & seed 42 notes
│   └── digits.csv              # Exported load_digits() dataset (1,797 x 65)
├── demo_evidence/              # Browser verification screenshots
├── model/
│   ├── digit_model.joblib      # Serialized Pipeline (scaler + Calibrated SVC)
│   └── evaluation_metrics.json # Exact Old vs. New CV/test metrics & confusion matrices
├── notebook/
│   └── digit_training.ipynb    # Executed training, EDA, tuning, augmentation & error analysis
├── sample_digits/              # Synthetic dark-on-white & edge-case test inputs
├── src/
│   ├── __init__.py
│   └── preprocess.py           # EXIF, Otsu (NumPy), adaptive dilation, 32x32->8x8 & splitting
├── .gitignore
├── README.md
├── VIVA_NOTES.md               # 15 viva Q&As in simple Hinglish
└── requirements.txt            # Exact pinned package versions
```

---

## 4. Setup & Run Commands

```bash
# 1. Clone the repository and enter the project folder
git clone https://github.com/sameer-Mishra869/ML_CHEQUE_DIGIT_RECOGNIGER.git
cd ML_CHEQUE_DIGIT_RECOGNIGER

# 2. Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install exact dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit application
streamlit run app/app.py
```

*(Optional)* To re-execute the training notebook from a clean kernel:
```bash
jupyter nbconvert --to notebook --execute --inplace notebook/digit_training.ipynb
```

---

## 5. Methodology & Engineering Justifications

### A. Dataset (`sklearn.datasets.load_digits`)
- **Size & Features:** `1,797` images ($8 \times 8 = 64$ features), block counts in `[0, 16]`, balanced across classes `0–9` (`174`–`183` per digit), `0` missing values, `0` duplicate rows.
- **Why Suitable:** Captures handwriting slant and thickness variations with a clean $32 \times 32 \rightarrow 8 \times 8$ block-sum representation that can be reproduced directly from camera/scanner uploads.
- **Limitations vs. Real Cheques:** $8 \times 8$ quantization blurs fine loops; real cheques contain security guilloche lines, stamps, creases, and multi-digit amounts.

### B. Cheque Image Preprocessing (`src/preprocess.py`)
1. **EXIF & Transparency Normalization:** Applies `ImageOps.exif_transpose()` for phone photos and composites transparent PNGs onto white paper.
2. **Paper Background Detection & Inversion:** Samples the outer 10% border median; light backgrounds (`>= 128`) are inverted so ink is bright, matching `load_digits()`.
3. **Denoising & Pure-NumPy Otsu Thresholding:** Uses adaptive median filtering, computes Otsu's between-class variance threshold in pure NumPy, removes specks, and rejects blank or static-noise images with `PreprocessingError`.
4. **32×32 Canvas & Adaptive Stroke Dilation:** Crops to the digit bounding box, fits proportionally onto a $32 \times 32$ binary canvas, and dilates thin strokes one step at a time (`ndimage.binary_dilation`) while ink fraction is below `0.30` (matching the `load_digits()` mean ink fraction of `0.3053`; thicker strokes `>= 0.30` are left untouched).
5. **4×4 Block Summation & Deterministic Scaling (`/ 16.0`):** Sums ink pixels per $4 \times 4$ block (`0–16`) and scales inside the scikit-learn `Pipeline` via `FunctionTransformer(scale_pixels)` instead of `StandardScaler` to preserve zero-variance border pixels cleanly.

### C. Leak-Free Training Augmentation & Model Selection
- **Split:** Stratified `80/20` split (`1,437` train / `360` test, `random_state=42`).
- **Training-Only Augmentation (`4,311` training samples):** After the split, **only `X_train`** was augmented (`2` variants per training digit) with small rotations (`±4.5°`), shifts (`±0.8 / ±1.0 px`), slant/shear (`±0.12`), narrower/wider widths (`0.88–1.14×`), and thinner/thicker strokes (`grey_erosion` / `grey_dilation` blends).
- **Group-Safe Original-Image CV:** All augmented copies of a digit remained in the same training fold while 5-fold validation accuracy was measured strictly on untouched original images.
- **Calibration:** Wrapped `SVC` in `CalibratedClassifierCV(..., cv=group_folds, method='sigmoid', ensemble=False)` instead of `SVC(probability=True)` for transparent Platt calibration and fast single-SVC inference.

---

## 6. Actual Observed Results (Old vs. New)

| Model | 5-Fold CV (Original Images) | Test Acc (`N=360`) | Macro Precision | Macro Recall | Macro F1 | Log Loss | Test Pred Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVC (Baseline, Calibrated)** | 99.10% ± 0.17% | 98.61% | 98.64% | 98.60% | 98.60% | 0.0945 | 4.06 ms |
| **KNN (Baseline, Tuned)** | 98.75% ± 0.75% | 98.33% | 98.34% | 98.31% | 98.30% | 0.1300 | 27.12 ms |
| **SVC (Augmented, Calibrated)** | **99.17% ± 0.35%** | **99.17%** | **99.20%** | **99.15%** | **99.16%** | **0.0836** | 28.73 ms |
| **KNN (Augmented, Tuned)** | 98.54% ± 0.67% | 98.33% | 98.36% | 98.30% | 98.29% | 0.3182 | 3.09 ms |

- **Selected Production Model:** `SVC (Augmented, Calibrated)` (`C=1, gamma='scale', kernel='rbf'`), accepted because original-image CV improved (`99.10% → 99.17%`) and held-out test errors fell from `5/360` to `3/360` (`8 → 1` twice, `9 → 7` once).
- **Synthetic Sample Check (`sample_digits/`):** Digits `0, 1, 2, 3, 4, 5, 6, 7, 9` and `synthetic_phone_photo_digit_5.jpg` predict accurately (`92.49%–97.90%`), `synthetic_blank_page.png` and `synthetic_noisy_static.png` are safely rejected, and `synthetic_digit_8.png` mispredicts as `9` (`97.56%`).

---

## 7. Author

- **Name:** Sameer Mishra
- **Roll No.:** `150096725193`
- **Project:** Case Study 148 — Cheque Amount Digit Recognizer (ML Fundamentals, Module V)
