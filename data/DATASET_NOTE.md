# Dataset Note — `digits.csv` (Case Study 148)

## Source
- **Original Benchmark:** UCI Optical Recognition of Handwritten Digits (`optdigits`), collected by E. Alpaydin and C. Kaynak (1998).
- **Python Distribution:** Loaded directly via `sklearn.datasets.load_digits()` and exported to `data/digits.csv` during notebook execution.
- **How Images Were Constructed:** Raw handwritten digits from 43 contributors (30 training, 13 test originally; re-merged into 1,797 samples in scikit-learn) were normalized into $32 \times 32$ binary bitmaps, divided into non-overlapping $4 \times 4$ blocks, and each block's ink pixel count was summed to yield an $8 \times 8$ matrix.

## Size & Structure
- **Total Samples:** `1,797`
- **Features:** `64` numeric columns (`pixel_0_0` through `pixel_7_7`), representing row-major $8 \times 8$ grid values.
- **Feature Value Range:** Integer-valued counts from `0` to `16` (stored as floating-point in `load_digits()`), where `0` is dark background (no ink) and `16` is maximum bright ink density.
- **Missing Values:** `0`
- **Duplicate Rows:** `0`

## Labels
- **Target Column:** `target`
- **Classes:** `10` balanced digit classes (`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`).
- **Class Counts:** Between `174` (digit `8`) and `183` (digit `3`) samples per class.

## Train / Test Split
- **Split Ratio:** `80%` Training (`1,437` samples) / `20%` Held-out Test (`360` samples).
- **Sampling Strategy:** Stratified (`stratify=y`) to preserve identical class proportions across both splits.
- **Random Seed:** `random_state=42` (used consistently in `train_test_split`, `StratifiedKFold`, `PCA`, and `SVC`).

## Feature Scaling Policy
- Both training and Streamlit app inference scale raw `[0, 16]` features to `[0.0, 1.0]` by dividing by `16.0` inside the scikit-learn `Pipeline` (`src.preprocess.scale_pixels`).
