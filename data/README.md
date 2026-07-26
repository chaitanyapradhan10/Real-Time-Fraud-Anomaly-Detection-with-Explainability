# Data Directory

The raw dataset is **not** committed to this repository (it's 150 MB and contains sensitive information).

## Download Instructions

### Option A — Kaggle API (recommended)
```bash
# Install kaggle CLI if not already done
pip install kaggle

# Place your kaggle.json token in ~/.kaggle/kaggle.json
# Then run:
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/ --unzip
```

### Option B — Manual Download
1. Go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click **Download**
3. Extract and place `creditcard.csv` at:
   ```
   data/raw/creditcard.csv
   ```

## Expected File

| File | Rows | Size |
|------|------|------|
| `data/raw/creditcard.csv` | 284,807 | ~150 MB |

## Schema

| Column | Description |
|--------|-------------|
| `Time` | Seconds elapsed since first transaction |
| `V1`–`V28` | PCA-anonymized features |
| `Amount` | Transaction amount (EUR) |
| `Class` | 0 = legitimate, 1 = fraud |

Class distribution: **492 frauds** out of 284,807 transactions (**~0.17% fraud rate**).
