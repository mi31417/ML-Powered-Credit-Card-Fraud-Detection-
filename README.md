# ML-Powered Credit Card Fraud Detection

**Goal:** Catch fraudulent credit card transactions in a dataset where fewer than 1 in 170 transactions is fraud, without flooding analysts with false alarms.

**Result:** A threshold-tuned **LightGBM** model reached **F1 = 0.90** (precision 0.94, recall 0.86) on 259,335 held-out transactions, while **XGBoost** caught **95.9% of frauds** with ROC-AUC 0.999.

*IS 733 Data Mining, UMBC. Team project with Sukhada Deshpande.*

---

## Data

- **1,296,675 credit card transactions** (2019 to 2020) from the Kaggle credit card fraud dataset (`fraudTrain.csv`)
- **7,506 fraudulent** (0.58%), a severe class imbalance
- Columns include amount, merchant, category, cardholder demographics, and cardholder and merchant locations

## Approach

1. **Data quality checks:** no missing values or duplicates; dropped index columns
2. **Exploratory analysis:** fraud skews toward larger amounts and certain categories; raw latitude and longitude columns were highly correlated and not useful as-is
3. **Feature engineering**
   - `distance`: cardholder-to-merchant distance, replacing four raw location columns
   - `repeat_merchant_count`: how many times a card had used the same merchant before
   - Time features: hour of day, day of week, weekend flag
   - `age` from date of birth
4. **Preprocessing:** label encoding for categorical columns, standard scaling, and a stratified 80/20 train-test split
5. **Handling imbalance:** compared class weights, **SMOTE** oversampling and `scale_pos_weight`
6. **Models:** Random Forest (baseline), Random Forest + SMOTE, XGBoost, LightGBM, and LightGBM with a tuned decision threshold chosen from the precision-recall curve
7. **Validation:** 5-fold cross-validation on XGBoost (ROC-AUC 0.9987 ± 0.0004, recall 0.95 ± 0.006)

## Results (test set: 259,335 transactions, 1,501 frauds)

| Model | Precision | Recall | F1 | ROC-AUC | Frauds caught | False alarms |
|---|---|---|---|---|---|---|
| Random Forest (baseline) | 0.99 | 0.68 | 0.81 | 0.996 | 1,028 | 15 |
| Random Forest + SMOTE | 0.92 | 0.76 | 0.83 | 0.993 | 1,142 | 101 |
| XGBoost | 0.51 | **0.96** | 0.67 | **0.999** | **1,440** | 1,382 |
| LightGBM | 0.50 | **0.96** | 0.66 | 0.998 | 1,442 | 1,442 |
| **LightGBM, tuned threshold** | **0.94** | 0.86 | **0.90** | 0.998 | 1,294 | 84 |

## Key takeaways

- **Accuracy is misleading here:** every model scores about 99% accuracy because fraud is so rare, so the project judged models on precision, recall, F1 and frauds caught
- **SMOTE helped Random Forest** catch 114 more frauds than the baseline
- **The right model depends on the cost of each mistake:** XGBoost misses the fewest frauds (61) but raises more false alarms, while the threshold-tuned LightGBM gives the best balance, with only 84 false alarms
- **Threshold tuning** turned LightGBM from F1 0.66 to 0.90 without retraining

## Tech

Python, Pandas, NumPy, Scikit-learn, imbalanced-learn (SMOTE), XGBoost, LightGBM, Matplotlib, Seaborn, Google Colab

## Run it

1. Download `fraudTrain.csv` from the Kaggle credit card fraud detection dataset
2. Open `credit_card_fraud_detection.ipynb` in Google Colab
3. Upload the CSV and run all cells
