# Microfinance Loan Risk Early Warning System (India, MIX Market)

An end-to-end data science project that builds an **early warning system for loan risk** in Indian microfinance institutions (MFIs). It uses panel data from the **MIX Market** database (2006–2019) to predict each lender's **loan loss rate** and to classify lenders into **green / yellow / red** risk levels.

The full analysis is in [`VrindaProject.ipynb`](VrindaProject.ipynb) (built in Google Colab).

---

## Project goals

1. Clean and reshape raw MIX Market extracts into a tidy lender-year dataset.
2. Explore the relationships between operational and portfolio indicators.
3. **Regression:** predict the loan loss rate (`FA.MIX.LNLR`) as a continuous value.
4. **Classification:** sort lender-years into a traffic-light risk category that a regulator or lender could use as an early warning signal.

## Data

- **Source:** MIX Market (Microfinance Information Exchange), extract `P_Data_Extract_From_MIX_Market.xlsx`, sheet `cdata_India`.
- **Unit of observation:** one loan-issuing entity (`Loan_O_entity`) in one year.
- **Period:** 2006–2019.
- **Size after cleaning:** 1,772 lender-years × 26 columns.

> The raw data file is not included in this repository. MIX Market data is distributed by the World Bank / CGAP; download the extract yourself and place it in the project folder (see *How to run*).

### Variables

| Code | Description |
|---|---|
| `FA.MIX.BRWR. LC` | Borrowers per loan officer |
| `FA.MIX.CTLN` | Cost per loan ($) |
| `FA.MIX.DPLN` | Deposits to loans (%) |
| `FA.MIX.FCLO` | Fee and commission income on loan portfolio ($) |
| `FA.MIX.FIRE.LN` | Financial revenue from loans |
| `FA.MIX.GLOP` | Average gross loan portfolio |
| `FA.MIX.ININ.LN` | Interest income on loan portfolio |
| `FA.MIX.LNBB` | Average loan balance per borrower |
| `FA.MIX.LNDS` | Loan portfolio disbursed |
| `FA.MIX.LNIM.AS` | Provision for loan impairment / assets (%) |
| **`FA.MIX.LNLR`** | **Loan loss rate (target)** |
| `FA.MIX.LNOF` | Number of loan officers |
| `FA.MIX.LNOF.FE` | Number of female loan officers |
| `FA.MIX.LNSM` | Loans per staff member |
| `FA.MIX.LNSO.AV` | Average number of loans outstanding |
| `FA.MIX.LOAN.D6` | Gross loan portfolio delinquency (1+, 3+, 6+ months) |
| `FA.MIX.LOAN.FE` | Gross loan portfolio – female borrowers |
| `FA.MIX.LOAN.MA` | Gross loan portfolio – male borrowers |
| `FA.MIX.LPOF` | Loans per loan officer |
| `FA.MIX.NILG` | Net impairment loss, gross loan portfolio |
| `FA.MIX.NLON` | Net loan portfolio |
| `FA.MIX.PENF` | Income from penalty fees on loan portfolio |
| `FA.MIX.PEXP.LP` | Personnel expense / loan portfolio (%) |
| `FA.MIX.PFEM.LC` | Percent of female loan officers (%) |

## Methodology

### 1. Data cleaning and reshaping
- Load the `cdata_India` sheet, drop empty rows, and keep the variable, entity, and year columns (2006–2019).
- **Melt and pivot** the wide variable-by-year table into a long format: one row per `(Year, Loan_O_entity)` with one column per indicator.
- Convert indicators to numeric, drop rows where every indicator is missing, and **fill remaining gaps with the median for that year**.
- Keep only valid loan loss rates (0–100%). After cleaning, `FA.MIX.LNLR` ranges from 0 to 92.11.

### 2. Exploratory analysis
- Summary statistics (exported to LaTeX for reporting).
- Correlation heatmap of all numeric indicators.

### 3. Feature selection
Seven features were chosen using domain knowledge:

`FA.MIX.LNBB`, `FA.MIX.LPOF`, `FA.MIX.NILG`, `FA.MIX.PEXP.LP`, `FA.MIX.PFEM.LC`, `FA.MIX.LNOF`, `FA.MIX.LNSM`

Features are standardised with `StandardScaler`.

### 4. Regression: predicting the loan loss rate
80/20 train/test split. Models:
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

Evaluated with MAE, RMSE and R², with feature-importance plots for the tree-based models.

### 5. Classification: traffic-light early warning
The loan loss rate is converted into a risk label:

| Label | Loan loss rate |
|---|---|
| 🟢 Green | below 1% |
| 🟡 Yellow | 1% to under 10% |
| 🔴 Red | 10% to 100% |

The classes are highly imbalanced, so the pipeline uses a **stratified split**, **SMOTE** oversampling on the training set, and class weighting. Models:
- Multinomial Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

Evaluated with accuracy, precision, recall, F1, confusion matrices, feature importances, and logistic regression coefficients per class.

## Key findings

On the test set (355 lender-years: 332 green, 21 yellow, 2 red):

- **Overall accuracy is about 89%**, but this mostly reflects the dominant green class.
- **Green:** precision 0.95, recall 0.93, F1 0.94.
- **Yellow:** precision 0.22, recall 0.29, F1 0.25.
- **Red:** not detected (only 2 test cases).
- Macro-average F1 is 0.40 versus a weighted F1 of 0.89, which shows the gap between majority and minority class performance.

**Takeaway:** the model reliably identifies low-risk lenders, but the very small number of high-risk observations limits its usefulness as an early warning tool for the riskiest lenders. Missing red cases could mean undetected defaults and losses.

## Future work
- Gather more high-risk (red/yellow) observations, or merge data from other countries.
- Try alternative thresholds, ordinal or cost-sensitive models, and anomaly detection.
- Use time-aware validation (train on earlier years, test on later years) and lagged features so the system can genuinely forecast.
- Tune hyperparameters and calibrate predicted probabilities.

## Repository structure

```
.
├── VrindaProject.ipynb   # Full analysis notebook (Colab)
├── requirements.txt      # Python dependencies
├── .gitignore
└── README.md
```

## How to run

**Google Colab (as originally built)**
1. Open the notebook in Colab.
2. Put `P_Data_Extract_From_MIX_Market.xlsx` in `MyDrive/VrindaProject/` on your Google Drive.
3. Run all cells; the notebook mounts Drive and writes intermediate CSVs to the same folder.

**Locally**
```bash
pip install -r requirements.txt
jupyter notebook VrindaProject.ipynb
```
Skip the `google.colab` / `drive.mount` cells and change the `/content/drive/MyDrive/VrindaProject/` paths to point at your local data folder.

## Tech stack
Python · pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · matplotlib · seaborn · Google Colab
