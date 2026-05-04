"""
=============================================================================
CSC 62201: FUNDAMENTALS OF MACHINE LEARNING  |  SEMESTER 2, 2025/26
QUESTION 1 – TELECOM CUSTOMER CHURN CLASSIFICATION
Dataset: WA_FnUseC_TelcoCustomerChurn.csv
=============================================================================
"""

# ── standard imports ──────────────────────────────────────────────────────
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression as MetaLR
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_curve, auc,
                              ConfusionMatrixDisplay)

warnings.filterwarnings('ignore')
np.random.seed(42)
FIGSIZE = (8, 5)


# =============================================================================
# PART A – DATA PREPARATION
# =============================================================================

# ── A1. Load dataset ──────────────────────────────────────────────────────
print("=" * 70)
print("A1. LOAD DATASET")
print("=" * 70)

df = pd.read_csv('WA_FnUseC_TelcoCustomerChurn.csv')

print(f"\nDataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nFirst 10 rows:")
print(df.head(10).to_string())

print("\nFeature types:")
for col in df.columns:
    print(f"  {col:25s} dtype={df[col].dtype}")

"""
EXPLANATION (A1):
  The dataset has 7,043 customers and 21 columns.
  Features include demographics (gender, SeniorCitizen, Partner, Dependents),
  service features (PhoneService, InternetService, …), account info (tenure,
  MonthlyCharges, TotalCharges, Contract), and the target column 'Churn'
  (Yes / No).  Most columns are categorical strings; tenure, MonthlyCharges,
  and SeniorCitizen are numeric.

HOW TO EXPLAIN IN PRESENTATION:
  "We loaded the Telco churn dataset. It has 7,043 customers and 21 features.
   Most features are categorical – like contract type and payment method.
   The target column is 'Churn', which tells us whether a customer left."
"""

# ── A2. Missing values ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("A2. MISSING VALUES")
print("=" * 70)

# TotalCharges is stored as string; spaces represent missing entries
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

print("\nMissing value count BEFORE cleaning:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Strategy: drop the 11 rows where TotalCharges is NaN (< 0.2 % of data)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print("\nMissing value count AFTER cleaning:")
missing_after = df.isnull().sum().sum()
print(f"  Total missing: {missing_after}")

"""
EXPLANATION (A2):
  TotalCharges was read as a string column.  11 rows had a blank space (' ')
  instead of a number.  Converting to numeric turns them into NaN.
  Because 11 rows is less than 0.2 % of the dataset, we simply drop them –
  this avoids introducing bias from mean/mode imputation.

HOW TO EXPLAIN IN PRESENTATION:
  "TotalCharges had 11 blank entries because they were stored as spaces, not
   numbers.  We converted the column to numeric, which turned those blanks
   into NaN, then dropped those 11 rows.  Dropping is safe because it's less
   than 0.2 % of our data."
"""

# ── A3. Encoding categorical variables ────────────────────────────────────
print("\n" + "=" * 70)
print("A3. ENCODING CATEGORICAL VARIABLES")
print("=" * 70)

# Drop customerID – it is an identifier, not a feature
df.drop('customerID', axis=1, inplace=True)

# Binary columns (Yes/No, Male/Female) → Label Encoding (0/1)
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService',
               'PaperlessBilling', 'Churn']
le = LabelEncoder()
for col in binary_cols:
    df[col] = le.fit_transform(df[col])

# Multi-class categoricals → One-Hot Encoding
multi_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity',
              'OnlineBackup', 'DeviceProtection', 'TechSupport',
              'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod']
df = pd.get_dummies(df, columns=multi_cols, drop_first=True)

print(f"\nShape after encoding: {df.shape}")
print("\nSample of encoded data (first 5 rows, first 10 cols):")
print(df.iloc[:5, :10].to_string())

"""
EXPLANATION (A3):
  Binary columns (only two values like Yes/No) are Label-Encoded to 0 and 1.
  Multi-class columns (e.g., Contract has three values) are One-Hot Encoded
  so the model does not assume an artificial order between categories.
  We drop the first dummy column to avoid multicollinearity (dummy variable trap).

HOW TO EXPLAIN IN PRESENTATION:
  "We used Label Encoding for Yes/No columns – that just changes Yes to 1
   and No to 0.  For columns with more than two options, like Contract type,
   we used One-Hot Encoding so the model doesn't assume Monthly is 'greater
   than' Month-to-month."
"""

# ── A4. Scaling numerical features ────────────────────────────────────────
print("\n" + "=" * 70)
print("A4. FEATURE SCALING")
print("=" * 70)

# Separate features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Only scale the three original numeric columns
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

print("Numerical features after StandardScaler (first 5 rows):")
print(X[num_cols].head().to_string())
print("\nMean after scaling (should be ~0):", X[num_cols].mean().round(4).to_dict())
print("Std after scaling  (should be ~1):", X[num_cols].std().round(4).to_dict())

"""
EXPLANATION (A4):
  Logistic Regression and k-NN are sensitive to feature scale.  If tenure
  ranges from 0–72 and MonthlyCharges from 18–118, the larger feature
  dominates distance calculations and gradient updates.
  StandardScaler subtracts the mean and divides by std, giving each
  numeric feature a mean of 0 and std of 1.

HOW TO EXPLAIN IN PRESENTATION:
  "Scaling is important because models like k-NN measure distances between
   points.  If one feature has large numbers like 1000 and another has
   small numbers like 0.5, the big feature unfairly dominates.
   We used StandardScaler to give all numeric features the same scale."
"""

# ── A5. Train-test split ──────────────────────────────────────────────────
print("\n" + "=" * 70)
print("A5. TRAIN-TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print(f"Training set : {X_train.shape[0]} samples")
print(f"Testing set  : {X_test.shape[0]} samples")
print(f"Churn ratio  – Train: {y_train.mean():.3f}  | Test: {y_test.mean():.3f}")

"""
EXPLANATION (A5):
  We use an 80/20 split: 80 % for training, 20 % for testing.
  stratify=y ensures both sets have the same proportion of churners (~26 %).
  80/20 is the standard choice for datasets of this size (≈7,000 rows).

HOW TO EXPLAIN IN PRESENTATION:
  "We split 80 % for training and 20 % for testing.  We also stratified
   the split so both sets have the same churn rate, which prevents one set
   from accidentally having all the churners."
"""


# =============================================================================
# PART B – EXPLORATORY DATA ANALYSIS
# =============================================================================

# ── B6. Scatter plots ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("B6. SCATTER PLOTS")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Use the un-scaled version for interpretability in EDA
df_plot = df.copy()

axes[0].scatter(
    df_plot.loc[df_plot['Churn'] == 0, 'tenure'],
    df_plot.loc[df_plot['Churn'] == 0, 'MonthlyCharges'],
    alpha=0.3, label='Not Churned', color='steelblue', s=20)
axes[0].scatter(
    df_plot.loc[df_plot['Churn'] == 1, 'tenure'],
    df_plot.loc[df_plot['Churn'] == 1, 'MonthlyCharges'],
    alpha=0.3, label='Churned', color='tomato', s=20)
axes[0].set_title('Tenure vs Monthly Charges by Churn')
axes[0].set_xlabel('Tenure (scaled)')
axes[0].set_ylabel('Monthly Charges (scaled)')
axes[0].legend()

axes[1].scatter(
    df_plot.loc[df_plot['Churn'] == 0, 'tenure'],
    df_plot.loc[df_plot['Churn'] == 0, 'TotalCharges'],
    alpha=0.3, label='Not Churned', color='steelblue', s=20)
axes[1].scatter(
    df_plot.loc[df_plot['Churn'] == 1, 'tenure'],
    df_plot.loc[df_plot['Churn'] == 1, 'TotalCharges'],
    alpha=0.3, label='Churned', color='tomato', s=20)
axes[1].set_title('Tenure vs Total Charges by Churn')
axes[1].set_xlabel('Tenure (scaled)')
axes[1].set_ylabel('Total Charges (scaled)')
axes[1].legend()

plt.tight_layout()
plt.savefig('Q1_B6_scatter_plots.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q1_B6_scatter_plots.png")

"""
INTERPRETATION:
  Plot 1 – Churned customers (red) cluster in the low-tenure, high-monthly-charge area.
  Long-tenure customers rarely churn regardless of monthly charges.
  Plot 2 – Churned customers also have low total charges, confirming they leave early.

HOW TO EXPLAIN IN PRESENTATION:
  "These scatter plots show that customers who churn tend to have short tenure
   and relatively high monthly charges.  Long-term customers almost never
   churn.  This means tenure and monthly charges are likely strong predictors."
"""

# ── B7. Correlation matrix ────────────────────────────────────────────────
print("\n" + "=" * 70)
print("B7. CORRELATION MATRIX")
print("=" * 70)

# Keep only numeric columns for correlation
numeric_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Churn']]
corr_matrix = numeric_df.corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, square=True)
plt.title('Correlation Matrix – Key Numeric Features')
plt.tight_layout()
plt.savefig('Q1_B7_correlation_matrix.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q1_B7_correlation_matrix.png")
print("\nCorrelation with Churn:")
print(corr_matrix['Churn'].sort_values(ascending=False).to_string())

"""
INTERPRETATION:
  1. Tenure vs Churn: strong negative correlation (~-0.35) – long-tenure
     customers rarely churn.
  2. MonthlyCharges vs TotalCharges: strong positive correlation (~0.65) –
     customers with high monthly charges accumulate high totals.
  3. MonthlyCharges vs Churn: positive correlation (~0.19) – higher charges
     slightly associated with more churn.

HOW TO EXPLAIN IN PRESENTATION:
  "The correlation matrix shows that tenure has the strongest (negative)
   relationship with churn – the longer a customer stays, the less likely
   they are to leave.  Monthly charges show a positive link with churn,
   meaning expensive plans are slightly more at risk."
"""

# ── B8. Boxplots ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("B8. BOXPLOTS ACROSS CHURN CLASSES")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, col, title in zip(axes,
                           ['tenure', 'MonthlyCharges', 'TotalCharges'],
                           ['Tenure', 'Monthly Charges', 'Total Charges']):
    df_plot.boxplot(column=col, by='Churn', ax=ax)
    ax.set_title(f'{title} by Churn Class')
    ax.set_xlabel('Churn (0=No, 1=Yes)')
    ax.set_ylabel(f'{title} (scaled)')

plt.suptitle('')  # remove auto suptitle
plt.tight_layout()
plt.savefig('Q1_B8_boxplots.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q1_B8_boxplots.png")

"""
INTERPRETATION:
  Tenure boxplot: Churn=1 box is much lower – churners have short tenure.
  Monthly Charges boxplot: Churn=1 box is higher – churners pay more per month.
  Total Charges boxplot: Churn=1 box is lower – churners leave before accumulating high totals.

HOW TO EXPLAIN IN PRESENTATION:
  "The boxplots confirm our scatter plot findings.  Customers who churn
   have much lower tenure and higher monthly charges than those who stay.
   These three features separate the two groups well."
"""

# ── B9. Three important features ──────────────────────────────────────────
print("\n" + "=" * 70)
print("B9. THREE IMPORTANT FEATURES")
print("=" * 70)
print("""
Based on correlation analysis and boxplots:

1. TENURE
   Evidence: Strongest negative correlation with Churn (-0.35).
   Boxplot shows clear separation. Long-tenure = loyal customer.

2. MONTHLY CHARGES
   Evidence: Positive correlation with Churn (+0.19).
   Churned customers' median monthly charge is higher.

3. CONTRACT TYPE (encoded as dummy columns)
   Evidence: Month-to-month customers have far higher churn rates than
   one-year or two-year contract holders. Short commitments = easy to leave.
""")

# ── B10. Key insights ─────────────────────────────────────────────────────
print("=" * 70)
print("B10. KEY INSIGHTS SUMMARY")
print("=" * 70)
print("""
Key Insights:
  • Short tenure + month-to-month contract + high monthly charges = highest churn risk.
  • Class imbalance: ~26 % churned vs 74 % retained. Models may bias toward majority.
  • Most churn happens in the first 12 months – early retention is critical.
  • These patterns suggest Logistic Regression may struggle with the minority class
    but Decision Trees and ensemble methods may handle it better.
""")


# =============================================================================
# PART C – MODEL TRAINING
# =============================================================================

print("\n" + "=" * 70)
print("PART C – MODEL TRAINING")
print("=" * 70)

models_info = {}  # store {name: {'model', 'time', 'pred'}}

# ── C11. Logistic Regression ──────────────────────────────────────────────
t0 = time.time()
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_time = time.time() - t0
lr_pred = lr.predict(X_test)
lr_prob = lr.predict_proba(X_test)[:, 1]

models_info['Logistic Regression'] = {'model': lr, 'time': lr_time,
                                       'pred': lr_pred, 'prob': lr_prob}
print(f"\nC11. Logistic Regression trained in {lr_time:.4f} s")

# ── C12. k-NN with k=3 and k=9 ───────────────────────────────────────────
for k in [3, 9]:
    t0 = time.time()
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    knn_time = time.time() - t0
    knn_pred = knn.predict(X_test)
    knn_prob = knn.predict_proba(X_test)[:, 1]

    name = f'k-NN (k={k})'
    models_info[name] = {'model': knn, 'time': knn_time,
                          'pred': knn_pred, 'prob': knn_prob}
    print(f"C12. {name} trained in {knn_time:.4f} s")

# ── C13. Decision Tree with depth control ─────────────────────────────────
t0 = time.time()
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
dt_time = time.time() - t0
dt_pred = dt.predict(X_test)
dt_prob = dt.predict_proba(X_test)[:, 1]

models_info['Decision Tree'] = {'model': dt, 'time': dt_time,
                                 'pred': dt_pred, 'prob': dt_prob}
print(f"C13. Decision Tree (depth=5) trained in {dt_time:.4f} s")

# ── C14. Training times comparison ───────────────────────────────────────
print("\nC14. Training Times:")
print(f"  {'Model':<25} {'Train Time (s)':>15}")
print("  " + "-" * 42)
for name, info in models_info.items():
    print(f"  {name:<25} {info['time']:>15.4f}")

"""
EXPLANATION (C14):
  Logistic Regression is fastest – it just solves an optimization equation.
  k-NN stores all training data and is slower at prediction time.
  Decision Tree splits data at each node, which takes some computation.

HOW TO EXPLAIN IN PRESENTATION:
  "Logistic Regression trains fastest because it just fits a straight line.
   k-NN doesn't actually 'train' – it memorizes all data and calculates
   distances at prediction time. Decision Tree builds a series of if-else
   rules based on the data."
"""

# ── C15. Prediction comparison table ─────────────────────────────────────
print("\nC15. Prediction Comparison Table (first 20 test samples):")
comparison_df = pd.DataFrame({
    'Actual': y_test.values[:20],
    'LR_Pred': lr_pred[:20],
    'kNN3_Pred': models_info['k-NN (k=3)']['pred'][:20],
    'kNN9_Pred': models_info['k-NN (k=9)']['pred'][:20],
    'DT_Pred': dt_pred[:20],
})
print(comparison_df.to_string(index=False))

# ── C16. Prediction differences ───────────────────────────────────────────
print("\nC16. Prediction Differences:")
lr_p = lr_pred
knn3_p = models_info['k-NN (k=3)']['pred']
knn9_p = models_info['k-NN (k=9)']['pred']
dt_p = dt_pred
print(f"  LR vs DT disagree on    : {(lr_p != dt_p).sum()} samples")
print(f"  kNN3 vs kNN9 disagree on: {(knn3_p != knn9_p).sum()} samples")
print(f"  LR vs kNN3 disagree on  : {(lr_p != knn3_p).sum()} samples")
print("""
  Observation: k-NN with k=3 is more 'nervous' – it changes its mind based on
  just 3 nearest neighbours, so it predicts more churners but may overfit.
  k-NN with k=9 is smoother and makes fewer churn predictions.
  Logistic Regression draws a linear decision boundary, so it may miss
  complex churn patterns that Decision Tree captures with its if-else rules.
""")


# =============================================================================
# PART D – ENSEMBLE LEARNING
# =============================================================================

print("=" * 70)
print("PART D – ENSEMBLE LEARNING")
print("=" * 70)

base_estimators = [
    ('lr', LogisticRegression(max_iter=1000, random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=9)),
    ('dt', DecisionTreeClassifier(max_depth=5, random_state=42))
]

# ── D17. Hard Voting ──────────────────────────────────────────────────────
t0 = time.time()
hard_vc = VotingClassifier(estimators=base_estimators, voting='hard')
hard_vc.fit(X_train, y_train)
hard_time = time.time() - t0
hard_pred = hard_vc.predict(X_test)   # hard VC supports proba when all do

# Hard voting doesn't support predict_proba; use predictions cast as float for ROC
hard_prob_approx = hard_pred.astype(float)
models_info['Hard Voting'] = {'model': hard_vc, 'time': hard_time,
                               'pred': hard_pred, 'prob': hard_prob_approx}
print(f"D17. Hard Voting trained in {hard_time:.4f} s")

# ── D18. Soft Voting ──────────────────────────────────────────────────────
t0 = time.time()
soft_vc = VotingClassifier(estimators=base_estimators, voting='soft')
soft_vc.fit(X_train, y_train)
soft_time = time.time() - t0
soft_pred = soft_vc.predict(X_test)
soft_prob = soft_vc.predict_proba(X_test)[:, 1]

models_info['Soft Voting'] = {'model': soft_vc, 'time': soft_time,
                               'pred': soft_pred, 'prob': soft_prob}
print(f"D18. Soft Voting trained in {soft_time:.4f} s")

"""
EXPLANATION (D17/D18):
  Hard voting: each model casts a vote (0 or 1); the majority wins.
  Soft voting: each model provides a probability; the average probability decides.
  Soft voting is usually more accurate because it uses richer information.

HOW TO EXPLAIN IN PRESENTATION:
  "Hard voting is like a show of hands – whichever side gets more votes wins.
   Soft voting is like asking each expert how confident they are and averaging
   those confidence scores.  Soft voting usually performs slightly better
   because it uses the full probability, not just the final decision."
"""

# ── D19. Stacking ─────────────────────────────────────────────────────────
t0 = time.time()
stacking = StackingClassifier(
    estimators=base_estimators,
    final_estimator=MetaLR(max_iter=1000, random_state=42),
    cv=5
)
stacking.fit(X_train, y_train)
stack_time = time.time() - t0
stack_pred = stacking.predict(X_test)
stack_prob = stacking.predict_proba(X_test)[:, 1]

models_info['Stacking'] = {'model': stacking, 'time': stack_time,
                            'pred': stack_pred, 'prob': stack_prob}
print(f"D19. Stacking trained in {stack_time:.4f} s")

"""
EXPLANATION (D19):
  Stacking trains LR, k-NN, and DT as base models.  Their predictions on
  5-fold cross-validation folds become new features for a meta-classifier
  (Logistic Regression).  The meta-learner learns how to best combine the
  base model predictions.

HOW TO EXPLAIN IN PRESENTATION:
  "Stacking is like having three experts give their opinions, and then a
   fourth expert – the meta-classifier – decides whose opinion to trust most.
   It often outperforms individual models because it learns the strengths and
   weaknesses of each base model."
"""

# ── D20. Compare ensembles vs base models ────────────────────────────────
print("\nD20. Ensemble vs Base Model Accuracy:")
for name, info in models_info.items():
    acc = accuracy_score(y_test, info['pred'])
    print(f"  {name:<25} Accuracy = {acc:.4f}")


# =============================================================================
# PART E – EVALUATION AND ERROR ANALYSIS
# =============================================================================

print("\n" + "=" * 70)
print("PART E – EVALUATION AND ERROR ANALYSIS")
print("=" * 70)

# ── E21. Metrics table ────────────────────────────────────────────────────
print("\nE21. Classification Metrics for All Models:\n")
header = f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}"
print(header)
print("-" * len(header))

metrics_rows = []
for name, info in models_info.items():
    acc  = accuracy_score(y_test, info['pred'])
    prec = precision_score(y_test, info['pred'], zero_division=0)
    rec  = recall_score(y_test, info['pred'], zero_division=0)
    f1   = f1_score(y_test, info['pred'], zero_division=0)
    print(f"  {name:<25} {acc:>10.4f} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f}")
    metrics_rows.append({'Model': name, 'Accuracy': acc, 'Precision': prec,
                         'Recall': rec, 'F1': f1})

# ── E22a. Confusion Matrices ──────────────────────────────────────────────
print("\nE22. Confusion Matrices + ROC Curves")

model_names = list(models_info.keys())
n = len(model_names)
fig, axes = plt.subplots(2, 4, figsize=(18, 9))

for i, (name, info) in enumerate(models_info.items()):
    if i < 4:
        ax = axes[0, i]
    else:
        ax = axes[1, i - 4]
    cm = confusion_matrix(y_test, info['pred'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Churn', 'Churn'])
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(name, fontsize=9)

# hide extra subplot
for j in range(len(model_names), 8):
    row, col = divmod(j, 4)
    axes[row, col].set_visible(False)

plt.suptitle('Confusion Matrices – All Models', fontsize=13)
plt.tight_layout()
plt.savefig('Q1_E22_confusion_matrices.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q1_E22_confusion_matrices.png")

# ── E22b. ROC Curves ──────────────────────────────────────────────────────
plt.figure(figsize=(9, 6))
for name, info in models_info.items():
    fpr, tpr, _ = roc_curve(y_test, info['prob'])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC=0.500)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves – All Models')
plt.legend(loc='lower right', fontsize=8)
plt.tight_layout()
plt.savefig('Q1_E22_ROC_curves.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q1_E22_ROC_curves.png")

"""
INTERPRETATION (E22):
  Confusion matrix: The diagonal values are correct predictions.
  Off-diagonal upper-right = False Positives (predicted churn but stayed).
  Off-diagonal lower-left  = False Negatives (predicted stay but left – costly!).
  ROC curve: A curve closer to the top-left corner = better model.
  AUC near 1.0 = excellent; near 0.5 = no better than random.

HOW TO EXPLAIN IN PRESENTATION:
  "The confusion matrix shows how many predictions were right and wrong.
   False Negatives are the most costly – those are customers who churned
   but we predicted they would stay, so we missed the chance to retain them.
   The ROC curve shows how well each model separates churners from non-churners.
   A higher AUC score means a better model."
"""

# ── E23. Error pattern ────────────────────────────────────────────────────
print("\nE23. Error Pattern Analysis:")
print("""
Pattern: All models under-predict churn (False Negatives > False Positives).

Reason: The dataset is imbalanced – only ~26 % of customers churned.
Models trained on imbalanced data learn to predict the majority class
(No Churn) more often because it reduces overall error.

Impact: We miss customers who are about to leave, which is exactly the
business problem we are trying to solve.

Possible fix (not required by exam): Use class_weight='balanced' or
oversample the minority class with SMOTE.
""")

print("\n=== QUESTION 1 COMPLETE ===")
