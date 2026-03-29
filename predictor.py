# ============================================================
#  Student Score Predictor
#  Dataset : Students Performance in Exams (Kaggle)
#  Model   : Linear Regression (Scikit-learn)
#  Author  : Sonika Deshwal
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')          # remove this line if running in Jupyter
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ── STEP 1 : LOAD DATA ───────────────────────────────────────────
print("=" * 50)
print("  STUDENT SCORE PREDICTOR")
print("=" * 50)

df = pd.read_csv("students.csv")
print(f"\n[1] Dataset loaded  →  {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# ── STEP 2 : DATA CLEANING ───────────────────────────────────────
print(f"\n[2] Missing values :\n{df.isnull().sum()}")
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
print(f"    After cleaning  →  {df.shape[0]} rows remaining")

# ── STEP 3 : FEATURE ENGINEERING ────────────────────────────────
le = LabelEncoder()
df['gender_enc']   = le.fit_transform(df['gender'])               # male=1, female=0
df['lunch_enc']    = le.fit_transform(df['lunch'])                # standard=1
df['testprep_enc'] = le.fit_transform(df['test_preparation_course'])  # completed=0, none=1

print("\n[3] Encoded categorical features")

# ── STEP 4 : TRAIN / TEST SPLIT ──────────────────────────────────
features = ['reading_score', 'writing_score', 'lunch_enc', 'testprep_enc', 'gender_enc']
X = df[features]
y = df['math_score']          # target → predict math score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n[4] Train size : {len(X_train)}  |  Test size : {len(X_test)}")

# ── STEP 5 : TRAIN MODEL ─────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\n[5] Model trained ✓")

# ── STEP 6 : EVALUATION ──────────────────────────────────────────
r2   = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n[6] Model Evaluation")
print(f"    R2 Score  : {r2:.4f}")
print(f"    RMSE      : {rmse:.2f}")
print(f"    Accuracy  : {r2 * 100:.2f}%  (explained variance)")

# ── STEP 7 : PREDICT A SINGLE STUDENT ───────────────────────────
sample = pd.DataFrame([{
    'reading_score': 78,
    'writing_score': 72,
    'lunch_enc':     1,    # standard lunch
    'testprep_enc':  0,    # completed test prep
    'gender_enc':    1     # male
}])
predicted = model.predict(sample)[0]
print(f"\n[7] Sample Prediction")
print(f"    Reading=78, Writing=72, Standard lunch, Test prep done")
print(f"    Predicted Math Score → {predicted:.1f}")

# ── STEP 8 : VISUALIZE ───────────────────────────────────────────
ACCENT='#7c3aed'; PINK='#ec4899'; CYAN='#06b6d4'; GREEN='#10b981'
TEXT='#e2e8f0';   CARD='#1e1b2e'

fig = plt.figure(figsize=(16, 10), facecolor='#0f0f1a')
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

def style_ax(ax, title):
    ax.set_facecolor(CARD)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=10)
    ax.tick_params(colors=TEXT, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor('#3d3a52')

# Plot 1 — Actual vs Predicted
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test, y_pred, alpha=0.75, color=ACCENT, edgecolors=PINK, linewidths=0.5, s=60)
ax1.plot([20, 100], [20, 100], 'w--', linewidth=1.5, label='Perfect fit')
ax1.set_xlabel('Actual Score', color=TEXT, fontsize=9)
ax1.set_ylabel('Predicted Score', color=TEXT, fontsize=9)
ax1.legend(fontsize=8, labelcolor=TEXT, facecolor=CARD)
style_ax(ax1, 'Actual vs Predicted')

# Plot 2 — Residuals
ax2 = fig.add_subplot(gs[0, 1])
residuals = y_test - y_pred
ax2.scatter(y_pred, residuals, alpha=0.7, color=CYAN, edgecolors='white', linewidths=0.3, s=50)
ax2.axhline(0, color=PINK, linewidth=1.5, linestyle='--')
ax2.set_xlabel('Predicted', color=TEXT, fontsize=9)
ax2.set_ylabel('Residual', color=TEXT, fontsize=9)
style_ax(ax2, 'Residual Plot')

# Plot 3 — Score Distributions
ax3 = fig.add_subplot(gs[0, 2])
for col, c, lbl in zip(['math_score','reading_score','writing_score'],
                        [ACCENT, CYAN, GREEN], ['Math','Reading','Writing']):
    ax3.hist(df[col], bins=20, alpha=0.55, color=c, label=lbl, edgecolor='none')
ax3.set_xlabel('Score', color=TEXT, fontsize=9)
ax3.set_ylabel('Count', color=TEXT, fontsize=9)
ax3.legend(fontsize=8, labelcolor=TEXT, facecolor=CARD)
style_ax(ax3, 'Score Distributions')

# Plot 4 — Feature Importance (coefficients)
ax4 = fig.add_subplot(gs[1, 0])
coefs = pd.Series(model.coef_, index=['Reading','Writing','Lunch','TestPrep','Gender']).sort_values()
bar_colors = [GREEN if v > 0 else PINK for v in coefs]
coefs.plot(kind='barh', ax=ax4, color=bar_colors)
ax4.set_xlabel('Coefficient', color=TEXT, fontsize=9)
style_ax(ax4, 'Feature Importance')

# Plot 5 — Avg score by Test Preparation
ax5 = fig.add_subplot(gs[1, 1])
prep_avg = df.groupby('test_preparation_course')[['math_score','reading_score','writing_score']].mean()
prep_avg.T.plot(kind='bar', ax=ax5, color=[ACCENT, CYAN], edgecolor='none', width=0.6)
ax5.set_xticklabels(['Math','Reading','Writing'], rotation=0, color=TEXT)
ax5.set_ylabel('Avg Score', color=TEXT, fontsize=9)
ax5.legend(fontsize=8, labelcolor=TEXT, facecolor=CARD, title='Test Prep', title_fontsize=8)
style_ax(ax5, 'Scores by Test Prep')

# Plot 6 — Metrics Card
ax6 = fig.add_subplot(gs[1, 2])
ax6.set_facecolor(CARD); ax6.axis('off')
rows = [
    ("Model",          "Linear Regression"),
    ("R2 Score",       f"{r2:.4f}"),
    ("RMSE",           f"{rmse:.2f}"),
    ("Train Samples",  str(len(X_train))),
    ("Test Samples",   str(len(X_test))),
    ("Features",       "5"),
]
yp = 0.88
for lbl, val in rows:
    ax6.text(0.05, yp, lbl + ":", color='#94a3b8', fontsize=10, transform=ax6.transAxes)
    ax6.text(0.55, yp, val, color=CYAN, fontsize=10, fontweight='bold', transform=ax6.transAxes)
    yp -= 0.14
ax6.set_title('Model Metrics', color=TEXT, fontsize=11, fontweight='bold', pad=10)
for sp in ax6.spines.values():
    sp.set_edgecolor('#3d3a52')

fig.suptitle('Student Score Predictor  |  ML Dashboard', color=TEXT, fontsize=16, fontweight='bold', y=0.98)
plt.savefig('result.png', dpi=150, bbox_inches='tight', facecolor='#0f0f1a')
print("\n[8] Dashboard saved → result.png")
print("\nDone!")
