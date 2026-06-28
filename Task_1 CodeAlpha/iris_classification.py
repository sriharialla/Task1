# ── Standard library ─────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')
# ── Third-party ───────────────────────────────────────────────────────────────
import pandas as pd
import numpy  as np
import matplotlib
matplotlib.use('Agg')                          # non-interactive backend
import matplotlib.pyplot     as plt
import matplotlib.gridspec   as gridspec
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.ensemble        import RandomForestClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.metrics         import (accuracy_score, classification_report,
                                     confusion_matrix)

# ─────────────────────────────────────────────────────────────────────────────
# 1 · LOAD & EXPLORE DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_data(excel_path: str = "iris_data.xlsx",
              csv_fallback: str = "Iris.csv") -> pd.DataFrame:
    """Load Iris dataset from Excel (.xlsx) or CSV fallback."""
    try:
        df = pd.read_excel(excel_path)
        print(f"[✓] Loaded from Excel: {excel_path}")
    except FileNotFoundError:
        df = pd.read_csv(csv_fallback)
        print(f"[✓] Loaded from CSV fallback: {csv_fallback}")

    if 'Id' in df.columns:
        df.drop(columns=['Id'], inplace=True)
    return df
df = load_data()

print("\n" + "=" * 60)
print("  DATASET OVERVIEW")
print("=" * 60)
print(f"  Shape       : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Features    : {list(df.columns[:-1])}")
print(f"  Target      : Species → {df['Species'].unique().tolist()}")
print(f"\n  Class distribution:")
print(df['Species'].value_counts().to_string(header=False))
print(f"\n  Descriptive statistics:")
print(df.describe().round(2).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 2 · DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

FEATURES = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
TARGET   = 'Species'

X = df[FEATURES]
y = df[TARGET]

# Encode string labels → integers (0, 1, 2)
le      = LabelEncoder()
y_enc   = le.fit_transform(y)
classes = le.classes_                 # ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']

# 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc,
    test_size   = 0.20,
    random_state= 42,
    stratify    = y_enc             # ensures equal class proportions in both sets
)

# Feature scaling (zero mean, unit variance) — fit on train, apply to all
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
X_full_sc  = scaler.transform(X)    # scaled full dataset for cross-validation


# ─────────────────────────────────────────────────────────────────────────────
# 3 · MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

MODELS = {
    'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM'                : SVC(kernel='rbf', probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
    'KNN'                : KNeighborsClassifier(n_neighbors=5),
}

results = {}

print("\n" + "=" * 60)
print("  MODEL RESULTS")
print("=" * 60)
print(f"  {'Model':<24}  {'Test Acc':>9}  {'CV (5-fold)':>14}")
print("  " + "-" * 52)

for name, model in MODELS.items():
    # Train
    model.fit(X_train_sc, y_train)

    # Predict on held-out test set
    preds    = model.predict(X_test_sc)
    test_acc = accuracy_score(y_test, preds)

    # 5-fold cross-validation on full scaled dataset
    cv_scores = cross_val_score(model, X_full_sc, y_enc, cv=5, scoring='accuracy')

    results[name] = {
        'model'   : model,
        'preds'   : preds,
        'test_acc': test_acc,
        'cv_mean' : cv_scores.mean(),
        'cv_std'  : cv_scores.std(),
    }

    print(f"  {name:<24}  {test_acc:>9.4f}  "
          f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── Best model detailed report ────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['test_acc'])
best      = results[best_name]

print(f"\n{'=' * 60}")
print(f"  BEST MODEL : {best_name}  (test accuracy = {best['test_acc']:.4f})")
print("=" * 60)
print(classification_report(y_test, best['preds'], target_names=classes))

# ── Feature importances (Random Forest) ───────────────────────────────────────
rf_importances = pd.Series(
    results['Random Forest']['model'].feature_importances_,
    index=FEATURES
).sort_values(ascending=False)

print("  Feature Importances (Random Forest):")
for feat, imp in rf_importances.items():
    bar = '█' * int(imp * 40)
    print(f"    {feat:<18} {imp:.4f}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# 4 · VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    'Iris-setosa'    : '#4CAF50',
    'Iris-versicolor': '#2196F3',
    'Iris-virginica' : '#FF5722',
}
BG, AX_BG = '#0F1117', '#1E2130'


def style_dark_axes(ax: plt.Axes) -> None:
    """Apply consistent dark-theme styling to a matplotlib Axes object."""
    ax.set_facecolor(AX_BG)
    ax.tick_params(colors='#CCCCCC')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444444')


# ──────────────────────────────────────────────
# Figure 1 · EDA Scatter Plots (2 × 2 grid)
# ──────────────────────────────────────────────
FEATURE_PAIRS = [
    ('SepalLengthCm', 'SepalWidthCm'),
    ('PetalLengthCm', 'PetalWidthCm'),
    ('SepalLengthCm', 'PetalLengthCm'),
    ('SepalWidthCm',  'PetalWidthCm'),
]

fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
fig1.patch.set_facecolor(BG)

for ax, (fx, fy) in zip(axes.flat, FEATURE_PAIRS):
    style_dark_axes(ax)
    for species, color in PALETTE.items():
        subset = df[df['Species'] == species]
        ax.scatter(subset[fx], subset[fy],
                   label      = species.replace('Iris-', ''),
                   color      = color,
                   alpha      = 0.7,
                   edgecolors = 'white',
                   linewidths = 0.3,
                   s          = 60)
    ax.set_xlabel(fx, color='#CCCCCC', fontsize=9)
    ax.set_ylabel(fy, color='#CCCCCC', fontsize=9)
    ax.legend(fontsize=8, facecolor=AX_BG, labelcolor='white', framealpha=0.6)

fig1.suptitle('Iris Dataset – Feature Scatter Plots',
              color='white', fontsize=15, fontweight='bold')
fig1.tight_layout()
fig1.savefig('eda_scatter.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig1)
print("\n[✓] Saved: eda_scatter.png")


# ──────────────────────────────────────────────
# Figure 2 · Box Plots (1 × 4 grid)
# ──────────────────────────────────────────────
fig2, axes2 = plt.subplots(1, 4, figsize=(16, 5))
fig2.patch.set_facecolor(BG)
species_colors = [PALETTE[c] for c in classes]

for ax, feature in zip(axes2, FEATURES):
    style_dark_axes(ax)
    data_groups = [df[df['Species'] == sp][feature].values for sp in classes]
    bp = ax.boxplot(data_groups, patch_artist=True, widths=0.5)

    for patch, color in zip(bp['boxes'], species_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    for element in ['whiskers', 'caps', 'medians', 'fliers']:
        for item in bp[element]:
            item.set_color('#CCCCCC')

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['Setosa', 'Versicolor', 'Virginica'],
                       rotation=20, fontsize=8, color='#CCCCCC')
    ax.set_title(feature, color='white', fontsize=9)

fig2.suptitle('Feature Distributions by Species',
              color='white', fontsize=14, fontweight='bold')
fig2.tight_layout()
fig2.savefig('eda_boxplot.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig2)
print("[✓] Saved: eda_boxplot.png")


# ──────────────────────────────────────────────
# Figure 3 · Model Performance Dashboard (2 × 3)
# ──────────────────────────────────────────────
fig3 = plt.figure(figsize=(18, 12))
fig3.patch.set_facecolor(BG)
gs = gridspec.GridSpec(2, 3, figure=fig3, hspace=0.42, wspace=0.38)

MODEL_NAMES  = list(results.keys())
TEST_ACCS    = [results[n]['test_acc'] for n in MODEL_NAMES]
CV_MEANS     = [results[n]['cv_mean']  for n in MODEL_NAMES]
CV_STDS      = [results[n]['cv_std']   for n in MODEL_NAMES]
SHORT_LABELS = ['RF', 'SVM', 'LR', 'KNN']
BAR_COLORS   = ['#4CAF50', '#2196F3', '#FF9800', '#E91E63']

# ── 3a : Test Accuracy Bar Chart ─────────────────────────────────────────────
ax3a = fig3.add_subplot(gs[0, 0])
style_dark_axes(ax3a)
bars = ax3a.bar(range(4), TEST_ACCS, color=BAR_COLORS,
                edgecolor='white', linewidth=0.5)
ax3a.set_xticks(range(4))
ax3a.set_xticklabels(SHORT_LABELS, color='#CCCCCC')
ax3a.set_ylim(0.88, 1.02)
ax3a.set_ylabel('Test Accuracy', color='#CCCCCC')
ax3a.set_title('Model Comparison – Test Accuracy', color='white', fontweight='bold')
for bar, val in zip(bars, TEST_ACCS):
    ax3a.text(bar.get_x() + bar.get_width() / 2, val + 0.003,
              f'{val:.3f}', ha='center', color='white', fontsize=9, fontweight='bold')

# ── 3b : 5-Fold Cross-Validation ─────────────────────────────────────────────
ax3b = fig3.add_subplot(gs[0, 1])
style_dark_axes(ax3b)
ax3b.bar(range(4), CV_MEANS, yerr=CV_STDS,
         color=BAR_COLORS, edgecolor='white', linewidth=0.5,
         capsize=5, error_kw=dict(ecolor='white', lw=1.5))
ax3b.set_xticks(range(4))
ax3b.set_xticklabels(SHORT_LABELS, color='#CCCCCC')
ax3b.set_ylim(0.88, 1.04)
ax3b.set_ylabel('CV Accuracy (5-fold)', color='#CCCCCC')
ax3b.set_title('5-Fold Cross-Validation Accuracy', color='white', fontweight='bold')

# ── 3c : Feature Importance (RF) ─────────────────────────────────────────────
ax3c = fig3.add_subplot(gs[0, 2])
style_dark_axes(ax3c)
sorted_imp = rf_importances.sort_values(ascending=True)
ax3c.barh(sorted_imp.index, sorted_imp.values,
          color=['#FF5722', '#FF9800', '#2196F3', '#4CAF50'],
          edgecolor='white', linewidth=0.5)
ax3c.set_title('Feature Importances (RF)', color='white', fontweight='bold')
for i, (feat, val) in enumerate(sorted_imp.items()):
    ax3c.text(val + 0.005, i, f'{val:.3f}', va='center', color='white', fontsize=9)

# ── 3d/e/f : Confusion Matrices (top 3 models) ───────────────────────────────
top3_models    = sorted(results, key=lambda k: results[k]['test_acc'], reverse=True)[:3]
cm_tick_labels = ['Set.', 'Vers.', 'Virg.']

for idx, model_name in enumerate(top3_models):
    ax = fig3.add_subplot(gs[1, idx])
    style_dark_axes(ax)

    cm = confusion_matrix(y_test, results[model_name]['preds'])
    ax.imshow(cm, cmap='YlOrRd', aspect='auto')

    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(cm_tick_labels, color='#CCCCCC', fontsize=8)
    ax.set_yticklabels(cm_tick_labels, color='#CCCCCC', fontsize=8)

    for i in range(3):
        for j in range(3):
            val = cm[i, j]
            text_color = 'black' if val > cm.max() * 0.5 else 'white'
            ax.text(j, i, str(val), ha='center', va='center',
                    color=text_color, fontsize=13, fontweight='bold')

    ax.set_title(
        f'Confusion – {model_name}\nAcc: {results[model_name]["test_acc"]:.3f}',
        color='white', fontsize=9, fontweight='bold'
    )
    ax.set_xlabel('Predicted', color='#CCCCCC', fontsize=8)
    ax.set_ylabel('Actual',    color='#CCCCCC', fontsize=8)

fig3.suptitle('Iris Classification – Model Performance Dashboard',
              color='white', fontsize=15, fontweight='bold')
fig3.savefig('model_dashboard.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig3)
print("[✓] Saved: model_dashboard.png")

print("\n" + "=" * 60)
print("  DONE — 3 charts generated successfully.")
print("=" * 60)
