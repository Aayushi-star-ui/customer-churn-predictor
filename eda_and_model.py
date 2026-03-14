import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline

plt.rcParams.update({
    'figure.facecolor': '#1a0a2e',
    'axes.facecolor':   '#16082a',
    'axes.edgecolor':   '#3d1f6e',
    'axes.labelcolor':  '#e8d5ff',
    'xtick.color':      '#b39ddb',
    'ytick.color':      '#b39ddb',
    'text.color':       '#e8d5ff',
    'grid.color':       '#2d1550',
    'grid.linestyle':   '--',
    'grid.alpha':       0.4,
    'font.family':      'monospace',
})

GOLD   = '#ffd700'
PURPLE = '#9b59b6'
PINK   = '#e91e8c'
CYAN   = '#00e5ff'
ORANGE = '#ff6b35'
PALETTE= [GOLD, PURPLE, PINK, CYAN, ORANGE]

os.makedirs('models', exist_ok=True)

df = pd.read_csv('data/churn_data.csv')
print("Shape:", df.shape)
print("Churn Rate:", df['churn'].mean()*100, "%")

# Encode
le_contract = LabelEncoder()
le_internet = LabelEncoder()
le_payment  = LabelEncoder()
le_age      = LabelEncoder()
df['contract_enc'] = le_contract.fit_transform(df['contract_type'])
df['internet_enc'] = le_internet.fit_transform(df['internet_service'])
df['payment_enc']  = le_payment.fit_transform(df['payment_method'])
df['age_enc']      = le_age.fit_transform(df['age_group'])

# EDA DASHBOARD
fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor('#1a0a2e')
gs  = gridspec.GridSpec(2, 3, hspace=0.5, wspace=0.35)

# 1 - Churn pie
ax1 = fig.add_subplot(gs[0, 0])
churn_counts = df['churn'].value_counts()
wedges, texts, autotexts = ax1.pie(
    churn_counts, labels=['Churned ❌', 'Retained ✅'],
    autopct='%1.1f%%', colors=[PINK, GOLD],
    startangle=90, pctdistance=0.75,
    wedgeprops=dict(edgecolor='#1a0a2e', linewidth=2))
for t in autotexts: t.set_color('white'); t.set_fontsize(11); t.set_fontweight('bold')
ax1.set_title('Churn Distribution', fontsize=13, color=GOLD, pad=10)

# 2 - Contract type vs churn
ax2 = fig.add_subplot(gs[0, 1])
contract_churn = df.groupby('contract_type')['churn'].mean() * 100
bars = ax2.bar(contract_churn.index, contract_churn.values,
               color=PALETTE[:3], edgecolor='#1a0a2e', alpha=0.85)
for bar, val in zip(bars, contract_churn.values):
    ax2.text(bar.get_x()+bar.get_width()/2, val+1,
             f'{val:.1f}%', ha='center', color='white', fontsize=10, fontweight='bold')
ax2.set_title('Churn Rate by Contract', fontsize=13, color=GOLD)
ax2.set_ylabel('Churn Rate (%)'); ax2.grid(True, alpha=0.3, axis='y')
ax2.tick_params(labelsize=8)

# 3 - Tenure vs Churn
ax3 = fig.add_subplot(gs[0, 2])
churned     = df[df['churn']==1]['tenure']
not_churned = df[df['churn']==0]['tenure']
ax3.hist(churned, bins=25, alpha=0.7, color=PINK, label='Churned', edgecolor='#1a0a2e')
ax3.hist(not_churned, bins=25, alpha=0.7, color=GOLD, label='Retained', edgecolor='#1a0a2e')
ax3.set_title('Tenure Distribution', fontsize=13, color=GOLD)
ax3.set_xlabel('Tenure (months)'); ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)

# 4 - Monthly charges vs churn
ax4 = fig.add_subplot(gs[1, 0])
ax4.boxplot([df[df['churn']==1]['monthly_charges'],
             df[df['churn']==0]['monthly_charges']],
            tick_labels=['Churned','Retained'],
            patch_artist=True, notch=True,
            medianprops=dict(color='white', lw=2),
            boxprops=dict(facecolor=PINK, alpha=0.7))
ax4.set_title('Monthly Charges vs Churn', fontsize=13, color=GOLD)
ax4.set_ylabel('Monthly Charges (Rs)'); ax4.grid(True, alpha=0.3)

# 5 - Complaints vs churn
ax5 = fig.add_subplot(gs[1, 1])
complaint_churn = df.groupby('num_complaints')['churn'].mean() * 100
ax5.plot(complaint_churn.index, complaint_churn.values,
         color=CYAN, lw=3, marker='o', markersize=6, markerfacecolor=GOLD)
ax5.fill_between(complaint_churn.index, complaint_churn.values, alpha=0.2, color=CYAN)
ax5.set_title('Complaints vs Churn Rate', fontsize=13, color=GOLD)
ax5.set_xlabel('Number of Complaints')
ax5.set_ylabel('Churn Rate (%)'); ax5.grid(True, alpha=0.3)

# 6 - Internet service
ax6 = fig.add_subplot(gs[1, 2])
internet_churn = df.groupby('internet_service')['churn'].mean() * 100
bars2 = ax6.barh(internet_churn.index, internet_churn.values,
                 color=PALETTE[:3], edgecolor='#1a0a2e', alpha=0.85)
for bar, val in zip(bars2, internet_churn.values):
    ax6.text(val+0.5, bar.get_y()+bar.get_height()/2,
             f'{val:.1f}%', va='center', color='white', fontsize=10, fontweight='bold')
ax6.set_title('Churn by Internet Service', fontsize=13, color=GOLD)
ax6.set_xlabel('Churn Rate (%)'); ax6.grid(True, alpha=0.3, axis='x')

fig.suptitle('📱 Telecom Customer Churn — EDA Dashboard',
             fontsize=18, color=GOLD, fontweight='bold')
plt.savefig('eda_dashboard.png', dpi=150, bbox_inches='tight', facecolor='#1a0a2e')
plt.close()
print("✅ EDA saved!")

# MODEL TRAINING
features = ['tenure','monthly_charges','total_charges','num_complaints',
            'support_calls','has_dependents','paperless_billing',
            'contract_enc','internet_enc','payment_enc','age_enc']
X = df[features]
y = df['churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'Logistic Regression': Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=1000))]),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred     = model.predict(X_test)
    y_prob     = model.predict_proba(X_test)[:,1]
    cv         = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    results[name] = {
        'model':    model,
        'accuracy': accuracy_score(y_test, y_pred),
        'auc':      roc_auc_score(y_test, y_prob),
        'cv_acc':   cv.mean(),
        'y_pred':   y_pred,
        'y_prob':   y_prob,
    }
    print(f"\n{name}")
    print(f"  Accuracy : {results[name]['accuracy']*100:.2f}%")
    print(f"  AUC-ROC  : {results[name]['auc']:.4f}")
    print(f"  CV Acc   : {results[name]['cv_acc']*100:.2f}%")

best_name = max(results, key=lambda k: results[k]['auc'])
joblib.dump(results[best_name]['model'], 'models/best_model.pkl')
joblib.dump(le_contract, 'models/le_contract.pkl')
joblib.dump(le_internet, 'models/le_internet.pkl')
joblib.dump(le_payment,  'models/le_payment.pkl')
joblib.dump(le_age,      'models/le_age.pkl')
print(f"\n✅ Best Model: {best_name}")

# PERFORMANCE CHARTS
fig2, axes = plt.subplots(1, 3, figsize=(16, 5))
fig2.patch.set_facecolor('#1a0a2e')
for ax in axes: ax.set_facecolor('#16082a')

names  = list(results.keys())
short  = ['Log Reg', 'Ran Forest', 'Grad Boost']
accs   = [results[m]['accuracy']*100 for m in names]
aucs   = [results[m]['auc'] for m in names]

b1 = axes[0].bar(short, accs, color=PALETTE[:3], edgecolor='#1a0a2e', alpha=0.85)
for bar, val in zip(b1, accs):
    axes[0].text(bar.get_x()+bar.get_width()/2, val+0.3,
                 f'{val:.1f}%', ha='center', color='white', fontsize=10, fontweight='bold')
axes[0].set_title('Accuracy Comparison', fontsize=12, color=GOLD)
axes[0].set_ylim(0, 105); axes[0].grid(True, alpha=0.3, axis='y')

b2 = axes[1].bar(short, aucs, color=PALETTE[:3], edgecolor='#1a0a2e', alpha=0.85)
for bar, val in zip(b2, aucs):
    axes[1].text(bar.get_x()+bar.get_width()/2, val+0.005,
                 f'{val:.3f}', ha='center', color='white', fontsize=10, fontweight='bold')
axes[1].set_title('AUC-ROC Score', fontsize=12, color=GOLD)
axes[1].set_ylim(0, 1.1); axes[1].grid(True, alpha=0.3, axis='y')

# ROC Curve
for name, color in zip(names, PALETTE[:3]):
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_prob'])
    axes[2].plot(fpr, tpr, color=color, lw=2, label=f"{name.split()[0]} (AUC={results[name]['auc']:.2f})")
axes[2].plot([0,1],[0,1], color='gray', lw=1, ls='--')
axes[2].set_title('ROC Curve', fontsize=12, color=GOLD)
axes[2].set_xlabel('False Positive Rate')
axes[2].set_ylabel('True Positive Rate')
axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

fig2.suptitle('Model Performance Comparison', fontsize=15, color=GOLD, fontweight='bold')
plt.tight_layout()
plt.savefig('model_performance.png', dpi=150, bbox_inches='tight', facecolor='#1a0a2e')
plt.close()

# Feature Importance
best_model = results[best_name]['model']
if hasattr(best_model, 'feature_importances_'):
    imp = pd.Series(best_model.feature_importances_, index=features).sort_values()
elif hasattr(best_model, 'named_steps'):
    imp = pd.Series(np.abs(best_model.named_steps['model'].coef_[0]), index=features).sort_values()

fig3, ax = plt.subplots(figsize=(9, 5))
fig3.patch.set_facecolor('#1a0a2e'); ax.set_facecolor('#16082a')
colors = [GOLD if i == imp.idxmax() else PURPLE for i in imp.index]
ax.barh(imp.index, imp.values, color=colors, edgecolor='#1a0a2e', alpha=0.85)
ax.set_title(f'Feature Importance ({best_name})', fontsize=13, color=GOLD)
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#1a0a2e')
plt.close()

print("✅ All done! Ab streamlit chalao!")
