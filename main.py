import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import shap

# Generate synthetic loan data
np.random.seed(42)
n_samples = 1000
data = {
    'credit_score': np.random.randint(500, 850, n_samples),
    'income': np.random.randint(30000, 150000, n_samples),
    'loan_amount': np.random.randint(5000, 50000, n_samples),
    'loan_term': np.random.choice([36, 60], n_samples),
    'dti': np.random.uniform(0.1, 0.5, n_samples), # Debt-to-income ratio
    'defaulted': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]) # 0: No default, 1: Default
}
df = pd.DataFrame(data)

# Feature Engineering (example: interaction term)
df['credit_income_ratio'] = df['credit_score'] / df['income']

# Split data into features (X) and target (y)
X = df.drop('defaulted', axis=1)
y = df['defaulted']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate the model
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("AUC:", roc_auc_score(y_test, y_prob))

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label='ROC Curve (AUC = {:.2f})'.format(roc_auc_score(y_test, y_prob)))
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend()
plt.show()

# Explainable AI using SHAP
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Summary plot (global feature importance)
shap.summary_plot(shap_values[1], X_test, plot_type="bar")

# Individual explanation (force plot for a single instance)
shap.force_plot(explainer.expected_value[1], shap_values[1][0,:], X_test.iloc[0,:], matplotlib=True, show=False)
plt.gcf().axes[-1].set_aspect(100) # Adjust aspect ratio for better visualization
plt.title("SHAP Force Plot for Individual Prediction")
plt.show()