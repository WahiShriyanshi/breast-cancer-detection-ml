import requests
import pandas as pd
import os


os.makedirs('dataset', exist_ok=True)


def download_dataset(url, file_name):
    response = requests.get(url)
    with open(file_name, 'wb') as file:
        file.write(response.content)
    print(f'Dataset downloaded and saved as {file_name}')


dataset_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data'
dataset_file_name = 'dataset/breast_cancer.csv'

download_dataset(dataset_url, dataset_file_name)


def import_dataset(file_name):
    column_names = ['id', 'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean',
                    'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
                    'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
                    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
                    'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se',
                    'fractal_dimension_se', 'radius_worst', 'texture_worst', 'perimeter_worst',
                    'area_worst', 'smoothness_worst', 'compactness_worst', 'concavity_worst',
                    'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst']
    
    dataset = pd.read_csv(file_name, header=None, names=column_names)
    return dataset

def export_dataset(dataset, file_name):
    dataset.to_csv(file_name, index=False)
    print(f'Dataset exported as {file_name}')


breast_cancer_dataset = import_dataset(dataset_file_name)
print('Dataset imported successfully.')


exported_file_name = 'dataset/breast_cancer_exported.csv'
export_dataset(breast_cancer_dataset, exported_file_name)

#Preprocessing of the Data 
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns


breast_cancer_dataset = import_dataset(dataset_file_name)

print("="*50)
print("STEP 1: INITIAL DATA EXPLORATION")
print("="*50)


print("\nDataset Shape:", breast_cancer_dataset.shape)
print("\nFirst 5 rows:")
print(breast_cancer_dataset.head())

print("\nDataset Info:")
print(breast_cancer_dataset.info())

print("\nStatistical Summary:")
print(breast_cancer_dataset.describe())

print("\nTarget Variable Distribution:")
print(breast_cancer_dataset['diagnosis'].value_counts())

print("\n" + "="*50)
print("STEP 2: CHECK FOR MISSING VALUES")
print("="*50)

missing_values = breast_cancer_dataset.isnull().sum()
print("\nMissing values per column:")
print(missing_values[missing_values > 0])

if missing_values.sum() == 0:
    print("\n✓ No missing values found!")
else:
    print(f"\nTotal missing values: {missing_values.sum()}")

print("\n" + "="*50)
print("STEP 3: CHECK FOR DUPLICATES")
print("="*50)

duplicates = breast_cancer_dataset.duplicated().sum()
print(f"\nNumber of duplicate rows: {duplicates}")

if duplicates > 0:
    breast_cancer_dataset = breast_cancer_dataset.drop_duplicates()
    print(f"✓ Removed {duplicates} duplicate rows")
else:
    print("✓ No duplicates found!")

print("\n" + "="*50)
print("STEP 4: ENCODE TARGET VARIABLE")
print("="*50)


label_encoder = LabelEncoder()
breast_cancer_dataset['diagnosis'] = label_encoder.fit_transform(breast_cancer_dataset['diagnosis'])

print("\nOriginal values: M (Malignant), B (Benign)")
print("Encoded values:")
print(f"  B (Benign) → 0")
print(f"  M (Malignant) → 1")
print(f"\nEncoded distribution:\n{breast_cancer_dataset['diagnosis'].value_counts()}")

print("\n" + "="*50)
print("STEP 5: REMOVE ID COLUMN")
print("="*50)


breast_cancer_dataset = breast_cancer_dataset.drop('id', axis=1)
print("✓ Removed 'id' column (not needed for prediction)")
print(f"New dataset shape: {breast_cancer_dataset.shape}")

print("\n" + "="*50)
print("STEP 6: CHECK FOR OUTLIERS")
print("="*50)


numerical_features = breast_cancer_dataset.columns.drop('diagnosis')

outlier_counts = {}
for column in numerical_features:
    Q1 = breast_cancer_dataset[column].quantile(0.25)
    Q3 = breast_cancer_dataset[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = ((breast_cancer_dataset[column] < lower_bound) | 
                (breast_cancer_dataset[column] > upper_bound)).sum()
    
    if outliers > 0:
        outlier_counts[column] = outliers

print(f"\nFeatures with outliers (top 10):")
sorted_outliers = sorted(outlier_counts.items(), key=lambda x: x[1], reverse=True)[:10]
for feature, count in sorted_outliers:
    print(f"  {feature}: {count} outliers")

print("\nNote: Outliers are kept as they may represent real biological variation")

print("\n" + "="*50)
print("STEP 7: FEATURE SCALING")
print("="*50)

X = breast_cancer_dataset.drop('diagnosis', axis=1)
y = breast_cancer_dataset['diagnosis']

print(f"\nFeatures (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("\n✓ Features scaled using StandardScaler")
print("\nBefore scaling (first feature):")
print(f"  Mean: {X.iloc[:, 0].mean():.2f}, Std: {X.iloc[:, 0].std():.2f}")
print("After scaling (first feature):")
print(f"  Mean: {X_scaled.iloc[:, 0].mean():.2e}, Std: {X_scaled.iloc[:, 0].std():.2f}")

print("\n" + "="*50)
print("STEP 8: SPLIT DATA")
print("="*50)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")
print(f"\nTarget distribution in training set:\n{y_train.value_counts()}")
print(f"\nTarget distribution in testing set:\n{y_test.value_counts()}")

print("\n" + "="*50)
print("STEP 9: SAVE PREPROCESSED DATA")
print("="*50)


preprocessed_data = X_scaled.copy()
preprocessed_data['diagnosis'] = y.values


preprocessed_file = 'dataset/breast_cancer_preprocessed.csv'
preprocessed_data.to_csv(preprocessed_file, index=False)
print(f"\n✓ Preprocessed data saved as '{preprocessed_file}'")


X_train.to_csv('dataset/X_train.csv', index=False)
X_test.to_csv('dataset/X_test.csv', index=False)
y_train.to_csv('dataset/y_train.csv', index=False)
y_test.to_csv('dataset/y_test.csv', index=False)
print("✓ Train-test splits saved separately")

print("\n" + "="*50)
print("PREPROCESSING COMPLETE!")
print("="*50)
print("\nYour data is now ready for machine learning!")
print(f"Final dataset shape: {preprocessed_data.shape}")
print(f"Features: {X_scaled.shape[1]}")
print(f"Samples: {preprocessed_data.shape[0]}")

#EDA
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("="*70)
print("EXPLORATORY DATA ANALYSIS (EDA)")
print("="*70)


breast_cancer_dataset = import_dataset(dataset_file_name)


from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
breast_cancer_dataset['diagnosis_encoded'] = label_encoder.fit_transform(breast_cancer_dataset['diagnosis'])

print("\n" + "="*70)
print("1. DESCRIPTIVE STATISTICS")
print("="*70)


numerical_features = breast_cancer_dataset.select_dtypes(include=[np.number]).columns.drop(['id', 'diagnosis_encoded'])

print("\n--- BASIC STATISTICS ---")
print(breast_cancer_dataset[numerical_features].describe())

print("\n--- ADVANCED STATISTICS ---")
print(f"\n{'Feature':<30} {'Mean':<12} {'Variance':<12} {'Skewness':<12} {'Kurtosis':<12}")
print("-" * 78)

stats_summary = []
for feature in numerical_features[:10]:  
    mean_val = breast_cancer_dataset[feature].mean()
    var_val = breast_cancer_dataset[feature].var()
    skew_val = breast_cancer_dataset[feature].skew()
    kurt_val = breast_cancer_dataset[feature].kurtosis()
    
    print(f"{feature:<30} {mean_val:<12.4f} {var_val:<12.4f} {skew_val:<12.4f} {kurt_val:<12.4f}")
    
    stats_summary.append({
        'Feature': feature,
        'Mean': mean_val,
        'Variance': var_val,
        'Skewness': skew_val,
        'Kurtosis': kurt_val
    })

stats_df = pd.DataFrame(stats_summary)

print("\n--- PERCENTILES (25th, 50th, 75th) ---")
percentiles = breast_cancer_dataset[numerical_features].quantile([0.25, 0.5, 0.75])
print(percentiles[numerical_features[:5]])  
print("\n--- TARGET VARIABLE DISTRIBUTION ---")
print(f"\nDiagnosis counts:")
print(breast_cancer_dataset['diagnosis'].value_counts())
print(f"\nDiagnosis percentage:")
print(breast_cancer_dataset['diagnosis'].value_counts(normalize=True) * 100)

print("\n" + "="*70)
print("2. DATA VISUALIZATIONS")
print("="*70)


fig = plt.figure(figsize=(16, 12))


print("\n✓ Creating Plot 1: Histogram - Distribution of Key Features")


important_features = ['radius_mean', 'texture_mean', 'area_mean', 'smoothness_mean']

for i, feature in enumerate(important_features, 1):
    plt.subplot(3, 2, i)
    

    breast_cancer_dataset[feature].hist(bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    
  
    density = stats.gaussian_kde(breast_cancer_dataset[feature])
    x_range = np.linspace(breast_cancer_dataset[feature].min(), 
                          breast_cancer_dataset[feature].max(), 100)
    plt.plot(x_range, density(x_range) * len(breast_cancer_dataset[feature]) * 
             (breast_cancer_dataset[feature].max() - breast_cancer_dataset[feature].min()) / 30, 
             'r-', linewidth=2, label='KDE')
    
    plt.xlabel(feature, fontsize=10)
    plt.ylabel('Frequency', fontsize=10)
    plt.title(f'Distribution of {feature}', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)

print("✓ Creating Plot 2: Boxplot - Outlier Detection by Diagnosis")

plt.subplot(3, 2, 5)


data_to_plot = [breast_cancer_dataset[breast_cancer_dataset['diagnosis'] == 'B']['radius_mean'],
                breast_cancer_dataset[breast_cancer_dataset['diagnosis'] == 'M']['radius_mean']]

bp = plt.boxplot(data_to_plot, labels=['Benign', 'Malignant'], patch_artist=True)


colors = ['lightgreen', 'lightcoral']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)

plt.ylabel('Radius Mean', fontsize=10)
plt.title('Radius Mean by Diagnosis (Boxplot)', fontsize=12, fontweight='bold')
plt.grid(alpha=0.3, axis='y')


print("✓ Creating Plot 3: Correlation Heatmap")

plt.subplot(3, 2, 6)


features_for_corr = ['radius_mean', 'texture_mean', 'perimeter_mean', 
                     'area_mean', 'smoothness_mean', 'diagnosis_encoded']

correlation_matrix = breast_cancer_dataset[features_for_corr].corr()

sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Correlation Heatmap (Key Features)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)

plt.tight_layout()
plt.savefig('dataset/eda_visualizations.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualizations saved as 'dataset/eda_visualizations.png'")
plt.show()


print("\n✓ Creating Plot 4: Scatter Plot - Feature Relationships")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))


colors_map = {'B': 'green', 'M': 'red'}
for diagnosis in ['B', 'M']:
    mask = breast_cancer_dataset['diagnosis'] == diagnosis
    axes[0].scatter(breast_cancer_dataset[mask]['radius_mean'], 
                   breast_cancer_dataset[mask]['texture_mean'],
                   c=colors_map[diagnosis], 
                   label=f'{"Benign" if diagnosis == "B" else "Malignant"}',
                   alpha=0.6, s=50)

axes[0].set_xlabel('Radius Mean', fontsize=11)
axes[0].set_ylabel('Texture Mean', fontsize=11)
axes[0].set_title('Radius Mean vs Texture Mean by Diagnosis', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)


for diagnosis in ['B', 'M']:
    mask = breast_cancer_dataset['diagnosis'] == diagnosis
    axes[1].scatter(breast_cancer_dataset[mask]['area_mean'], 
                   breast_cancer_dataset[mask]['smoothness_mean'],
                   c=colors_map[diagnosis], 
                   label=f'{"Benign" if diagnosis == "B" else "Malignant"}',
                   alpha=0.6, s=50)

axes[1].set_xlabel('Area Mean', fontsize=11)
axes[1].set_ylabel('Smoothness Mean', fontsize=11)
axes[1].set_title('Area Mean vs Smoothness Mean by Diagnosis', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('dataset/eda_scatter_plots.png', dpi=300, bbox_inches='tight')
print("✓ Scatter plots saved as 'dataset/eda_scatter_plots.png'")
plt.show()


print("\n" + "="*70)
print("3. KEY INSIGHTS FROM EDA")
print("="*70)

print("\n✓ Statistical Insights:")
print(f"  - Dataset has {breast_cancer_dataset.shape[0]} samples and {breast_cancer_dataset.shape[1]} features")
print(f"  - Target distribution: {breast_cancer_dataset['diagnosis'].value_counts()['B']} Benign, "
      f"{breast_cancer_dataset['diagnosis'].value_counts()['M']} Malignant")

highly_skewed = stats_df[abs(stats_df['Skewness']) > 1]['Feature'].tolist()
if highly_skewed:
    print(f"  - Highly skewed features (|skewness| > 1): {', '.join(highly_skewed[:3])}")


high_variance = stats_df.nlargest(3, 'Variance')['Feature'].tolist()
print(f"  - Features with highest variance: {', '.join(high_variance)}")

print("\n✓ Visual Insights:")
print("  - Histograms show the distribution patterns of key features")
print("  - Boxplots reveal outliers and differences between Benign/Malignant cases")
print("  - Correlation heatmap shows relationships between features")
print("  - Scatter plots demonstrate how features separate the two classes")

print("\n" + "="*70)
print("EDA COMPLETE!")
print("="*70)

#Model Selection and Training 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("MODEL SELECTION & TRAINING - LOGISTIC REGRESSION")
print("="*80)


print("\n📊 SELECTED MODEL: LOGISTIC REGRESSION")
print("-" * 80)
print("\nWhat is Logistic Regression?")
print("  • A supervised learning algorithm for BINARY CLASSIFICATION")
print("  • Uses the logistic (sigmoid) function to predict probabilities")
print("  • Output: Probability between 0 and 1")
print("  • Decision boundary: If probability > 0.5 → Class 1, else → Class 0")

print("\nWhy Logistic Regression for Breast Cancer Classification?")
print("  ✓ Works well with binary outcomes (Benign/Malignant)")
print("  ✓ Interpretable - can see feature importance through coefficients")
print("  ✓ Fast training and prediction")
print("  ✓ Provides probability estimates for medical decision making")
print("  ✓ Robust and less prone to overfitting")

print("\nModel Type: CLASSIFICATION")
print("Task: Predict whether a tumor is Benign (0) or Malignant (1)")


print("\n" + "="*80)
print("STEP 1: Loading Preprocessed Data")
print("="*80)


def import_dataset(file_name):
    column_names = ['id', 'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean',
                    'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
                    'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
                    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
                    'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se',
                    'fractal_dimension_se', 'radius_worst', 'texture_worst', 'perimeter_worst',
                    'area_worst', 'smoothness_worst', 'compactness_worst', 'concavity_worst',
                    'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst']
    
    dataset = pd.read_csv(file_name, header=None, names=column_names)
    return dataset

dataset_file_name = 'dataset/breast_cancer.csv'
breast_cancer_dataset = import_dataset(dataset_file_name)


label_encoder = LabelEncoder()
breast_cancer_dataset['diagnosis'] = label_encoder.fit_transform(breast_cancer_dataset['diagnosis'])

breast_cancer_dataset = breast_cancer_dataset.drop('id', axis=1)


X = breast_cancer_dataset.drop('diagnosis', axis=1)
y = breast_cancer_dataset['diagnosis']

print(f"✓ Data loaded successfully")
print(f"  Total samples: {X.shape[0]}")
print(f"  Total features: {X.shape[1]}")
print(f"  Target classes: Benign (0) and Malignant (1)")

print("\n" + "="*80)
print("STEP 2: Splitting Data (80% Train, 20% Test)")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Testing set: {X_test.shape[0]} samples")


print("\n" + "="*80)
print("STEP 3: Feature Scaling (Standardization)")
print("="*80)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ Features standardized using StandardScaler")
print("  (Converts all features to mean=0, std=1)")

print("\n" + "="*80)
print("STEP 4: TRAINING LOGISTIC REGRESSION MODEL")
print("="*80)


log_reg = LogisticRegression(
    random_state=42,
    max_iter=1000,
    solver='lbfgs',
    C=1.0  
)

print("\n🔧 Model Hyperparameters:")
print(f"  • Solver: {log_reg.solver} (optimization algorithm)")
print(f"  • Max iterations: {log_reg.max_iter}")
print(f"  • Regularization (C): {log_reg.C}")
print(f"  • Random state: {log_reg.random_state}")


print("\n⏳ Training model on training data...")
log_reg.fit(X_train_scaled, y_train)
print("✅ MODEL TRAINING COMPLETE!")


print("\n" + "="*80)
print("STEP 5: MODEL EVALUATION")
print("="*80)


y_train_pred = log_reg.predict(X_train_scaled)
y_test_pred = log_reg.predict(X_test_scaled)


train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

train_precision = precision_score(y_train, y_train_pred)
test_precision = precision_score(y_test, y_test_pred)

train_recall = recall_score(y_train, y_train_pred)
test_recall = recall_score(y_test, y_test_pred)

train_f1 = f1_score(y_train, y_train_pred)
test_f1 = f1_score(y_test, y_test_pred)

print("\n📊 PERFORMANCE METRICS:")
print("-" * 80)
print(f"{'Metric':<20} {'Training Set':<20} {'Testing Set':<20}")
print("-" * 80)
print(f"{'Accuracy':<20} {train_accuracy:.4f} ({train_accuracy*100:.2f}%)     {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"{'Precision':<20} {train_precision:.4f}                {test_precision:.4f}")
print(f"{'Recall':<20} {train_recall:.4f}                {test_recall:.4f}")
print(f"{'F1-Score':<20} {train_f1:.4f}                {test_f1:.4f}")
print("-" * 80)


print("\n🔄 Cross-Validation (5-Fold):")
cv_scores = cross_val_score(log_reg, X_train_scaled, y_train, cv=5, scoring='accuracy')
print(f"  CV Scores: {cv_scores}")
print(f"  Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

print("\n📋 CONFUSION MATRIX (Test Set):")
cm = confusion_matrix(y_test, y_test_pred)
print(cm)
print("\nInterpretation:")
print(f"  True Negatives (Benign correctly classified): {cm[0,0]}")
print(f"  False Positives (Benign wrongly as Malignant): {cm[0,1]}")
print(f"  False Negatives (Malignant wrongly as Benign): {cm[1,0]}")
print(f"  True Positives (Malignant correctly classified): {cm[1,1]}")

print("\n📄 DETAILED CLASSIFICATION REPORT:")
print(classification_report(y_test, y_test_pred, 
                          target_names=['Benign (0)', 'Malignant (1)']))


y_test_proba = log_reg.predict_proba(X_test_scaled)[:, 1]
roc_auc = roc_auc_score(y_test, y_test_proba)
print(f"\n🎯 ROC-AUC Score: {roc_auc:.4f}")


print("\n" + "="*80)
print("STEP 6: FEATURE IMPORTANCE (Top 10)")
print("="*80)


feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': log_reg.coef_[0]
})
feature_importance['Abs_Coefficient'] = abs(feature_importance['Coefficient'])
feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))


print("\n" + "="*80)
print("STEP 7: Generating Visualizations")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))


sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0],
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
axes[0,0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
axes[0,0].set_ylabel('Actual')
axes[0,0].set_xlabel('Predicted')


fpr, tpr, thresholds = roc_curve(y_test, y_test_proba)
axes[0,1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
axes[0,1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
axes[0,1].set_xlim([0.0, 1.0])
axes[0,1].set_ylim([0.0, 1.05])
axes[0,1].set_xlabel('False Positive Rate')
axes[0,1].set_ylabel('True Positive Rate')
axes[0,1].set_title('ROC Curve', fontsize=14, fontweight='bold')
axes[0,1].legend(loc="lower right")
axes[0,1].grid(alpha=0.3)


top_features = feature_importance.head(10)
axes[1,0].barh(range(len(top_features)), top_features['Abs_Coefficient'], color='steelblue')
axes[1,0].set_yticks(range(len(top_features)))
axes[1,0].set_yticklabels(top_features['Feature'], fontsize=9)
axes[1,0].set_xlabel('Absolute Coefficient Value')
axes[1,0].set_title('Top 10 Feature Importance', fontsize=14, fontweight='bold')
axes[1,0].invert_yaxis()
axes[1,0].grid(alpha=0.3, axis='x')


metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
train_scores = [train_accuracy, train_precision, train_recall, train_f1]
test_scores = [test_accuracy, test_precision, test_recall, test_f1]

x = np.arange(len(metrics))
width = 0.35

axes[1,1].bar(x - width/2, train_scores, width, label='Training', color='lightblue')
axes[1,1].bar(x + width/2, test_scores, width, label='Testing', color='lightcoral')
axes[1,1].set_ylabel('Score')
axes[1,1].set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
axes[1,1].set_xticks(x)
axes[1,1].set_xticklabels(metrics)
axes[1,1].legend()
axes[1,1].set_ylim([0, 1.1])
axes[1,1].grid(alpha=0.3, axis='y')


for i, (train, test) in enumerate(zip(train_scores, test_scores)):
    axes[1,1].text(i - width/2, train + 0.02, f'{train:.3f}', ha='center', fontsize=9)
    axes[1,1].text(i + width/2, test + 0.02, f'{test:.3f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('dataset/logistic_regression_results.png', dpi=300, bbox_inches='tight')
print("✓ Visualizations saved as 'dataset/logistic_regression_results.png'")
plt.show()


print("\n" + "="*80)
print("MODEL TRAINING SUMMARY")
print("="*80)
print(f"\n✅ Model: Logistic Regression (Binary Classification)")
print(f"✅ Training Samples: {X_train.shape[0]}")
print(f"✅ Testing Samples: {X_test.shape[0]}")
print(f"✅ Number of Features: {X_train.shape[1]}")
print(f"\n🎯 Final Test Accuracy: {test_accuracy*100:.2f}%")
print(f"🎯 ROC-AUC Score: {roc_auc:.4f}")
print(f"\n💡 Model can correctly classify breast cancer tumors with {test_accuracy*100:.2f}% accuracy!")
print("\n" + "="*80)
