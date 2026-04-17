# Heart Disease Prediction - Jupyter Notebook Style
# Complete ML pipeline for heart disease classification

# Step 1: Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

print("✅ All required libraries imported successfully!")
print("\n" + "="*60)
print("HEART DISEASE PREDICTION ANALYSIS")
print("="*60)

# Step 2: Load dataset
print("\n📊 Step 2: Loading and Exploring Dataset")
print("-" * 40)

# Load the dataset
df = pd.read_csv('heart.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Dataset information
print("\nDataset info:")
print(df.info())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical summary:")
print(df.describe())

# Step 3: Data Visualization
print("\n📈 Step 3: Data Visualization")
print("-" * 40)

# Set up the plotting style
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 3.1 Countplot of target variable
sns.countplot(x='target', data=df, ax=axes[0, 0])
axes[0, 0].set_title('Distribution of Heart Disease Cases')
axes[0, 0].set_xlabel('Heart Disease (0 = No, 1 = Yes)')
axes[0, 0].set_ylabel('Count')

# 3.2 Correlation heatmap
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
axes[0, 1].set_title('Correlation Heatmap')

# 3.3 Distribution of age
sns.histplot(df['age'], bins=20, kde=True, ax=axes[1, 0])
axes[1, 0].set_title('Age Distribution')
axes[1, 0].set_xlabel('Age')
axes[1, 0].set_ylabel('Frequency')

# 3.4 Additional plot: Distribution of cholesterol
sns.histplot(df['chol'], bins=20, kde=True, ax=axes[1, 1])
axes[1, 1].set_title('Cholesterol Distribution')
axes[1, 1].set_xlabel('Cholesterol')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('data_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Visualizations created and saved as 'data_visualization.png'")

# Step 4: Data Preprocessing
print("\n🔧 Step 4: Data Preprocessing")
print("-" * 40)

# Separate features and target
X = df.drop('target', axis=1)
y = df['target']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Data preprocessing completed - features scaled and data split")

# Step 5: Model Training and Evaluation
print("\n🤖 Step 5: Model Training and Evaluation")
print("-" * 40)

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Support Vector Machine': SVC(random_state=42, probability=True)
}

# Train and evaluate each model
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train the model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    # Store results
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'classification_report': classification_report(y_test, y_pred)
    }
    
    print(f"{name} Accuracy: {accuracy:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    print(f"Classification Report:\n{classification_report(y_test, y_pred)}")

# Step 6: Model Comparison
print("\n🏆 Step 6: Model Comparison")
print("-" * 40)

# Compare model accuracies
print("Model Performance Comparison:")
print("-" * 30)
for name, result in results.items():
    print(f"{name}: {result['accuracy']:.4f}")

# Find the best model
best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
best_model = results[best_model_name]['model']
best_accuracy = results[best_model_name]['accuracy']

print(f"\n🎯 Best Model: {best_model_name} with accuracy: {best_accuracy:.4f}")

# Step 7: Sample Prediction
print("\n🔮 Step 7: Sample Prediction")
print("-" * 40)

# Sample input: [63,1,3,145,233,1,0,150,0,2.3,0,0,1]
sample_input = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])

# Scale the sample input
sample_scaled = scaler.transform(sample_input)

# Make prediction using the best model
prediction = best_model.predict(sample_scaled)
prediction_proba = best_model.predict_proba(sample_scaled)

print(f"Sample Input: {sample_input[0]}")
print(f"Prediction: {'Heart Disease Detected' if prediction[0] == 1 else 'No Heart Disease'}")
print(f"Confidence: {prediction_proba[0][prediction[0]]:.4f}")
print(f"Probability [No Disease, Disease]: {prediction_proba[0]}")

# Step 8: Summary
print("\n📋 Step 8: Summary")
print("-" * 40)
print("✅ Analysis completed successfully!")
print(f"📊 Dataset: {df.shape[0]} samples, {df.shape[1]} features")
print(f"🎯 Best performing model: {best_model_name}")
print(f"📈 Best accuracy: {best_accuracy:.4f}")
print(f"🔮 Sample prediction completed")
print("\nFiles created:")
print("- data_visualization.png (visualizations)")
print("- heart_disease_prediction.py (this script)")

# Feature importance for Random Forest (if it's the best model)
if best_model_name == 'Random Forest':
    print("\n🌳 Random Forest Feature Importance:")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(feature_importance)

print("\n" + "="*60)
print("ANALYSIS COMPLETE - READY FOR DEPLOYMENT")
print("="*60)
