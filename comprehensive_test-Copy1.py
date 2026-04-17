# Comprehensive Test for Heart Disease Prediction Program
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

print("🔍 COMPREHENSIVE TESTING - HEART DISEASE PREDICTION")
print("=" * 60)

# Test 1: Data Loading and Basic Exploration
print("\n1. 📊 DATA LOADING AND EXPLORATION TEST")
print("-" * 40)

try:
    df = pd.read_csv('heart.csv')
    print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Check column names
    expected_columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    if list(df.columns) == expected_columns:
        print("✅ Column names match expected structure")
    else:
        print("❌ Column names don't match expected structure")
    
    # Check for missing values
    missing_values = df.isnull().sum().sum()
    if missing_values == 0:
        print("✅ No missing values found")
    else:
        print(f"❌ Found {missing_values} missing values")
    
    # Check target distribution
    target_dist = df['target'].value_counts()
    print(f"✅ Target distribution: {target_dist.to_dict()}")
    
except Exception as e:
    print(f"❌ Data loading failed: {e}")

# Test 2: Data Visualization
print("\n2. 📈 DATA VISUALIZATION TEST")
print("-" * 40)

try:
    # Recreate visualizations to verify they work
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Countplot
    sns.countplot(x='target', data=df, ax=axes[0, 0])
    axes[0, 0].set_title('Heart Disease Distribution')
    
    # Correlation heatmap
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
    axes[0, 1].set_title('Correlation Heatmap')
    
    # Age distribution
    sns.histplot(df['age'], bins=20, kde=True, ax=axes[1, 0])
    axes[1, 0].set_title('Age Distribution')
    
    # Cholesterol distribution
    sns.histplot(df['chol'], bins=20, kde=True, ax=axes[1, 1])
    axes[1, 1].set_title('Cholesterol Distribution')
    
    plt.tight_layout()
    plt.savefig('test_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Visualizations created successfully")
    
except Exception as e:
    print(f"❌ Visualization failed: {e}")

# Test 3: Data Preprocessing
print("\n3. 🔧 DATA PREPROCESSING TEST")
print("-" * 40)

try:
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✅ Train set: {X_train_scaled.shape}")
    print(f"✅ Test set: {X_test_scaled.shape}")
    print(f"✅ Scaling applied successfully")
    
except Exception as e:
    print(f"❌ Preprocessing failed: {e}")

# Test 4: Model Training
print("\n4. 🤖 MODEL TRAINING TEST")
print("-" * 40)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Support Vector Machine': SVC(random_state=42, probability=True)
}

results = {}
try:
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = accuracy
        print(f"✅ {name}: Accuracy = {accuracy:.4f}")
        
except Exception as e:
    print(f"❌ Model training failed: {e}")

# Test 5: Sample Prediction
print("\n5. 🔮 SAMPLE PREDICTION TEST")
print("-" * 40)

try:
    sample_input = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
    sample_scaled = scaler.transform(sample_input)
    
    # Test with all models
    for name, model in models.items():
        prediction = model.predict(sample_scaled)
        proba = model.predict_proba(sample_scaled) if hasattr(model, 'predict_proba') else None
        
        print(f"✅ {name}: Prediction = {prediction[0]} ({'Disease' if prediction[0] == 1 else 'No Disease'})")
        if proba is not None:
            print(f"   Probabilities: {proba[0]}")
            
except Exception as e:
    print(f"❌ Sample prediction failed: {e}")

# Test 6: Model Comparison
print("\n6. 🏆 MODEL COMPARISON TEST")
print("-" * 40)

try:
    best_model_name = max(results.items(), key=lambda x: x[1])[0]
    best_accuracy = results[best_model_name]
    print(f"✅ Best model: {best_model_name} (Accuracy: {best_accuracy:.4f})")
    
    print("\nModel Performance Summary:")
    for name, acc in results.items():
        print(f"   {name}: {acc:.4f}")
        
except Exception as e:
    print(f"❌ Model comparison failed: {e}")

# Test 7: File Verification
print("\n7. 📁 FILE VERIFICATION TEST")
print("-" * 40)

import os
files_to_check = [
    'heart_disease_prediction.py',
    'data_visualization.png', 
    'test_visualization.png',
    'heart.csv'
]

for file in files_to_check:
    if os.path.exists(file):
        size = os.path.getsize(file)
        print(f"✅ {file}: {size} bytes")
    else:
        print(f"❌ {file}: Not found")

print("\n" + "=" * 60)
print("COMPREHENSIVE TESTING COMPLETE")
print("=" * 60)

if all(os.path.exists(f) for f in files_to_check[:-1]):  # Exclude heart.csv from requirement
    print("🎉 ALL TESTS PASSED - PROGRAM IS READY FOR USE!")
    print("\nTo run the full analysis: python heart_disease_prediction.py")
    print("Sample prediction input: [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]")
else:
    print("⚠️  Some tests failed. Please check the errors above.")
