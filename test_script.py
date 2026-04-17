# Simple test script to check environment
print("Testing Python environment...")

try:
    import pandas as pd
    print("✅ pandas imported successfully")
    
    import numpy as np
    print("✅ numpy imported successfully")
    
    import matplotlib
    print("✅ matplotlib imported successfully")
    
    import seaborn as sns
    print("✅ seaborn imported successfully")
    
    from sklearn.ensemble import RandomForestClassifier
    print("✅ scikit-learn imported successfully")
    
    # Test data loading
    df = pd.read_csv('heart.csv')
    print(f"✅ Dataset loaded successfully: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"First row: {df.iloc[0].values}")
    
    print("\nEnvironment test completed successfully!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("Please install required packages: pip install pandas numpy matplotlib seaborn scikit-learn")
