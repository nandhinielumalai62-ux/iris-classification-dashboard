import pandas as pd
import numpy as np
import os
import joblib
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler

def remove_outliers_zscore(df, columns, threshold=3):
    """Removes rows where any specified numerical column has a Z-score > threshold."""
    z_scores = np.abs(stats.zscore(df[columns]))
    return df[(z_scores < threshold).all(axis=1)]

def build_pipeline(df, model_dir='model'):
    """Cleans data, handles missing values, removes outliers, encodes target, scales features, and saves objects."""
    os.makedirs(model_dir, exist_ok=True)
    
    data = df.copy()
    
    # 1. Remove Duplicates
    data.drop_duplicates(inplace=True)
    
    # 2. Identify Features and Target
    if 'Species' not in data.columns:
        raise ValueError("Dataset must contain a 'Species' column.")
        
    numerical_features = [col for col in ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'] if col in data.columns]
    
    # 3. Handle Missing Values
    for col in numerical_features:
        data[col] = data[col].fillna(data[col].median())
    data['Species'] = data['Species'].fillna(data['Species'].mode()[0])
    
    # 4. Outlier Removal (Optional but recommended for robust models)
    if not data.empty and len(numerical_features) > 0:
        data = remove_outliers_zscore(data, numerical_features)
    
    # 5. Encode Target (Species)
    le = LabelEncoder()
    data['Species_Encoded'] = le.fit_transform(data['Species'])
    
    # 6. Scale Numerical Features
    scaler = StandardScaler()
    data[numerical_features] = scaler.fit_transform(data[numerical_features])
    
    # Save transformers for live prediction
    joblib.dump(le, os.path.join(model_dir, 'label_encoder.pkl'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    joblib.dump(numerical_features, os.path.join(model_dir, 'features.pkl'))
    
    return data

def preprocess_live_input(input_dict, model_dir='model'):
    """Preprocesses a single user input row using the saved scaler."""
    scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
    features = joblib.load(os.path.join(model_dir, 'features.pkl'))
    
    df = pd.DataFrame([input_dict])
    
    # Scale only the features the model was trained on
    num_feats_to_scale = [f for f in features if f in df.columns]
    
    if num_feats_to_scale:
        df[num_feats_to_scale] = scaler.transform(df[num_feats_to_scale])
        
    # Ensure column order matches exactly
    return df[features]
