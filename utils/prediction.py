import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def train_and_evaluate(data, target_col='Species_Encoded', model_dir='model'):
    os.makedirs(model_dir, exist_ok=True)
    features = joblib.load(os.path.join(model_dir, 'features.pkl'))
    
    X = data[features]
    y = data[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(probability=True, random_state=42) # probability=True enables predict_proba for confidence score
    }
    
    results = []
    best_model = None
    best_f1 = -1
    best_model_name = ""
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        # Using 'weighted' average because it handles slight class imbalances well
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average='weighted', zero_division=0)
        rec = recall_score(y_test, preds, average='weighted', zero_division=0)
        f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1
        })
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
            
    # Save the best model
    joblib.dump(best_model, os.path.join(model_dir, 'trained_model.pkl'))
    joblib.dump(best_model_name, os.path.join(model_dir, 'model_name.pkl'))
    
    return pd.DataFrame(results).sort_values(by='F1 Score', ascending=False)

def predict_species(input_df, model_dir='model'):
    """Predicts species and returns the string name and confidence percentage."""
    model = joblib.load(os.path.join(model_dir, 'trained_model.pkl'))
    le = joblib.load(os.path.join(model_dir, 'label_encoder.pkl'))
    
    pred_encoded = model.predict(input_df)[0]
    pred_species = le.inverse_transform([pred_encoded])[0]
    
    # Get confidence score if model supports it
    confidence = 100.0
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        confidence = max(probabilities) * 100
        
    return pred_species, confidence
