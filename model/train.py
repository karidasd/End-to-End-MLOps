import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

def train_and_save_model():
    """
    Trains a Random Forest model on a synthetic Customer Churn dataset
    and saves it to disk as a joblib file for the API to serve.
    """
    print("Generating synthetic Churn data...")
    # Synthetic dataset for Customer Churn
    # Features: Age, Tenure (months), MonthlyCharge, SupportTickets
    # Target: Churn (0 = Stayed, 1 = Left)
    data = {
        'age': [25, 45, 30, 50, 35, 60, 22, 40, 55, 28] * 10,
        'tenure': [12, 1, 24, 2, 36, 5, 6, 48, 3, 10] * 10,
        'monthly_charge': [50.0, 120.0, 60.0, 110.0, 45.0, 95.0, 30.0, 80.0, 105.0, 55.0] * 10,
        'support_tickets': [0, 4, 1, 5, 0, 3, 1, 0, 4, 2] * 10,
        'churn': [0, 1, 0, 1, 0, 1, 0, 0, 1, 0] * 10
    }
    
    df = pd.DataFrame(data)
    X = df.drop('churn', axis=1)
    y = df['churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Model trained with accuracy: {acc:.2f}")
    
    # Save the model
    model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save_model()
