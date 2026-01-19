import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score

# --- CONFIGURATION ---
INPUT_FILE = 'btc_features.csv'

def load_data():
    print(f"Loading {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE, index_col=0, parse_dates=True)
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found. Did you finish Week 1?")
        exit()
    
    # Clean up infinite values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    return df

def train_and_evaluate(df):
    # 1. Split Data (Strict Time Split)
    # We use the first 80% of time to train, and the last 20% to test.
    # This simulates "future" trading.
    split_point = int(len(df) * 0.8)
    
    # X = Features (The clues), y = Target (The answer)
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train, X_test = X.iloc[:split_point], X.iloc[split_point:]
    y_train, y_test = y.iloc[:split_point], y.iloc[split_point:]
    
    print(f"\n--- DATA SPLIT ---")
    print(f"Training Data (Past): {len(X_train)} rows")
    print(f"Testing Data (Future): {len(X_test)} rows")
    
    # 2. Baseline Check
    # How often does the market go up 0.2% naturally?
    baseline_win_rate = y_test.mean()
    print(f"Baseline Win Rate (Blind Guessing): {baseline_win_rate:.2%}")
    
    # 3. Train Model
    print("\nTraining Random Forest Model... (Please wait)")
    model = RandomForestClassifier(
        n_estimators=100,      # 100 decision trees
        min_samples_split=50,  # Prevent overfitting
        random_state=42,
        n_jobs=-1              # Use all CPU cores
    )
    model.fit(X_train, y_train)
    
    # 4. Predict & Filter
    print("Evaluating performance...")
    # Get the confidence (probability) for the Test data
    probs = model.predict_proba(X_test)[:, 1]
    
    # Create a results table
    results = pd.DataFrame({
        'Actual': y_test,
        'Confidence': probs
    })
    
    # 5. Check Performance at High Confidence
    # We only trade if the model is > 60% sure
    threshold = 0.60
    trades = results[results['Confidence'] > threshold]
    
    print(f"\n--- RESULTS (Confidence > {threshold:.0%}) ---")
    
    if len(trades) > 0:
        model_win_rate = trades['Actual'].mean()
        lift = model_win_rate - baseline_win_rate
        
        print(f"Total Trades Found: {len(trades)}")
        print(f"Model Win Rate:     {model_win_rate:.2%}")
        print(f"Improvement:        +{lift:.2%}")
        
        if model_win_rate > 0.5:
            print("\nVERDICT: ✅ PROFITABLE! (Win Rate > 50%)")
        else:
            print("\nVERDICT: ❌ LOSING MONEY (Win Rate < 50%)")
            print("Action: We need to improve features or change the threshold.")
    else:
        print("No trades found. The model is too conservative.")
        print("Action: Try lowering the threshold in the code to 0.55.")

if __name__ == "__main__":
    df = load_data()
    train_and_evaluate(df)