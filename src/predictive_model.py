import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
import joblib
import warnings
warnings.filterwarnings('ignore')

def preprocess_and_train(csv_filepath, model_save_path='predictive_brain.joblib'):
    """
    Loads data, creates lag features and choke delta, scales the data,
    and trains a Multi-Layer Perceptron (MLP) for better extrapolation.
    """
    print(f"Loading data from {csv_filepath}...")
    df = pd.read_csv(csv_filepath)
    
    # 1. Clean Data (Remove NaNs/Infinities and enforce physical bounds)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    cols_to_check = ['OilRate_bbl_hr', 'WHP_psi', 'FLP_psi', 'BHP_psi']
    for col in cols_to_check:
        df = df[df[col] >= 0]
        
    # Statistical Outlier Removal (Conservative 5th to 95th percentile)
    for col in cols_to_check:
        Q1 = df[col].quantile(0.05)
        Q3 = df[col].quantile(0.95)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        
    print(f"Cleaned data shape: {df.shape}")
    
    # 2. Feature Engineering (Adding History / Momentum)
    # State at time t
    df['Q_t'] = df['OilRate_bbl_hr']
    df['WHP_t'] = df['WHP_psi']
    df['FLP_t'] = df['FLP_psi']
    df['BHP_t'] = df['BHP_psi']
    df['Choke_t'] = df['Choke_pct']
    
    # State at time t-1 (Lag features)
    df['Q_t-1'] = df['Q_t'].shift(1)
    df['WHP_t-1'] = df['WHP_t'].shift(1)
    df['FLP_t-1'] = df['FLP_t'].shift(1)
    df['BHP_t-1'] = df['BHP_t'].shift(1)
    df['Choke_t-1'] = df['Choke_t'].shift(1)
    
    # Action (t) - The choke setting applied to get to t+1
    df['Choke_action'] = df['Choke_pct'].shift(-1)
    
    # Delta Choke (Strong signal for ramp movement)
    df['Delta_Choke'] = df['Choke_action'] - df['Choke_t']
    
    # Next State (t+1) - Targets
    df['Q_next'] = df['Q_t'].shift(-1)
    df['WHP_next'] = df['WHP_t'].shift(-1)
    df['FLP_next'] = df['FLP_t'].shift(-1)
    df['BHP_next'] = df['BHP_t'].shift(-1)
    
    # Drop rows with NaNs caused by shifting
    df = df.dropna()
    
    # 3. Define Features (X) and Targets (y)
    features = [
        'Q_t', 'WHP_t', 'FLP_t', 'BHP_t', 'Choke_t',
        'Q_t-1', 'WHP_t-1', 'FLP_t-1', 'BHP_t-1', 'Choke_t-1',
        'Choke_action', 'Delta_Choke'
    ]
    targets = ['Q_next', 'WHP_next', 'FLP_next', 'BHP_next']
    
    X = df[features]
    y = df[targets]
    
    print(f"Training Model on {len(X)} historical samples with {len(features)} features...")
    
    # 4. Build Pipeline (Scaler + MLP Neural Network)
    # The inner pipeline scales inputs (X) and applies the Neural Network
    inner_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(
            hidden_layer_sizes=(64, 64), # 2 hidden layers with 64 neurons each
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42
        ))
    ])
    
    # We wrap it in TransformedTargetRegressor to also scale the outputs (y) automatically
    # This prevents the model from ignoring 'Q' (small values) in favor of 'BHP' (huge values)
    model = TransformedTargetRegressor(
        regressor=inner_pipeline,
        transformer=StandardScaler()
    )
    
    # Train the model
    model.fit(X, y)
    
    # Evaluate
    score = model.score(X, y)
    print(f"Model Trained! Training R^2 Score: {score:.4f} (Closer to 1.0 is better)")
    
    # Save the pipeline so the controller can use it later
    joblib.dump(model, model_save_path)
    print(f"Model saved to {model_save_path}")
    
    return model

if __name__ == "__main__":
    from pathlib import Path
    
    # Resolve paths relative to this script
    BASE_DIR = Path(__file__).resolve().parent.parent
    csv_path = BASE_DIR / 'data' / 'simulated_well_data.csv'
    model_path = BASE_DIR / 'models' / 'predictive_brain.joblib'
    
    if not csv_path.exists():
        print(f"ERROR: '{csv_path}' not found. Please ensure it is in the correct directory.")
    else:
        trained_model = preprocess_and_train(csv_path, model_save_path=model_path)
