import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt

class DummySimulator:
    """
    A stand-in for the hackathon simulator. It mimics basic well physics:
    Opening choke -> Increases Q, Decreases WHP and BHP, Increases FLP.
    Includes 'inertia' so changes take time to settle, mimicking real dynamics.
    """
    def __init__(self):
        # Initializing exactly as row 0 of the provided sample data
        self.choke = 30.0
        self.Q = 90.0
        self.WHP = 250.0
        self.FLP = 180.0
        self.BHP = 3000.0
        self.alpha = 0.25 # Lower alpha means slower settling (more inertia)

    def step(self, target_choke):
        self.choke = max(0.0, min(100.0, target_choke))
        
        # Calculate theoretical steady-state values based on choke
        # Tuned to roughly match the magnitudes of the sample data provided
        steady_Q = self.choke * 3.15
        steady_WHP = 350.0 - (self.choke * 2.8)
        steady_FLP = 150.0 + (self.choke * 1.25)
        steady_BHP = 3500.0 - (self.choke * 13.0)
        
        # Apply inertia (it doesn't jump immediately to steady state)
        self.Q = (self.alpha * steady_Q) + ((1 - self.alpha) * self.Q)
        self.WHP = (self.alpha * steady_WHP) + ((1 - self.alpha) * self.WHP)
        self.FLP = (self.alpha * steady_FLP) + ((1 - self.alpha) * self.FLP)
        self.BHP = (self.alpha * steady_BHP) + ((1 - self.alpha) * self.BHP)
        
        # Add a tiny bit of noise to make the data realistic for ML
        self.Q += np.random.normal(0, 0.2)
        self.WHP += np.random.normal(0, 0.5)
        self.FLP += np.random.normal(0, 0.3)
        self.BHP += np.random.normal(0, 2.0)
        
        return self.Q, self.WHP, self.FLP, self.BHP

def generate_system_excitation_data(simulator, num_steps=3000):
    """
    Generates a rich dataset by applying random valid choke movements.
    Records State(t) and Action(t) predicting State(t+1).
    """
    print(f"Starting data generation for {num_steps} hours...")
    
    data = []
    current_choke = 50.0
    
    for t in range(num_steps):
        # 1. Decide on a choke move respecting the +/- 5% ramp rate
        move_type = random.choices(['steady', 'small', 'max'], weights=[0.2, 0.4, 0.4])[0]
        
        if move_type == 'steady':
            delta_u = 0.0
        elif move_type == 'small':
            delta_u = random.uniform(-2.5, 2.5)
        else:
            delta_u = random.choice([random.uniform(-5, -3), random.uniform(3, 5)])
            
        proposed_choke = np.clip(current_choke + delta_u, 0.0, 100.0)
        
        # 2. Record Pre-Step State (t)
        Q_t, WHP_t, FLP_t, BHP_t = simulator.Q, simulator.WHP, simulator.FLP, simulator.BHP
        
        # 3. Step the simulator
        Q_next, WHP_next, FLP_next, BHP_next = simulator.step(proposed_choke)
        
        # 4. Save the current state at time t (Exactly 6 variables matching sample)
        data.append([
            t, proposed_choke, Q_next, WHP_next, FLP_next, BHP_next
        ])
        
        current_choke = proposed_choke
        
        if t % 500 == 0 and t > 0:
            print(f"Generated {t} rows...")

    # Convert to DataFrame with exactly matching column headers
    columns = ['Time_hr', 'Choke_pct', 'OilRate_bbl_hr', 'WHP_psi', 'FLP_psi', 'BHP_psi']
    df = pd.DataFrame(data, columns=columns)
    
    # Save to CSV
    filename = "simulated_well_data.csv"
    df.to_csv(filename, index=False)
    print(f"\nSuccess! Generated {len(df)} rows and saved to {filename}")
    
    # Plotting
    plt.figure(figsize=(12, 6))
    plt.plot(df['Time_hr'][:500], df['Choke_pct'][:500], label='Choke Opening (%)', color='purple', alpha=0.6)
    plt.plot(df['Time_hr'][:500], df['OilRate_bbl_hr'][:500], label='Oil Flow Rate (bbl/hr)', color='green')
    plt.title("First 500 Hours of System Excitation")
    plt.xlabel("Time (Hours)")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    return df

if __name__ == "__main__":
    # Instantiate our dummy simulator
    my_sim = DummySimulator()
    
    # Generate 2000 hours of operational data
    df = generate_system_excitation_data(my_sim, num_steps=2000)
    
    print("\nSample of generated data:")
    print(df.head())
