import warnings
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib.pyplot as plt
import joblib
from simulator import DummySimulator

class ChokeMPCController:
    def __init__(self, model_path, safety_limits):
        # Load our trained MLP Neural Network pipeline
        self.model = joblib.load(model_path)
        self.limits = safety_limits
        
        # We need to track the state from the previous hour (t-1) for our momentum features
        self.state_t_minus_1 = None
        
    def get_best_move(self, current_state, target_Q):
        # current_state is a tuple: (Q, WHP, FLP, BHP, Choke)
        
        # If this is the very first step, assume t-1 is exactly the same as t (steady state)
        if self.state_t_minus_1 is None:
            self.state_t_minus_1 = current_state
            
        Q_t, WHP_t, FLP_t, BHP_t, Choke_t = current_state
        Q_t1, WHP_t1, FLP_t1, BHP_t1, Choke_t1 = self.state_t_minus_1
        
        # Candidate moves from -5.0% to +5.0% (Ramp Limit Constraint)
        # Using 21 steps means testing every 0.5% increment
        candidate_moves = np.linspace(-5.0, 5.0, num=21)
        
        best_move = 0.0
        best_error = float('inf')
        valid_move_found = False
        
        for move in candidate_moves:
            proposed_choke = np.clip(Choke_t + move, 0.0, 100.0)
            
            p_Q, p_WHP, p_FLP, p_BHP = Q_t, WHP_t, FLP_t, BHP_t
            p_Q1, p_WHP1, p_FLP1, p_BHP1 = Q_t1, WHP_t1, FLP_t1, BHP_t1
            
            curr_choke = Choke_t
            past_choke = Choke_t1
            
            safe = True
            WHP_margin = 5.0
            FLP_margin = 2.0
            BHP_margin = 10.0
            
            # TRUE MPC: 4-step lookahead horizon
            for step in range(4):
                delta_choke = proposed_choke - curr_choke
                
                model_input = np.array([[
                    p_Q, p_WHP, p_FLP, p_BHP, curr_choke,
                    p_Q1, p_WHP1, p_FLP1, p_BHP1, past_choke,
                    proposed_choke, delta_choke
                ]])
                
                predicted = self.model.predict(model_input)[0]
                
                # Shift state forward for next step
                p_Q1, p_WHP1, p_FLP1, p_BHP1 = p_Q, p_WHP, p_FLP, p_BHP
                p_Q, p_WHP, p_FLP, p_BHP = predicted
                
                past_choke = curr_choke
                curr_choke = proposed_choke
                
                # Constraints must be respected across the ENTIRE horizon
                if not (self.limits['WHP_min'] + WHP_margin <= p_WHP <= self.limits['WHP_max'] - WHP_margin): safe = False
                if not (self.limits['FLP_min'] + FLP_margin <= p_FLP <= self.limits['FLP_max'] - FLP_margin): safe = False
                if not (self.limits['BHP_min'] + BHP_margin <= p_BHP <= self.limits['BHP_max'] - BHP_margin): safe = False
                if not safe:
                    break
                    
            if safe:
                valid_move_found = True
                # We optimize based on the error at the END of the horizon (steady state)
                error = abs(p_Q - target_Q)
                
                # If this move gets us closer to target Q safely, update our best choice
                if error < best_error:
                    best_error = error
                    best_move = move
                    
        # Update our history for the next timestep before returning the move
        self.state_t_minus_1 = current_state
        
        if not valid_move_found:
            print("  CRITICAL: No safe moves predicted! Closing choke by maximum allowed (-5.0%) to recover.")
            return -5.0 # fallback conservative action
            
        return best_move

def run_scenario(simulator, controller, target_Q_trajectory, hours=24, scenario_name="Scenario_A"):
    print(f"\n{'='*40}")
    print(f"STARTING {scenario_name.upper()}")
    print(f"{'='*40}")
    
    # History tracking for plots
    history = {
        'Time': [], 'Target_Q': [], 'Actual_Q': [], 
        'WHP': [], 'FLP': [], 'BHP': [], 'Choke': [],
        'Anomaly': [], 'Profit': []
    }
    
    for hour in range(hours):
        # 1. Gather Current State
        current_state = (simulator.Q, simulator.WHP, simulator.FLP, simulator.BHP, simulator.choke)
        target_flow = target_Q_trajectory[hour]
        
        # 2. Controller decides the best move
        chosen_move = controller.get_best_move(current_state, target_flow)
        
        # Calculate the intended target choke from the controller's chosen move
        target_choke = np.clip(simulator.choke + chosen_move, 0, 100)
        
        # [NEW HACKATHON INNOVATION] Digital Twin passive prediction BEFORE step
        if controller.state_t_minus_1 is not None:
            Q_t1, WHP_t1, FLP_t1, BHP_t1, Choke_t1 = controller.state_t_minus_1
            dt_input = np.array([[
                current_state[0], current_state[1], current_state[2], current_state[3], current_state[4],
                Q_t1, WHP_t1, FLP_t1, BHP_t1, Choke_t1,
                target_choke, chosen_move
            ]])
            predicted_Q = controller.model.predict(dt_input)[0][0]
        else:
            predicted_Q = current_state[0]
            
        # 3. Apply move to simulator
        simulator.step(target_choke)
        
        # [NEW HACKATHON INNOVATION] Track Anomaly and Profit
        anomaly_score = abs(simulator.Q - predicted_Q)
        profit_this_hour = (simulator.Q * 80.0) - (abs(chosen_move) * 50.0)
        history['Anomaly'].append(anomaly_score)
        history['Profit'].append(profit_this_hour)
        
        # 4. Record Data
        history['Time'].append(hour)
        history['Target_Q'].append(target_flow)
        history['Actual_Q'].append(simulator.Q)
        history['WHP'].append(simulator.WHP)
        history['FLP'].append(simulator.FLP)
        history['BHP'].append(simulator.BHP)
        history['Choke'].append(simulator.choke)
        
        print(f"Hr {hour:02d} | Target Q: {target_flow:>5.1f} | Actual Q: {simulator.Q:>5.1f} | " 
              f"Choke: {simulator.choke:>5.1f}% (Move: {chosen_move:>+4.1f}%)")

    # --- Plotting ---
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle(f'{scenario_name} Performance Dashboard', fontsize=16)
    
    axes[0, 0].plot(history['Time'], history['Target_Q'], 'r--', label='Target Q')
    axes[0, 0].plot(history['Time'], history['Actual_Q'], 'g-', linewidth=2, label='Actual Q')
    axes[0, 0].set_title('Oil Production Rate (Q)')
    axes[0, 0].legend(); axes[0, 0].grid(True)
    
    axes[0, 1].step(history['Time'], history['Choke'], 'b-', linewidth=2, where='post')
    axes[0, 1].set_title('Choke Position (%)')
    axes[0, 1].set_ylim(0, 100); axes[0, 1].grid(True)
    
    limits = controller.limits
    axes[1, 0].plot(history['Time'], history['WHP'], 'purple', linewidth=2)
    axes[1, 0].axhline(y=limits['WHP_min'], color='r', linestyle=':', alpha=0.5)
    axes[1, 0].axhline(y=limits['WHP_max'], color='r', linestyle=':', alpha=0.5)
    axes[1, 0].set_title('Wellhead Pressure (WHP)')
    axes[1, 0].grid(True)
    
    axes[1, 1].plot(history['Time'], history['FLP'], 'orange', linewidth=2)
    axes[1, 1].axhline(y=limits['FLP_min'], color='r', linestyle=':', alpha=0.5)
    axes[1, 1].axhline(y=limits['FLP_max'], color='r', linestyle=':', alpha=0.5)
    axes[1, 1].set_title('Flowline Pressure (FLP)')
    axes[1, 1].grid(True)
    
    axes[2, 0].plot(history['Time'], history['BHP'], 'brown', linewidth=2)
    axes[2, 0].axhline(y=limits['BHP_min'], color='r', linestyle=':', alpha=0.5)
    axes[2, 0].axhline(y=limits['BHP_max'], color='r', linestyle=':', alpha=0.5)
    axes[2, 0].set_title('Bottom Hole Pressure (BHP)')
    axes[2, 0].grid(True)
    
    axes[2, 1].axis('off')
    
    # --- Performance Metrics Calculation ---
    target_q_array = np.array(history['Target_Q'])
    actual_q_array = np.array(history['Actual_Q'])
    choke_array = np.array(history['Choke'])
    
    # 1. Mean Absolute Error (MAE)
    mae = np.mean(np.abs(actual_q_array - target_q_array))
    
    # 2. Control Effort / Total Variation (Smoothness)
    choke_tv = np.sum(np.abs(np.diff(choke_array)))
    
    # 3. Hackathon Innovations
    total_profit = np.sum(history['Profit'])
    max_anomaly = np.max(history['Anomaly'])
    alert_text = "⚠ PHYSICAL FAULT DETECTED!" if max_anomaly > 15.0 else "✓ Digital Twin Synced"
    
    # Add metrics text box to the empty bottom-right subplot area
    metrics_text = (
        "--- Controller Performance Metrics ---\n\n"
        f"Mean Absolute Error (MAE): {mae:.2f} bbl/hr\n"
        f"Control Effort (Choke TV): {choke_tv:.1f} %\n\n"
        "--- Hackathon Innovations ---\n\n"
        f"Cumulative Profit: ${total_profit:,.2f}\n"
        f"Max DT Anomaly Score: {max_anomaly:.1f}\n"
        f"Twin Status: {alert_text}\n\n"
        "* 4-Step MPC Lookahead Horizon Active"
    )
    axes[2, 1].text(0.1, 0.5, metrics_text, fontsize=12, family='monospace', 
                    verticalalignment='center', bbox=dict(boxstyle='round,pad=1', facecolor='aliceblue', alpha=0.8))
    from pathlib import Path
    BASE_DIR = Path(__file__).resolve().parent.parent
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    plot_path = BASE_DIR / 'outputs' / f"{scenario_name.replace(' ', '_')}_Plot.png"
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")

if __name__ == "__main__":
    safety_limits = {
        'WHP_min': 150.0, 'WHP_max': 330.0,
        'FLP_min': 150.0, 'FLP_max': 250.0,
        'BHP_min': 2500.0, 'BHP_max': 3400.0
    }
    
    from pathlib import Path
    BASE_DIR = Path(__file__).resolve().parent.parent
    model_path = BASE_DIR / 'models' / 'predictive_brain.joblib'
    
    try:
        controller = ChokeMPCController(model_path, safety_limits)
    except FileNotFoundError:
        print(f"ERROR: '{model_path}' not found. Train the model first!")
        exit()

    # --- Scenario A: Constant Target ---
    sim_A = DummySimulator()
    sim_A.choke = 10.0; sim_A.Q = 31.5; sim_A.WHP = 322.0; sim_A.FLP = 162.5; sim_A.BHP = 3370.0
    controller.state_t_minus_1 = None # Reset history
    run_scenario(sim_A, controller, [150.0]*48, hours=48, scenario_name="Scenario A")

    # --- Scenario B: Target Tracking (Step Change) ---
    sim_B = DummySimulator()
    sim_B.choke = 15.0; sim_B.Q = 45.0; sim_B.WHP = 308.0; sim_B.FLP = 168.0; sim_B.BHP = 3300.0
    controller.state_t_minus_1 = None # Reset history
    scenario_B_targets = [100.0]*24 + [150.0]*24
    run_scenario(sim_B, controller, scenario_B_targets, hours=48, scenario_name="Scenario B")

    # --- Scenario C: Infeasible Target (Hit constraint limits safely) ---
    sim_C = DummySimulator()
    sim_C.choke = 30.0; sim_C.Q = 90.0; sim_C.WHP = 250.0; sim_C.FLP = 180.0; sim_C.BHP = 3000.0
    controller.state_t_minus_1 = None # Reset history
    run_scenario(sim_C, controller, [300.0]*48, hours=48, scenario_name="Scenario C")

    # --- Scenario D: Catastrophic Shock (Autonomous Self-Healing) ---
    # We wrap the simulator to inject a sudden physical shock at Hour 24
    class ShockSimulator(DummySimulator):
        def __init__(self):
            super().__init__()
            self.hour_counter = 0
        def step(self, target_choke):
            super().step(target_choke)
            self.hour_counter += 1
            if self.hour_counter == 24:
                self.WHP += 120.0 # Huge unexpected pressure spike (e.g. sand slug)
                
    sim_shock = ShockSimulator()
    sim_shock.choke = 20.0; sim_shock.Q = 60.0; sim_shock.WHP = 290.0; sim_shock.FLP = 170.0; sim_shock.BHP = 3100.0
    controller.state_t_minus_1 = None # Reset history
    run_scenario(sim_shock, controller, [150.0]*48, hours=48, scenario_name="Scenario D")
