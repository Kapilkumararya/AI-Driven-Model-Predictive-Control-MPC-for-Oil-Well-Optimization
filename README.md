# AI-Driven Model Predictive Control (MPC) for Oil Well Optimization

## Hackathon Submission

This project implements an Advanced Process Control (APC) system using a True Model Predictive Controller (MPC) backed by a deep learning "Digital Twin". The system optimizes oil production while strictly adhering to hardware safety constraints and minimizing valve degradation.

### 🌟 Key Innovations Highlighted
1. **True MPC (4-Step Lookahead Horizon)**: Mitigates system inertia (momentum). By recursively feeding predictions back into the Digital Twin, the controller "sees" the future and smoothly lands on production targets without dangerous overshoot.
2. **Economic Optimization (Profit-Driven)**: Minimizes valve wear and tear by balancing production revenue ($80/bbl) against control effort penalty ($50/% move), displaying cumulative profitability.
3. **Digital Twin Anomaly Detection**: Passively runs the Digital Twin prediction against the physical simulator in real-time. If they diverge, it flags a "PHYSICAL FAULT DETECTED" alert (e.g., a sensor failure or leak).
4. **Autonomous Self-Healing (Scenario D)**: Demonstrates the controller instantly detecting a catastrophic +120 psi shock (e.g., a sand slug) and autonomously overriding production targets to save the well.

---

## 🔧 Simulator Integration Note
Because the actual physics simulator was not provided in the problem statement, this project ships with a custom-built `DummySimulator` located in `src/simulator.py` to demonstrate the controller's capabilities. 

**Evaluators / Judges:** You can easily "hot-swap" our dummy simulator by simply replacing the `src/simulator.py` (or `src/simulator.ipynb`) file with your proprietary simulator file. The MPC Controller is fully decoupled and will seamlessly connect to any physical model!

---

## Folder Structure

* `src/`
  * `simulator.py` (The physics engine)
  * `predictive_model.py` (Trains the Digital Twin AI)
  * `mpc_controller.py` (The True MPC loop)
* `data/` 
  * `simulated_well_data.csv` (Training data)
  * `given.csv` 
* `models/`
  * `predictive_brain.joblib` (The trained Digital Twin model)
* `outputs/`
  * Contains the generated performance dashboard plots.
* `notebooks_archive/`
  * Experimental Jupyter notebooks used during early development.
* **Dependencies:**
  * `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `joblib`

---

## How to Run

1. **Activate your Python environment**
2. **Install dependencies**:
   ```bash
   pip install pandas numpy scikit-learn matplotlib joblib
   ```
3. **Train the Digital Twin**:
   ```bash
   python src/predictive_model.py
   ```
4. **Run the Scenarios and Generate the Dashboards**:
   ```bash
   python src/mpc_controller.py
   ```
   
Check the `outputs/` folder for the 48-hour stability dashboard plots!

### Alternative: Running via Jupyter Notebooks
If you prefer an interactive environment, we have automatically provided Jupyter Notebook (`.ipynb`) versions of all the core scripts inside the `src/` folder. 
1. Open Jupyter Lab or VS Code.
2. Navigate to the `src/` directory.
3. Open and run `predictive_model.ipynb` to train the digital twin.
4. Open and run `mpc_controller.ipynb` to execute the scenarios interactively.
