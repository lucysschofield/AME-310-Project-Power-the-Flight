# Power the Flight — Streamlit Edition

Python port of the AME 310 virtual thermodynamics laboratory. The original MATLAB source remains in the sibling `PowerTheFlight/` folder. This edition keeps the open Brayton model and course assumptions while presenting the same dark engineering control-room flow in Streamlit.

## Open in Spyder

1. Open Spyder 6 and choose **File → Open**; select `PowerTheFlight_Streamlit/app.py`.
2. Open `start_streamlit.py` in Spyder and click **Run**. It starts the local server with the same Python interpreter Spyder uses. Alternatively, paste this in Spyder's IPython Console:

   ```python
   from pathlib import Path
   import subprocess, sys
   project = Path.home() / "Downloads" / "PowerTheFlight_Streamlit"
   subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(project / "app.py")], cwd=str(project))
   ```

   If you saved the project elsewhere, change `project` to that folder. Streamlit opens the local app in your browser at `http://localhost:8501`.

3. To stop the app, close its browser tab and stop the `streamlit` process started from Spyder (or use the terminal opened by Spyder).

## Environment setup

The provided Spyder environment can install the requirements from the Spyder IPython Console:

```python
from pathlib import Path
import subprocess, sys
project = Path.home() / "Downloads" / "PowerTheFlight_Streamlit"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(project / "requirements.txt")])
```

Or use a separate Python environment. Python 3.10+ is recommended. Do not install packages into Spyder's protected base environment if you prefer a clean environment; Spyder can use a separate interpreter via Preferences → Python interpreter.

## Run directly

From a terminal in this directory:

```text
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app uses local airport/coastline coordinates and does not require map tiles or an internet connection at runtime. Internet access is needed only once to install the listed Python packages.

## Project layout

- `app.py` — Streamlit menu, free-play lab, route planner, mission mode, animated flight view, performance feedback, and comparison mode. This file contains presentation and input handling only.
- `engine.py` — ISA atmosphere, compressor, combustor, turbine, cycle states, efficiencies, fuel flow, and energy residuals.
- `flight.py` — aircraft class data, airport coordinates, great-circle routing, phase schedule, force-balance power demand, fuel model, and time-stepped simulation.
- `game.py` — sequential mission definitions and the documented engineering grade thresholds.
- `validation/run_all_validation.py` — Python checks for energy balances, hand case, ideal limit, mass conservation, fuel/heat agreement, timestep stability, trends, and real-engine comparison direction.
- `validation/run_investigations.py` — parameter sweeps and trade-off figures/tables.
- `results/` — generated validation and investigation outputs.

## Model fidelity

The Python modules carry over the equations and constants in the MATLAB model: `cp=1.005 kJ/(kg K)`, `k=1.4`, `R=0.287 kJ/(kg K)`, `n_t=2k-n_c`, constant-pressure heat addition, 43,000 kJ/kg Jet-A LHV, 0.99 combustor efficiency, exhaust to ambient, and neglected fuel mass in engine balances. Flight equations and approximations are also ported. UI charts use browser-side Plotly and bundled coordinates.

Engine airflow is density-limited using the ISA inlet density ratio relative to sea level. Mission grades compare flight fuel against the least-fuel feasible route-sized design from a documented rp/n_c sweep: A up to 1.10x, B up to 1.25x, and C for any other design that meets the mission target; D means the flight arrived but missed a target, and F means it did not arrive. The reference sweeps T3 from 1,000 to 1,400 K at rp = 25 and n_c = 1.40. Missions start from deliberately non-optimal designs (Mission 4's starting design does not reach Honolulu), so players must improve them. The visual design is translated to Streamlit's layout system rather than pixel-identical MATLAB widgets. Menus, named screens, slider controls, units, warnings, plots, briefing/setup/fly/feedback flow, comparison inputs, and output exports are retained. The existing MATLAB project is unchanged and can still be opened with its own `main.m`.

## Reproduce validation/investigation artifacts

From this folder run:

```text
python validation/run_all_validation.py
python validation/run_investigations.py
```

Validation writes CSV/MAT-compatible JSON summary files and PNGs to `validation/figures/`. Investigation outputs are written to `results/` as CSVs and PNGs. The scripts import only `engine.py`, `flight.py`, and `game.py` for model logic.

## GitHub Streamlit deployment

Push this folder to the intended **private** GitHub repository, then choose `app.py` as the entry point in the deployment service. Comparison tables use time-averaged flight quantities, and comparison summary bars use Case B percent change relative to Case A. Investigation 5 requires a 10% landing reserve; Investigation 6 sizes airflow against climb power and excludes failed flights. The application itself has no accounts or access-control layer; a private source repository is separate from the access controls of any deployed web app. Keep repository and deployment visibility settings aligned with the team's review needs.
