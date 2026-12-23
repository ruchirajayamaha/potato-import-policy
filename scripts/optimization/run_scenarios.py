"""Print the named-scenario results of the Study C calibrated policy simulation."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.optimization.scenario_service import load_experiment, solve_scenario


def main():
    experiment = load_experiment()
    rows = []
    for name in experiment[1]:
        result = solve_scenario(experiment, name)
        rows.append({
            "Scenario": name,
            "Status": result["status"],
            "Tied policies": len(result["tied_policies"]),
            **(result["representative"] or {}),
        })
    print("Named scenarios, calibrated policy simulation (weighted goal programming)")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
