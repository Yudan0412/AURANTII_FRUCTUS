import os
import subprocess

scripts = [
    "scripts/01_load_and_filter.py",
    "scripts/02_preprocess.py",
    "scripts/03_exploratory_analysis.py",
    "scripts/04_global_multiclass_ml.py",
    "scripts/05_one_vs_rest_stats.py",
    "scripts/06_one_vs_rest_ml.py",
    "scripts/07_integrate_markers.py",
    "scripts/08_export_manuscript_results.py"
]

for script in scripts:
    if os.path.exists(script):
        print(f"Running {script}...")
        result = subprocess.run(["python", script], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Error running {script}:\n{result.stderr}")
            break
        print(f"{script} completed successfully.")
print("All steps finished.")
