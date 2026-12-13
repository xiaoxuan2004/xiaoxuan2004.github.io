"""Current coursework entry: CSV six-feature reference, then full-variable models."""
from pathlib import Path
import runpy
from full_csv_analysis import run
ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    runpy.run_path(str(ROOT/"six_feature_analysis.py"),run_name="__main__")
    run()
    from full_model_explanation import run as explain
    explain()
