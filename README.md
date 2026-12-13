# FIFA World Cup 2026 Data Science Notebooks

This project contains a seven-notebook audit, exploratory analysis, statistical
testing, predictive modeling, and tournament simulation workflow for the CSV
files and SQLite database in the project root.

## Setup and execution

1. Use Python 3.10 or later.
2. Install the dependencies with `python -m pip install -r requirements.txt`.
3. Open `notebooks/01_data_audit.ipynb` and run each notebook from top to bottom,
   or execute all notebooks in order with:

   ```powershell
   jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
   ```

The datasets may be synthetic or forecast data. The notebooks distinguish
recorded values from verified real-world tournament facts and report missing or
inconsistent evidence rather than silently correcting it.
