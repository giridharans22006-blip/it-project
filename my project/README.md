# Intelligent IT Infrastructure Monitoring and Anomaly Detection System

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract this folder.
3. Open Command Prompt / VS Code terminal inside the project folder.
4. Create a virtual environment (recommended):

   python -m venv .venv
   .venv\Scripts\activate

5. Install dependencies:

   pip install -r requirements.txt

6. Start the dashboard:

   streamlit run app.py

7. Open the local URL Streamlit displays (normally http://localhost:8501).

## Included
- `app.py`: complete Streamlit application
- `data/IT_Dataset.csv`: supplied dataset
- `requirements.txt`: Python packages
- `database/`: SQLite database is created automatically on first save

## Features
- CSV / Excel import
- Duplicate removal and basic missing-value cleanup
- Metric summary, distribution charts, time charts and correlation
- Isolation Forest anomaly detection
- Data explorer and CSV downloads
- Live CPU, memory, disk and network counters for the local computer
- SQLite storage for captured snapshots and analyzed records

## Notes
- The live monitor reads the computer running the app; it does not automatically monitor remote servers.
- Isolation Forest flags statistical outliers, not verified security incidents.
- The supplied dataset's existing `IS_MALICIOUS` field is displayed as a separate reference count; it is not used as the ML target.
