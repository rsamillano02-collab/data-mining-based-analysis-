# Bunawan Flood / Fertilizer / Rice Yield Dashboard

Files: app.py, generate_data.py, requirements.txt, bunawan_rice_data.csv (SYNTHETIC demo data).

## Run locally
1. Install Python 3.10+ and open a terminal in this folder.
2. python -m venv .venv
   - Windows: .venv\Scripts\activate
   - Mac/Linux: source .venv/bin/activate
3. pip install -r requirements.txt
4. (Optional) python generate_data.py   # recreates the 300-row synthetic CSV
5. streamlit run app.py                 # opens http://localhost:8501

## Use your real data
Open the sidebar and upload your CSV. It must contain these columns (exact names):
barangay, season_year (e.g. 2023-Wet), flood_exposure_level (Low/Medium/High), flooded_area_ha,
fertilizer_type, fertilizer_kg_per_ha, planted_area_ha, rainfall_mm, yield_tons_per_ha.
Or simply replace bunawan_rice_data.csv with your file (same name).

## Deploy on Streamlit Community Cloud
1. Create a GitHub account and a new PUBLIC repository (e.g. bunawan-rice-dss).
2. Upload app.py, generate_data.py, requirements.txt, bunawan_rice_data.csv
   (do NOT upload real data containing personal information to a public repo).
3. Go to share.streamlit.io and sign in with GitHub.
4. Click "Create app" -> pick the repo, branch (main), main file path: app.py.
5. (Advanced settings) choose Python 3.11 -> Deploy. Wait for the build.
6. Share the app URL. Upload real data through the sidebar at demo time instead of committing it.
