# Streamlit entrypoint for Streamlit Community Cloud
# This file simply runs the existing Streamlit app at src/ui_streamlit.py
# Streamlit Cloud will use this file as the app entrypoint.

import runpy

# Execute the app file in-place so all Streamlit top-level code runs
runpy.run_path("src/ui_streamlit.py", run_name="__main__")
