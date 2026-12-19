# Analyzing atmospheric rivers with WeatherNext2-Mini

This is a pipeline for analyzing the performance of WeatherNext2-Mini (specifically WeatherNextCyclones_Mini<2023) on predicting US West Coast atmospheric rivers (ARs). It works as follows:
 1. Select an AR event from [CW3E's catalog](https://cw3e.ucsd.edu/Projects/ARCatalog/catalog.html)
 2. Run WN2-Mini 1, 3, 5, and 7 days out from the event's peak IVT
 3. Compare / evaluate its performance; want to compare both strength of the AR and its progression over time. Idea: try IVT weighted average along the coast?

## Local setup

 1. Download the AR event catalog to `/data` from [here](https://cw3e.ucsd.edu/Projects/ARCatalog/csv/eventData/CW3E_ARoutput_375_1225.csv). For now, these are just landfalling ARs at 37.5°N, 122.5°W, but eventually this will be expanded to cover the entire West Coast.
 2. Set up a Python virtual environment
 3. Run `pip install -r requirements.txt`. **Note: for Python 3.15, CMake must be installed to build `dm-tree` (required by WeatherNext2)**
 4. Profit