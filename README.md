# Analyzing atmospheric rivers with WeatherNext2-Mini

This is a pipeline for analyzing the performance of WeatherNext2-Mini (specifically WeatherNextCyclones_Mini<2023) on predicting US West Coast atmospheric rivers (ARs). It works as follows:
 1. Select an AR event from [CW3E's catalog](https://cw3e.ucsd.edu/Projects/ARCatalog/catalog.html)
 2. Run WN2-Mini 1, 3, 5, and 7 days out from the event's peak IVT
 3. Compare / evaluate its performance; want to compare both strength of the AR and its progression over time.

For now, we determine the AR location by taking the weighted average of cells with >=250 IVT along the coast. However, this detection method has a few problems.
 - Tends to jump around when there are multiple IVT regions along the coast (e.g. a cold front and the associated low pressure center)
 - Since it's calculated only for "strong enough" cells (which we need to do otherwise the location gets skewed by no-AR cells), it can change drastically for weak ARs that are barely above the threshold
 - Similar issue for the "coast overlap" score, which can be very low if there are cells right on the threshold

Next steps:
 - Start forecast period from before *start* instead of max (otherwise long AR events start before the forecast)
 - Try one of the AR detection algorithms below, and see if we get different results by using the centroid along the coast. Would also be more flexible for ARs outside just the US West Coast
 - Measure AR size in addition to other metrics (location, strength) because size matters
 - Add some more "padding" to the forecast and try to adjust the scores for timing error
 - More analysis on whether error changes based on latitude
 - See if we can run an ensemble (probably need GPU for this)
 - Add a physics check (try 850mb winds vs heights)
 - Try and fine tune the model to be better (although it already seems pretty good)

### Plan for AR detection
 - Problem: what are we trying to measure? Main metric is AR latitude difference, but we also eventually want to factor in timing and centroid location error
 - Need to match ARs detected in ERA5 to ARs detected in forecast. Simple method: look at detected AR that intersects US West Coast and is closest to 37.5°N. If no AR where there should be one, assume it's a miss for now
 - Should see improvements if AR objects don't account for extraneous "filaments"
 - Algorithms we can try: GW2015, MODE
 - GW2015 drawbacks: AR definition can be too strict. Contiguous region of high IVT might also be too simplistic (like for 01/04/23 "spiral AR"), which also gives us weird AR shapes / more misses

## Related work

[Can data-driven weather models accurately forecast atmospheric rivers?](https://publications.pik-potsdam.de/rest/items/item_33517_1/component/file_33518/content)
 - Uses PIKART and TempestExtremes AR detection algorithms
 - Measures # ARs detected, mean AR area, and mean area-integrated IVT (i.e. aggregate moisture content) and scores over various forecast lead times
 - Difference from our work: looks more at the characteristics of the AR than where it impacts in a specific region

[Global Assessment of Atmospheric River Prediction Skill](https://cw3e.ucsd.edu/wp-content/uploads/2018/01/DeFlorioetal2018-JHM.pdf)
 - Uses / introduces ATRISK AR evaluation algorithm. GW2015 used for initial AR detection
 - Checks whether AR centroid is within a certain distance of the true value to see if it's a hit or miss
 - Computes percentages of hits over various forecast lead times
 - Difference from our work: binary outcome (hit or miss) analyzed globally; also looks at the impact of teleconnections (ENSO, AO, PNA)

[Atmospheric Rivers in Machine Learning Weather Models](https://journals.ametsoc.org/view/journals/wefo/41/7/WAF-D-25-0142.1.xml)
 - Uses MODE algorithm for AR detection and compares with grid-point based evaluation (which is more rigid) and calculates MoE (measure of effectiveness)
 > Method for Object-Based Diagnostic Evaluation (MODE) from the Developmental Testbed Center’s (DTC) enhanced [Model Evaluation Tools (METplus) package](https://www.dtcenter.org/community-code/model-evaluation-tools-met)
 >
 > MoE is a two-component measure used to verify object-based forecasts that succinctly describes aspects of the AR size and location error. This measure must be applied to matched objectsand is defined in Eq. (6). A perfect forecast, where the observed and forecast objects completely overlap, would have an MoE of (1, 1). In a plot of MoE, a perfect forecast falls in the upperright-hand corner. A forecast AR with the same area as the matched observed AR falls along the 1:1 line in the 2D MoE space. A point falls below the line when the forecast object is larger than the observed object and above the line when the forecast object is smaller than the observed object
 - Compares physics-based and machine learning models
 - Breaks IVT down into wind & moisture components to see if there are systematic errors in one or the other

## Local setup

 1. Download the AR event catalog to `/data` from [here](https://cw3e.ucsd.edu/Projects/ARCatalog/csv/eventData/CW3E_ARoutput_375_1225.csv). For now, these are just landfalling ARs at 37.5°N, 122.5°W, but eventually this will be expanded to cover the entire West Coast.
 2. Set up a Python virtual environment
 3. Run `pip install -r requirements.txt`. **Note: for Python 3.15, CMake must be installed to build `dm-tree` (required by WeatherNext2)**
 4. Profit