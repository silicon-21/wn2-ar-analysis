# Analyzing atmospheric rivers with WeatherNext2-Mini

This is a pipeline for analyzing the performance of WeatherNext2-Mini (specifically WeatherNextCyclones_Mini<2023) on predicting US West Coast atmospheric rivers (ARs). It works as follows:
 1. Select an AR event from [CW3E's catalog](https://cw3e.ucsd.edu/Projects/ARCatalog/catalog.html)
 2. Run WN2-Mini 1, 3, 5, and 7 days out from the event's peak IVT
 3. Compare / evaluate its performance; want to compare both strength of the AR and its progression over time.

We detect landfall based on the AR detection algorithm below. A few changes were made from GW2015's landfall detection.
 - Only the mean IVT of coastal cells needs to be onshore (rather than over the whole object). This accounts for southerly or southeasterly ARs, whose mean IVT wouldn't be onshore but may curve back around to hit land.
 - Instead of picking the single cell with the highest onshore IVT, we use an IVT weighted average over all coastal cells. This reduces the jumps that could happen with the previous method, but now the AR won't necessarily be very strong at the landfall location (and there might not even be an AR there). The AR's landfalling strength is still determined based on that strongest cell.
 - The requirement for at least 1000km of the AR to be over ocean for landfall was also dropped, as I have no idea why that was even there in the first place.

We examine the landfalling AR closest to 37.5°N, 122.5°W as the "primary AR". To determine whether the primary AR in the forecast is the same as in the reference ERA5 renalysis, we check whether the forecast and reference objects have any grid cells on their boundary within 200km. Apparently, in most cases so far the objects actually just overlap in this case, but we'll keep this buffer for flexibility.

Overall, this object-based method provides some significant advantages over our previous method.
 - We're no longer averaging over only US West Coast cells, so this same method could in theory be used to analyze landfalls elsewhere in the globe.
 - If there are multiple AR objects on the West Coast, or if there's a larger area of high IVT (e.g. the IVT "spiral" around a strong low pressure system), we can isolate the object we care about

## Overall Results
 - Latitude / IVT error and miss percentages generally increase with greater lead times (as you would expect). We'd need to do a similar experiment for physics-based forecasts, but it seems to be about the same as what you'd normally expect (66km one day out, 374km a week out)
 - Errors are somewhat less for the coast IVT-weighted method, likely since it's artificially clamped to strictly the US West Coast. The 7-day forecast will sometimes send very strong ARs into British Columbia that wouldn't get fully counted here

![Scores from object detection method](data/summary/landfall_20230104T10_to_20251231T14.png)
![Scores from coast IVT-weighted method](data/summary/ar_20230104T10_to_20251231T14.png)

 - Short-term forecasts also seem to have a "wet bias" (especially in the 1 to 3 day range); IVT values are on average forecast too high (statistically significant)
 - Seven-day latitude forecasts are also on average too far north, but this isn't statistically significant. The event list also includes years like 2023 and 2024, which were much wetter in California (so forecasts might have had a tendency to trend further south)

![Biases for object detection method](data/summary/landfall_20230104T10_to_20251231T14_bias.png)

## Full AR detection algorithm
Based on GW2015, but overall more lenient and geared towards detecting West Coast moisture plumes
 1. Start by detecting regions of high IVT; use a maximum of 200 IVT and 85th percentile (as in the paper)
 2. To "clean up" the objects, only select the grid cells with at least 20mm IWV or 85th percentile IWV (whichever is greater). This helps get rid of things like spirals of IVT around the core of low pressure systems, which are drier and windier, and trims objects down to their moist core. This does get rid of grid cells in more inland areas (e.g. the Great Basin), but this is fine since we're only looking at coastal landfalls.
 3. To the resulting objects, apply only the orientation consistency check in the paper, but relaxed; mean IVT direction can now vary by up to 75° from the orientation of the object. The coherence and poleward requirement are dropped.
    - Coherence only rejected 2% of objects in the paper, and sometimes ARs do drastically change in flow direction over long distances. IMO this isn't a reason to outright reject an object (see 12-23-2025 as an example)
    - Sometimes ARs hitting the West Coast tend to be very zonally oriented (see 10-26-2025 as an example). These would fail the poleward requirement despite having other characteristics of an AR (it just wouldn't be a typical "Pineapple Express" with a subtropical moisture tap)
    - For strangely shaped ARs (like the southeasterly oriented object on 12-23-2025), the flow can sometimes vary by quite a bit from the calculated orientation. Overall, there just aren't that many non-AR high-IVT objects impacting the West Coast that make a strict 45° limit necessary
 4. The axis and AR length are calculated the same as in GW2015. The length limit is relaxed to 1000km to help detect smaller systems along the West Coast. The minimum required length / width ratio is also relaxed to 1. Sometimes ARs just tend to be wide, or they're strangely shaped, which results in a lower length but more total area.

 ## Next Steps
 - Measure AR size in addition to other metrics (location, strength) because size matters
 - Add some more "padding" to the forecast and try to adjust the scores for timing error
 - More analysis on whether error changes based on latitude
 - See if we can run an ensemble (probably need GPU for this)
 - Add a physics check (try 850mb winds vs heights)
 - Try and fine tune the model to be better (although it already seems pretty good)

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