Intro: 
This code is used to: Train the ML Models, Accuracy Assessment, SHAP analysis, Analyze the importance values created by the ML models, and create the base graphics.
____________________________________________________________________________________________________________________________________________________________________________
Folder: 1_XGBoost_Training_Graphics -- File contents: README, system requirements, scripts

Machine learning methods and scripts were designed/adapted by Chao Wang. 
1. "Readme.md" -- all readme info for XGBoost analysis and SHAP plotting workflow. 
2. "requirements.txt" -- python environment dependencies
3. scripts -- folder with all scripts for XGBoost training and graphics. 
	a.  ".DS_Store"
	b. "BuildTemporalXGBSHAPSummaryFigures.py"
	c. "DamTempDiff_XGB_ManuscriptReplacement.py"
	d. "DamTempDiff_XGB_TemporalAttribution.py"
	e. "Fig7_DamTemp_SHAP_Dependence.py"
	f. "fig7_shap_common.py"

Inputs: "Temp_Change_Attributes_All.csv"

Outputs: XGBoost models, accuracy information, importance values/attribution, SHAP dependence -- base figures
____________________________________________________________________________________________________________________________________________________________________________

File: 2_Other_Analysis_Graphics.ipynb

Inputs: "Final_Dam_List.csv" (from Prepare_ML_Data_Tables_for_ML); "Study_Dams.shp";  "NA_SWORD_reach_v16_gt100.shp"; "Obstructed_Nodes_Base_Clean.shp"; 
"CONUS_Boundaries.shp"; "Temp_Change_Attributes_All.csv" (from Prepare_ML_Data_Tables_for_ML); 

Outputs: "StudyArea.png"; "Seasonal_Temp_Diffs.pdf"

____________________________________________________________________________________________________________________________________________________________________________

Notes:
This code creates the elements for each graphic in the manuscript. The graphics found in the manuscript have been combined and edited in Adobe Illustrator to create final images.  
