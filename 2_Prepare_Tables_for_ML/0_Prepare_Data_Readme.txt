Intro: 
This notebook is used to prepare and format the data to be used in the XGBoost ML models. It compiles and formats the data. 
________________________________________________________________________________________________________________________________________________

This code is used to pull in temperature profile mean differences, join with the predictor variables, export the tables for ML Training

File: 1_Prepare_ML_Data_Tables_for_ML.ipynb

Inputs: "Clean_Dams_Site_Info.csv" (from Prepare_ML_Data_Organize_Temps.ipynb); "Dam_Reservoir_Check.csv"; 
"Avg_Profile_Changes_Final.csv" (from Prepare_ML_Data_Organize_Temps.ipynb); "Obstructed_Nodes_Base_Clean.shp"; "Basins_of_Interest_Hydro7.shp"; 
"attributes_caravan_Dams_HA_Hydro7.csv" (Caravan); "attributes_hydroatlas_Dams_HA_Hydro7.csv" (Caravan); "attributes_other_Dams_HA_Hydro7.csv" (Caravan); 
Caravan Timeseries File Location (Caravan); "Avg_Profile_Changes_Final.csv"(from Prepare_ML_Data_Organize_Temps.ipynb); 
"Combined_Temps_Nodes.csv" (from Combine_All_Temp_Profile_Data); "RTMA_Data_P#.csv" (All outputs from pull); "Daymet_P#.csv" (All outputs from pull); 
"Avg_Q_by_Dam.csv"; "Physiographic_Regions.shp"; "Study_Dams.shp"

Intermediate Outputs: There are several intermediate outputs saved between steps for reference. 

Final Outputs: "Temp_Change_Attributes_All.csv"; "Final_Dam_List.csv"

________________________________________________________________________________________________________________________________________________
