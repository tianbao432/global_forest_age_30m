# Global Forest Age Mapping – Code

This repository contains the Python and R scripts used to produce and evaluate the global forest age map for 2020 at 30 m resolution.

## Code Structure

| Directory | Description |
|---|---|
| `01_data_preparation/` | Ecoregion delineation, forest plot data preparation, predictor extraction, and independent validation sample selection. |
| `02_model_training_and_mapping/` | AGB downscaling, XGBoost model training, and forest age prediction. |
| `03_map_integration/` | Disturbance-based recovery age estimation and integration of forest age maps. |
| `04_visualization/` | Scripts for generating Figures 1–9. |

## Usage
Run the scripts in the order of the four directories:

1. **Data preparation:** Prepare forest plot observations, environmental predictors, and validation datasets.
2. **Model training and mapping:** Train forest age models and generate predicted age maps.
3. **Map integration:** Combine model predictions with disturbance-derived forest ages.
4. **Visualization:** Generate maps, validation figures, and comparisons with existing forest age products.
