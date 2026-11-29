# Predicting Road-Icing Risk in Estonia

**Authors:** Paul Morlie, Kota Makabe
**Course:** LTAT.02.002 Introduction to Data Science, Autumn 2026

## Motivation and goal
Icy roads are a serious traffic safety risk. Our goal is to predict, one day
in advance, whether the next day will have conditions favouring road icing
(temperature <= 0 °C and precipitation > 0 mm), using only previous-day
weather data from Estonian weather stations (1991-2026).

## Data
- `data_rain.csv`: daily precipitation per station
- `data_temperature.csv`: daily temperature per station
Source: [add source, e.g. Estonian Environment Agency open weather data]

## Files
- `IDS2026_HW10.ipynb`: full analysis (data preparation, modelling,
  evaluation, graphs)
- `data_rain.csv`, `data_temperature.csv`: raw data
- `README.md`: this file

## How to reproduce
1. Clone the repository and put the two CSV files in the same folder as
   the notebook.
2. Install the requirements: `pip install pandas scikit-learn matplotlib`
3. Open the notebook and run Kernel > Restart & Run All.

## Method and main result
We merged and cleaned the two datasets, split them by time (train: 1991-2020,
test: 2021-2026), and compared a majority-class baseline with a balanced
logistic regression using the previous day's temperature, precipitation
and the month. The model reaches a recall of 0.90 on freezing-risk days
(baseline: 0.00), with a precision of 0.38.

## Limitations
The target is a proxy for icing conditions, not observed road ice.
