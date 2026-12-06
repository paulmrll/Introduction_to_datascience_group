# Predicting Road-Icing Risk in Estonia

**Authors:** Paul Morlie, Kota Makabe
**Course:** LTAT.02.002 Introduction to Data Science, Autumn 2026

## Motivation and goal
Icy roads are a serious traffic safety risk. Our goal is to predict, one day
in advance, whether the next day will have conditions favouring road icing
(temperature <= 0 °C and precipitation > 0 mm), using only previous-day
weather data from Estonian weather stations (1991-2026).

## Project Structure

```text
├── homeworks/               # Homework files
├── code_project/           # Source code
│   ├── figures/            # Generated figures
│   ├── main.py             # Main script
|   ├── ...                 # Other python script
│   └── data                # data
└── README.md
```

## Data
- `data_rain.csv`: daily precipitation per station
- `data_temperature.csv`: daily temperature per station
Source: https://www.ilmateenistus.ee/kliima/ajaloolised-ilmaandmed/

## Files
- Homework in the folder : homeworks
- `data_rain.csv`, `data_temperature.csv`: raw data
- `README.md`: this file
- Code of the project in a separate folder with all the python files and the results
  
## How to Run the project code

1. Open your terminal and go to the code folder:

   ```bash
   cd code_project
   ```

2. Run the project:

   ```bash
   python main.py
   ```
   
## How to reproduce the homework
1. Clone the repository and put the two CSV files in the same folder as
   the notebook.
2. Install the requirements: `pip install pandas scikit-learn matplotlib`
3. Open the notebook and run Kernel > Restart & Run All.

## Method and main result
We merged and cleaned the two datasets, split them by time (train: 1991-2020,
test: 2021-2026), and compared a majority-class baseline with a balanced
logistic regression, random forest, and HistGradientBoosting using the previous day's temperature, precipitation
and the month. The model reaches a recall of 0.8677 on freezing-risk days, with a precision of 0.511.

## Limitations
The target is a proxy for icing conditions, not observed road ice.

## Results

- Once the script finishes running, you will find all generated figures in the `figures` folder.
- You can find the prevision for the next days right after running the script at the end.
