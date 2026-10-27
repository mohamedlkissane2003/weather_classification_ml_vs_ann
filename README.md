# Weather Classification: ML vs ANN

This is a simple Python project that follows five main stages: collect data, cleaning, EDA, ML, and ANN. It collects weather data from Open-Meteo for several Moroccan cities, prepares the data, explores it, and then compares two classification approaches:

- Logistic Regression as a traditional machine learning baseline
- Artificial Neural Network as a neural network approach

At the end, the project displays each model's accuracy and saves the confusion
matrices and ANN training curves as image files.

## Main Workflow

The project is organized into simple Python modules:

- `data_utils.py`: API fetching, cleaning, feature engineering, and EDA plots
- `model_utils.py`: data splitting, model training, evaluation, and model plots
- `main.py`: orchestrates the complete workflow

## Project Idea

The script uses historical/recent weather data for each city and converts `weathercode` into 3 main weather classes:

- `0` clear or mostly clear weather
- `1` partly cloudy or variable weather
- `2` rainy or worse weather

The following features are then used for prediction:

- Temperature
- Humidity
- Wind speed
- Surface pressure
- Cloud cover
- Hour
- Month

## Requirements

- Python 3.9 or later
- Internet connection to fetch data from Open-Meteo

### Required Packages

- `requests`
- `pandas`
- `numpy`
- `seaborn`
- `matplotlib`
- `scipy`
- `scikit-learn`
- `tensorflow`

## Installation

Install the dependencies manually with:

```bash
pip install requests pandas numpy seaborn matplotlib scipy scikit-learn tensorflow
```

## How to Run

Run the project:

```bash
python main.py
```

## Generated Files

When the project runs, it saves CSV files in `data/`:

- `data/weather_raw.csv`
- `data/weather_data_cleaned.csv`
- `data/weather_model_dataset.csv`
- `data/weather_train.csv`
- `data/weather_test.csv`

The EDA plots, confusion matrices, and ANN learning curves are saved in
`plots/`.

During execution, the script will display:

- Data size after collection and cleaning
- Target class distribution
- Logistic Regression results
- ANN results
- Saved confusion matrix for each model
- Saved loss and accuracy curves for the neural network

## Notes

- The scaler is fitted only on the training split to prevent data leakage.
- API failures are reported for each city; the program stops clearly if no city
  returns data.

## License

No license has been specified for this project yet.