# Heart Disease Risk Classifier

A Flask web app that uses a K-Nearest Neighbors (KNN) model to classify a patient's risk of heart disease as **higher** or **lower** from 13 clinical inputs.

> **Educational project only. This is not medical advice or a diagnostic tool.**

## Features

- Web form grouped into body measurements, blood tests, exercise and ECG, and medical history
- Checks for empty fields before submitting
- Predictions from a saved scikit-learn model

## Tech stack

Python, Flask, scikit-learn, pandas, HTML, CSS and JavaScript.

## Project structure

```
heart-diseases/
├── app.py                # Flask app
├── main.py               # Trains, evaluates and saves the model
├── KNN_Heart_model.pkl   # Trained model
├── requirements.txt      # Dependencies
├── procfile              # Start command for deployment
└── templates/
    └── index.html        # Web page
```

## Getting started

You need Python 3.12 or newer.

```bash
git clone https://github.com/SrujanReddy1122/heart-diseases.git
cd heart-diseases

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser.

`python app.py` runs Flask in debug mode, which is for local development only.

## Model inputs

| Field | Description |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (coded 0–3) |
| `trestbps` | Resting blood pressure (mmHg) |
| `chol` | Serum cholesterol (mg/dL) |
| `fbs` | Fasting blood sugar above 120 mg/dL (1 = yes, 0 = no) |
| `restecg` | Resting ECG result (coded 0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes, 0 = no) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment (coded 0–2) |
| `ca` | Number of major vessels seen on fluoroscopy (0–4) |
| `thal` | Thalassemia test result (coded 0–3) |

The app treats a model output of `0` as higher risk and `1` as lower risk.

## Training the model

The dataset (`heart.csv`) is not included in this repository.

1. Get a copy of `heart.csv` with the 13 columns above, followed by the target column.
2. In `main.py`, change `dataset_path` to the location of your file.
3. Run `python main.py`.

The script uses an 80/20 train-test split (`random_state=42`), prints the accuracy, confusion matrix and classification report, and saves the model to `KNN_Heart_model.pkl`.

## Limitations

- Features are not scaled, so inputs with large values, such as cholesterol, have more influence on KNN predictions.
- The model uses the default settings of `KNeighborsClassifier` (5 neighbors), with no tuning.

## Author

[SrujanReddy1122](https://github.com/SrujanReddy1122)
