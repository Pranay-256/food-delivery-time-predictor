# 🍕 Food Delivery Time Predictor

A machine learning web app that estimates food delivery time (in minutes) from order, road and weather conditions, using a **Random Forest Regressor** and **Streamlit**.

### 🔗 [Try the live app](https://food-delivery-estimated-time-predictor.streamlit.app/)

---

## 📌 Overview

Large delivery platforms can afford advanced logistics software, but small restaurants, cafés and local businesses often cannot. This project gives them a simple way to estimate delivery times, using either the pre-trained models or models trained on their own delivery data.

## ✨ Features

- **Two models to choose from:** all 7 features, or only the 4 statistically significant ones.
- **Bring your own dataset:** upload a CSV and get models trained on your data.
- **Automatic data cleaning:** handles blank values, junk entries (`--`, `?`, `unknown`) and duplicate rows in uploads.
- **Data quality report:** distributions, box plots, heatmaps, correlations and plain-English insights.
- **CSV templates:** download an empty template or a filled sample.

## 🔄 Project Workflow

![Project workflow: input, processing and output](images/image_1.png)

## 🧭 Application Structure

![Structure of the Streamlit application](images/image_2.png)

## 📊 Dataset

The models use the [Food Delivery Time Prediction dataset](https://www.kaggle.com/datasets/denkuznetz/food-delivery-time-prediction) from Kaggle (1,000 records).

| Column | Description |
|---|---|
| `Order_ID` | Order identifier (not used for modelling) |
| `Distance_km` | Delivery distance in km |
| `Weather` | Clear, Foggy, Rainy, Snowy or Windy |
| `Traffic_Level` | Low, Medium or High |
| `Time_of_Day` | Morning, Afternoon, Evening or Night |
| `Vehicle_Type` | Bike, Car or Scooter |
| `Preparation_Time_min` | Food preparation time in minutes |
| `Courier_Experience_yrs` | Courier experience in years |
| `Delivery_Time_min` | **Target:** delivery time in minutes |

**Preprocessing:** missing categorical values are filled with the mode, missing courier experience with the median, `Order_ID` is dropped and categorical columns are label encoded.

## 🔍 Exploratory Data Analysis

### Delivery time distribution

![Distribution of delivery time](images/image_3.png)

### Distance vs. delivery time

Distance is the strongest driver of delivery time (r = 0.84).

![Distance vs delivery time](images/image_4.png)

### Impact of categorical factors

Traffic level and weather matter far more than vehicle type or time of day.

![Impact of each categorical factor](images/image_5.png)

### Delivery time by weather

![Box plot of delivery time by weather](images/image_6.png)

### Weather and vehicle type combined

![Heatmap of average delivery time by weather and vehicle type](images/image_7.png)

## 🧪 Feature Selection

Numerical features were tested with **Pearson correlation** and categorical features with **One-Way ANOVA** (significance level 0.05).

| Feature | Test | p-value | Selected |
|---|---|---|---|
| Distance | Pearson | < 0.0001 | ✅ |
| Weather | ANOVA | < 0.0001 | ✅ |
| Traffic Level | ANOVA | < 0.0001 | ✅ |
| Preparation Time | Pearson | < 0.0001 | ✅ |
| Courier Experience | Pearson | 0.1673 | ❌ |
| Vehicle Type | ANOVA | 0.7120 | ❌ |
| Time of Day | ANOVA | 0.9288 | ❌ |

## 🏆 Model Performance

The data was split 80:20 (`random_state=42`). Both Random Forest models use the default 100 trees.

| Model | MAE (min) | MSE | RMSE (min) | R² |
|---|---|---|---|---|
| Decision Tree (baseline) | 4.79 | 38.28 | 6.19 | 0.92 |
| Random Forest (7 features) | 3.72 | 24.67 | 4.97 | 0.95 |
| **Random Forest (4 features)** | **3.56** | **21.79** | **4.67** | **0.96** |

The smaller model performed slightly better than the full one on this test set.

![Model performance comparison](images/image_8.png)

## 🖥️ App Screenshots

### Test The Model

![Test The Model tab](images/image_9.png)

### Try With Your Own Dataset

![Try With Your Own Dataset tab](images/image_10.png)

## 📤 Using Your Own Dataset

1. Open the **Try With Your Own Dataset** tab.
2. Download the empty template (or the sample CSV).
3. Fill one row per delivery, keeping the column names unchanged.
4. Upload the CSV. At least 30 valid rows are required; 200 or more is recommended.
5. Choose all features or the best features and predict.

## 🛠️ Tech Stack

Python · Pandas · NumPy · SciPy · Scikit-learn · Matplotlib · Seaborn · Streamlit

## 📁 Project Structure

```
├── app.py                      # Main Streamlit application
├── custom_dataset_tab.py       # "Try With Your Own Dataset" tab
├── ml_pipeline.py              # Cleaning, feature selection and training
├── eda_engine.py               # Data quality report
├── Food_Delivery_Time_Prediction_model.ipynb
├── Food_Delivery_Times.csv     # Training dataset
├── testing.csv                 # Sample CSV offered for download
├── rf_model.pkl                # All-features model
├── rf_model_best.pkl           # Best-features model
├── label_encoders.pkl
├── best_features.json
├── requirements.txt
└── images/                     # README images
```

## 🚀 Run Locally

Requires Python 3.9 or higher.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
streamlit run app.py
```
## 👤 Maintainer

**Pranay Jha**
