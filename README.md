Housing Price Prediction

An interactive multipage Streamlit app that predicts house prices from features such as area, number of bedrooms and bathrooms, furnishing status and nearness to a main road. It compares a linear model, a non-linear model and a neural network on the same data.

Live app: https://housing-price-pqgecg9ebloefkgjrhmeqr.streamlit.app/

About the dataset

housing_prices_dataset.csv contains house sale prices together with each property's features. The dataset is small but challenging because several features are strongly correlated with each other (multicollinearity), which makes it harder for a linear model to separate the effect of each feature.

Categorical yes/no columns (mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea) and furnishingstatus are converted to numbers with label encoding before modelling.

What the app shows
Main page — dataset description, preview and statistical summary
1 · Regression Model — correlation heatmap, Linear Regression vs Random Forest, residual analysis, and feature importance for both models
2 · Neural Network (TensorFlow/Keras) — a feed-forward neural network (64 → 32 → 1 neurons with dropout), actual vs predicted prices, and training history to check for overfitting
3 · Compare Models Performance — Linear Regression, Random Forest and the neural network compared on MSE, MAE and R² in a table and a chart
4 · Visualize — pairplot of the data distributions
Methods
80 / 20 train–test split (random_state=42)
Feature scaling with StandardScaler (on the Regression Model page)
Models: Linear Regression, Random Forest Regressor (100 trees), neural network (Keras)
Evaluation metrics: Mean Squared Error (MSE), Mean Absolute Error (MAE), R² score
Project structure
housing-price-prediction/
├── Main.py                     # Home page
├── vs.py                       # Standalone script version (no Streamlit)
├── housing_prices_dataset.csv
├── requirements.txt
├── README.md
└── pages/
    ├── 1_Regression_Model.py
    ├── 2_Neural_Network_TensorFlow_Keras.py
    ├── 3_Compare_Models_Performance.py
    └── 4_Visulize.py
Running locally

Use Python 3.10–3.12 (TensorFlow does not support newer versions yet).

bash
pip install -r requirements.txt
streamlit run Main.py

To run the standalone script instead:

bash
python vs.py
Built with

Python · Streamlit · pandas · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib · Seaborn


