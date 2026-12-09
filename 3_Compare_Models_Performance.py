import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor




df = pd.read_csv("housing_prices_dataset.csv",delimiter= ',')

# Copy dataset for preprocessing
df_processed = df.copy()

# Encode categorical variables
label_encoders = {}
categorical_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", 
                    "airconditioning", "prefarea", "furnishingstatus"]

for col in categorical_cols:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col])
    label_encoders[col] = le  # Store encoder for later use

# Define feature variables and target variable
X = df_processed.drop(columns=["price"])
y = df_processed["price"]

# Split dataset into training and testing sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Create a linear regression model
linear_regressor = LinearRegression()
linear_regressor.fit(X_train, y_train)

# Predict on the test set
y_pred = linear_regressor.predict(X_test)

# Calculate performance metrics for the linear regression model
mse_linear = mean_squared_error(y_test, y_pred)
r2_linear = r2_score(y_test, y_pred)
lin_mae = mean_absolute_error(y_test, y_pred)


# Train a Random Forest Regressor (non-linear model)
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train, y_train)

# Predictions
y_pred_rf = rf_reg.predict(X_test)

# Evaluate models
rf_mse = mean_squared_error(y_test, y_pred_rf)
rf_r2 = r2_score(y_test, y_pred_rf)
rf_mae = mean_absolute_error(y_test, y_pred_rf)


# Create Neural Network model
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1)  
])


# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# Train the model
history = model.fit(X_train, y_train, epochs=100, validation_data=(X_test, y_test), batch_size=10, verbose=0)


# Predict on the test set using the neural network model
y_pred_nn = model.predict(X_test).flatten()

# Calculate performance metrics for the neural network model
mse_nn = mean_squared_error(y_test, y_pred_nn)
r2_nn = r2_score(y_test, y_pred_nn)
nn_mae = mean_absolute_error(y_test, y_pred_nn)



# Compare the performance of the models and document the findings
results_comparison = pd.DataFrame({
    'Model': ['Linear Regression','RandomForestRegressor', 'Neural Network'],
    'Mean Squared Error': [mse_linear,rf_mse, mse_nn],
    'R2 Score': [r2_linear,rf_r2,  r2_nn],
	'MAE' : [lin_mae, rf_mae, nn_mae ]
})

st.subheader("Comparison of Model Performance:")
st.write("This table compares Linear Regression vs Neural Network models, showing which one performs better based on MSE and R Score.")
st.write(results_comparison)


st.subheader("Graphical Comparison of Model Performance")

# Set up the figure
fig, ax = plt.subplots(figsize=(8, 5))

# Melt the dataframe for better plotting
df_melted = results_comparison.melt(id_vars=['Model'], var_name='Metric', value_name='Value')

# Create bar plot
sns.barplot(x='Model', y='Value', hue='Metric', data=df_melted, palette='coolwarm', ax=ax)
ax.set_title("Comparison of MSE, R Score & MAE")
ax.set_ylabel("Performance Metrics")
ax.set_xlabel("Models")
ax.legend(title="Metric")

# Display the plot
st.pyplot(fig)
plt.close(fig)


