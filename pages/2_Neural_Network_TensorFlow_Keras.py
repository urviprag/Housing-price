import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.inspection import permutation_importance

st.title("Neural Network Model using TensorFlow/Keras")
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


# Create Neural Network model
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1)  # Output layer for regression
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

#display
st.subheader("Neural Network Models performance")
st.write("This displays the Mean Squared Error  and R Score of the Neural Network model, evaluating how well the model predicts house prices.")
st.write(f"Neural Network Model - Mean Squared Error: {mse_nn}")
st.write(f"Neural Network Model - R2 Score: {r2_nn}")

# Plot Actual vs Predicted Prices Scatter Plot
st.subheader("Actual vs. Predicted Prices Scatter Plot")
st.write("This graph compares the actual vs predicted house prices, helping us see if the model is making accurate predictions or if there are large deviations.")
fig, ax = plt.subplots()
ax.scatter(y_test, y_pred_nn, color='blue')
ax.plot([0.2e7, 1.2e7], [0.2e7, 1.2e7], color='red', linewidth=2)  # Adjusted x-axis range
ax.set_xlabel('Actual Prices')
ax.set_ylabel('Predicted Prices')
ax.set_title('Neural Network Model - Actual vs Predicted Prices')
ax.set_xticks([0.2e7, 0.4e7, 0.6e7, 0.8e7, 1.0e7, 1.2e7])  # Set x-axis range
st.pyplot(fig)
plt.close(fig)  

# Plot Training History
st.subheader("Training History for Neural Network Model")
st.write("This graph tracks the models learning process over epochs, helping us detect overfitting")
fig, ax = plt.subplots()
ax.plot(history.history['loss'], label='Training Loss')
ax.plot(history.history['val_loss'], label='Validation Loss')
ax.set_xlabel('Epochs')
ax.set_ylabel('Loss')
ax.set_title('Neural Network Model - Training History')
ax.legend()
st.pyplot(fig)
plt.close(fig)  


# Compare the performance of the models and document the findings
results_comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Neural Network'],
    'Mean Squared Error': [mse_linear, mse_nn],
    'R2 Score': [r2_linear, r2_nn]
})

st.subheader("Comparison of Model Performance:")
st.write("This table compares Linear Regression vs. Neural Network models, showing which one performs better based on MSE and Score.")
st.write(results_comparison)