import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
#from tensorflow import keras
#from tensorflow.keras.models import Sequential
#from tensorflow.keras.layers import Dense, Dropout


# Load the dataset
df = pd.read_csv('housing_prices_dataset.csv')

# Display the first few rows of the dataset
print(df.head())

# Transform categorical variables into numerical
label_encoders = {}
categorical_columns = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']

for column in categorical_columns:
    label_encoders[column] = LabelEncoder()
    df[column] = label_encoders[column].fit_transform(df[column])

# Define independent variables (features) and dependent variable (target)
X = df.drop(columns=['price'])
y = df['price']

# Split the dataset into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a linear regression model
linear_regressor = LinearRegression()
linear_regressor.fit(X_train, y_train)

# Predict on the test set
y_pred = linear_regressor.predict(X_test)

# Calculate performance metrics for the linear regression model
mse_linear = mean_squared_error(y_test, y_pred)
r2_linear = r2_score(y_test, y_pred)

print(f"Linear Regression Model - Mean Squared Error: {mse_linear}")
print(f"Linear Regression Model - R^2 Score: {r2_linear}")

# Plotting the results for Linear Regression Model
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, color='blue')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linewidth=2)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Linear Regression Model - Actual vs Predicted Prices')
plt.show()

# Display feature importance for Linear Regression Model
feature_importance_linear = pd.Series(linear_regressor.coef_, index=X.columns).sort_values(ascending=False)
print("Feature Importance for Linear Regression Model:")
print(feature_importance_linear)

# Neural Network Model using TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Create a neural network model
nn_model = Sequential()
nn_model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
nn_model.add(Dense(32, activation='relu'))
nn_model.add(Dense(1))

# Compile the model
nn_model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
history = nn_model.fit(X_train, y_train, epochs=100, batch_size=10, validation_split=0.2)

# Predict on the test set using the neural network model
y_pred_nn = nn_model.predict(X_test).flatten()

# Calculate performance metrics for the neural network model
mse_nn = mean_squared_error(y_test, y_pred_nn)
r2_nn = r2_score(y_test, y_pred_nn)

print(f"Neural Network Model - Mean Squared Error: {mse_nn}")
print(f"Neural Network Model - R^2 Score: {r2_nn}")

# Plotting the results for Neural Network Model
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_nn, color='blue')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linewidth=2)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Neural Network Model - Actual vs Predicted Prices')
plt.show()

# Plotting training history for Neural Network Model
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Neural Network Model - Training History')
plt.legend()
plt.show()
