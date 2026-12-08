import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import seaborn as sns

st.title("Linear & Non-linear Regression Analysis Model")
df = pd.read_csv("housing_prices_dataset.csv",delimiter= ',')


# Copy dataset for preprocessing
#df_processed = df.copy()

# Transform categorical variables into numerical
label_encoders = {}
categorical_columns = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']
for column in categorical_columns:
    label_encoders[column] = LabelEncoder()
    df[column] = label_encoders[column].fit_transform(df[column])  

# Define feature variables and target variable
X = df.drop(columns=['price'])
y = df['price']



# Split dataset into training and testing sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test = pd.DataFrame(X_test_scaled, columns=X.columns)

#***********************************


# Correlation Heatmap
st.subheader("Feature Correlation Heatmap")
st.write("A correlation heatmap helps visualize relationships between numerical features, identify highly correlated variables, guide feature selection by removing redundancies, and detect multi-collinearity that can impact regression models")
fig_corr, ax_corr = plt.subplots(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax_corr)
st.pyplot(fig_corr)

st.subheader("Splitting the dataset into training and testing sets")
st.write("We split the dataset into training (80 percent) and testing (20 percent) sets to ensure that our model learns patterns from one part of the data and is tested on unseen data for accuracy. This prevents overfitting, helps evaluate performance using metrics like MSE and R Score, and ensures the model generalizes well. After splitting, we scale the features for better model performance. This step is a standard practice in machine learning to create reliable models.")



#linear regression
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)


# Predictions
y_pred_lin = lin_reg.predict(X_test)

# Evaluate models
lin_mse = mean_squared_error(y_test, y_pred_lin)
lin_r2 = r2_score(y_test, y_pred_lin)
lin_mae = mean_absolute_error(y_test, y_pred_lin)

# Display results
#st.subheader("Linear Regression Model")
#st.write(f"Mean Squared Error: {lin_mse}")
#st.write(f"R Score: {lin_r2}")


#***********************************

# Train a Random Forest Regressor (non-linear model)
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train, y_train)

# Predictions
y_pred_rf = rf_reg.predict(X_test)

# Evaluate models
rf_mse = mean_squared_error(y_test, y_pred_rf)
rf_r2 = r2_score(y_test, y_pred_rf)
rf_mae = mean_absolute_error(y_test, y_pred_rf)



# Display results
#st.subheader("Non-Linear Regression Model")
#st.write(f"Mean Squared Error: {rf_mse}")
#st.write(f"R Score: {rf_r2}")

#***********************************


# Model Comparison 
st.subheader("Model Comparison")
st.write("Model Comparison helps evaluate performance by comparing errors (MSE, MAE) and accuracy (R Score), allowing us to visualize which model (Linear Regression or Random Forest) makes better predictions")

st.write("Linear Regression")
st.write("Linear Regression predicts trends and relationships between features and the target variable to estimate future values")
st.write(f" - Mean Squared Error: {lin_mse}")
st.write(f" - R Score: {lin_r2}")
st.write(f" - Mean Absolute Error: {lin_mae}")

st.write("Random Forest Regressor")
st.write("Random Forest Regressor predicts outcomes by averaging multiple decision trees, capturing complex patterns and reducing overfitting for more accurate results")
st.write(f" - Mean Squared Error: {rf_mse}")
st.write(f" - RScore: {rf_r2}")
st.write(f" - Mean Absolute Error: {rf_mae}")

# Residual Analysis 
st.subheader("Residual Analysis")
st.write("This residual plot helps evaluate how well the models (Random Forest & Linear Regression) are predicting and whether there is a pattern in the errors.")
fig, ax = plt.subplots()
ax.scatter(y_test, y_test - y_pred_rf, alpha=0.5, label="Random Forest Residuals")
ax.scatter(y_test, y_test - y_pred_lin, alpha=0.5, color='r', label="Linear Regression Residuals")
ax.axhline(y=0, color='black', linestyle='--')
ax.set_xlabel("Actual Prices")
ax.set_ylabel("Residuals")
ax.legend()
st.pyplot(fig)

# Display feature importance for Linear Regression Model
st.subheader("Feature Importance for Linear Regression Model")
st.write("Feature Importance for Linear Regression shows how much each feature impacts the target variable, helping identify the most influential factors in predictions")

feature_importance_linear = pd.Series(lin_reg.coef_, index=X.columns).sort_values(ascending=False)

st.write(feature_importance_linear)

# Display feature importance for Random Forest Regression Model
st.subheader("Feature Importance for Random Forest Model")
#st.write("Some features may have a higher impact on predictions")
st.write("Feature Importance for Random Forest ranks features based on their contribution to predictions, highlighting the most influential factors in the model")

feature_importance_rf = pd.Series(rf_reg.feature_importances_, index=X.columns).sort_values(ascending=False)
fig_feat, ax_feat = plt.subplots()
feature_importance_rf.plot(kind='bar', ax=ax_feat, color='teal')
ax_feat.set_title("Feature Importance")
ax_feat.set_ylabel("Importance Score")
st.pyplot(fig_feat)
