import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


st.set_page_config(page_title="Housing Prices Dataset",layout="wide")

st.title("Housing Prices Dataset")

df = pd.read_csv("housing_prices_dataset.csv",delimiter= ',')

#about dataset
st.subheader("About Dataset")
st.write("A simple yet challenging project, to predict the housing price based on certain factors like house area, bedrooms, furnished, nearness to mainroad, etc. The dataset is small yet, it's complexity arises due to the fact that it has strong multicollinearity. Can you overcome these obstacles & build a decent predictive model?")

st.subheader("Dataset Preview")
st.write(df.head())
#st.write(df.info())

st.subheader("Statistical summary of only the numerical columns")
st.write(df.describe())






