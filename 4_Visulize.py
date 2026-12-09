import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns




st.title("Visulize Housing Prices Prediction")
df = pd.read_csv("housing_prices_dataset.csv",delimiter= ',')

st.write("Data Distribution")
fig = sns.pairplot(df)
plt.suptitle('Data Distributions', y=1.02)
st.pyplot(fig)