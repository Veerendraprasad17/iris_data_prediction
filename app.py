import streamlit as st
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import pickle


##Load the model and the scaler
with open("iris_scaler.pkl", "wb") as f:
    scaler = pickle.load(f)

with open("iris_model.pkl", "wb") as f:
    model = pickle.load(f)

st.title("Iris Data prediction App")
st.write("Enter the 4 features of your flower for predicting the flower names")

sepal_length=st.number_input("sepal_length",min_value=0.0)
sepal_width=st.number_input("sepal_width",min_value=0.0)
petal_length=st.number_input("petal_length",min_value=0.0)
petal_width=st.number_input("petal_width",min_value=0.0)

if st.button("Predict"):
    input_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    scaled_features = scaler.transform(input_features)
    prediction = model.predict(scaled_features)
    st.success("The flower name is {}".formatprediction[0]]))