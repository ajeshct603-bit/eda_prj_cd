
import streamlit as st
import pandas as pd
import pickle

# Page Configuration
st.set_page_config(
    page_title="Retail Sales Prediction",
    page_icon="🛍️",
    layout="centered"
)

# Load Trained Model
with open("retail_eda_dataset_20000.pkl", "rb") as file:
    model = pickle.load(file)

# Application Title
st.title("🛍️ Retail Sales Prediction")

st.write(
    "Enter customer and purchase details "
    "to predict the total sales amount."
)

st.divider()

# Customer Details
st.subheader("👤 Customer Details")

age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=25
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

city = st.selectbox(
    "City",
    [
        "Kannur",
        "Palakkad",
        "Kozhikode",
        "Thrissur",
        "Trivandrum",
        "Alappuzha",
        "Kochi",
        "Kollam"
    ]
)

st.divider()

# Purchase Details
st.subheader("🛒 Purchase Details")

product_category = st.selectbox(
    "Product Category",
    [
        "Electronics",
        "Clothing",
        "Groceries",
        "Furniture",
        "Books",
        "Beauty",
        "Sports"
    ]
)

quantity = st.number_input(
    "Quantity",
    min_value=1,
    value=1
)

unit_price = st.number_input(
    "Unit Price (₹)",
    min_value=0.0,
    value=1000.0
)

discount_percent = st.number_input(
    "Discount Percentage",
    min_value=0.0,
    max_value=100.0,
    value=5.0
)

purchase_date = st.date_input(
    "Purchase Date"
)

st.divider()

# Prediction Button
if st.button("🔮 Predict Sales", use_container_width=True):

    # Extract Date Features
    year = purchase_date.year
    month = purchase_date.month
    day = purchase_date.day

    # Create Input Data
    input_data = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "City": [city],
        "Product_Category": [product_category],
        "Quantity": [quantity],
        "Unit_Price": [unit_price],
        "Discount_Percent": [discount_percent],
        "Year": [year],
        "Month": [month],
        "Day": [day]
    })

    # One-Hot Encoding
    input_data = pd.get_dummies(
        input_data,
        drop_first=True
    )

    # Match Training Features
    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Predict Sales
    prediction = model.predict(input_data)

    # Display Result
    st.success("Prediction Completed!")

    st.metric(
        "Predicted Sales Amount",
        f"₹ {prediction[0]:,.2f}"
    )

    st.info(
        "Prediction generated using the trained "
        "Linear Regression model."
    )
