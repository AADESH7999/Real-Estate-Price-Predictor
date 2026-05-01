import streamlit as st
import pandas as pd
import joblib


# background image 
import base64

def set_background_local():
    with open("app/dubai.png", "rb") as f:
        data = f.read()

    encoded = base64.b64encode(data).decode()
    bg_image = f"data:image/png;base64,{encoded}"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background:
                linear-gradient(rgba(0,0,0,0.75), rgba(0,0,0,0.75)),
                url("{bg_image}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
set_background_local()

# Load trained model
model = joblib.load("models/real_estate_model.pkl")

# Load feature columns used during training
model_columns = joblib.load("models/model_columns.pkl")

st.title("Real Estate Price Predictor & Investment Analyzer")

#sidebar performance section
st.sidebar.title("Model Insights")

st.sidebar.markdown("""
**Model Used:** Random Forest  
**R² Score:** 0.73  
**MAE:** ~25 Lakhs  

""")

# User Inputs
total_sqft = st.number_input("Total Square Feet", min_value=300, max_value=10000, value=1000)
bath = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)
bhk = st.number_input("BHK", min_value=1, max_value=10, value=2)

# Extract location names from saved model columns
locations = [col.replace("location_", "") for col in model_columns if "location_" in col]

location = st.selectbox("Location", locations)

if st.button("Predict Price"):

    # Create empty dataframe with correct columns
    input_df = pd.DataFrame(columns=model_columns)
    input_df.loc[0] = 0

    input_df.at[0, "total_sqft"] = total_sqft
    input_df.at[0, "bath"] = bath
    input_df.at[0, "bhk"] = bhk

    loc_column = "location_" + location
    if loc_column in input_df.columns:
        input_df.at[0, loc_column] = 1

    prediction = model.predict(input_df)[0]

    # SAVE prediction
    st.session_state["prediction"] = prediction

    if "prediction" in st.session_state:
     st.success(f"Estimated Price: {round(st.session_state['prediction'], 2)} Lakhs")


#Investment Analyzer
#Separate Sections Properly
st.divider()
st.header("Investment Analysis")

down_payment = st.number_input("Down Payment (Lakhs)", min_value=0.0, value=10.0)
interest_rate = st.number_input("Loan Interest Rate (%)", min_value=1.0, value=8.5)
loan_years = st.number_input("Loan Tenure (Years)", min_value=1, value=20)
monthly_rent = st.number_input("Expected Monthly Rent (₹)", min_value=0, value=15000)

if st.button("Analyze Investment"):

    property_price_lakh = st.session_state["prediction"]
    property_price = property_price_lakh * 100000  # convert to rupees

    down_payment_rupees = down_payment * 100000
    loan_amount = property_price - down_payment_rupees

    # EMI Calculation
    r = interest_rate / (12 * 100)
    n = loan_years * 12

    emi = loan_amount * r * (1 + r)**n / ((1 + r)**n - 1)

    annual_rent = monthly_rent * 12
    rental_yield = (annual_rent / property_price) * 100

    five_year_rent = annual_rent * 5
    five_year_emi = emi * 12 * 5

    net_profit_5yr = five_year_rent - five_year_emi

    st.write(f"Loan Amount: ₹{loan_amount:,.2f}")
    st.write(f"Monthly EMI: ₹{emi:,.2f}")
    st.write(f"5-Year Net Profit: ₹{net_profit_5yr:,.2f}")

# Visualization for EMI vs Rent
import matplotlib.pyplot as plt

st.subheader("EMI vs Monthly Rent Comparison")

#cahrt styling
fig, ax = plt.subplots()
bars = ax.bar(["Monthly EMI", "Monthly Rent"], [emi, monthly_rent])
ax.set_ylabel("Amount (₹)")
ax.set_title("EMI vs Monthly Rent")
st.pyplot(fig)

if rental_yield > 3:
        st.success("Investment Rating: Good Investment ✅")
elif rental_yield > 2:
        st.warning("Investment Rating: Moderate Investment ⚠️")
else:
       st.error("Investment Rating: High Risk Investment ❌") 