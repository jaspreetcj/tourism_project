import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_prediction_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI Configuration
st.set_page_config(page_title="Tourism Package Purchase Prediction", layout="centered")
st.title("Tourism Package Purchase Prediction")
st.write("""
This application predicts whether a customer will purchase the newly introduced **Wellness Tourism Package**
based on demographic characteristics and customer interaction data.
""")

# Create tabs for structured inputs
tab1, tab2 = st.tabs(["👤 Customer Demographic Profile", "📞 Sales Interaction & Preferences"])

with tab1:
    st.header("Customer Demographics")
    age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly Income (INR)", min_value=0, max_value=1000000, value=25000, step=500)
    city_tier = st.selectbox("City Tier", [1, 2, 3], index=0, help="Tier of the city where the customer lives (1: Metro, 3: Semi-urban/Rural)")
    
with tab2:
    st.header("Sales Interaction & Travel Profile")
    typeof_contact = st.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    preferred_property_star = st.slider("Preferred Hotel Star Rating", min_value=3, max_value=5, value=3, step=1)
    duration_of_pitch = st.number_input("Duration of Pitch (minutes)", min_value=0, max_value=120, value=15, step=1)
    number_of_followups = st.slider("Number of Follow-ups", min_value=0, max_value=10, value=3, step=1)
    pitch_satisfaction_score = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3, step=1)
    number_of_trips = st.number_input("Number of Annual Trips", min_value=0, max_value=20, value=2, step=1)
    number_of_person_visiting = st.number_input("Number of Adults Accompanying", min_value=1, max_value=10, value=2, step=1)
    number_of_children_visiting = st.number_input("Number of Children Accompanying (Age < 5)", min_value=0, max_value=10, value=0, step=1)
    
    st.subheader("Ownership Flags")
    passport = st.checkbox("Holds a valid Passport", value=False)
    own_car = st.checkbox("Owns a Car", value=False)

# --- Assemble & Feature Engineer Input data to match Model expectations ---
# Feature engineering calculations
family_size = number_of_person_visiting + number_of_children_visiting
income_per_person = monthly_income / (family_size + 1)
interaction_density = number_of_followups / (duration_of_pitch + 1)

input_data = pd.DataFrame([{
    'Age': float(age),
    'TypeofContact': typeof_contact,
    'CityTier': int(city_tier),
    'DurationOfPitch': float(duration_of_pitch),
    'Occupation': occupation,
    'Gender': gender,
    'NumberOfPersonVisiting': int(number_of_person_visiting),
    'PreferredPropertyStar': float(preferred_property_star),
    'MaritalStatus': marital_status,
    'NumberOfTrips': float(number_of_trips),
    'Passport': 1 if passport else 0,
    'OwnCar': 1 if own_car else 0,
    'NumberOfChildrenVisiting': float(number_of_children_visiting),
    'Designation': designation,
    'MonthlyIncome': float(monthly_income),
    'PitchSatisfactionScore': int(pitch_satisfaction_score),
    'ProductPitched': product_pitched,
    'NumberOfFollowups': float(number_of_followups),
    'FamilySize': float(family_size),
    'IncomePerPerson': float(income_per_person),
    'InteractionDensity': float(interaction_density)
}])

# Predict Button Action
st.markdown("--- ")
if st.button("Predict Purchase Likelihood", type="primary"):
    try:
        # Generate prediction class and probabilities
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0][1]
        
        st.subheader("Prediction Results")
        
        # Standard progress bar displaying confidence metric
        st.progress(float(prediction_proba))
        
        if prediction == 1:
            st.success(f"🎯 **Highly Likely to Purchase!** Confidence level is **{prediction_proba * 100:.2f}%**.")
            st.balloons()
        else:
            st.info(f"⚠️ **Unlikely to Purchase.** Confidence level is only **{prediction_proba * 100:.2f}%**.")
            
    except Exception as e:
        st.error(f"An error occurred while generating prediction: {e}")
