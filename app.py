import streamlit as st
import pandas as pd
import joblib
import base64

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def set_png_as_page_bg(png_file):
    bin_str = get_base64_of_bin_file(png_file)
    page_bg_img = f'''
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{bin_str}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    [data-testid="stHeader"] {{
        background-color: rgba(0,0,0,0);
    }}
    /* Style for the explanation cards */
    .explanation-card {{
        background-color: rgba(255, 255, 255, 0.8);
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
        margin-bottom: 10px;
    }}
    </style>
    '''
    st.markdown(page_bg_img, unsafe_allow_html=True)

model = joblib.load("xgboost_diabetes_pipeline.pkl")

FEATURES = [
    'age','alcohol_consumption_per_week','physical_activity_minutes_per_week',
    'diet_score','sleep_hours_per_day','screen_time_hours_per_day','bmi',
    'waist_to_hip_ratio','systolic_bp','diastolic_bp','heart_rate',
    'cholesterol_total','hdl_cholesterol','ldl_cholesterol','triglycerides',
    'gender','ethnicity','education_level','income_level','smoking_status',
    'employment_status','family_history_diabetes','hypertension_history',
    'cardiovascular_history'
]

st.set_page_config(
    page_title="GlucoGuard ",
    page_icon="💉",
    layout="centered"
)

set_png_as_page_bg('Images/bg_01.png')

st.title("💉 GlucoGuard ")
st.write(
    "This tool estimates **diabetes risk** using an AI model trained on "
    "health, lifestyle, and demographic data."
)

st.markdown("---")

with st.expander("Personal Information", expanded=True):
    age = st.number_input("Age (years)", 1, 100, 35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    employment = st.selectbox(
        "Employment Status",
        ["Employed", "Student", "Unemployed", "Retired"]
    )

with st.expander(" Lifestyle Habits"):
    bmi = st.number_input(
        "BMI (Body Mass Index)",
        10.0, 60.0, 25.0,
        help="Calculated from height and weight"
    )
    sleep = st.slider(
        "Sleep Hours per Day",
        0.0, 12.0, 7.0,
        help="Average sleep duration"
    )
    smoking = st.radio(
        "Smoking Status",
        ["Never", "Former", "Current"],
        horizontal=True
    )

with st.expander("Medical History"):
    family_history = st.radio(
        "Family history of diabetes?",
        ["No", "Yes"],
        horizontal=True
    )
    hypertension = st.radio(
        "History of high blood pressure?",
        ["No", "Yes"],
        horizontal=True
    )
    cardio = st.radio(
        "History of heart disease?",
        ["No", "Yes"],
        horizontal=True
    )

st.markdown("---")

if st.button(" Predict My Diabetes Risk", use_container_width=True):
    with st.spinner("Analyzing health data..."):
        data = {col: 0 for col in FEATURES}

        data.update({
            "age": age,
            "bmi": bmi,
            "sleep_hours_per_day": sleep,
            "gender": gender,
            "smoking_status": smoking,
            "employment_status": employment,
            "family_history_diabetes": 1 if family_history == "Yes" else 0,
            "hypertension_history": 1 if hypertension == "Yes" else 0,
            "cardiovascular_history": 1 if cardio == "Yes" else 0,
            "ethnicity": "Other",
            "education_level": "Bachelor",
            "income_level": "Medium"
        })

        df = pd.DataFrame([data])
        prob = float(model.predict_proba(df)[0][1])

    st.subheader("📊 Risk Assessment Result")
    st.progress(prob)

    if prob >= 0.7:
        st.error(f"🔴 **High Risk ({prob:.1%})**")
    elif prob >= 0.4:
        st.warning(f"🟠 **Moderate Risk ({prob:.1%})**")
    else:
        st.success(f"🟢 **Low Risk ({prob:.1%})**")

   
    if prob >= 0.4:
        with st.expander("🧐 Why am I at risk?", expanded=True):
            st.write("Based on your inputs, the following factors contributed significantly to your risk score:")
            
            risk_factors = []
            if bmi > 25: risk_factors.append(f"**High BMI ({bmi}):** Excess weight is a primary driver of insulin resistance.")
            if family_history == "Yes": risk_factors.append("**Genetics:** A family history of diabetes significantly increases susceptibility.")
            if age > 45: risk_factors.append(f"**Age ({age}):** Risk naturally increases as you get older.")
            if hypertension == "Yes": risk_factors.append("**Hypertension:** High blood pressure is often co-morbid with diabetic risk.")
            if sleep < 6: risk_factors.append(f"**Poor Sleep ({sleep}h):** Inadequate sleep affects glucose metabolism.")

            if risk_factors:
                for factor in risk_factors:
                    st.markdown(f"• {factor}")
            else:
                st.write("The AI model identified complex patterns in your overall health profile that suggest increased risk.")

    if prob >= 0.7:
        st.write("We strongly recommend consulting a healthcare professional for further evaluation.")
    elif prob >= 0.4:
        st.write("Improving lifestyle habits such as diet, exercise, and sleep may help reduce risk.")
    else:
        st.write("Your risk is currently low. Continue maintaining a healthy lifestyle.")

    st.caption("⚠️ This prediction is for educational purposes only and is not a medical diagnosis.")