import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Page Configuration
st.set_page_config(page_title="Insurance Predictor", page_icon="💰", layout="wide")
st.markdown("<style>div.block-container{padding-top:2rem;}</style>", unsafe_allow_html=True)

st.title("💰 Medical Insurance Cost Prediction")
st.markdown("---")

def get_data():
    df = pd.read_csv("insurance.csv")
    df['sex'] = df['sex'].map({'male': 1, 'female': 0})
    df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
    return pd.get_dummies(df, columns=['region'], drop_first=True)

df = get_data()

from sklearn.model_selection import train_test_split

def train_model(df):
    X, y = df.drop('charges', axis=1), df['charges']
    # Removing fixed random_state so you can see the accuracy change live
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = RandomForestRegressor(n_estimators=100).fit(X_train, y_train)
    score = model.score(X_test, y_test) * 100
    return model, X.columns, score

model, cols, accuracy = train_model(df)

# UI Layout
col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.subheader("📝 Enter Details")
    c_acc, c_rec = st.columns(2)
    c_acc.metric("Model Accuracy", f"{accuracy:.1f}%")
    c_rec.metric("Data Records", len(df))
    age = st.slider("Age", 1, 100, 25)
    bmi = st.slider("BMI", 10.0, 50.0, 25.0)
    children = st.select_slider("Children/Dependents", options=[0, 1, 2, 3, 4, 5])
    
    sub_c1, sub_c2 = st.columns(2)
    with sub_c1: sex = st.radio("Sex", ["male", "female"])
    with sub_c2: smoker = st.radio("Smoker", ["yes", "no"])
    
    region_options = {
        "India (North)": "northeast",
        "India (South)": "southwest",
        "India (East)": "southeast",
        "India (West)": "northwest",
        "USA (East)": "northeast",
        "USA (West)": "northwest",
        "UK / Europe": "northwest",
        "Asia / Pacific": "southeast"
    }
    
    selected_display_region = st.selectbox("Region", options=list(region_options.keys()))
    region = region_options[selected_display_region]

# Prediction Logic
input_df = pd.DataFrame([[age, 1 if sex == "male" else 0, bmi, children, 1 if smoker == "yes" else 0,
                         region == "northwest", region == "southeast", region == "southwest"]], columns=cols)

# Currency & Market Adjustment
INR_RATE = 83.5
INDIA_ADJUSTMENT = 0.05 # Indian premiums are approx 5% of US costs for middle-class affordability

with col2:
    st.subheader("📊 Results & Analytics")
    if st.button("Generate Prediction", use_container_width=True):
        val_usd = model.predict(input_df)[0]
        # Bringing the price into the real Indian range (Approx ₹5k - ₹50k)
        val_inr = (val_usd * INR_RATE) * INDIA_ADJUSTMENT
        
        st.metric("Estimated Local Annual Premium", f"₹{val_inr:,.0f}", 
                  help="Adjusted for Indian Purchasing Power (PPP)")
        st.success(f"Based on Indian market rates, your premium is roughly **₹{val_inr:,.2f}** per year.")
        
    st.write("---")
    st.write("**Feature Importance** (What drives the cost?)")
    st.bar_chart(pd.Series(model.feature_importances_, index=cols), color="#4a90e2")
    st.info("💡 **Insight:** Smoking status and BMI are usually the strongest predictors of medical costs.")