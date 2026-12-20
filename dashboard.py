import streamlit as st
import pandas as pd
import joblib # save and load python object

st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #f5fbff 0%,
        #e6f4ff 50%,
        #d6efff 100%
    );
}

</style>
""", unsafe_allow_html=True) #allows Streamlit to display HTML and CSS code as actual design 
# elements instead of showing them as plain text.

# LOAD MODEL AND RESULTS
MODEL_PATH = r"C:\Users\samyu\OneDrive\projects\heart-disease-project\models\heart_disease_model.pkl"
RESULTS_PATH = r"C:\Users\samyu\OneDrive\projects\heart-disease-project\models\model_results.csv"

model = joblib.load(MODEL_PATH)
results_df = pd.read_csv(RESULTS_PATH)

# TITLE
st.title("Heart Disease Risk Prediction")

#st.success("Model loaded successfully.")

# DATASET SUMMARY
st.markdown("""
<style>
.dataset-summary {
    color: grey;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<h2 class="dataset-summary">Dataset Summary</h2>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Usable Respondents", "452,464")
col2.metric("Heart Disease Positive", "42,338")
col3.metric("Heart Disease Negative", "410,126")
col4.metric("Best ROC-AUC", "0.8318")

# MODEL PERFORMANCE
st.header("Model Performance")

st.dataframe(
    results_df,
    use_container_width=True
)

st.subheader("ROC-AUC Comparison")

import altair as alt

chart_data = results_df[["Model", "ROC-AUC"]]

chart = alt.Chart(chart_data).mark_bar().encode(
    x=alt.X("Model:N", title="Model"),
    y=alt.Y(
        "ROC-AUC:Q",
        title="ROC-AUC",
        scale=alt.Scale(domain=[0, 1])
    ),
    tooltip=["Model", "ROC-AUC"]
)

st.altair_chart(chart, use_container_width=True)

# PREDICTION SECTION

st.header("Individual Risk Prediction")

st.write(
    "Enter respondent information below to estimate the predicted "
    "probability of a heart-disease-related outcome."
)

col1, col2 = st.columns(2)
# LEFT COLUMN

with col1:

    genhlth = st.selectbox(
        "General Health",
        [1, 2, 3, 4, 5],
        format_func=lambda x: {
            1: "Excellent",
            2: "Very Good",
            3: "Good",
            4: "Fair",
            5: "Poor"
        }[x]
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=80.0,
        value=25.0
    )

    income = st.selectbox(
        "Income Category",
        [1, 2, 3, 4, 5],
        format_func=lambda x: {
            1: "Below 10,000",
            2: "10,000 to 50,000",
            3: "50,001 to 1,00,000",
            4: "1,00,000 to 10,00,000",
            5: "10,00,001 and above"
        }[x]
    )

    educa = st.selectbox(
        "Education Level",
        [1, 2, 3, 4, 5, 6],
        format_func=lambda x: {
            1: "Never attended school",
            2: "Elementary school",
            3: "Some high school",
            4: "High school graduate",
            5: "Some college or technical school",
            6: "College graduate"
        }[x]
    )

    age_group = st.selectbox(
    "Age Group",
    list(range(1, 14)),
    format_func=lambda x: {
        1: "18-24 years",
        2: "25-29 years",
        3: "30-34 years",
        4: "35-39 years",
        5: "40-44 years",
        6: "45-49 years",
        7: "50-54 years",
        8: "55-59 years",
        9: "60-64 years",
        10: "65-69 years",
        11: "70-74 years",
        12: "75-79 years",
        13: "80 years or older"
    }[x]
)

    sex = st.selectbox(
        "Sex",
        [1, 2],
        format_func=lambda x: "Male" if x == 1 else "Female"
    )

# RIGHT COLUMN
with col2:

    exercise = st.selectbox(
        "Exercise in Past 30 Days",
        [1, 2],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    diabetes = st.selectbox(
        "Diabetes",
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "Yes",
            2: "Yes, during pregnancy",
            3: "No",
            4: "No, borderline"
        }[x]
    )

    kidney = st.selectbox(
        "Kidney Disease",
        [1, 2],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    asthma = st.selectbox(
        "Asthma",
        [1, 2],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    stroke = st.selectbox(
        "History of Stroke",
        [1, 2],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    smoker = st.selectbox(
        "Smoking Status",
        [1, 2, 3, 4],
        format_func=lambda x: {
            1: "Current every day smoker",
            2: "Current occasional smoker",
            3: "Former smoker",
            4: "Never smoker"
        }[x]
    )

# PREDICTION BUTTON

st.divider()

predict_button = st.button(
    "Predict Heart Disease Risk",
    type="primary"
)

if predict_button:

    input_data = pd.DataFrame(
        [{
            "GENHLTH": genhlth,
            "PHYSHLTH": 0,
            "MENTHLTH": 0,
            "EXERANY2": exercise,
            "DIABETE4": diabetes,
            "CHCKDNY2": kidney,
            "ASTHMA3": asthma,
            "CVDSTRK3": stroke,
            "SEXVAR": sex,
            "_AGEG5YR": age_group,

            # BRFSS _BMI5 is BMI multiplied by 100
            "_BMI5": bmi * 100,

            "_SMOKER3": smoker,
            "EDUCA": educa,
            "INCOME3": income
        }]
    )

    probability = model.predict_proba(input_data)[0][1]

    st.header("Prediction Result")

    st.metric(
        "Predicted Probability",
        f"{probability * 100:.2f}%"
    )

    if probability >= 0.5:
        st.error(
            "Higher predicted risk of a heart-disease-related outcome."
        )
    else:
        st.success(
            "Lower predicted risk of a heart-disease-related outcome."
        )

    st.warning(
        "This prediction is for academic/project purposes only "
        "and is not a medical diagnosis."
    )

#python -m streamlit run dashboard.py