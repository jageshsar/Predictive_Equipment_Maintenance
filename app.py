import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.dashboard-title {
    font-size: 34px;
    font-weight: 700;
    color: #FFFFFF;
}

.dashboard-subtitle {
    color: #AAB4C3;
    font-size: 16px;
}

.metric-card {
    background-color: #1E293B;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #334155;
}

.metric-title {
    color: #94A3B8;
    font-size: 14px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: bold;
}

.section-heading {
    font-size: 23px;
    font-weight: 600;
    color: #FFFFFF;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():

    failure_model = joblib.load(
        "models/failure_model.pkl"
    )

    failure_type_model = joblib.load(
        "models/failure_type_model.pkl"
    )

    feature_columns = joblib.load(
        "models/feature_columns.pkl"
    )

    return failure_model, failure_type_model, feature_columns


failure_model, failure_type_model, feature_columns = load_models()
# Load saved evaluation metrics
model_metrics = joblib.load(
    "models/model_metrics.pkl"
)

decision_threshold = joblib.load(
    "models/decision_threshold.pkl"
)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("⚙️ Maintenance AI")

st.sidebar.caption(
    "Predictive Equipment Monitoring System"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Prediction Dashboard",
        "Model Insights",
        "Data Analytics"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning Project\n\n"
    "B.Tech CSE | AI & ML"
)


# ==========================================
# PREDICTION DASHBOARD
# ==========================================

if page == "Prediction Dashboard":

    st.markdown(
        '<div class="dashboard-title">'
        'Predictive Equipment Maintenance'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="dashboard-subtitle">'
        'AI-powered machine failure prediction and classification'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # Dashboard metric cards

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">ML Algorithm</div>
            <div class="metric-value">Random Forest</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Prediction Type</div>
            <div class="metric-value">Binary + Multi-label</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Dataset Records</div>
            <div class="metric-value">10,000</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Machine Sensor Configuration")

    st.write(
        "Enter the machine sensor readings to analyze "
        "its operating condition."
    )

    # ======================================
    # SENSOR INPUT FORM
    # ======================================

    with st.form("machine_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Temperature & Speed")

            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=290.0,
                max_value=310.0,
                value=300.0
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=300.0,
                max_value=320.0,
                value=310.0
            )

            rotational_speed = st.number_input(
                "Rotational Speed (RPM)",
                min_value=1000,
                max_value=3000,
                value=1500
            )

        with col2:

            st.markdown("### Mechanical Parameters")

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=100.0,
                value=40.0
            )

            tool_wear = st.number_input(
                "Tool Wear (Minutes)",
                min_value=0,
                max_value=300,
                value=100
            )

            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"]
            )

        submitted = st.form_submit_button(
            "Analyze Machine Condition",
            use_container_width=True
        )

    # ======================================
    # PREDICTION
    # ======================================

    if submitted:

        input_data = pd.DataFrame(
            [[
                air_temp,
                process_temp,
                rotational_speed,
                torque,
                tool_wear,
                machine_type
            ]],
            columns=[
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
                "Type"
            ]
        )

        input_data = pd.get_dummies(
            input_data,
            columns=["Type"],
            dtype=int
        )

        input_data = input_data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Failure prediction

        probability = failure_model.predict_proba(
            input_data
        )[0][1]

        threshold = decision_threshold
        prediction = int(
            probability >= threshold
        )

        st.divider()

        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Model Failure Score",
                f"{probability * 100:.2f}%"
            )

        with result_col2:

            st.metric(
                "Decision Threshold",
                "30%"
            )

        if prediction == 1:

            st.error(
                "⚠️ MACHINE FAILURE PREDICTED"
            )

            st.subheader("Failure Classification")

            failure_predictions = failure_type_model.predict(
                input_data
            )[0]

            failure_names = {
                "TWF": "Tool Wear Failure",
                "HDF": "Heat Dissipation Failure",
                "PWF": "Power Failure",
                "OSF": "Overstrain Failure",
                "RNF": "Random Failure"
            }

            detected = [
                failure_names[name]
                for name, value in zip(
                    ["TWF", "HDF", "PWF", "OSF", "RNF"],
                    failure_predictions
                )
                if value == 1
            ]

            if detected:

                for name in detected:
                    st.warning("⚠️ " + name)

            else:

                st.info(
                    "No specific failure category was identified."
                )

            st.info(
                "Recommendation: Arrange an equipment inspection "
                "and review the sensor readings."
            )

        else:

            st.success(
                "✅ MACHINE OPERATING NORMALLY"
            )

            st.info(
                "Recommendation: Continue regular preventive "
                "maintenance and monitoring."
            )

        st.caption(
            "The failure score is a model estimate, "
            "not a guarantee of actual machine failure."
        )


# ==========================================
# MODEL INSIGHTS
# ==========================================

# ==========================================
# MODEL INSIGHTS
# ==========================================

elif page == "Model Insights":

    st.title("📊 Model Performance Analysis")

    st.write(
        "Evaluation results from the current test-set experiment "
        f"using a decision threshold of {decision_threshold:.2f}."
    )

    st.divider()

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    with metric_col1:
        st.metric(
            "Accuracy",
            f"{model_metrics['accuracy'] * 100:.2f}%"
        )

    with metric_col2:
        st.metric(
            "Precision",
            f"{model_metrics['precision'] * 100:.2f}%"
        )

    with metric_col3:
        st.metric(
            "Recall",
            f"{model_metrics['recall'] * 100:.2f}%"
        )

    with metric_col4:
        st.metric(
            "F1 Score",
            f"{model_metrics['f1_score'] * 100:.2f}%"
        )

    st.divider()

    st.subheader("Confusion Matrix")

    if os.path.exists("models/confusion_matrix.png"):

        st.image(
            "models/confusion_matrix.png",
            use_container_width=True
        )

    st.subheader("Feature Importance")

    if os.path.exists("models/feature_importance.png"):

        st.image(
            "models/feature_importance.png",
            use_container_width=True
        )
# ==========================================
# DATA ANALYTICS
# ==========================================

elif page == "Data Analytics":

    st.title("📈 Exploratory Data Analysis")

    st.write(
        "Visual analysis of the AI4I 2020 "
        "Predictive Maintenance Dataset."
    )

    st.divider()

    graphs = {
        "Machine Failure Distribution": "machine_failure.png",
        "Failure Types": "failure_types.png",
        "Temperature Analysis": "temperature_analysis.png",
        "Torque Analysis": "torque_analysis.png",
        "Tool Wear Analysis": "tool_wear_analysis.png",
        "Correlation Heatmap": "correlation_heatmap.png"
    }

    for title, path in graphs.items():

        if os.path.exists(path):

            st.subheader(title)

            st.image(
                path,
                use_container_width=True
            )

            st.divider()

        else:

            st.warning(
                f"Graph not found: {path}"
            )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.caption(
    "Predictive Maintenance System | Version 2.0"
)

st.caption(
    "Developed as a B.Tech CSE AI & ML Machine Learning Project."
)