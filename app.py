
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD FILES ----------------

@st.cache_data
def load_data():
    return pd.read_csv("Telco-Customer-Churn.csv")

@st.cache_resource
def load_model():
    return joblib.load("customer_churn_model.pkl")

@st.cache_resource
def load_columns():
    original = joblib.load("original_columns.pkl")
    features = joblib.load("feature_columns.pkl")
    return original, features

df = load_data()
model = load_model()
original_columns, feature_columns = load_columns()

# ---------------- SIDEBAR ----------------

st.sidebar.title("📊 Customer Churn")
st.sidebar.write("DATHEON Internship Project")
st.sidebar.info("Machine Learning Classification")

# ---------------- MAIN TITLE ----------------

st.title("📊 Customer Churn Prediction")
st.write(
    "An interactive Machine Learning application "
    "to analyze and predict telecom customer churn."
)

st.divider()

# ---------------- WEBSITE TABS ----------------

home, dataset, eda, performance, importance, prediction = st.tabs([
    "🏠 Home",
    "📁 Dataset",
    "📈 EDA",
    "🤖 Model Performance",
    "⭐ Feature Importance",
    "🔮 Prediction"
])

# ---------------- HOME PAGE ----------------

with home:

    st.header("Welcome to Customer Churn Prediction")

    st.write("""
    Customer churn happens when customers stop using a company's services.

    This project uses Machine Learning to identify customers
    who may leave a telecom company.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", len(df))
    col2.metric("Total Features", len(original_columns))
    col3.metric(
        "Churn Rate",
        f"{(df['Churn'].eq('Yes').mean() * 100):.1f}%"
    )

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyze customer information.
    - Identify patterns related to customer churn.
    - Handle class imbalance using SMOTE.
    - Train Random Forest and XGBoost models.
    - Evaluate models using classification metrics.
    - Predict whether a customer is likely to churn.
    """)

# ---------------- DATASET PAGE ----------------

with dataset:

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(info_df, use_container_width=True)

# ---------------- EDA PAGE ----------------

with eda:

    st.header("Exploratory Data Analysis")

    st.subheader("Customer Churn Distribution")

    churn_counts = df["Churn"].value_counts()
    st.bar_chart(churn_counts)

    st.subheader("Contract Type vs Churn")

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"]
    )

    st.bar_chart(contract_churn)

    st.subheader("Internet Service vs Churn")

    internet_churn = pd.crosstab(
        df["InternetService"],
        df["Churn"]
    )

    st.bar_chart(internet_churn)

    st.subheader("Average Tenure by Churn")

    tenure_data = df.groupby("Churn")["tenure"].mean()
    st.bar_chart(tenure_data)

    st.subheader("Monthly Charges Distribution")

    st.bar_chart(
        df["MonthlyCharges"].value_counts(
            bins=20
        ).sort_index()
    )

# ---------------- MODEL PERFORMANCE ----------------

with performance:

    st.header("Model Performance")

    st.write(
        "The following results are from the corrected "
        "cross-validation procedure."
    )

    results = pd.DataFrame({
        "Model": [
            "Corrected Random Forest",
            "Corrected XGBoost"
        ],
        "Accuracy": [0.762, 0.761],
        "Precision": [0.539, 0.537],
        "Recall": [0.698, 0.722],
        "F1 Score": [0.608, 0.616],
        "ROC-AUC": [0.830, 0.833]
    })

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.1%}",
            "Precision": "{:.1%}",
            "Recall": "{:.1%}",
            "F1 Score": "{:.1%}",
            "ROC-AUC": "{:.1%}"
        }),
        use_container_width=True
    )

    st.subheader("Accuracy Comparison")

    st.bar_chart(
        results.set_index("Model")[["Accuracy"]]
    )

    st.subheader("F1 Score Comparison")

    st.bar_chart(
        results.set_index("Model")[["F1 Score"]]
    )

    st.success(
        "Corrected XGBoost was selected as the preferred model "
        "because it achieved the highest Recall, F1 Score "
        "and ROC-AUC among these two models."
    )

# ---------------- FEATURE IMPORTANCE ----------------

with importance:

    st.header("Important Features")

    try:
        classifier = model.named_steps["classifier"]

        importance_values = classifier.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": importance_values
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        st.subheader("Top 10 Important Features")

        st.bar_chart(
            importance_df.head(10).set_index("Feature")
        )

        st.dataframe(
            importance_df,
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Could not load feature importance: {e}")

# ---------------- CUSTOMER PREDICTION ----------------

with prediction:

    st.header("Predict Customer Churn")

    st.write(
        "Enter the customer's details below to predict "
        "whether the customer is likely to leave."
    )

    category_options = {
        "gender": ["Female", "Male"],
        "Partner": ["No", "Yes"],
        "Dependents": ["No", "Yes"],
        "PhoneService": ["No", "Yes"],
        "MultipleLines": ["No phone service", "No", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "Yes", "No internet service"],
        "OnlineBackup": ["No", "Yes", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["No", "Yes", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["No", "Yes"],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    }

    with st.form("customer_form"):

        st.subheader("Customer Information")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender", category_options["gender"]
            )

            SeniorCitizen = st.selectbox(
                "Senior Citizen", [0, 1]
            )

            Partner = st.selectbox(
                "Partner", category_options["Partner"]
            )

            Dependents = st.selectbox(
                "Dependents", category_options["Dependents"]
            )

            tenure = st.number_input(
                "Tenure (months)", 0, 72, 12
            )

            PhoneService = st.selectbox(
                "Phone Service", category_options["PhoneService"]
            )

            MultipleLines = st.selectbox(
                "Multiple Lines", category_options["MultipleLines"]
            )

            InternetService = st.selectbox(
                "Internet Service", category_options["InternetService"]
            )

            OnlineSecurity = st.selectbox(
                "Online Security", category_options["OnlineSecurity"]
            )

        with col2:
            OnlineBackup = st.selectbox(
                "Online Backup", category_options["OnlineBackup"]
            )

            DeviceProtection = st.selectbox(
                "Device Protection", category_options["DeviceProtection"]
            )

            TechSupport = st.selectbox(
                "Tech Support", category_options["TechSupport"]
            )

            StreamingTV = st.selectbox(
                "Streaming TV", category_options["StreamingTV"]
            )

            StreamingMovies = st.selectbox(
                "Streaming Movies", category_options["StreamingMovies"]
            )

            Contract = st.selectbox(
                "Contract", category_options["Contract"]
            )

            PaperlessBilling = st.selectbox(
                "Paperless Billing", category_options["PaperlessBilling"]
            )

            PaymentMethod = st.selectbox(
                "Payment Method", category_options["PaymentMethod"]
            )

            MonthlyCharges = st.number_input(
                "Monthly Charges", min_value=0.0,
                max_value=1000.0, value=70.0
            )

            TotalCharges = st.number_input(
                "Total Charges", min_value=0.0,
                max_value=100000.0, value=840.0
            )

        submit = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submit:

        input_data = {
            "gender": gender,
            "SeniorCitizen": SeniorCitizen,
            "Partner": Partner,
            "Dependents": Dependents,
            "tenure": tenure,
            "PhoneService": PhoneService,
            "MultipleLines": MultipleLines,
            "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity,
            "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection,
            "TechSupport": TechSupport,
            "StreamingTV": StreamingTV,
            "StreamingMovies": StreamingMovies,
            "Contract": Contract,
            "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges
        }

        input_df = pd.DataFrame(
            [input_data],
            columns=original_columns
        )

        categorical_columns = list(category_options.keys())

        # Keep the same category order as training
        for column in categorical_columns:
            input_df[column] = pd.Categorical(
                input_df[column],
                categories=sorted(category_options[column])
            )

        input_encoded = pd.get_dummies(
            input_df,
            columns=categorical_columns,
            drop_first=True,
            dtype=int
        )

        # Match the training columns and their order
        input_encoded = input_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        result = model.predict(input_encoded)[0]
        probability = model.predict_proba(input_encoded)[0][1]

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        if result == 1:
            st.error(
                "⚠️ This customer is predicted to CHURN."
            )
        else:
            st.success(
                "✅ This customer is predicted to STAY."
            )

        st.progress(float(probability))

        st.caption(
            "The probability represents the model's estimated "
            "probability of churn. Predictions are not guaranteed."
        )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Customer Churn Prediction | DATHEON Internship Project"
)
