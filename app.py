import streamlit as st
import pandas as pd
import joblib
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="🎬",
    layout="wide"
)
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
if "history" not in st.session_state:
    st.session_state.history = []
st.title("🎬 Sentiment Analysis Dashboard")
st.markdown("---")
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🏠 Home",
        "🔍 Prediction",
        "📊 Analytics",
        "ℹ️ About"
    ]
)
with tab1:
    st.header("Project Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Dataset Size", "50,000")
    with col2:
        st.metric("Vocabulary Size", "5000")
    with col3:
        st.metric("Models Compared", "3")
    st.write("""
    This project predicts whether a movie review is
    Positive or Negative using Machine Learning.
    Models Used:
    • Logistic Regression
    • Naive Bayes
    • Random Forest
    NLP Technique:
    • TF-IDF Vectorization
    """)
with tab2:
    st.header("Predict Sentiment")
    review = st.text_area(
        "Enter Movie Review",
        height=150
    )
    if st.button("Predict Sentiment"):
        if review.strip() == "":
            st.warning("Please enter a review.")
        else:
            transformed = vectorizer.transform([review])
            prediction = model.predict(transformed)[0]
            probabilities = model.predict_proba(
                transformed
            )[0]
            positive_prob = probabilities[1] * 100
            negative_prob = probabilities[0] * 100
            confidence = max(
                positive_prob,
                negative_prob
            )
            if prediction == 1:
                st.success("Positive Review 😊")
            else:
                st.error("Negative Review 😞")
            st.write(
                f"Confidence Score: {confidence:.2f}%"
            )
            st.progress(int(confidence))
            st.write(
                f"Positive Probability: {positive_prob:.2f}%"
            )
            st.write(
                f"Negative Probability: {negative_prob:.2f}%"
            )
            st.session_state.history.append(
                {
                    "Review": review[:60],
                    "Prediction":
                    "Positive" if prediction == 1 else "Negative",
                    "Confidence":
                    round(confidence, 2)
                }
            )
    if len(st.session_state.history) > 0:
        st.subheader("Prediction History")
        history_df = pd.DataFrame(
            st.session_state.history
        )
        st.dataframe(
            history_df,
            use_container_width=True
        )
with tab3:
    st.header("Analytics")
    try:
        metrics = pd.read_csv(
            "model_metrics.csv"
        )
        st.subheader("Model Performance")
        st.dataframe(
            metrics,
            use_container_width=True
        )
        st.bar_chart(
            metrics.set_index("Model")
        )
        best_model = metrics.loc[
            metrics["Accuracy"].idxmax()
        ]
        st.success(
            f"Best Model: {best_model['Model']} ({best_model['Accuracy']})"
        )
    except:
        st.warning(
            "Run train_model.py first."
        )
with tab4:
    st.header("About Project")
    st.write("""
    ### Technologies Used
    - Python
    - Pandas
    - NumPy
    - Scikit-Learn
    - Streamlit
    - TF-IDF
    ### Features
    ✅ Sentiment Prediction
    ✅ Confidence Score
    ✅ Prediction History
    ✅ Analytics Dashboard
    ✅ Model Comparison
    ### Dataset
    IMDb Dataset of 50,000 Movie Reviews
    """)