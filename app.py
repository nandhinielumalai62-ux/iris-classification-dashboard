import streamlit as st
import pandas as pd
import os
import joblib

# Import utilities
from utils.preprocessing import build_pipeline, preprocess_live_input
from utils.prediction import train_and_evaluate, predict_species
from utils.visualization import (
    plot_species_distribution, plot_sepal_analysis, 
    plot_petal_analysis, plot_correlation_heatmap, plot_model_comparison
)
from utils.report_generator import generate_prediction_pdf

st.set_page_config(page_title="AI Iris Classifier", page_icon="🌸", layout="wide")

# Load CSS
with open("assets/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/862/862085.png", width=100)
st.sidebar.title("🌸 AI Botany")
st.sidebar.markdown("Classify Iris flowers using 5 advanced Machine Learning models.")

# Main Title
st.title("🌿 Iris Flower Classification Dashboard")

# Caching model training to prevent retraining on every interaction
@st.cache_resource
def load_and_train(dataset_path):
    raw_df = pd.read_csv(dataset_path)
    
    # Adapt to Kaggle dataset formats (like Iris.csv)
    if 'Id' in raw_df.columns:
        raw_df.drop('Id', axis=1, inplace=True)
    
    rename_map = {
        'SepalLengthCm': 'Sepal Length',
        'SepalWidthCm': 'Sepal Width',
        'PetalLengthCm': 'Petal Length',
        'PetalWidthCm': 'Petal Width'
    }
    raw_df.rename(columns=rename_map, inplace=True)
    
    processed_df = build_pipeline(raw_df)
    results = train_and_evaluate(processed_df)
    return raw_df, results

data_path = "dataset/Iris.csv"

if os.path.exists(data_path):
    with st.spinner("Initializing AI Engine and processing dataset..."):
        raw_df, model_results = load_and_train(data_path)
        
    tab1, tab2, tab3 = st.tabs(["📊 Dataset & EDA", "🧠 Model Performance", "✨ Classify Flower"])
    
    with tab1:
        st.subheader("Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Flowers", f"{len(raw_df):,}")
        col2.metric("Features", raw_df.shape[1] - 1)
        col3.metric("Species Classes", raw_df['Species'].nunique())
        col4.metric("Avg Petal Length", f"{raw_df['Petal Length'].mean():.2f} cm")
        
        st.dataframe(raw_df.head(10))
        
        st.markdown("### Exploratory Data Analysis")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_species_distribution(raw_df), use_container_width=True)
            st.plotly_chart(plot_sepal_analysis(raw_df), use_container_width=True)
        with c2:
            st.plotly_chart(plot_petal_analysis(raw_df), use_container_width=True)
            st.plotly_chart(plot_correlation_heatmap(raw_df), use_container_width=True)
            
    with tab2:
        st.subheader("Multi-Class Machine Learning Evaluation")
        st.markdown("Automatically trained **Logistic Regression**, **Decision Tree**, **Random Forest**, **KNN**, and **SVM**.")
        
        # Display best model
        best = model_results.iloc[0]
        st.success(f"🏆 Best Model: **{best['Model']}** with an F1 Score of {best['F1 Score']:.3f} and Accuracy of {best['Accuracy']:.1%}")
        
        st.dataframe(model_results, use_container_width=True)
        st.plotly_chart(plot_model_comparison(model_results), use_container_width=True)
        
    with tab3:
        st.subheader("Classify a New Iris Flower")
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                sepal_len = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
                sepal_wid = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
            with c2:
                petal_len = st.slider("Petal Length (cm)", 1.0, 7.0, 4.3)
                petal_wid = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3)
                
            submit = st.form_submit_button("🚀 Classify Species")
            
        if submit:
            input_dict = {
                'Sepal Length': sepal_len, 'Sepal Width': sepal_wid, 
                'Petal Length': petal_len, 'Petal Width': petal_wid
            }
            
            processed_input = preprocess_live_input(input_dict)
            species, confidence = predict_species(processed_input)
            
            emoji = "🌸"
            if "setosa" in species.lower(): emoji = "🌱"
            elif "virginica" in species.lower(): emoji = "🌺"
            
            st.markdown(f"""
            <div class="result-card">
                <h2>{species.upper()} {emoji}</h2>
                <p><strong>{confidence:.2f}% Confidence</strong></p>
                <p style="font-size: 0.9em; opacity: 0.8;">Based on mathematical petal/sepal ratios</p>
            </div>
            """, unsafe_allow_html=True)
            
            best_model_name = joblib.load('model/model_name.pkl')
            pdf_path = generate_prediction_pdf(input_dict, species, confidence, best_model_name)
            
            with open(pdf_path, "rb") as file:
                st.download_button(
                    label="📥 Download Classification Report (PDF)",
                    data=file,
                    file_name="Iris_Classification_Report.pdf",
                    mime="application/pdf"
                )

else:
    st.warning("Please wait, the Iris dataset was not found.")
