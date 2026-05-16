# Iris Flower Classification AI Dashboard

This is an advanced, production-ready Streamlit application that classifies Iris flowers into Setosa, Versicolor, or Virginica using a highly modular Machine Learning pipeline.

## Features
- **Multi-Class Engine**: Trains Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors (KNN), and Support Vector Machines (SVM) simultaneously.
- **Automated Metric Evaluation**: Evaluates models using Accuracy, Precision, Recall, and weighted F1-Score, automatically deploying the best one.
- **Interactive UI**: A vibrant dark-mode dashboard tailored with purple/glassmorphism aesthetics, Plotly charts, and an interactive prediction slider form.
- **PDF Report Generation**: Users can download a clean PDF report containing the flower dimensions and predicted classification.

## Project Structure
```text
codsoft_iris_classification/
│
├── app.py                      # Main Streamlit dashboard
├── dataset/
│   └── iris.csv                # Generated Iris dataset
├── model/                      # Stores the trained .pkl models and encoders
├── utils/
│   ├── preprocessing.py        # Data cleaning, outlier removal, and scaling
│   ├── visualization.py        # Plotly graph generation
│   ├── prediction.py           # ML model training and evaluation
│   └── report_generator.py     # FPDF2 implementation for PDF downloads
├── assets/
│   └── styles.css              # Custom dashboard styling
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Git ignore rules
```

## Installation & Running Locally
1. Navigate to this directory in your terminal:
   ```bash
   cd codsoft_iris_classification
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

## Deployment Guide (Streamlit Community Cloud)
1. Push this code to a new repository on your GitHub account.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in.
3. Click **New app**, select your repository, set the branch to `main`, and the main file path to `app.py`.
4. Click **Deploy!** The app will automatically build using the `requirements.txt` file and provide you with a permanent public link.
