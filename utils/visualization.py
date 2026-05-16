import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def plot_species_distribution(df):
    if 'Species' not in df.columns: return None
    species_counts = df['Species'].value_counts().reset_index()
    species_counts.columns = ['Species', 'Count']
    fig = px.pie(species_counts, names='Species', values='Count', title="Species Distribution", 
                 hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
    fig.update_layout(template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

def plot_sepal_analysis(df):
    if 'Sepal Length' not in df.columns or 'Sepal Width' not in df.columns: return None
    fig = px.scatter(df, x='Sepal Length', y='Sepal Width', color='Species', 
                     title="Sepal Length vs Width", symbol='Species',
                     color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

def plot_petal_analysis(df):
    if 'Petal Length' not in df.columns or 'Petal Width' not in df.columns: return None
    fig = px.scatter(df, x='Petal Length', y='Petal Width', color='Species', 
                     title="Petal Length vs Width", size='Petal Length', hover_data=['Sepal Length'],
                     color_discrete_sequence=px.colors.qualitative.Set1)
    fig.update_layout(template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

def plot_correlation_heatmap(df):
    num_df = df.select_dtypes(include=['float64', 'int64'])
    if num_df.empty: return None
    corr = num_df.corr()
    fig = px.imshow(corr, text_auto=True, title="Feature Correlation Heatmap", color_continuous_scale='Magma')
    fig.update_layout(template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

def plot_model_comparison(results_df):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=results_df['Model'], y=results_df['Accuracy'], name="Accuracy", marker_color='#00ff9d'))
    fig.add_trace(go.Bar(x=results_df['Model'], y=results_df['F1 Score'], name="F1 Score", marker_color='#00b8ff'))
    fig.update_layout(barmode='group', title="Model Performance Comparison", yaxis_title="Score",
                      template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig
