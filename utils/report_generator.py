from fpdf import FPDF
import tempfile
import os

def generate_prediction_pdf(flower_details, predicted_species, confidence, best_model_name):
    # Sanitize text to prevent FPDF latin-1 encoding errors with emojis
    predicted_species = str(predicted_species).encode('latin-1', 'ignore').decode('latin-1').strip()
    best_model_name = str(best_model_name).encode('latin-1', 'ignore').decode('latin-1').strip()
    
    pdf = FPDF()
    pdf.add_page()
    
    # Background color to mimic dark mode
    pdf.set_fill_color(18, 18, 25)
    pdf.rect(0, 0, 210, 297, 'F')
    
    # Title
    pdf.set_font("Arial", 'B', 24)
    pdf.set_text_color(170, 0, 255) # Purple
    pdf.cell(0, 20, "AI Iris Flower Classification Report", ln=True, align="C")
    pdf.ln(10)
    
    # Details
    pdf.set_font("Arial", 'B', 14)
    pdf.set_text_color(250, 250, 250)
    pdf.cell(0, 10, "Flower Dimensions (cm):", ln=True)
    pdf.set_font("Arial", '', 12)
    pdf.set_text_color(200, 200, 200)
    
    for key, value in flower_details.items():
        pdf.cell(0, 8, f"{key}: {value:.1f}", ln=True)
        
    pdf.ln(10)
    
    # Prediction Section
    pdf.set_font("Arial", 'B', 18)
    pdf.set_text_color(0, 255, 157) # Neon Green
    pdf.cell(0, 10, f"Predicted Species: {predicted_species.upper()}", ln=True)
    
    pdf.set_font("Arial", 'I', 14)
    pdf.set_text_color(250, 250, 250)
    pdf.cell(0, 10, f"Confidence Level: {confidence:.2f}%", ln=True)
    
    pdf.ln(10)
    
    # Engine Details
    pdf.set_font("Arial", '', 10)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(0, 5, f"Classification powered by {best_model_name} Engine.", ln=True)
    
    # Save to temp
    tmp_path = os.path.join(tempfile.gettempdir(), 'iris_prediction_report.pdf')
    pdf.output(tmp_path)
    return tmp_path
