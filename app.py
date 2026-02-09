import streamlit as st
import numpy as np
import joblib

# ---------------- 1. Designer Page Config ----------------
st.set_page_config(
    page_title="Intelligence Hub | Customer Analytics",
    page_icon="📊",
    layout="centered"
)

# ---------------- 2. Vibrant Professional CSS ----------------
# Fixed the curly braces for Streamlit f-string compatibility
st.markdown(f"""
    <style>
    /* Background: Image with dark overlay */
    .stApp {{
        background: 
            linear-gradient(rgba(2, 6, 23, 0.8), rgba(2, 6, 23, 0.8)),
            url("https://www.addressofchoice.com/aoc_assets/blog/1564728752_Top_7_luxurious_shopping_Malls_in_India.jpg");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    /* Input Field Styling */
    .stNumberInput div div input {{
        background-color: #1e293b !important;
        color: #f1c40f !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }}

    /* The Results Card: Glassmorphism with Color Glow */
    .results-card {{
        background: rgba(30, 41, 59, 0.8);
        backdrop-filter: blur(12px);
        border-radius: 15px;
        padding: 2.5rem;
        border-left: 8px solid var(--accent-color, #f1c40f);
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.4);
        margin-top: 2rem;
    }}

    /* Professional Action Button */
    div.stButton > button {{
        background: linear-gradient(90deg, #10b981, #3b82f6);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        font-weight: 700;
        width: 100%;
        transition: 0.3s all ease;
        letter-spacing: 1px;
    }}

    div.stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(16, 185, 129, 0.4);
        opacity: 0.9;
        color: white;
    }}

    h1 {{
        background: linear-gradient(to right, #f1c40f, #ffffff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
    }}
    </style>
    """, unsafe_allow_html=True)

# ---------------- 3. Load Model ----------------
try:
    kmeans = joblib.load("Kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
except:
    st.error("System Error: Model assets not found.")
    st.stop()

# ---------------- 4. Branding ----------------
st.title("Customer Intelligence Hub")
st.markdown("<p style='color: white; opacity: 0.8;'>High-fidelity behavioral clustering for strategic decision making.</p>", unsafe_allow_html=True)
st.write("---")

# ---------------- 5. User Inputs ----------------
with st.container():
    col1, col2 = st.columns(2)
    with col1:
        annual_income = st.number_input("Annual Income (k$)", 10, 150, 50)
    with col2:
        spending_score = st.number_input("Spending Score (1–100)", 1, 100, 50)

scenario = st.selectbox(
    "Deployment Strategy",
    ["Marketing Strategy", "Customer Retention", "Pricing Strategy"]
)

# ---------------- 6. Trigger Button ----------------
st.write("")
if st.button("RUN ANALYSIS ENGINE"):
    # --- Logic ---
    input_data = np.array([[annual_income, spending_score]])
    input_scaled = scaler.transform(input_data)
    cluster = kmeans.predict(input_scaled)[0]

    # --- Personas with Professional Colors ---
    personas = {
        0: {"name": "Conservative", "color": "#f1c40f", "desc": "Fiscal caution with high utility focus."},
        1: {"name": "High-Value Platinum", "color": "#00d2ff", "desc": "Premium engagement and capital availability."},
        2: {"name": "Standard Core", "color": "#10b981", "desc": "Consistent behavior within predictable parameters."},
        3: {"name": "High-Velocity", "color": "#ff4757", "desc": "Rapid transaction cycles irrespective of income."},
        4: {"name": "Affluent Cautious", "color": "#a55eea", "desc": "Strong capital reserves with analytical spending traits."}
    }
    
    p = personas[cluster]
    
    # Recommendation logic
    rec = "Focus on loyalty and quality"
    if scenario == "Marketing Strategy": rec = "Aggressive digital outreach."
    elif scenario == "Customer Retention": rec = "Tiered reward structures."
    else: rec = "Value-based dynamic pricing."

    # ---------------- 7. Dynamic Colourful Card ----------------
    st.markdown(f"""
        <div class="results-card" style="--accent-color: {p['color']};">
            <h5 style='color: {p['color']}; text-transform: uppercase; letter-spacing: 2px; margin:0;'>Classification Success</h5>
            <h2 style='margin: 10px 0; color: white;'>{p['name']} Segment</h2>
            <p style='font-size: 1.1rem; color: white; opacity: 0.9;'>{p['desc']}</p>
            <hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.1); margin: 20px 0;'>
            <h5 style='color: #f1c40f; text-transform: uppercase; margin:0;'>Strategic Recommendation</h5>
            <p style='font-size: 1.2rem; font-weight: 500; color: white;'>{rec}</p>
        </div>
        """, unsafe_allow_html=True)

# ---------------- 8. Footer ----------------
st.write("")
st.markdown("<p style='text-align: center; opacity: 0.5; font-size: 0.8rem; color: white;'>© 2026 Enterprise Analytics Group</p>", unsafe_allow_html=True)