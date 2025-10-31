import streamlit as st
import joblib
import pandas as pd
import numpy as np 

# --- CSS STYLING ---
def local_css():
    """Injects custom CSS into the Streamlit app."""
    st.markdown(
        """
        <style>
        /* Import a clean, modern font from Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;700&display=swap');

        /* Apply the font to the entire app */
        html, body, [class*="st-"], [class*="css-"] {
            font-family: 'Montserrat', sans-serif;
        }

        /* Style the title */
        [data-testid="stAppViewContainer"] > section > div > div > div > h1 {
            font-weight: 700;
            letter-spacing: -0.5px;
        }

        /* Style the sidebar */
        [data-testid="stSidebar"] {
            background-color: #181818; /* Slightly different dark */
            border-right: 1px solid #262626;
        }
        
        [data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
            font-size: 20px;
            font-weight: 600;
            color: #FAFAFA;
            padding-top: 20px;
        }

        /* Style the main metric value (the risk score) */
        [data-testid="stMetricValue"] {
            font-size: 3.5rem; /* Make the number much bigger */
            font-weight: 700;
            /* We let the success/warning/error handle the color */
        }
        
        /* Add a "card" style for our containers */
        .card {
            background-color: #262626; /* Card background color */
            padding: 24px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
            border: 1px solid #333333;
            height: 100%; /* Make cards in a row the same height */
        }
        
        /* Style the subheaders inside the cards */
        .card h3 {
            font-size: 1.25rem;
            font-weight: 600;
            margin-bottom: 16px;
        }

        </style>
        """,
        unsafe_allow_html=True
    )

# --- MODEL LOADING ---
@st.cache_resource
def load_model():
    """Loads the saved XGBoost model from disk."""
    try:
        model = joblib.load('accident_predictor_model.joblib')
    except ModuleNotFoundError:
        st.error("ERROR: The 'xgboost' library is not installed.")
        st.error("Please stop this app, run 'pip install xgboost' in your terminal, and restart.")
        return None
    except FileNotFoundError:
        st.error("ERROR: Model file 'accident_predictor_model.joblib' not found.")
        st.error("Please make sure the model file is in the same folder as app.py.")
        return None
    return model

# --- Main App ---

# Set page config FIRST - this must be the first Streamlit command
st.set_page_config(page_title="Road Safety Explorer", page_icon="🚧", layout="wide")

# Apply our custom CSS
local_css()

# Load the model
model = load_model()

# --- APP LAYOUT ---
st.title('🚧 Road Accident Safety Explorer 🚧')
st.write("This app predicts the **Accident Risk Score** based on road conditions you select.")

# --- STOP APP IF MODEL FAILED TO LOAD ---
if model is None:
    st.stop()

# --- USER INPUT SIDEBAR ---
# (This section is unchanged)
st.sidebar.header("Select Road Conditions:")
road_type = st.sidebar.selectbox("Road Type", ["urban", "rural", "highway"])
lighting = st.sidebar.selectbox("Lighting Conditions", ["daylight", "dim", "night"])
weather = st.sidebar.selectbox("Weather", ["clear", "rainy", "foggy"])
time_of_day = st.sidebar.selectbox("Time of Day", ["morning", "afternoon", "evening"])
num_lanes = st.sidebar.number_input("Number of Lanes", min_value=1, max_value=8, value=2)
curvature = st.sidebar.slider("Road Curvature", 0.0, 1.0, 0.35, 0.01)
speed_limit = st.sidebar.number_input("Speed Limit (mph)", min_value=20, max_value=80, value=35, step=5)
num_reported_accidents = st.sidebar.number_input("Number of Past Accidents", min_value=0, max_value=10, value=0)
road_signs_present = st.sidebar.checkbox("Road Signs Present?", value=True)
public_road = st.sidebar.checkbox("Public Road?", value=True)
holiday = st.sidebar.checkbox("Is it a Holiday?", value=False)
school_season = st.sidebar.checkbox("Is it School Season?", value=True)


# --- PREDICTION LOGIC ---
# (This section is unchanged)
input_data = {
    'num_lanes': num_lanes,
    'curvature': curvature,
    'speed_limit': speed_limit,
    'num_reported_accidents': num_reported_accidents,
    'road_signs_present': int(road_signs_present),
    'public_road': int(public_road),
    'holiday': int(holiday),
    'school_season': int(school_season),
    'road_type_highway': 1 if road_type == 'highway' else 0,
    'road_type_rural':   1 if road_type == 'rural' else 0,
    'road_type_urban':   1 if road_type == 'urban' else 0,
    'lighting_daylight': 1 if lighting == 'daylight' else 0,
    'lighting_dim':      1 if lighting == 'dim' else 0,
    'lighting_night':    1 if lighting == 'night' else 0,
    'weather_clear': 1 if weather == 'clear' else 0,
    'weather_foggy': 1 if weather == 'foggy' else 0,
    'weather_rainy': 1 if weather == 'rainy' else 0,
    'time_of_day_afternoon': 1 if time_of_day == 'afternoon' else 0,
    'time_of_day_evening':   1 if time_of_day == 'evening' else 0,
    'time_of_day_morning':   1 if time_of_day == 'morning' else 0,
}

feature_order = [
    'num_lanes', 'curvature', 'speed_limit', 'road_signs_present', 'public_road',
    'holiday', 'school_season', 'num_reported_accidents', 'road_type_highway',
    'road_type_rural', 'road_type_urban', 'lighting_daylight', 'lighting_dim',
    'lighting_night', 'weather_clear', 'weather_foggy', 'weather_rainy',
    'time_of_day_afternoon', 'time_of_day_evening', 'time_of_day_morning'
]

input_df = pd.DataFrame([input_data])
input_df = input_df[feature_order]

prediction = model.predict(input_df)
predicted_risk = prediction[0] 


# --- DISPLAY RESULTS (with new "card" layout) ---
# We wrap the content of each column in a card

col1, col2 = st.columns([1, 2]) # Keep the same column split

with col1:
    # Wrap the prediction in a card
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Prediction") # Use st.subheader for consistency
    
    st.metric(
        label="Predicted Accident Risk Score",
        value=f"{predicted_risk:.4f}"
    )
    
    if predicted_risk > 0.4:
        st.error("🔴 This road is predicted to be HIGH RISK.")
    elif predicted_risk > 0.2:
        st.warning("🟡 This road is predicted to be MEDIUM RISK.")
    else:
        st.success("🟢 This road is predicted to be LOW RISK.")
    
    st.caption("Risk Score is from 0 to 1, where higher means more risk.")
    st.markdown('</div>', unsafe_allow_html=True) # Close the card

with col2:
    # Wrap the dataframe in a card
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Your Selections (Processed for Model)")
    st.write("This is the 20-column data row that is fed into the model:")
    st.dataframe(input_df)
    st.markdown('</div>', unsafe_allow_html=True) # Close the card