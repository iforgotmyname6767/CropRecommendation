import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb


st.set_page_config(
    page_title="Crop Recommendation System",
    layout="wide"
)


@st.cache_data
def load_data():
    crop_df = pd.read_csv('Crop_recommendation.csv')
    price_df = pd.read_csv('commodity_price.csv')
    return crop_df, price_df

crop_df, price_df = load_data()


@st.cache_resource
def train_model(crop_df):
    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    le = LabelEncoder()
    crop_df['label_encoded'] = le.fit_transform(crop_df['label'])

    X = crop_df[features]
    y = crop_df['label_encoded']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = xgb.XGBClassifier(n_estimators=300, learning_rate=0.1,
                                max_depth=6, random_state=42,
                                eval_metric='mlogloss')
    model.fit(X_scaled, y)
    return model, le, scaler

model, le, scaler = train_model(crop_df)


@st.cache_data
def build_price_lookup(price_df):
    commodity_map = {
        'Paddy(Dhan)(Common)': 'rice',
        'Maize': 'maize',
        'Bengal Gram(Gram)(Whole)': 'chickpea',
    'Cotton': 'cotton',
    'Jute': 'jute',
    'Banana': 'banana',
    'Mango': 'mango',
    'Papaya': 'papaya',
    'Orange': 'orange',
    'Grapes': 'grapes',
    'Pomegranate': 'pomegranate',
    'Water Melon': 'watermelon',
    'Muskmelon': 'muskmelon',
    'Coconut': 'coconut',
    'Coffee': 'coffee',
    'Black Gram (Urd Beans)(Whole)': 'blackgram',
    'Lentil (Masur)(Whole)': 'lentil',
    'Moath Dal': 'mothbeans',
    'Green Gram (Moong)(Whole)': 'mungbean',
    'Kidney Beans(Rajmash)': 'kidneybeans',
    'Arhar (Tur/Red Gram)(Whole)': 'pigeonpeas',
    'Apple': 'apple'
    }
    price_df['crop_label'] = price_df['Commodity'].map(commodity_map)
    price_df = price_df.dropna(subset=['crop_label'])
    avg_price = price_df.groupby('crop_label')['Modal_x0020_Price'].mean().reset_index()
    avg_price.columns = ['label', 'avg_market_price']
    return avg_price.set_index('label')['avg_market_price'].to_dict()

crop_price_lookup = build_price_lookup(price_df)


st.title(" Crop Recommendation & Profitability System")
st.markdown("Enter your soil and weather conditions to get crop recommendations.")

st.sidebar.header("Enter Your Conditions")

N           = st.sidebar.number_input("Nitrogen (N) kg/ha",           min_value=0.0, max_value=200.0, value=90.0)
P           = st.sidebar.number_input("Phosphorus (P) kg/ha",         min_value=0.0, max_value=200.0, value=42.0)
K           = st.sidebar.number_input("Potassium (K) kg/ha",          min_value=0.0, max_value=200.0, value=43.0)
temperature = st.sidebar.number_input("Temperature (°C)",              min_value=0.0, max_value=50.0,  value=21.0)
humidity    = st.sidebar.number_input("Humidity (%)",                  min_value=0.0, max_value=100.0, value=82.0)
ph          = st.sidebar.number_input("Soil pH",                       min_value=0.0, max_value=14.0,  value=6.5)
rainfall    = st.sidebar.number_input("Rainfall (mm)",                 min_value=0.0, max_value=500.0, value=200.0)
land_size   = st.sidebar.number_input("Total land size (acres)",       min_value=0.1, max_value=1000.0,value=10.0)
top_n       = st.sidebar.slider("Number of recommendations",           min_value=3,   max_value=10,    value=3)

recommend_btn = st.sidebar.button(" Get Recommendations")

if recommend_btn:
    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                               columns=features)
    input_scaled = scaler.transform(input_data)

    probs = model.predict_proba(input_scaled)[0]
    crop_probs = pd.DataFrame({'crop': le.classes_, 'suitability_score': probs})

    viable = crop_probs.sort_values('suitability_score', ascending=False).head(top_n * 3).copy()
    viable['market_price'] = viable['crop'].map(crop_price_lookup)
    viable = viable.dropna(subset=['market_price'])
    viable['profitability_score'] = viable['suitability_score'] * viable['market_price']
    viable = viable.sort_values('profitability_score', ascending=False).head(top_n)

    total_score = viable['profitability_score'].sum()
    viable['land_allocation_%'] = (viable['profitability_score'] / total_score * 100).round(1)
    viable['land_acres'] = (viable['land_allocation_%'] / 100 * land_size).round(2)

    
    st.subheader(f"Top {top_n} Recommendations")
    cols = st.columns(min(top_n, 3))

    for i, (_, row) in enumerate(viable.iterrows()):
        with cols[i % 3]:
            st.metric(label=f"#{i+1} {row['crop'].upper()}", 
                      value=f"{row['land_allocation_%']}% of land",
                      delta=f"{row['land_acres']} acres")
            st.caption(f"Suitability: {row['suitability_score']*100:.1f}%")
            st.caption(f"Market Price: Rs {row['market_price']:.2f}/quintal")

    st.divider()

    
    st.subheader("Detailed Breakdown")
    st.dataframe(viable[['crop','suitability_score','market_price',
                          'land_allocation_%','land_acres']].reset_index(drop=True),
                 use_container_width=True)

   
    st.subheader("Land Allocation Chart")
    fig, ax = plt.subplots(figsize=(8, max(3, top_n)))
    ax.barh(viable['crop'][::-1], viable['land_allocation_%'][::-1], color='#2E7D32')
    ax.set_xlabel('Land Allocation (%)')
    ax.set_title('Recommended Crops — Land Allocation')
    st.pyplot(fig)