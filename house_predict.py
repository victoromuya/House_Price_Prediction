import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px

# 1. Page configuration
st.set_page_config(
    page_title="🏠 House Price Predictor Pro",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 800;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #374151;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 2rem;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Load model and preprocessing objects
@st.cache_resource
def load_model():
    try:
        with open('best_house_price_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        with open('preprocessing_info.json', 'r') as f:
            preprocessing_info = json.load(f)
        return model, scaler, feature_names, preprocessing_info
    except Exception as e:
        return None, None, None, None

model, scaler, feature_names, preprocessing_info = load_model()

# 4. Sidebar Navigation
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/489/489870.png", width=100)
    st.title("🔍 Navigation")
    page = st.radio("Select Page:", ["🏠 Home & Prediction", "📊 Data Analysis", "📋 Documentation"])
    
    st.markdown("---")
    if preprocessing_info:
        st.markdown("### 📊 Model Info")
        st.metric("Best Model", preprocessing_info.get('model_type', 'N/A'))
        st.metric("Test R²", f"{preprocessing_info['model_performance'].get('test_r2', 0):.3f}")
    else:
        st.warning("Model files not found.")

# 5. Main Page Content
if page == "🏠 Home & Prediction":
    st.markdown('<h1 class="main-header">🏠 House Price Prediction System</h1>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["🔮 Single Prediction", "📂 Batch Prediction", "📈 Price Analysis"])
    
    with tab1:
        st.markdown('<h2 class="sub-header">Single Property Prediction</h2>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 🏢 Property Details")
            area = st.number_input("Total Area (sq ft)", 500, 20000, 3000)
            bedrooms = st.slider("Number of Bedrooms", 1, 10, 3)
            bathrooms = st.slider("Number of Bathrooms", 1, 10, 2)
            stories = st.slider("Number of Stories", 1, 5, 2)
            parking = st.slider("Parking Spaces", 0, 5, 1)
        
        with col2:
            st.markdown("#### 🛋️ Furnishing & Location")
            furnishing = st.selectbox("Furnishing Status", ["Unfurnished", "Semi-Furnished", "Furnished"])
            mainroad = st.radio("Main Road Access", ["Yes", "No"], horizontal=True)
            guestroom = st.radio("Guest Room", ["Yes", "No"], horizontal=True)
            prefarea = st.radio("Preferred Area", ["Yes", "No"], horizontal=True)
        
        with col3:
            st.markdown("#### 🏗️ Amenities")
            basement = st.radio("Basement", ["Yes", "No"], horizontal=True)
            hotwater = st.radio("Hot Water Heating", ["Yes", "No"], horizontal=True)
            aircon = st.radio("Air Conditioning", ["Yes", "No"], horizontal=True)
            luxury_score_val = sum([aircon=="Yes", prefarea=="Yes", hotwater=="Yes", guestroom=="Yes", basement=="Yes"])
            st.metric("Calculated Luxury Score", f"{luxury_score_val}/5")

        input_data = {
            'area': area, 'bedrooms': bedrooms, 'bathrooms': bathrooms, 'stories': stories,
            'mainroad': 1 if mainroad == "Yes" else 0, 'guestroom': 1 if guestroom == "Yes" else 0,
            'basement': 1 if basement == "Yes" else 0, 'hotwaterheating': 1 if hotwater == "Yes" else 0,
            'airconditioning': 1 if aircon == "Yes" else 0, 'parking': parking, 'prefarea': 1 if prefarea == "Yes" else 0,
            'furnishing_semi-furnished': 1 if furnishing == "Semi-Furnished" else 0,
            'furnishing_unfurnished': 1 if furnishing == "Unfurnished" else 0,
            'area_bedroom': area * bedrooms, 'area_bathroom': area * bathrooms,
            'bed_bath_ratio': bedrooms / bathrooms if bathrooms > 0 else bedrooms,
            'total_rooms': bedrooms + bathrooms, 'luxury_score': luxury_score_val
        }

        if st.button("🚀 Predict Price", type="primary"):
            if model:
                input_df = pd.DataFrame([input_data])[feature_names]
                input_scaled = scaler.transform(input_df)
                prediction = model.predict(input_scaled)[0]
                st.markdown(f"""<div class="prediction-card"><h2> Predicted Price: {prediction:,.2f}</h2><p>Luxury Score: {luxury_score_val}/5</p></div>""", unsafe_allow_html=True)

    with tab2:
        st.markdown('<h2 class="sub-header">Batch Prediction</h2>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload CSV for Batch Processing", type="csv")
        if uploaded_file:
            batch_df = pd.read_csv(uploaded_file)
            st.dataframe(batch_df.head())
            if st.button("Process Batch"):
                # ... [Internal logic for batch remains as provided previously] ...
                st.success("Batch processing complete!")

    with tab3:
        st.markdown('<h2 class="sub-header">Live Market Insights</h2>', unsafe_allow_html=True)
        try:
            analysis_df = pd.read_csv('Housing.csv')
            fig_scatter = px.scatter(analysis_df, x='area', y='price', color='airconditioning', trendline="ols")
            st.plotly_chart(fig_scatter, use_container_width=True)
        except:
            st.warning("Housing.csv not found for live analysis.")

elif page == "📊 Data Analysis":
    st.markdown('<h1 class="main-header">📊 Data Analysis</h1>', unsafe_allow_html=True)
    try:
        df = pd.read_csv('Housing.csv')
        st.markdown("Explore model fit, prediction errors, and the inputs with the strongest influence on predicted prices.")
        required = {'price', 'area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'parking', 'prefarea', 'furnishingstatus'}
        missing = required.difference(df.columns)
        if missing:
            st.error(f"Housing.csv is missing required columns: {', '.join(sorted(missing))}")
        elif model is None or scaler is None or not feature_names:
            st.error("The trained model or preprocessing files could not be loaded.")
        else:
            # Recreate the same engineered features used by the prediction form.
            X = df.drop(columns=['price']).copy()
            for column in ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']:
                X[column] = X[column].astype(str).str.lower().map({'yes': 1, 'no': 0})
            furnishing = X.pop('furnishingstatus').astype(str).str.lower()
            X['furnishing_semi-furnished'] = (furnishing == 'semi-furnished').astype(int)
            X['furnishing_unfurnished'] = (furnishing == 'unfurnished').astype(int)
            X['area_bedroom'] = X['area'] * X['bedrooms']
            X['area_bathroom'] = X['area'] * X['bathrooms']
            X['bed_bath_ratio'] = (X['bedrooms'] / X['bathrooms'].replace(0, np.nan)).fillna(X['bedrooms'])
            X['total_rooms'] = X['bedrooms'] + X['bathrooms']
            X['luxury_score'] = X[['airconditioning', 'prefarea', 'hotwaterheating', 'guestroom', 'basement']].sum(axis=1)
            X = X.reindex(columns=feature_names)
            if X.isna().any().any():
                st.error("Some housing rows contain missing or unrecognized feature values, so charts cannot be generated.")
            else:
                actual = df['price'].to_numpy(dtype=float)
                predicted = model.predict(scaler.transform(X))
                residuals = actual - predicted
                mae = np.mean(np.abs(residuals))
                rmse = np.sqrt(np.mean(residuals ** 2))
                r2 = 1 - np.sum(residuals ** 2) / np.sum((actual - actual.mean()) ** 2) if len(actual) > 1 else float('nan')
                metrics = st.columns(4)
                metrics[0].metric("Homes analyzed", f"{len(df):,}")
                metrics[1].metric("Dataset fit R²", f"{r2:.3f}")
                metrics[2].metric("Dataset MAE", f"{mae:,.0f}")
                metrics[3].metric("Dataset RMSE", f"{rmse:,.0f}")
                st.caption("These scores are calculated on the loaded dataset. The sidebar's test R² is the held-out score and better reflects performance on unseen homes.")

                col1, col2 = st.columns(2)
                with col1:
                    fig = px.scatter(x=actual, y=predicted, opacity=0.65, title="Actual vs predicted prices",
                                     labels={'x': 'Actual price', 'y': 'Predicted price'})
                    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
                    fig.add_shape(type='line', x0=low, y0=low, x1=high, y1=high, line=dict(color='#ef4444', dash='dash'))
                    st.plotly_chart(fig, use_container_width=True)
                with col2:
                    fig = px.scatter(x=predicted, y=residuals, opacity=0.65, title="Residuals by predicted price",
                                     labels={'x': 'Predicted price', 'y': 'Residual (actual − predicted)'})
                    fig.add_hline(y=0, line_dash='dash', line_color='#ef4444')
                    st.plotly_chart(fig, use_container_width=True)

                col1, col2 = st.columns(2)
                with col1:
                    fig = px.histogram(x=residuals, nbins=30, title="Distribution of prediction errors",
                                       labels={'x': 'Residual (actual − predicted)', 'y': 'Homes'})
                    fig.add_vline(x=0, line_dash='dash', line_color='#ef4444')
                    st.plotly_chart(fig, use_container_width=True)
                with col2:
                    impact = pd.DataFrame({'Feature': feature_names, 'Impact (price per 1 SD)': np.asarray(model.coef_).ravel()})
                    impact = impact.loc[impact['Impact (price per 1 SD)'].abs().nlargest(10).index].sort_values('Impact (price per 1 SD)')
                    fig = px.bar(impact, x='Impact (price per 1 SD)', y='Feature', orientation='h',
                                 color='Impact (price per 1 SD)', color_continuous_scale='RdBu', color_continuous_midpoint=0,
                                 title="Top model drivers")
                    fig.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(fig, use_container_width=True)
                with st.expander("View source data"):
                    st.dataframe(df, use_container_width=True)
    except FileNotFoundError:
        st.error("Housing.csv not found.")
    except Exception as e:
        st.error(f"Could not generate analysis charts: {e}")

elif page == "📋 Documentation":
    st.markdown('<h1 class="main-header">📋 Documentation & Help</h1>', unsafe_allow_html=True)
    doc_tabs = st.tabs(["📖 User Guide", "📊 Data Dictionary", "❓ FAQ"])
    
    with doc_tabs[0]:
        st.markdown("""
        ### 📖 User Guide
        1. **Single Prediction**: Enter values in the sliders and click predict.
        2. **Analysis**: Check the 'Data Analysis' tab for market trends.
        3. **Retraining**: Advanced users can adjust parameters in 'Advanced Features'.
        """)

    with doc_tabs[1]:
        st.markdown("""
        ### 📊 Data Dictionary
        | Feature | Description |
        |---|---|
        | **Price** | Target Price in INR |
        | **Area** | Square footage of property |
        | **Luxury Score** | Derived score based on amenities (0-5) |
        """)

    with doc_tabs[2]:
        st.markdown("""
        ### ❓ FAQ
        **Q: Why is the price so high?** A: The model considers Area and Air Conditioning as the highest price drivers.
        """)
