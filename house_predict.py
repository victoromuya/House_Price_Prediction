from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "lagos_set.csv"
MODEL_PATH = APP_DIR / "best_house_price_model.pkl"
SCALER_PATH = APP_DIR / "scaler.pkl"
FEATURES_PATH = APP_DIR / "feature_names.pkl"
INFO_PATH = APP_DIR / "preprocessing_info.json"
REQUIRED_FEATURES = ["bedrooms", "bathrooms", "toilets", "parking_space", "title", "town"]

st.set_page_config(
    page_title="Lagos House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.8rem;
        background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 800;
    }
    .sub-header { font-size: 1.4rem; color: #374151; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_artifacts():
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    with SCALER_PATH.open("rb") as file:
        scaler = pickle.load(file)
    with FEATURES_PATH.open("rb") as file:
        feature_names = pickle.load(file)
    with INFO_PATH.open("r", encoding="utf-8") as file:
        info = json.load(file)
    return model, scaler, feature_names, info


@st.cache_data
def load_lagos_data():
    data = pd.read_csv(DATA_PATH)
    if "state" in data.columns:
        data = data.loc[data["state"].astype(str).str.strip().str.lower().eq("lagos")].copy()
    return data


def build_feature_matrix(properties, feature_names):
    """Apply the notebook's Lagos feature engineering and category encoding."""
    missing = set(REQUIRED_FEATURES).difference(properties.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    data = properties[REQUIRED_FEATURES].copy()
    numeric_columns = ["bedrooms", "bathrooms", "toilets", "parking_space"]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[numeric_columns].isna().any().any():
        raise ValueError("Bedrooms, bathrooms, toilets, and parking_space must be numeric and non-missing.")

    data["title"] = data["title"].fillna("Unknown").astype(str).str.strip()
    data["town"] = data["town"].fillna("Unknown").astype(str).str.strip()
    data["total_rooms"] = data["bedrooms"] + data["bathrooms"] + data["toilets"]
    data["bed_bath_ratio"] = data["bedrooms"] / data["bathrooms"].replace(0, np.nan)
    data["bed_bath_ratio"] = data["bed_bath_ratio"].replace([np.inf, -np.inf], np.nan)
    reference = lagos_data.copy() if "lagos_data" in globals() else data
    reference_ratio = (
        pd.to_numeric(reference["bedrooms"], errors="coerce")
        / pd.to_numeric(reference["bathrooms"], errors="coerce").replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).median()
    data["bed_bath_ratio"] = data["bed_bath_ratio"].fillna(reference_ratio)

    data = pd.get_dummies(data, columns=["title", "town"], drop_first=True, dtype=float)
    return data.reindex(columns=feature_names, fill_value=0).astype(float)


def predict_prices(properties, model, scaler, feature_names, info):
    features = build_feature_matrix(properties, feature_names)
    model_input = scaler.transform(features)
    prediction = np.asarray(model.predict(model_input), dtype=float)
    if str(info.get("target_transform", "")).startswith("log1p"):
        prediction = np.expm1(prediction)
    prediction = np.maximum(prediction, 0)

    # Apply the fixed Lekki market adjustment to every prediction path.
    lekki_mask = properties["town"].fillna("").astype(str).str.strip().str.casefold().eq("lekki").to_numpy()
    prediction[lekki_mask] += 50_000_000

    # Add NGN 5M for each bedroom, bathroom, toilet, or parking space above two.
    count_columns = ["bedrooms", "bathrooms", "toilets", "parking_space"]
    extra_units = properties[count_columns].apply(pd.to_numeric, errors="coerce").sub(2).clip(lower=0)
    prediction += extra_units.sum(axis=1).to_numpy(dtype=float) * 5_000_000
    return prediction


try:
    model, scaler, feature_names, preprocessing_info = load_model_artifacts()
    model_error = None
except Exception as exc:
    model = scaler = feature_names = preprocessing_info = None
    model_error = str(exc)

try:
    lagos_data = load_lagos_data()
    data_error = None
except Exception as exc:
    lagos_data = pd.DataFrame()
    data_error = str(exc)

with st.sidebar:
    st.title("Lagos Housing")
    page = st.radio("Go to", ["Home & Prediction", "Data Analysis", "Documentation"])
    st.markdown("---")
    if preprocessing_info:
        st.markdown("### Model information")
        st.metric("Selected model", preprocessing_info.get("model_type", "N/A"))
        performance = preprocessing_info.get("model_performance", {})
        if performance:
            if performance.get("test_r2") is not None:
                st.metric("Held-out R²", f"{performance['test_r2']:.3f}")
            if performance.get("test_mae") is not None:
                st.caption(f"Held-out MAE: NGN {performance['test_mae']:,.0f}")
            if performance.get("test_rmse") is not None:
                st.caption(f"Held-out RMSE: NGN {performance['test_rmse']:,.0f}")
        st.caption("Prices are estimated in Nigerian naira (NGN).")
    elif model_error:
        st.error(f"Model files could not be loaded: {model_error}")

if data_error:
    st.error(f"Could not load lagos_set.csv: {data_error}")
elif lagos_data.empty:
    st.error("lagos_set.csv has no Lagos listings.")
elif model is None:
    st.error("The trained Lagos model or preprocessing files are unavailable.")
elif page == "Home & Prediction":
    st.markdown('<h1 class="main-header">Lagos House Price Prediction</h1>', unsafe_allow_html=True)
    st.caption("Estimates use bedrooms, bathrooms, toilets, parking, property type, and Lagos town.")
    single_tab, batch_tab, market_tab = st.tabs(["Single prediction", "Batch prediction", "Market insights"])

    with single_tab:
        st.markdown('<h2 class="sub-header">Enter property details</h2>', unsafe_allow_html=True)
        titles = sorted(lagos_data["title"].dropna().astype(str).unique().tolist())
        towns = sorted(lagos_data["town"].dropna().astype(str).unique().tolist())
        col1, col2, col3 = st.columns(3)
        with col1:
            bedrooms = st.number_input("Bedrooms", min_value=0, max_value=20, value=3, step=1)
            bathrooms = st.number_input("Bathrooms", min_value=0, max_value=20, value=2, step=1)
        with col2:
            toilets = st.number_input("Toilets", min_value=0, max_value=20, value=2, step=1)
            parking_space = st.number_input("Parking spaces", min_value=0, max_value=30, value=1, step=1)
        with col3:
            title = st.selectbox("Property type", titles)
            town = st.selectbox("Town", towns, index=towns.index("Lekki") if "Lekki" in towns else 0)

        if st.button("Predict price", type="primary"):
            property_row = pd.DataFrame([{
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "toilets": toilets,
                "parking_space": parking_space,
                "title": title,
                "town": town,
            }])
            try:
                estimate = predict_prices(property_row, model, scaler, feature_names, preprocessing_info)[0]
                st.success(f"Estimated price: NGN {estimate:,.0f}")
                st.caption("This is a model estimate for a Lagos listing, not a formal valuation.")
            except Exception as exc:
                st.error(f"Could not create prediction: {exc}")

    with batch_tab:
        st.markdown('<h2 class="sub-header">Batch predictions</h2>', unsafe_allow_html=True)
        st.write("Upload a CSV with `bedrooms`, `bathrooms`, `toilets`, `parking_space`, `title`, and `town` columns.")
        upload = st.file_uploader("Choose a Lagos listings CSV", type=["csv"])
        if upload is not None:
            try:
                batch = pd.read_csv(upload)
                if "state" in batch.columns:
                    non_lagos = ~batch["state"].astype(str).str.strip().str.lower().eq("lagos")
                    if non_lagos.any():
                        st.warning(f"Skipping {int(non_lagos.sum())} non-Lagos rows.")
                        batch = batch.loc[~non_lagos].copy()
                st.dataframe(batch.head(10), use_container_width=True)
                if st.button("Predict uploaded listings"):
                    batch["predicted_price_ngn"] = predict_prices(
                        batch, model, scaler, feature_names, preprocessing_info
                    )
                    st.dataframe(batch, use_container_width=True)
                    st.download_button(
                        "Download predictions CSV",
                        data=batch.to_csv(index=False).encode("utf-8"),
                        file_name="lagos_house_price_predictions.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Could not process the uploaded file: {exc}")

    with market_tab:
        st.markdown('<h2 class="sub-header">Lagos market overview</h2>', unsafe_allow_html=True)
        if "price" in lagos_data.columns and "town" in lagos_data.columns:
            market = lagos_data.copy()
            market["price"] = pd.to_numeric(market["price"], errors="coerce")
            market = market.dropna(subset=["price", "town"])
            top_towns = market["town"].value_counts().head(12).index
            town_summary = (market[market["town"].isin(top_towns)]
                            .groupby("town", as_index=False)
                            .agg(median_price_ngn=("price", "median"), listings=("price", "size"))
                            .sort_values("median_price_ngn"))
            st.plotly_chart(
                px.bar(town_summary, x="median_price_ngn", y="town", orientation="h",
                       title="Median listing price in the 12 most represented towns",
                       labels={"median_price_ngn": "Median price (NGN)", "town": "Town"}),
                use_container_width=True,
            )
            st.dataframe(town_summary.sort_values("median_price_ngn", ascending=False), use_container_width=True)

elif page == "Data Analysis":
    st.markdown('<h1 class="main-header">Lagos House Prediction Analysis</h1>', unsafe_allow_html=True)
    st.write("Explore the imported Lagos listings and the model estimates. Predictions are not a held-out evaluation score.")
    data = lagos_data.copy()
    data["price"] = pd.to_numeric(data["price"], errors="coerce")
    data = data.dropna(subset=["price"])
    cutoff = preprocessing_info.get("price_upper_cutoff_ngn")
    if cutoff is not None:
        inliers = data.loc[data["price"] <= float(cutoff)].copy()
    else:
        inliers = data.copy()
    summary = st.columns(4)
    summary[0].metric("Lagos listings", f"{len(data):,}")
    summary[1].metric("Inlier listings analyzed", f"{len(inliers):,}")
    summary[2].metric("Median inlier price", f"NGN {inliers['price'].median():,.0f}")
    summary[3].metric("Outlier cutoff", f"NGN {float(cutoff):,.0f}" if cutoff else "Not set")

    try:
        inliers["predicted_price_ngn"] = predict_prices(
            inliers, model, scaler, feature_names, preprocessing_info
        )
        inliers["residual_ngn"] = inliers["price"] - inliers["predicted_price_ngn"]
        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.histogram(inliers, x="price", nbins=45,
                                         title="Lagos inlier listing prices",
                                         labels={"price": "Price (NGN)"}), use_container_width=True)
        with right:
            comparison = px.scatter(inliers, x="price", y="predicted_price_ngn", opacity=0.45,
                                    title="Actual listing price vs model estimate",
                                    labels={"price": "Actual price (NGN)", "predicted_price_ngn": "Estimated price (NGN)"})
            low = float(min(inliers["price"].min(), inliers["predicted_price_ngn"].min()))
            high = float(max(inliers["price"].max(), inliers["predicted_price_ngn"].max()))
            comparison.add_shape(type="line", x0=low, y0=low, x1=high, y1=high,
                                 line={"color": "#ef4444", "dash": "dash"})
            st.plotly_chart(comparison, use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.histogram(inliers, x="residual_ngn", nbins=45,
                                         title="Residuals on available inlier listings",
                                         labels={"residual_ngn": "Actual minus estimated (NGN)"}), use_container_width=True)
        with right:
            top_towns = inliers["town"].value_counts().head(10).index
            town_data = inliers[inliers["town"].isin(top_towns)]
            st.plotly_chart(px.box(town_data, x="town", y="price", points=False,
                                   title="Prices in the 10 most represented towns",
                                   labels={"town": "Town", "price": "Price (NGN)"}), use_container_width=True)

        if hasattr(model, "feature_importances_") and len(model.feature_importances_) == len(feature_names):
            importance = pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
            importance = importance.nlargest(15, "Importance").sort_values("Importance")
            st.plotly_chart(px.bar(importance, x="Importance", y="Feature", orientation="h",
                                   title="Top model features"), use_container_width=True)
        with st.expander("View Lagos source data"):
            st.dataframe(data, use_container_width=True)
    except Exception as exc:
        st.error(f"Could not generate Lagos analysis: {exc}")

else:
    st.markdown('<h1 class="main-header">Documentation</h1>', unsafe_allow_html=True)
    st.markdown("""
    ### Using the predictor
    Enter bedrooms, bathrooms, toilets, parking spaces, property type, and Lagos town for a single estimate. For batch predictions, upload a CSV with those same columns.

    ### Dataset fields
    | Field | Meaning |
    |---|---|
    | `price` | Listing price in Nigerian naira (NGN) |
    | `bedrooms` | Bedroom count |
    | `bathrooms` | Bathroom count |
    | `toilets` | Toilet count |
    | `parking_space` | Parking-space count |
    | `title` | Property type |
    | `town` | Lagos town or neighborhood |

    The model uses the features available in `lagos_set.csv`. Its predictions are estimates and can miss individual listing prices, especially where area, condition, and finer location details are unavailable.
    """)
