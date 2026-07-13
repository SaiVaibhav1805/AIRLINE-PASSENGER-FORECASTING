## main application file to run the project
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import DataLoader
from src.forecast import Forecaster
from src.evaluate import Evaluator

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------

st.set_page_config(
    page_title="✈️ Airline Passenger Forecaster",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------
# CUSTOM CSS (NEON + GLASSMORPHISM)
# ------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Poppins:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family:'Poppins',sans-serif;
}

/* Background */

.stApp{
background:
radial-gradient(circle at top left,#5522ff 0%,transparent 35%),
radial-gradient(circle at bottom right,#00ffee 0%,transparent 35%),
linear-gradient(135deg,#040814,#0d1028,#141b38);

background-size:400% 400%;
animation:gradient 12s ease infinite;
color:white;
}

@keyframes gradient{
0%{background-position:0% 50%;}
50%{background-position:100% 50%;}
100%{background-position:0% 50%;}
}

/* Sidebar */

section[data-testid="stSidebar"]{
background:rgba(255,255,255,.05);
backdrop-filter:blur(25px);
border-right:1px solid rgba(255,255,255,.15);
}

/* Headings */

h1,h2,h3{
font-family:'Orbitron',sans-serif;
}

h1{
color:#00F5FF;
text-shadow:0 0 18px #00F5FF;
}

/* Cards */

div[data-testid="stMetric"]{

background:rgba(255,255,255,.08);
border:1px solid rgba(255,255,255,.15);
backdrop-filter:blur(18px);
border-radius:18px;
padding:18px;

box-shadow:
0 0 20px rgba(0,255,255,.25),
inset 0 0 15px rgba(255,255,255,.05);

}

/* Buttons */

.stButton>button{

width:100%;
height:55px;

border:none;
border-radius:15px;

background:linear-gradient(90deg,#00F5FF,#8E2DE2);

color:white;
font-weight:bold;
font-size:17px;

transition:.3s;

box-shadow:0 0 18px rgba(0,255,255,.5);

}

.stButton>button:hover{

transform:translateY(-3px);

box-shadow:
0 0 15px #00F5FF,
0 0 35px #8E2DE2;

}

/* Download */

.stDownloadButton>button{

background:linear-gradient(90deg,#00F5FF,#8E2DE2);
color:white;
border:none;
border-radius:15px;

}

/* Tabs */

.stTabs [role="tab"]{

background:rgba(255,255,255,.05);

border-radius:12px;

margin-right:10px;

}

.stTabs [aria-selected="true"]{

background:#00F5FF;
color:black;

box-shadow:0 0 18px #00F5FF;

}

/* Dataframe */

[data-testid="stDataFrame"]{

background:rgba(255,255,255,.05);

border-radius:15px;

backdrop-filter:blur(12px);

}

/* Success */

.stSuccess{

background:rgba(0,255,100,.15);

border-radius:15px;

}

/* Glass Box */

.glass{

background:rgba(255,255,255,.08);

backdrop-filter:blur(20px);

border:1px solid rgba(255,255,255,.15);

padding:30px;

border-radius:25px;

box-shadow:0 0 30px rgba(0,255,255,.25);

}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------

with st.sidebar:

    st.image("assets/201623.png", width=120)

    st.title("⚙️ Dashboard Settings")

    future_months = st.slider(
        "Forecast Horizon",
        1,
        24,
        12
    )

    st.info(
        "Move the slider to forecast future passenger demand."
    )

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------

loader = DataLoader("data/airline-passengers.csv")
df = loader.load_data()
df.rename(columns={"total_passengers": "Passengers"}, inplace=True)

# ------------------------------------------------
# HERO SECTION
# ------------------------------------------------

st.markdown("""

<div class="glass">

<h1 align="center">
✈️ AIRLINE PASSENGER FORECASTER
</h1>

<h4 align="center" style="color:#DDDDDD;">
Deep Learning • Time Series Forecasting • Recurrent Neural Networks
</h4>

</div>

<br>

""", unsafe_allow_html=True)

# ------------------------------------------------
# TABS
# ------------------------------------------------

tab1, tab2 = st.tabs(
    [
        "📈 Model Performance",
        "📊 Data Analysis"
    ]
)

# ------------------------------------------------
# METRICS
# ------------------------------------------------

with tab1:

    st.subheader("Model Performance")

    mae, mse, rmse = Evaluator().evaluate()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{mae:.2f}"
    )

    c2.metric(
        "MSE",
        f"{mse:.2f}"
    )

    c3.metric(
        "RMSE",
        f"{rmse:.2f}"
    )

# ------------------------------------------------
# EDA
# ------------------------------------------------

with tab2:

    left, right = st.columns([1,2])

    with left:

        st.subheader("Dataset")

        st.dataframe(
            df,
            use_container_width=True,
            height=420
        )

    with right:

        st.subheader("Historical Passenger Trend")

        fig = px.line(
            df,
            x=df.index,
            y="Passengers"
        )

        fig.update_traces(
            line=dict(
                color="#00F5FF",
                width=4
            )
        )

        fig.update_layout(

            template="plotly_dark",

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(0,0,0,0)",

            font=dict(color="white"),

            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20
            )

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ------------------------------------------------
# FORECAST
# ------------------------------------------------

st.markdown("---")

st.header("🔮 Generate Forecast")

if st.button("🚀 Run RNN Forecast"):

    with st.spinner("Running Deep Learning Model..."):

        forecaster = Forecaster()

        future = forecaster.forecast(
            future_months
        )

        last_date = df.index[-1]

        future_dates = pd.date_range(

            start=last_date + pd.DateOffset(months=1),

            periods=future_months,

            freq="MS"

        )

        forecast_df = pd.DataFrame({

            "Month":future_dates,

            "Predicted Passengers":future.flatten()

        })

    st.success(
        "Forecast Generated Successfully!"
    )

    left,right = st.columns([1,2])

    with left:

        st.subheader("Forecast Values")

        st.dataframe(
            forecast_df,
            use_container_width=True
        )

        csv = forecast_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            "📥 Download CSV",

            csv,

            "forecast.csv",

            "text/csv"

        )

    with right:

        st.subheader("Forecast Visualization")

        fig = go.Figure()

        fig.add_trace(

            go.Scatter(

                x=df.index,

                y=df["Passengers"],

                mode="lines",

                name="Historical",

                line=dict(

                    color="#00F5FF",

                    width=3

                )

            )

        )

        fig.add_trace(

            go.Scatter(

                x=forecast_df["Month"],

                y=forecast_df["Predicted Passengers"],

                mode="lines+markers",

                name="Forecast",

                line=dict(

                    color="#FF00E5",

                    width=4,

                    dash="dash"

                )

            )

        )

        fig.update_layout(

            template="plotly_dark",

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(0,0,0,0)",

            font=dict(color="white"),

            hovermode="x unified",

            legend=dict(

                orientation="h",

                y=1.05

            )

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

st.markdown(
    """
    <br><br>
    <center style="color:#AAAAAA;">
    🚀 Built with Streamlit • TensorFlow • Plotly
    </center>
    """,
    unsafe_allow_html=True,
)