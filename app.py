from pathlib import Path
import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.svm import SVR

st.set_page_config(page_title="Food Price Intelligence", page_icon="🌾", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "total.csv"
INDEX_PATH = ROOT / "data" / "wholesale_price.csv"
PRED_PATH = ROOT / "data" / "price_prediction.csv"

px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#167D65", "#E5A93D", "#3976A8", "#8B6BB1", "#D46A5D", "#6C9A83"]

st.markdown("""
<style>
:root { --ink:#172B27; --muted:#64756F; --green:#167D65; --green-dark:#0D463A; --mint:#EAF5F0; --line:#E3EBE7; }
.stApp { background:linear-gradient(180deg,#F5F8F6 0%,#F8FAF9 42%,#F5F8F6 100%); color:var(--ink); }
.block-container { max-width:1500px; padding-top:1.35rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#102F29; border-right:1px solid #23483F; }
[data-testid="stSidebar"] * { color:#EAF5F0 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .42rem .55rem; border-radius:9px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#21483E; }
[data-testid="stSidebar"] hr { border-color:#31564D; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#B9D1C8 !important; }
.hero { position:relative; overflow:hidden; padding:1.65rem 1.8rem; border:1px solid #285C4E; border-radius:20px; background:linear-gradient(118deg,#103C32 0%,#17634F 58%,#25836A 100%); color:white; margin:.15rem 0 1.45rem 0; box-shadow:0 12px 30px rgba(16,60,50,.12); }
.hero:after { content:""; position:absolute; width:260px; height:260px; border:1px solid rgba(255,255,255,.13); border-radius:50%; right:-55px; top:-125px; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
.hero-kicker { text-transform:uppercase; letter-spacing:.14em; font-size:.72rem; font-weight:700; color:#BCE3D2; margin-bottom:.45rem; }
.hero h1 { color:white; font-size:clamp(1.55rem,3vw,2.25rem); line-height:1.15; margin:0 0 .55rem 0; font-weight:750; }
.hero p { color:#E0F1E9; font-size:1rem; margin:0; max-width:850px; }
.hero-tag { display:inline-block; margin-top:1rem; padding:.28rem .68rem; border:1px solid rgba(255,255,255,.24); border-radius:999px; color:#E8F6EF; background:rgba(255,255,255,.09); font-size:.76rem; }
h1,h2,h3,h4 { color:var(--ink); letter-spacing:-.02em; }
h2 { font-weight:750; }
h3,h4 { font-weight:700; }
[data-testid="stMetric"] { background:#FFFFFF; border:1px solid var(--line); border-radius:15px; padding:1rem 1.05rem; box-shadow:0 4px 14px rgba(24,55,44,.035); }
[data-testid="stMetricLabel"] { color:var(--muted) !important; font-weight:600; }
[data-testid="stMetricValue"] { color:var(--green-dark); font-weight:750; }
[data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] { gap:1rem; }
[data-testid="stAlert"] { border-radius:12px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
[data-testid="stPlotlyChart"] { background:#FFFFFF; border:1px solid var(--line); border-radius:14px; padding:.35rem .45rem .1rem .45rem; box-shadow:0 4px 14px rgba(24,55,44,.025); }
.stButton button, .stDownloadButton button { border-radius:10px; font-weight:650; border:1px solid #C9DED5; }
.stButton button[kind="primary"] { background:#167D65; border-color:#167D65; }
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] { border-radius:9px; }
.small-note { font-size:.84rem; color:var(--muted); }
.section-kicker { color:var(--green); font-size:.72rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.15rem; }
div[data-testid="stExpander"] { border:1px solid var(--line); border-radius:12px; background:#fff; }
@media (max-width: 700px) { .block-container { padding-left:1rem; padding-right:1rem; } .hero { padding:1.25rem; } }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    for c in ["state","district","market","commodity","variety","arrival_date"]:
        df[c] = df[c].astype("string").str.strip()
    for c in ["min_price","max_price","modal_price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["arrival_dt"] = pd.to_datetime(df["arrival_date"], dayfirst=True, errors="coerce")
    # Zero is treated as missing for min/max only. Modal price is the observed market price.
    df["min_price_clean"] = df["min_price"].where(df["min_price"] > 0)
    df["max_price_clean"] = df["max_price"].where(df["max_price"] > 0)
    df["modal_price_clean"] = df["modal_price"].where(df["modal_price"] > 0)
    df["price_range"] = df["max_price_clean"] - df["min_price_clean"]
    return df

@st.cache_data
def load_index():
    idx = pd.read_csv(INDEX_PATH)
    idx["crop"] = idx["crop"].astype("string").str.strip()
    year_cols = [c for c in idx.columns if c.startswith("_")]
    idx = idx.dropna(subset=["crop"]).copy()
    for c in year_cols:
        idx[c] = pd.to_numeric(idx[c], errors="coerce")
    return idx, year_cols

df = load_data()
idx, year_cols = load_index()
years = [c[1:].replace("_","-") for c in year_cols]
# The supplied historical price table has one date only; do not imply daily trend forecasting.
valid_modal = df[df["modal_price_clean"].notna()].copy()

with st.sidebar:
    st.markdown("<div style='font-size:2rem;margin:.2rem 0 .3rem 0'>🌾</div><div style='font-size:1.08rem;font-weight:800;line-height:1.25'>AGRI<span style='color:#8DD2B7'>WISE</span></div><div style='font-size:.76rem;color:#B9D1C8;margin:.25rem 0 1rem 0'>FOOD PROCUREMENT INTELLIGENCE</div>", unsafe_allow_html=True)
    st.caption("GROUP 1 · DECISION SUPPORT SUITE")
    page = st.radio("Navigate", ["Overview", "Procurement planner", "Market-wise analysis", "Commodity-wise comparison", "Price quality & risk", "Wholesale index forecast", "About & methodology"])
    st.divider()
    st.caption("DATA COVERAGE")
    st.write("Market snapshot · 06 Apr 2018")
    st.write("Wholesale index · 2004–05 to 2011–12")
    st.markdown("<div style='margin-top:1rem;padding:.75rem;border:1px solid #31564D;border-radius:10px;background:#183D34;font-size:.76rem;color:#C7DDD4'>Prototype mode<br><b style='color:#F4D58B'>Historical data · Not live</b></div>", unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="hero-kicker">AGRICULTURE · FOOD SUPPLY CHAIN · BUSINESS INTELLIGENCE</div><h1>Food Price Intelligence<br>& Procurement Decision System</h1><p>Turn market price observations into clearer sourcing decisions. Compare markets, plan allocations and estimate purchase costs with your operational inputs.</p><span class="hero-tag">✦ Procurement analytics workspace</span></div>', unsafe_allow_html=True)

if page == "Overview":
    st.subheader("Dataset snapshot")
    a,b,c,d1 = st.columns(4)
    a.metric("Market records", f"{len(df):,}")
    b.metric("States", f"{df.state.nunique():,}")
    c.metric("Markets", f"{df.market.nunique():,}")
    d1.metric("Commodities", f"{df.commodity.nunique():,}")
    st.info("The market dataset contains 7,418 records for a single arrival date: 06/04/2018. It supports cross-market comparisons for that date, not a historical daily trend or a validated market-price time-series forecast.")
    left,right = st.columns([1.2,1])
    with left:
        st.markdown("#### Modal price by commodity")
        comm = (valid_modal.groupby("commodity",as_index=False)
                .agg(avg_modal=("modal_price_clean","mean"), records=("modal_price_clean","size"))
                .sort_values("avg_modal",ascending=False).head(15))
        fig=px.bar(comm,x="commodity",y="avg_modal",hover_data=["records"],labels={"avg_modal":"Average modal price (₹/quintal)","commodity":"Commodity"},title="15 commodities with highest average modal price")
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("#### Records by state")
        states=df.state.value_counts().head(12).rename_axis("state").reset_index(name="records")
        fig=px.bar(states,x="records",y="state",orientation="h",labels={"records":"Records","state":"State"})
        fig.update_layout(yaxis={"categoryorder":"total ascending"})
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Price measures")
    corr = df[["min_price_clean","max_price_clean","modal_price_clean"]].corr()
    fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdYlGn",zmin=-1,zmax=1,aspect="auto",title="Correlation between available price measures")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Correlation is descriptive, not proof of causation. Zero min/max values are treated as missing in these calculations.")

elif page == "Procurement planner":
    st.subheader("Procurement planner · Find the best market mix")
    st.write("Build a practical buying scenario for one commodity. The app ranks markets by estimated landed cost and allocates your order to the cheapest eligible sources.")
    st.info("Market modal prices are historical observations from 06 Apr 2018. Transport cost and available quantity are entered by you because they are not present in the supplied dataset. Replace them with current quotations and confirmed supplier capacities before making a purchase.")

    p1, p2, p3 = st.columns([1.2, 1, 1])
    commodity_options = sorted(valid_modal.commodity.dropna().unique())
    selected_commodity = p1.selectbox("Commodity", commodity_options, key="proc_commodity")
    requested_qty = p2.number_input("Required quantity (quintals)", min_value=1.0, value=100.0, step=5.0, key="proc_qty")
    strategy = p3.radio("Procurement strategy", ["Split across markets", "Single market only"], help="Split mode fills the order from the lowest landed-cost markets first, subject to the capacity you enter.")

    candidates = (valid_modal[valid_modal.commodity == selected_commodity]
        .groupby(["state", "district", "market"], as_index=False)
        .agg(observed_modal_price=("modal_price_clean", "mean"),
             observed_min_price=("min_price_clean", "mean"),
             observed_max_price=("max_price_clean", "mean"),
             records=("modal_price_clean", "size")))
    candidates = candidates.dropna(subset=["observed_modal_price"]).copy()
    candidates = candidates.sort_values("observed_modal_price").reset_index(drop=True)

    if candidates.empty:
        st.warning("No positive modal-price observations are available for this commodity.")
    else:
        st.markdown("#### Add your operational inputs")
        st.caption("These two columns are planning assumptions, not dataset facts. Enter a current transport charge and a supplier-confirmed available quantity for each market. Default capacity is set to the requested quantity only to make the scenario editable; confirm it before relying on the plan.")
        edit = candidates[["state", "district", "market", "observed_modal_price", "observed_min_price", "observed_max_price", "records"]].copy()
        edit["transport_cost_per_quintal"] = 0.0
        edit["available_qty_quintal"] = float(requested_qty)
        edited = st.data_editor(
            edit,
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            column_config={
                "state": st.column_config.TextColumn("State", disabled=True),
                "district": st.column_config.TextColumn("District", disabled=True),
                "market": st.column_config.TextColumn("Market", disabled=True),
                "observed_modal_price": st.column_config.NumberColumn("Historical modal ₹/qtl", format="₹%.2f", disabled=True),
                "observed_min_price": st.column_config.NumberColumn("Historical min ₹/qtl", format="₹%.2f", disabled=True),
                "observed_max_price": st.column_config.NumberColumn("Historical max ₹/qtl", format="₹%.2f", disabled=True),
                "records": st.column_config.NumberColumn("Records", disabled=True),
                "transport_cost_per_quintal": st.column_config.NumberColumn("Your transport ₹/qtl", min_value=0.0, step=10.0, format="₹%.2f"),
                "available_qty_quintal": st.column_config.NumberColumn("Confirmed supply (qtl)", min_value=0.0, step=10.0, format="%.2f"),
            },
            key="procurement_market_inputs")

        edited = edited.copy()
        edited["landed_cost_per_quintal"] = edited["observed_modal_price"] + edited["transport_cost_per_quintal"].fillna(0)
        eligible = edited[(edited["available_qty_quintal"].fillna(0) > 0) & (edited["landed_cost_per_quintal"] > 0)].sort_values("landed_cost_per_quintal").copy()
        st.markdown("#### Recommendation")
        if eligible.empty:
            st.warning("Enter a positive available quantity for at least one market to generate a procurement plan.")
        else:
            allocations = []
            remaining = float(requested_qty)
            if strategy == "Single market only":
                feasible = eligible[eligible.available_qty_quintal >= requested_qty]
                if not feasible.empty:
                    best_row = feasible.iloc[0]
                    allocations.append((best_row, float(requested_qty)))
                    remaining = 0.0
            else:
                for _, row in eligible.iterrows():
                    if remaining <= 0:
                        break
                    qty = min(remaining, float(row.available_qty_quintal))
                    if qty > 0:
                        allocations.append((row, qty))
                        remaining -= qty
            if not allocations:
                st.error("No single market has enough confirmed capacity for the full order. Switch to split procurement or increase a supplier's confirmed capacity.")
            else:
                plan_rows = []
                for row, qty in allocations:
                    plan_rows.append({
                        "State": row.state, "District": row.district, "Market": row.market,
                        "Quantity (quintals)": qty,
                        "Historical modal price (₹/qtl)": row.observed_modal_price,
                        "Transport input (₹/qtl)": row.transport_cost_per_quintal,
                        "Estimated landed cost (₹/qtl)": row.landed_cost_per_quintal,
                        "Estimated line total (₹)": qty * row.landed_cost_per_quintal,
                    })
                plan = pd.DataFrame(plan_rows)
                purchased = float(plan["Quantity (quintals)"].sum())
                total_cost = float(plan["Estimated line total (₹)"].sum())
                avg_landed = total_cost / purchased if purchased else 0
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Quantity allocated", f"{purchased:,.2f} qtl")
                m2.metric("Estimated purchase + transport", f"₹{total_cost:,.0f}")
                m3.metric("Average landed cost", f"₹{avg_landed:,.2f}/qtl")
                m4.metric("Markets selected", f"{len(plan)}")
                if remaining > 0:
                    st.warning(f"Shortfall: {remaining:,.2f} quintals could not be allocated from the capacities entered. Confirm more supply before purchase.")
                else:
                    st.success("The entered quantity is fully allocated under the current scenario inputs.")
                st.dataframe(plan, use_container_width=True, hide_index=True)
                if len(plan) > 1:
                    fig = px.pie(plan, names="Market", values="Quantity (quintals)", title="Recommended quantity split by market", hover_data=["Estimated line total (₹)"])
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info(f"Best feasible single-market option in this scenario: **{plan.iloc[0]['Market']}** ({plan.iloc[0]['District']}, {plan.iloc[0]['State']}).")

                st.markdown("#### Compare against your current buying market")
                benchmark_names = [f"{r.market} · {r.district} · {r.state}" for _, r in edited.iterrows()]
                benchmark_choice = st.selectbox("Current / benchmark market", benchmark_names, key="proc_benchmark")
                benchmark_idx = benchmark_names.index(benchmark_choice)
                benchmark = edited.iloc[benchmark_idx]
                benchmark_capacity_ok = float(benchmark.available_qty_quintal) >= requested_qty
                if benchmark_capacity_ok:
                    benchmark_cost = float(requested_qty * benchmark.landed_cost_per_quintal)
                    difference = benchmark_cost - total_cost if remaining == 0 else None
                    if difference is not None:
                        st.metric("Estimated difference vs benchmark", f"₹{difference:,.0f}", help="Positive means the recommended plan is cheaper. This compares only the user-entered scenario costs.")
                    else:
                        st.caption("A full-order comparison is unavailable because the recommended plan has a supply shortfall.")
                else:
                    st.caption("The benchmark market does not have enough capacity entered to cover the full order; comparison is not shown.")

                st.download_button("⬇ Download procurement plan (CSV)", plan.to_csv(index=False).encode("utf-8"), file_name="procurement_recommendation.csv", mime="text/csv")
                with st.expander("How the recommendation is calculated"):
                    st.write("Estimated landed cost per quintal = historical observed modal price + transport cost entered by you. The planner sorts markets from lowest to highest landed cost, then allocates demand against the available quantities entered. It does not include taxes, market fees, loading, unloading, quality differences, wastage, credit terms or supplier reliability unless you include them in your own transport/cost inputs.")

elif page == "Market-wise analysis":
    st.subheader("Market-wise commodity prices")
    c1,c2,c3=st.columns(3)
    state=c1.selectbox("State",sorted(df.state.dropna().unique()))
    districts=sorted(df.loc[df.state==state,"district"].dropna().unique())
    district=c2.selectbox("District",districts)
    markets=sorted(df.loc[(df.state==state)&(df.district==district),"market"].dropna().unique())
    market=c3.selectbox("Market",markets)
    subset=df[(df.state==state)&(df.district==district)&(df.market==market)].copy()
    st.write(f"**{state} → {district} → {market}** · {len(subset)} commodity/variety records")
    chart_metric=st.radio("Price measure",["Modal price","Minimum price","Maximum price"],horizontal=True)
    col={"Modal price":"modal_price_clean","Minimum price":"min_price_clean","Maximum price":"max_price_clean"}[chart_metric]
    chart_data=subset.dropna(subset=[col]).sort_values(col,ascending=False)
    if chart_data.empty:
        st.warning("No positive values are available for this measure in the selected market.")
    else:
        fig=px.bar(chart_data,x="commodity",y=col,color="variety",hover_data=["min_price","max_price","modal_price"],labels={col:f"{chart_metric} (₹/quintal)","commodity":"Commodity","variety":"Variety"},title=f"{chart_metric} by commodity")
        fig.update_layout(xaxis_tickangle=-40)
        st.plotly_chart(fig,use_container_width=True)
        # chart_data still contains the selected cleaned price column (e.g. modal_price_clean).
        # Sort the full DataFrame first, then select only the display columns.
        table_data = chart_data.sort_values(by=col, ascending=False)[
            ["commodity", "variety", "min_price", "max_price", "modal_price"]
        ]
        st.dataframe(table_data, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download selected market data (CSV)",chart_data[["state","district","market","commodity","variety","arrival_date","min_price","max_price","modal_price"]].to_csv(index=False).encode("utf-8"),file_name="market_prices.csv",mime="text/csv")

elif page == "Commodity-wise comparison":
    st.subheader("Compare one commodity across markets")
    c1,c2,c3=st.columns(3)
    state=c1.selectbox("State",sorted(df.state.dropna().unique()),key="cs")
    districts=sorted(df.loc[df.state==state,"district"].dropna().unique())
    district=c2.selectbox("District",districts,key="cd")
    commodities=sorted(df.loc[(df.state==state)&(df.district==district),"commodity"].dropna().unique())
    commodity=c3.selectbox("Commodity",commodities)
    subset=df[(df.state==state)&(df.district==district)&(df.commodity==commodity)].copy()
    subset=subset.dropna(subset=["modal_price_clean"])
    if subset.empty:
        st.warning("No positive modal-price records found for this selection.")
    else:
        # One record per market/commodity/variety can occur; aggregate within market for a fair comparison.
        comp=(subset.groupby("market",as_index=False)
              .agg(min_price=("min_price_clean","mean"),max_price=("max_price_clean","mean"),
                   modal_price=("modal_price_clean","mean"),records=("modal_price_clean","size")))
        comp=comp.sort_values("modal_price")
        best=comp.iloc[0]
        st.success(f"Lowest observed average modal price in this selection: **{best['market']} — ₹{best['modal_price']:,.0f}/quintal**. This is a historical observation for the supplied date, not a live quote.")
        fig=px.bar(comp,x="market",y="modal_price",hover_data=["min_price","max_price","records"],labels={"modal_price":"Average modal price (₹/quintal)","market":"Market"},title=f"{commodity}: modal price comparison across {len(comp)} markets")
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(comp,use_container_width=True,hide_index=True)
        st.download_button("⬇ Download commodity comparison (CSV)",comp.to_csv(index=False).encode("utf-8"),file_name="commodity_market_comparison.csv",mime="text/csv")

elif page == "Price quality & risk":
    st.subheader("Data quality and procurement risk indicators")
    zero_min=int((df.min_price.fillna(0)<=0).sum())
    zero_max=int((df.max_price.fillna(0)<=0).sum())
    zero_modal=int((df.modal_price.fillna(0)<=0).sum())
    reversed_range=int(((df.min_price>0)&(df.max_price>0)&(df.min_price>df.max_price)).sum())
    outside=int(((df.min_price>0)&(df.max_price>0)&(df.modal_price>0)&((df.modal_price<df.min_price)|(df.modal_price>df.max_price))).sum())
    x1,x2,x3,x4=st.columns(4)
    x1.metric("Zero/missing min price",f"{zero_min:,}")
    x2.metric("Zero/missing max price",f"{zero_max:,}")
    x3.metric("Zero/missing modal price",f"{zero_modal:,}")
    x4.metric("Min price > max price",f"{reversed_range:,}")
    st.caption("Zero values are treated as missing, not as free produce. The checks above are field-level checks; a missing min/max does not automatically invalidate a positive modal price.")
    st.markdown("#### Modal price distribution")
    fig=px.histogram(valid_modal,x="modal_price_clean",nbins=40,marginal="box",labels={"modal_price_clean":"Modal price (₹/quintal)"})
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Markets with highest within-market modal-price spread")
    spread=(valid_modal.groupby(["state","district","market"],as_index=False)
            .agg(lowest_modal=("modal_price_clean","min"),highest_modal=("modal_price_clean","max"),commodities=("commodity","nunique")))
    spread["spread"]=spread.highest_modal-spread.lowest_modal
    spread=spread.sort_values("spread",ascending=False).head(15)
    st.dataframe(spread,use_container_width=True,hide_index=True)
    st.caption("This spread compares different commodities in the same market. It is not a volatility measure for one commodity over time.")
    st.markdown("#### Records needing review")
    bad=df[(df.min_price.fillna(0)<=0)|(df.max_price.fillna(0)<=0)|((df.min_price>0)&(df.max_price>0)&(df.min_price>df.max_price))]
    st.write(f"{len(bad):,} rows have a zero/missing min or max price, or a reversed min/max range.")
    st.dataframe(bad[["state","district","market","commodity","arrival_date","min_price","max_price","modal_price"]].head(300),use_container_width=True,hide_index=True)
    st.download_button("⬇ Download flagged records (CSV)",bad.to_csv(index=False).encode("utf-8"),file_name="price_quality_flags.csv",mime="text/csv")

elif page == "Wholesale index forecast":
    st.subheader("Wholesale price index: historical values and SVR illustration")
    st.warning("This is a separate annual wholesale price-index dataset (2004–05 to 2011–12), not the 2018 market-level commodity-price file. The supplied notebook fits an RBF Support Vector Regression model to only eight annual observations and extrapolates eight years. Treat its forecast as an illustration, not a dependable procurement forecast.")
    crops=sorted(idx.crop.dropna().unique())
    crop=st.selectbox("Select crop / index group",crops,index=crops.index("All Agriculture") if "All Agriculture" in crops else 0)
    row=idx[idx.crop==crop].iloc[0]
    vals=row[year_cols].astype(float).values
    X=np.arange(len(vals)).reshape(-1,1)
    # Preserve the supplied notebook's SVR settings.
    model=SVR(C=0.5,epsilon=0.01,gamma="auto")
    model.fit(X,vals)
    future_X=np.arange(len(vals),len(vals)+8).reshape(-1,1)
    pred=model.predict(future_X)
    hist_years=[c[1:].replace("_","-") for c in year_cols]
    future_years=["2012-13","2013-14","2014-15","2015-16","2016-17","2017-18","2018-19","2019-20"]
    plot=pd.DataFrame({"Year":hist_years+future_years,"Index":list(vals)+list(pred),"Type":["Historical"]*len(vals)+["SVR estimate"]*len(pred)})
    fig=px.line(plot,x="Year",y="Index",color="Type",markers=True,title=f"{crop}: historical index and SVR extrapolation")
    st.plotly_chart(fig,use_container_width=True)
    hist_col,pred_col=st.columns(2)
    hist_col.metric("Last supplied historical index",f"{vals[-1]:.1f}",hist_years[-1])
    pred_col.metric("First SVR estimate",f"{pred[0]:.2f}",future_years[0])
    result=plot.copy()
    st.dataframe(result,use_container_width=True,hide_index=True)
    st.download_button("⬇ Download historical + SVR series (CSV)",result.to_csv(index=False).encode("utf-8"),file_name="wholesale_index_svr_forecast.csv",mime="text/csv")
    st.markdown("#### Model limitations")
    st.write("- Only eight annual data points are available for each group.")
    st.write("- The supplied notebook does not report a held-out test score or compare against a baseline.")
    st.write("- Extrapolation from eight observations is highly uncertain; the near-flat All Agriculture forecast in the supplied `price_prediction.csv` demonstrates this limitation.")
    st.write("- The notebook's `price_prediction.csv` records All Agriculture historical values and the supplied 2012–13 to 2019–20 SVR estimates. This app reproduces the same SVR configuration for the selected group.")

elif page == "About & methodology":
    st.subheader("Project scope, data lineage and method")
    st.markdown("#### Data sources supplied with this project")
    st.write("**1. `total.csv`** — 7,418 market-level records with state, district, market, commodity, variety, arrival date, minimum price, maximum price and modal price.")
    st.write("**2. `wholesale_price.csv`** — 12 crop/index groups with annual index values from 2004–05 through 2011–12, plus one blank row.")
    st.write("**3. `price_prediction.csv`** — the original notebook output: eight historical All Agriculture index values and eight SVR estimates for 2012–13 through 2019–20.")
    st.markdown("#### Data preparation")
    st.write("- Text columns are trimmed to remove surrounding whitespace.")
    st.write("- Numeric price columns are parsed as numbers.")
    st.write("- Zero min/max values are treated as unavailable for min/max analysis; they are not interpreted as zero-cost prices.")
    st.write("- Market comparisons use positive modal prices and aggregate repeated rows by market where needed.")
    st.markdown("#### Analytical methods")
    st.write("- Descriptive aggregation for commodity and market comparisons.")
    st.write("- Correlation analysis across minimum, maximum and modal price fields.")
    st.write("- Data-quality checks for zero/missing prices and reversed min/max ranges.")
    st.write("- RBF SVR with C=0.5 and epsilon=0.01, matching the supplied forecasting notebook.")
    st.markdown("#### Business use")
    st.write("Use the Procurement planner to create a scenario-based market allocation. Enter current transport costs and confirmed supply capacities; then verify current quotations, quality, fees, delivery time and perishability before purchasing. The app is a decision-support prototype, not a live market feed. The procurement planner uses user-entered logistics and supply assumptions.")
    st.markdown("#### Known limitations")
    st.write("- The market dataset contains only one arrival date (06/04/2018), so it cannot establish price trends, seasonality or daily price volatility.")
    st.write("- The dataset is historical and must not be presented as current market prices.")
    st.write("- The annual index dataset has only eight historical points per series and no documented validation metrics.")
    st.write("- No transport, supplier capacity, quality grade, arrivals/volume, demand, storage or spoilage data are supplied. The Procurement planner therefore relies on user-entered transport and capacity assumptions and estimates only a partial landed cost; it does not calculate true end-to-end cost or profit.")
    st.write("- Forecast outputs are estimates and should not be treated as guarantees.")
    st.markdown("#### Run locally")
    st.code("pip install -r requirements.txt\nstreamlit run app.py",language="bash")

st.divider()
foot_l, foot_r = st.columns([2,1])
with foot_l:
    st.caption("AGRIWISE · GROUP 1 | ARPANA · NAVAJITH · YASIM · UVAISE")
with foot_r:
    st.caption("Prototype · Historical data only · Verify quotations before purchase")