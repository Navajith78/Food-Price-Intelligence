# AGRIWISE | Food Price Intelligence & Procurement Decision System

A Streamlit decision-support prototype for agricultural commodity price comparison and scenario-based procurement planning.

## Professional interface
- Responsive workspace layout with branded navigation and visual hierarchy.
- Interactive Plotly charts and downloadable analysis tables.
- Procurement planner with editable transport cost and supplier-capacity assumptions.
- Market and commodity comparison, data-quality review, and annual wholesale-index SVR illustration.

## Run on Windows
1. Extract the project ZIP.
2. Open PowerShell in the `food_price_intelligence_app` folder (the folder containing `app.py`).
3. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
4. Start the app:
   ```powershell
   python -m streamlit run app.py
   ```
5. Open `http://localhost:8501` in your browser.

## Data and decision limitations
- `data/total.csv` contains 7,418 market-level records for one arrival date, 06/04/2018. Prices are historical observations, not current quotations; the file cannot establish daily price trends or volatility.
- The procurement planner adds user-entered transport cost per quintal to the historical observed modal price. Supplier capacity is also entered by the user. Confirm current quotations and supply before making a purchase.
- The estimated landed cost excludes costs not entered, including taxes, market fees, loading/unloading, quality differences, wastage, storage, financing and delivery risk.
- `wholesale_price.csv` contains only eight annual observations per index group. The SVR extrapolation is illustrative and has no documented held-out validation score.
- The prototype is not connected to a live AGMARKNET/data.gov.in feed or supplier inventory system.

## Team
Group 1 · ARPANA · NAVAJITH · YASIM · UVAISE
