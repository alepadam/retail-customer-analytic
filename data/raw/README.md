# Raw data (not committed)

Download the following files and place them in this folder:

1. **Online Retail II** — https://archive.ics.uci.edu/dataset/502/online+retail+ii
   - Download the `.xlsx` file. It contains two sheets: `Year 2009-2010` and
     `Year 2010-2011`. Save it here as `online_retail_II.xlsx`.

2. **UK CPI (monthly)** — https://fred.stlouisfed.org/series/GBRCPIALLMINMEI
   - Download as CSV, save as `uk_cpi.csv`.

3. **GBP/USD exchange rate (daily)** — https://fred.stlouisfed.org/series/DEXUSUK
   - Save as `gbp_usd.csv`. FRED's download button defaults to the last 5
     years, which does **not** include 2009–2011. Either choose **Max** as the
     date range before downloading, or use this direct link, which covers the
     transaction period:
     https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSUK&cosd=2009-01-01&coed=2012-12-31

Both macro files must cover every month from Dec 2009 to Dec 2011.
`01_data_loading_sql.ipynb` checks this and stops with an error if a month
is missing.

`01_data_loading_sql.ipynb` expects exactly these three filenames in this folder.
