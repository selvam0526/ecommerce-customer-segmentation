# E-commerce Customer Segmentation & Repeat-Purchase Prediction

**Live app:** [https://ecommerce-customer-segmentation-26.streamlit.app/](https://ecommerce-customer-segmentation-26.streamlit.app/)

![Dashboard](images/Dashboard_1.png)
![Customer lookup](images/Dashboard_2.png)
![Upload and score](images/Dashboard_3.png)

An end-to-end data science project on the UCI **Online Retail** data set (541,909 invoice lines, 1 Dec 2010 - 9 Dec 2011):

* **Customer segmentation** with K-Means on log-scaled RFM features (2 segments; the higher-value group is 41% of customers and about 87% of net sales).
* **90-day repeat-purchase prediction** with a gradient-boosting model trained on leakage-safe, point-in-time snapshots (test ROC-AUC 0.740, F1 0.725).
* A **Streamlit app** with a dashboard, a customer lookup and a page that scores your own transactions file.

The full analysis lives in `notebooks/Ecommerce_Customer_Segmentation_Complete_Project_.ipynb` (included unchanged).

## Project structure

```
ecommerce-customer-segmentation/
├── app.py                         Streamlit app (Dashboard, Customer lookup, Upload and score)
├── src/
│   ├── features.py                Cleaning and feature engineering (mirrors notebook Parts 2, 4, 7)
│   └── predict.py                 Model loading, segment naming and scoring
├── models/
│   ├── customer_segmentation_pipeline.joblib
│   ├── repeat_purchase_model.joblib
│   └── package_metadata.json
├── data/                          Small files used by the app (full data.csv is NOT required)
│   ├── sample_transactions.csv    Raw-format sample for the upload page
│   ├── customer_scores.csv        Scores for all 4,339 customers
│   └── *.csv                      Result tables used by the dashboard
├── notebooks/                     The original notebook (unchanged)
├── scripts/prepare_artifacts.py   Rebuilds the files in data/ from the full data.csv
├── tests/test_pipeline.py         Automated tests
├── .streamlit/config.toml         Theme and upload limit
├── .vscode/                       VS Code settings and a debug launcher
├── requirements.txt               Pinned runtime dependencies
├── requirements-dev.txt           Adds pytest
└── LICENSE
```

## 1. Run in VS Code

Requirements: **Python 3.12** and VS Code with the Python extension.

1. Open VS Code, choose **File > Open Folder** and select this project folder.
2. Open a terminal (**Terminal > New Terminal**) and create a virtual environment.

   Windows (PowerShell):
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

   macOS / Linux:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements-dev.txt
   ```
4. In VS Code press **Ctrl+Shift+P** > **Python: Select Interpreter** and choose the `.venv` one.
5. Start the app:
   ```bash
   streamlit run app.py
   ```
   It opens at http://localhost:8501. You can also use **Run and Debug > Streamlit: run app.py**.
6. (Optional) Run the tests: `python -m pytest -q`

> The package versions are pinned on purpose: the `.joblib` model files were created with scikit-learn 1.8.0 and may not load with other versions.

## 2. Push to GitHub from VS Code

1. Create an empty repository on https://github.com/new (for example `ecommerce-customer-segmentation`). Do not add a README there.
2. In the VS Code terminal, from the project folder:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: customer segmentation project and Streamlit app"
   git branch -M main
   git remote add origin https://github.com/<your-username>/ecommerce-customer-segmentation.git
   git push -u origin main
   ```
   (You can do the same from the **Source Control** panel using **Publish to GitHub**.)

`data/data.csv` is excluded by `.gitignore`, so the 45 MB raw file is not uploaded. Everything the app needs is already in the repository.

## 3. Deploy on Streamlit Community Cloud (free)

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** > **Deploy a public app from GitHub**.
3. Choose your repository, branch `main` and main file path `app.py`.
4. Open **Advanced settings** and select **Python 3.12**.
5. Click **Deploy**. The first build takes a few minutes. Every later `git push` redeploys automatically.

Add the live URL and the GitHub link to your resume and LinkedIn.

## Using the app

* **Dashboard**: segment sizes, share of sales, business recommendations, sales trends, top products and model performance.
* **Customer lookup**: pick a CustomerID to see the segment, the chance of buying again within 90 days and how the customer compares with the segment median.
* **Upload and score**: use the bundled sample or upload your own CSV with these columns: `InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country` (dates as `12/1/2010 8:26`). Download the scored table as CSV.

## Re-running the notebook or rebuilding the data files

1. Put the full `data.csv` in `data/` (it is git-ignored).
2. Run the notebook from VS Code (select the `.venv` kernel). It saves its results in `notebooks/outputs/`.
3. Rebuild the app files if you change the data or models:
   ```bash
   python scripts/prepare_artifacts.py --data data/data.csv --notebook-outputs notebooks/outputs
   ```
   The notebook also writes fresh model files to `notebooks/outputs/deployment/models/`; copy them into `models/` to use them.

## Limitations

* The repeat-purchase model has moderate strength (ROC-AUC about 0.74) and was trained on one retailer's one-year history. Use the probabilities to rank customers, and validate before any production use.
* The segmentation has two broad segments (silhouette about 0.31), so it is a coarse view of the customer base.
* Dates in uploaded files are expected as month/day/year; other formats are parsed on a best-effort basis.
* The data set is a public UCI sample and contains data-quality issues (cancellations, duplicates, extreme quantities) that the notebook documents.

## Tech stack

Python 3.12, pandas, NumPy, scikit-learn, Streamlit, Plotly, joblib.
