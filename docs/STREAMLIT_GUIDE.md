# Stock Price Prediction with AI-Powered Analysis

A comprehensive stock price prediction system using ARIMA, SARIMA, and Moving Average models with AI-generated insights using Google Gemini API.

## Features

✨ **Forecasting Models:**
- Moving Average
- Auto ARIMA (automatic parameter optimization)
- SARIMA (Seasonal ARIMA)
- ACF/PACF analysis

🤖 **AI Integration:**
- Google Gemini API for AI-generated analysis reports
- Automated market insights and recommendations
- Real-time stock analysis

📊 **Web UI:**
- Interactive Streamlit dashboard
- Multiple analysis views (Dashboard, Analysis, AI Insights, Model Comparison)
- Model performance comparison
- Beautiful visualizations

## Setup Instructions

### 1. Prerequisites
- Python 3.8+
- Virtual environment (venv)
- pip package manager

### 2. Install Dependencies

```powershell
# Activate virtual environment
venv\Scripts\Activate

# Install all packages
pip install -r requirements.txt
```

### 3. Get Google Gemini API Key (Free)

1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign up (free account)
3. Create API key
4. Copy the key

### 4. Set Environment Variable

Create `.env` file in project root:

```bash
# Copy from .env.example
cp .env.example .env

# Edit .env and add your API key
GEMINI_API_KEY=your_key_here
```

Or set it directly in PowerShell:

```powershell
$env:GEMINI_API_KEY="your_key_here"
```

### 5. Run the Streamlit App

```powershell
# Activate venv first
venv\Scripts\Activate

# Run the app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage Guide

### 📊 Dashboard Page
- View current stock price and key metrics
- See historical price trends
- 30-day performance tracking

### 🔍 Analysis Page
- Seasonal decomposition of stock price
- ADF stationarity test results
- Validate if series is stationary for ARIMA

### 🤖 AI Insights Page
- Click "Generate AI Report" button
- Google Gemini AI analyzes your stock data
- Get automated investment recommendations
- Analysis includes trend, volatility, and outlook

### 📈 Model Comparison Page
- Select which models to train
- Compare predictions side-by-side
- View RMSE scores for each model
- Visual forecast comparison

## Project Structure

```
stock-price-prediction-ARIMA-SARIMA/
├── app.py                          # Main Streamlit application
├── stock-price-prediction.ipynb     # Jupyter notebook with models
├── NSE-TATAGLOBAL.csv              # Stock data
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment template
├── .gitignore                      # Git ignore rules
└── README.md                       # This file
```

## Technologies Used

- **Time Series**: statsmodels, pmdarima
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **ML**: scikit-learn
- **Web UI**: Streamlit
- **AI**: Google Gemini API (free LLM)
- **Statistical**: scipy

## Model Details

### Moving Average
- Simple moving average forecasting
- Good for identifying trends
- RMSE-based evaluation

### Auto ARIMA
- Automatically finds optimal (p,d,q) parameters
- Tests combinations up to (3,1,3)
- Uses AIC for model selection
- Note: ACF/PACF analysis available in notebook

### SARIMA
- Seasonal ARIMA model
- Parameters: (1,1,1) x (1,1,1,12)
- Captures seasonal patterns
- Best for data with seasonal trends

## ACF/PACF Analysis

The Jupyter notebook includes ACF/PACF visualizations that help determine optimal ARIMA parameters:

- **ACF (AutoCorrelation)**: Shows correlation at different lags
- **PACF (Partial AutoCorrelation)**: Direct correlation after removing intermediate lags
- Use these to guide AR(p) and MA(q) parameter selection

## AI Insights Features

The AI report generator analyzes:
1. **Price Momentum**: 30-day trend and direction
2. **Volatility Analysis**: Risk assessment
3. **Volume Patterns**: Trading activity
4. **Investment Outlook**: Recommendations

Reports are generated using Google Gemini models (gemini-pro).

## Troubleshooting

### Issue: "GEMINI_API_KEY not found"
- Create `.env` file with your API key
- Or set environment variable in PowerShell

### Issue: "NSE-TATAGLOBAL.csv not found"
- Ensure CSV file is in project root directory

### Issue: Models training slowly
- This is normal for first run
- Results are cached for faster subsequent runs

### Issue: Stationarity test fails
- Try differencing the data more
- Adjust seasonal period in decomposition

## Future Enhancements

- [ ] Add more stock symbols
- [ ] Integrate real-time data APIs
- [ ] Add trading signals
- [ ] Portfolio optimization
- [ ] Risk analytics dashboard
- [ ] MLOps pipeline for model retraining
- [ ] Mobile app version
- [ ] Advanced deep learning models (LSTM, Transformer)

## License

MIT License - See LICENSE file

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review Streamlit docs: https://docs.streamlit.io
3. Check Gemini docs: https://ai.google.dev/docs
4. Review statsmodels documentation for model details

## Author Notes

This project demonstrates:
- Time series forecasting with classical methods (ARIMA/SARIMA)
- Data preprocessing and stationarity testing
- Model comparison and evaluation
- Integration with free AI APIs
- Building production-ready web applications with Streamlit

Happy forecasting! 📈
