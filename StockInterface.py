import TimeSeries as ts
import streamlit as st
import requests

def intro():
    st.title("Welcome to the Stock Prediction Model!")
    st.warning("AI Stock Prediction models are never 100% true as they can't predict events that may happen in the future.")
intro()

def main():
    st.subheader("Great! Let's Begin.")
    searchInput = st.text_input('Enter your desired stock below.', placeholder="Ex. BA, IBM, WMT, etc..")
    apiKey = st.text_input('Enter your Alpha Vantage API key.', type="password")
    searchList = []
    if not searchInput:
        st.info("Please enter a stock symbol to search.")
        return
    if not apiKey:
        st.info("Please enter your Alpha Vantage API key.")
        return
    try:
        #URL Search Builder
        baseurl = "https://www.alphavantage.co/query"
        params = {"function": "SYMBOL_SEARCH", "keywords": searchInput, "apikey": apiKey}
        r = requests.get(baseurl, params=params, timeout=10)
        data = r.json()

        if "bestMatches" not in data:
            message = data.get("Error Message") or data.get("Note") or data.get("Information") or "Unexpected response from Alpha Vantage."
            st.warning(message, icon="⚠️")
            return

        try:
            for infoDict in data["bestMatches"]:
                searchList += [infoDict['1. symbol']]
            stock = st.selectbox("Let's make it specific :)", tuple(searchList))
            ts.runModel(stock, apiKey)

        except Exception:
            st.warning('Sorry No Results!', icon="⚠️")
    except Exception:
        st.warning('Sorry it looks like we\'re experiencing high traffic at the moment! Please try again later.', icon="😢")


agree = st.checkbox("Click to accept this warning, indicating that you understand the model will NOT perfectly predict the future")
if agree:
    main()




