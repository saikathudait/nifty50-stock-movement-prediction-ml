# NIFTY50 Stock Movement Prediction using Machine Learning

This project builds an end-to-end machine learning pipeline to predict next-day stock price movement (Up/Down) for NIFTY-50 companies using historical market data.

## Dataset
The dataset used in this project is sourced from Kaggle:

https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data

It contains daily stock-level data for NIFTY-50 companies, including open, high, low, close, volume, VWAP, and delivery metrics.

## Project Overview
The goal is to predict whether the next day’s closing price will be higher or lower than the current day. The project covers the full ML workflow:
- Data loading and merging of multiple stock CSV files
- Data cleaning and preprocessing
- Feature engineering for time-series stock data
- Training and evaluating multiple ML models
- Saving trained models for future inference

## Features Engineered
- Daily returns (1-day, 3-day, 5-day)
- Moving averages (5-day, 10-day)
- Momentum and volatility indicators
- Volume change and price range features
- VWAP-based signals

## Machine Learning Models
The following models are trained and compared:
- Random Forest Classifier
- XGBoost Classifier
- LightGBM Classifier

Models are evaluated using accuracy, confusion matrix, ROC curve, and feature importance analysis.

## Visualizations
- Price and volume trends for individual stocks
- Feature distributions and correlation heatmap
- Model comparison plots
- Predicted vs actual movement charts

## Saved Artifacts
Trained models and preprocessing objects are saved for reuse:
- random_forest.pkl
- xgboost.pkl
- lightgbm.pkl
- scaler.pkl

## Installation
Install required dependencies:
```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn joblib
