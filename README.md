# Customer Churn Prediction Web App

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)

## Live Web App

Live URL: [https://customer-churn-streamlit.streamlit.app/](https://customer-churn-app-bflmftduy98etvn6o4h52a.streamlit.app/

## Project Overview

This project is a Customer Churn Prediction Web Application built using Machine Learning and Streamlit.

The application allows users to enter customer information and predicts whether the customer is likely to churn or stay.

This project is part of my Machine Learning Fundamentals Internship - Week 5 assignment.

## Objective

- Build a customer churn prediction model.
- Preprocess customer data using a Machine Learning pipeline.
- Save the trained model using `joblib`.
- Build an interactive Streamlit application.
- Allow users to enter customer details.
- Generate real-time churn predictions.
- Display the churn probability.
- Deploy the application as a live web app.

## Machine Learning Problem

Customer churn occurs when a customer stops using a company's products or services.

Businesses can use churn prediction to identify customers who are at high risk of leaving and take preventive actions such as personalized offers, discounts, better customer support, retention campaigns, and customized service plans.

## App Output

### Customer Information

![Customer Information Output](outputs/customer_churn_prediction_output.png)

### Services

![Services Output](outputs/services_output.png)

### Contract, Payment, and Prediction

![Contract Payment Prediction Output](outputs/contract_payment_prediction_output.png)

## Tech Stack

- Python
- Streamlit
- Pandas
- Scikit-learn
- Joblib
- NumPy

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Prediction

The app predicts whether a customer is likely to:

- Churn
- Stay

It also displays the churn probability when the trained model supports probability prediction.
