import streamlit as st 
import pandas as pd  
import pickle

with open("churn.pkl","rb") as file:
    model=pickle.load(file)

st.title("Customer Churn Prediction")
Age=st.number_input("Enter the age of the customer")
Gender=st.selectbox("Select the Gender of customer",['Male','Female'])
Tenure=st.slider("Enter the customer tenure",1,100)
Usage_Frequency=st.number_input("Enter the usage frequency")
Support_Calls=st.number_input("Enter the Support Calls taken")
Payment_delay=st.number_input("Enter the payment delay days")
Subscription_Type=st.selectbox("Select the subscription type",["Basic","Standard","Premium"])
Contract_Length=st.selectbox("Select the Contract length",["Quarterly","Monthly","Annual"])
Total_Spend=st.number_input("Enter the Total spend")
Last_Interaction=st.number_input("Enter the last interaction")
#Age,Gender,Tenure,Usage Frequency,Support Calls,Payment Delay,Subscription Type,Contract Length,Total Spend,Last Interaction
if st.button("Predict"):
    input_data=pd.DataFrame({
        "Age":[Age],
        "Gender":[Gender],
        "Tenure":[Tenure],
        "Usage Frequency":[Usage_Frequency],
        "Support Calls":[Support_Calls],
        "Payment Delay":[Payment_delay],
        "Subscription Type":[Subscription_Type],
        "Contract Length":[Contract_Length],
        "Total Spend":[Total_Spend],
        "Last Interaction":[Last_Interaction]
        
    })
    prediction=model.predict(input_data)
       
    if prediction==1:
        st.subheader("The Customer Won't leave the company")
    else:
        st.subheader("The Customer leaving the Company and immediately conduct surveys") 