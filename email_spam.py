from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import  accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import streamlit as st

# Data load
df=pd.read_csv("C:/Users/dell/AppData/Roaming/JetBrains/PyCharm2025.2/scratches/Email_spam_project/spam.csv",encoding='latin-1')
df=df[['v1','v2']]
df.columns=['label', 'message']
print(df.head)
print(df.shape)
print(df.columns)
print(df.info)
print(df['label'].value_counts())
print(df.isnull().sum())

# label encode (ham=0, spam=1)
le=LabelEncoder()
df['label']=le.fit_transform(df['label'])
print(df['label'].value_counts())
print(df.head())

# change text into number
cv=CountVectorizer()
X=cv.fit_transform(df['message'])
y=df['label']
print(X.shape)
print(y.shape)

# train_test_split data
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2, random_state=42)
print("Train data:",X_train.shape)
print("Test data:",X_test.shape)

# model
model=MultinomialNB()

# train model
model.fit(X_train,y_train)

# test data
y_pred=model.predict(X_test)


# Accuracy
print("Accuracy:",accuracy_score(y_test,y_pred))

# Detailed report
print(classification_report(y_test,y_pred))

# App UI
st.title("Email Spam Detector")
st.write("write any message - I'll find spam or not spam")

# User message input
user_input=st.text_area("Enter your message")

# Color theme
st.markdown("""
       <style>
       .stApp{
       background-color: black;
       }
       h1,h2,h3,p,label, .stText {
       color: #00ff00 !important;
       }
       .stTextArea textarea{
           background-color: black !important;
           color: #00FFFF !important;
           border: 1px solid #00FF00 !important;
           }
           .stButton {
           background-color: black !important;
           color: #00FF00 !important;
           border: 2px solid #00FF00 !important;
       </style>
       """,unsafe_allow_html=True)

# Button 
if st.button("Check"):
    input_vector=cv.transform([user_input])
    prediction=model.predict(input_vector)
    if prediction[0]==1:
        st.error("SPAM Detected")
    else:
        st.success("It'S NORMAL MESSAGE,NOT SPAM")
