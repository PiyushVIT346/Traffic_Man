from dotenv import load_dotenv
load_dotenv()
import streamlit as st 
import os
import sqlite3
import google.generativeai as genai

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def get_gemini_response(question,prompt):
    model=genai.GenerativeModel("gemini-pro")
    response=model.generate_content([prompt,question])
    return response.text

def read_sql_query(sql,db):
    conn=sqlite3.connect(db)
    cur=conn.cursor()
    cur.execute(sql)
    rows=cur.fetchall()
    conn.commit()
    conn.close()
    for row in rows:
        print(row)
    return rows

prompt=[
    """
You are an expert in converting English question to SQL query!
The SQL database has the name trafic2 and has the following columns - VIOLATION, PENALTY\n
\nFor example,\nExample 1- What penalty will be impose on person if he is Using Mobile While Driving,
the SQL command will be something like this SELECT PENALTY FROM RULES where VIOLATION="using mobile while driving" ;
\nExample2- Tell me if any person violated one way rule than what penalty will be imposed?,
the SQL command will be something like this SELECT PENALTY FROM RULES where VIOLATION="violating one way rule";
The values of column VIOLATION are: 'over speeding','drunk driving','jumping red light','driving without a license','using mobile while driving','not wearing a seatbelt ','not wearing a helmet','wrong lane driving','hit and run','rash & negligent driving','driving without insurance','parking violation','no pollution under control certificate','violating one-way rule','overloading','riding more than 2 Persons','minor driving a vehicle'.
\nTry to understand meaaning and find the similarity meaning of input with that of the value of VIOLATION column given.
Try to find dimilarity of input with value of column VIOLATION , if any similarity is found than use that value to construct sql command.
Use these value only for making SQL command.

also the sql code should not have ``` in beginning or end and sql word in output
    """
]

st.set_page_config(page_title="Trafic Management")
st.header("Ask me about rules and penalty")
question=st.text_input("Input: ",key="input")
submit=st.button("Ask the question")

if submit:
    response=get_gemini_response(question,prompt[0])
    print(response)
    data=read_sql_query(response,"trafic2.db")
    st.subheader("The Response is")
    for row in data:
        print(row)
        st.header(row)