import streamlit as st
import pandas as pd
import pickle

# Load model
with open("employee_attrition_model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")
st.title("🧑‍💼 Employee Attrition Prediction (Decision Tree)")

st.write("Enter all employee details below:")

# ---------- INPUTS ----------
col1, col2, col3 = st.columns(3)

with col1:
    Age = st.number_input("Age", 18, 60, 30)
    DailyRate = st.number_input("Daily Rate", 100, 1500, 500)
    DistanceFromHome = st.number_input("Distance From Home", 1, 30, 5)
    Education = st.selectbox("Education (1-5)", [1,2,3,4,5])
    EnvironmentSatisfaction = st.selectbox("Environment Satisfaction", [1,2,3,4])
    HourlyRate = st.number_input("Hourly Rate", 20, 100, 50)
    JobInvolvement = st.selectbox("Job Involvement", [1,2,3,4])
    JobLevel = st.selectbox("Job Level", [1,2,3,4,5])

with col2:
    JobSatisfaction = st.selectbox("Job Satisfaction", [1,2,3,4])
    MonthlyIncome = st.number_input("Monthly Income", 1000, 200000, 30000)
    MonthlyRate = st.number_input("Monthly Rate", 2000, 30000, 10000)
    NumCompaniesWorked = st.number_input("Companies Worked", 0, 10, 2)
    PercentSalaryHike = st.number_input("Salary Hike %", 10, 30, 15)
    PerformanceRating = st.selectbox("Performance Rating", [1,2,3,4])
    RelationshipSatisfaction = st.selectbox("Relationship Satisfaction", [1,2,3,4])
    TotalWorkingYears = st.number_input("Total Working Years", 0, 40, 10)

with col3:
    YearsAtCompany = st.number_input("Years at Company", 0, 40, 5)
    WorkLifeBalance = st.selectbox("Work Life Balance", [1,2,3,4])
    Gender = st.selectbox("Gender", ["Male", "Female"])
    MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    OverTime = st.selectbox("Over Time", ["Yes", "No"])
    BusinessTravel = st.selectbox("Business Travel", ["Rarely", "Frequently", "Non-Travel"])
    Department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    JobRole = st.selectbox("Job Role", ["Sales Executive","Research Scientist","Laboratory Technician",
                                       "Manufacturing Director","Healthcare Representative",
                                       "Manager","Sales Representative","Research Director","Human Resources"])
    EducationField = st.selectbox("Education Field",
                                  ["Life Sciences","Medical","Marketing","Technical Degree","Human Resources","Other"])

# ---------- ENCODING (MUST MATCH TRAINING) ----------
Gender = 1 if Gender == "Male" else 0
OverTime = 1 if OverTime == "Yes" else 0
MaritalStatus = {"Single":0,"Married":1,"Divorced":2}[MaritalStatus]
BusinessTravel = {"Rarely":0,"Frequently":1,"Non-Travel":2}[BusinessTravel]
Department = {"Sales":0,"Research & Development":1,"Human Resources":2}[Department]

JobRole_map = {
    "Sales Executive":0,"Research Scientist":1,"Laboratory Technician":2,
    "Manufacturing Director":3,"Healthcare Representative":4,
    "Manager":5,"Sales Representative":6,"Research Director":7,"Human Resources":8
}
JobRole = JobRole_map[JobRole]

EduField_map = {
    "Life Sciences":0,"Medical":1,"Marketing":2,
    "Technical Degree":3,"Human Resources":4,"Other":5
}
EducationField = EduField_map[EducationField]

# ---------- DATAFRAME ----------
input_df = pd.DataFrame([[
    Age,BusinessTravel,DailyRate,Department,DistanceFromHome,
    Education,EducationField,EnvironmentSatisfaction,Gender,
    HourlyRate,JobInvolvement,JobLevel,JobRole,JobSatisfaction,
    MaritalStatus,MonthlyIncome,MonthlyRate,NumCompaniesWorked,
    OverTime,PercentSalaryHike,PerformanceRating,
    RelationshipSatisfaction,TotalWorkingYears,
    WorkLifeBalance,YearsAtCompany
]], columns=model.feature_names_in_)

# ---------- PREDICTION ----------
if st.button("Predict Attrition"):
    result = model.predict(input_df)[0]
    if result == 1:
        st.error("⚠️ Employee is likely to LEAVE the company")
    else:
        st.success("✅ Employee is likely to STAY in the company")
