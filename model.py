import pandas as pd 
import numpy as np 
from sklearn import linear_model
import math
import matplotlib.pyplot as plt 


df = pd.read_excel('ex_LR.xlsx')
print(df.head())
 #Data cleaning 
  #experience
df['experience'] = df['experience'].fillna('zero')
df['experience'] = df['experience'].str.strip().str.lower()
maps = {
    "zero" : 0 ,
    "one" : 1 ,  
    "two" : 2 , 
    "three" : 3 , 
    "four" : 4 , 
    "five" : 5 , 
    "six" : 6 , 
    "seven" : 7,
    "eight" : 8 , 
    "nine" : 9 , 
    "ten" : 10,
    "eleven": 11
}
df['experience'] = df['experience'].map(maps)
print(df)

 #test_score 
mean_test_score = math.floor(df['test_score'].mean())
df['test_score'] = df['test_score'].fillna(mean_test_score)
print(df)

#modéle : 
 #création : 
reg_model = linear_model.LinearRegression()
reg_model.fit(df[['experience' , 'test_score' , 'interview_score']] , df['salary(DHS)'])
val = reg_model.predict([[8 , 7.5 , 9]])
price = math.floor(val[0])
print(f"prix : {price} DHS")



X = np.linspace(df['experience'].min() , df['experience'].max() , 100)
mean_test = df['test_score'].mean()
mean_interview = df['interview_score'].mean()
y_predict = reg_model.predict(np.array([X , [mean_test]*100 , [mean_interview]*100]).T)

plt.scatter(df['experience'] , df['salary(DHS)'])
plt.plot(X , y_predict , color='red')
plt.title('Salary depending on experiences')
plt.xlabel('experience')
plt.ylabel('salary')
plt.show()
