import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier


data=pd.read_csv("customer_churn_dataset-testing-master.csv")
print(data)
data.isnull().sum()
data.duplicated().sum()
data.drop(columns=['CustomerID'],inplace=True)
x=data.drop("Churn",axis=1)
y=data['Churn']
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2)
categorical_obj=['Gender','Subscription Type','Contract Length']
numerical_obj=['Age','Tenure','Usage Frequency','Support Calls','Payment Delay','Total Spend','Last Interaction']
transformer=ColumnTransformer(transformers=(
    ('ohe',OneHotEncoder(drop="first"),categorical_obj),
    ('std',StandardScaler(),numerical_obj)
), remainder='passthrough')
model=Pipeline(steps=[
    ('transfomers',transformer),
    ('Randomforest',RandomForestClassifier())
])
model.fit(x_train,y_train)
#model.predict(x_train)
model.score(x_train,y_train)*100,model.score(x_test,y_test)*100

pickle.dump(model,open("churn.pkl",'wb'))