import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score

df=pd.read_csv("project.csv")

print(df.shape)
print(df.isna().sum())

total=df.shape[0]

df=df.drop_duplicates(subset=df.columns.drop("Order_ID"))
df=df.dropna(subset=["Delivery_Time_min"])

removed=total-df.shape[0]
print("Rows removed=",removed)

df.to_csv("clean_data.csv",index=False)

plt.scatter(df["Distance_km"],df["Delivery_Time_min"])
plt.title("Distance vs Delivery Time")
plt.xlabel("Distance_km")
plt.ylabel("Delivery_Time_min")
plt.savefig("distance.png",bbox_inches="tight")
plt.close()

for col in ["Traffic_Level","Weather","Time_of_Day"]:
    avg=df.groupby(col)["Delivery_Time_min"].mean()
    print(avg)
    avg.plot(kind="bar")
    plt.title("Delivery Time by "+col)
    plt.savefig(col+".png",bbox_inches="tight")
    plt.close()

orders=df["Time_of_Day"].value_counts()
print(orders)
orders.plot(kind="bar")
plt.title("Orders by Time of Day")
plt.savefig("peak_orders.png",bbox_inches="tight")
plt.close()

x=df[["Distance_km","Preparation_Time_min","Weather","Traffic_Level","Time_of_Day"]]
y=df["Delivery_Time_min"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

fill={}
for col in ["Distance_km","Preparation_Time_min"]:
    fill[col]=x_train[col].median()
for col in ["Weather","Traffic_Level","Time_of_Day"]:
    fill[col]=x_train[col].mode()[0]

x_train=pd.get_dummies(x_train.fillna(fill))
x_test=pd.get_dummies(x_test.fillna(fill))
x_test=x_test.reindex(columns=x_train.columns,fill_value=0)

model=LinearRegression()
model.fit(x_train,y_train)

pred=model.predict(x_test)

mae=round(mean_absolute_error(y_test,pred),2)
r2=round(r2_score(y_test,pred),3)

report="Linear Regression  MAE="+str(mae)+"  R2="+str(r2)
print(report)

with open("evaluation.txt","w") as f:
    f.write(report)

joblib.dump([model,list(x_train.columns)],"model.joblib")