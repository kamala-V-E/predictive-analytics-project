import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = {
'Month':[1,2,3,4,5,6,7,8,9,10],
'Sales':[100,150,200,250,300,350,400,450,500,550]
}

df = pd.DataFrame(data)

X = df[['Month']]
Y = df['Sales']

model = LinearRegression()
model.fit(X,Y)

future1 = model.predict([[11]])
future2 = model.predict([[12]])

print("Month 11 Prediction =", future1)
print("Month 12 Prediction =", future2)

plt.scatter(X,Y)
plt.plot(X,model.predict(X))
plt.savefig("sales_prediction.png")
plt.show()