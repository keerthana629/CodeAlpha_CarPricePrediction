import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

print("="*60)
print("CAR PRICE PREDICTION")
print("="*60)

df = pd.read_csv("car_price.csv")

print(df.head())
print(df.shape)
print(df.info())

le = LabelEncoder()

df["Car_Name"] = le.fit_transform(df["Car_Name"])
df["Fuel_Type"] = le.fit_transform(df["Fuel_Type"])
df["Seller_Type"] = le.fit_transform(df["Seller_Type"])
df["Transmission"] = le.fit_transform(df["Transmission"])

plt.figure(figsize=(8,5))
sns.barplot(data=df, x="Year", y="Selling_Price")
plt.title("Selling Price by Year")
plt.savefig("graph1.png")
plt.close()

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="Present_Price", y="Selling_Price")
plt.title("Present Price vs Selling Price")
plt.savefig("graph2.png")
plt.close()

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="Kms_Driven", y="Selling_Price")
plt.title("Kilometers Driven vs Selling Price")
plt.savefig("graph3.png")
plt.close()

plt.figure(figsize=(8,5))
sns.boxplot(y=df["Selling_Price"])
plt.title("Selling Price Box Plot")
plt.savefig("graph4.png")
plt.close()

plt.figure(figsize=(8,5))
plt.hist(df["Selling_Price"], bins=5)
plt.title("Selling Price Distribution")
plt.savefig("graph5.png")
plt.close()

plt.figure(figsize=(8,5))
sns.countplot(data=df, x="Fuel_Type")
plt.title("Fuel Type Count")
plt.savefig("graph6.png")
plt.close()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("graph7.png")
plt.close()

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("\nActual Prices")
print(y_test.values)

print("\nPredicted Prices")
print(prediction)

print("\nR2 Score")
print(r2_score(y_test, prediction))

print("\nMean Absolute Error")
print(mean_absolute_error(y_test, prediction))

plt.figure(figsize=(8,5))
plt.scatter(y_test, prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")
plt.savefig("graph8.png")
plt.close()

print("\nProject Completed Successfully")
print("Graphs saved as graph1.png to graph8.png")