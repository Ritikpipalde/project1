import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_excel(r"C:\Users\hp\Desktop\Fuel comsumption project ML\dataset\Fuel_Consumption_2000-2022.csv.xlsx")
print(df)

print(df.isnull().sum())

print(df.info())

# Drop unnecessary columns, keep 'COMB (L/100 km)' as target for fuel consumption
df = df.drop(['FUEL CONSUMPTION', 'HWY (L/100 km)', 'COMB (mpg)', 'EMISSIONS'], axis=1)

print(df.info())

# Fit and save encoders for categorical columns
encoders = {}
cols = ['MAKE', 'MODEL', 'FUEL','VEHICLE CLASS', 'TRANSMISSION']
for c in cols:
    try:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le
    except:
        print(f"Column {c} not changed")

# Save encoders
pickle.dump(encoders, open("encoders.pkl", "wb"))

x = df.drop('COMB (L/100 km)', axis=1)
y = df['COMB (L/100 km)']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

lm = LinearRegression()
lm.fit(x_train, y_train)

y_pred = lm.predict(x_test)
r2 = r2_score(y_test, y_pred)
print(f"R2 Score: {r2}")

pipelineobj = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])
pipelineobj.fit(x_train, y_train)

pickle.dump(pipelineobj, open("fuel_consuption.pkl", "wb"))