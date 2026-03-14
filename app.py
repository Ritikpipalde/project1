from flask import Flask, render_template, request
import pickle
import pandas as pd
import os

app = Flask(__name__)

# Define paths
model_path = r"C:\Users\hp\Desktop\Fuel comsumption project ML\fuel_consuption.pkl"
encoders_path = r"C:\Users\hp\Desktop\Fuel comsumption project ML\encoders.pkl"

# Check if files exist
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")
if not os.path.exists(encoders_path):
    raise FileNotFoundError(f"Encoders file not found: {encoders_path}")

# Load the trained pipeline and encoders
modelobject = pickle.load(open(model_path, "rb"))
encoders = pickle.load(open(encoders_path, "rb"))

# Get valid categories for dropdowns and validation
valid_makes = list(encoders['MAKE'].classes_)
valid_models = list(encoders['MODEL'].classes_)
valid_fuels = list(encoders['FUEL'].classes_)
# Added based on your HTML update
valid_classes = list(encoders['VEHICLE CLASS'].classes_) 
valid_transmissions = list(encoders['TRANSMISSION'].classes_)

# Mapping for full fuel names
fuel_names = {
    'X': 'Regular Gasoline',
    'Z': 'Premium Gasoline',
    'D': 'Diesel',
    'E': 'Ethanol',
    'N': 'Natural Gas'
}

@app.route("/", methods=["GET", "POST"])
def home():
    output = None
    error = None

    if request.method == "POST":
        try:
            # Getting data from updated HTML form names
            YEAR = int(request.form.get("YEAR"))
            MAKE = request.form.get("MAKE")
            MODEL = request.form.get("MODEL")
            VEHICLE_CLASS = request.form.get("VEHICLE_CLASS")
            ENGINE_SIZE = float(request.form.get("ENGINE_SIZE"))
            CYLINDERS = int(request.form.get("CYLINDERS"))
            TRANSMISSION = request.form.get("TRANSMISSION")
            FUEL = request.form.get("FUEL")

            # Create DataFrame with exact column names used during training
            # Note: Ensure these column names match your CSV headers exactly (e.g., 'VEHICLE CLASS' vs 'VEHICLE_CLASS')
            sample = pd.DataFrame([[YEAR, MAKE, MODEL, VEHICLE_CLASS, ENGINE_SIZE, CYLINDERS, TRANSMISSION, FUEL]], 
                                  columns=['YEAR', 'MAKE', 'MODEL', 'VEHICLE CLASS', 'ENGINE SIZE', 'CYLINDERS', 'TRANSMISSION', 'FUEL'])

            # Encode all categorical columns using saved encoders
            categorical_cols = ['MAKE', 'MODEL', 'VEHICLE CLASS', 'TRANSMISSION', 'FUEL']
            for col in categorical_cols:
                sample[col] = encoders[col].transform([sample[col].iloc[0]])[0]

            # Predict
            prediction = modelobject.predict(sample)[0]
            output = round(prediction, 2)

        except ValueError as e:
            error = f"Input Error: Please ensure all numeric fields are filled correctly."
        except Exception as e:
            error = f"Error: {str(e)}"

    return render_template("first.html", 
                           output=output, 
                           error=error, 
                           valid_makes=valid_makes, 
                           valid_models=valid_models, 
                           valid_fuels=valid_fuels,
                           valid_classes=valid_classes,
                           valid_transmissions=valid_transmissions,
                           fuel_names=fuel_names)

if __name__ == "__main__":
    app.run(debug=True)
