# # app.py
# from flask import Flask, render_template, request, jsonify
# import joblib
# import numpy as np
# import pandas as pd

# app = Flask(__name__)

# # Load the trained model, scaler, and encoders
# model = joblib.load('heart_disease_model.pkl')
# scaler = joblib.load('scaler.pkl')
# label_encoders = joblib.load('label_encoders.pkl')
# columns = joblib.load('columns.pkl')
# categorical_cols = columns['categorical_cols']
# numerical_cols = columns['numerical_cols']

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         # Get form data
#         form_data = request.form.to_dict()
        
#         # Create a dataframe from the form data
#         input_data = {}
#         for col in numerical_cols + categorical_cols:
#             if col in form_data:
#                 input_data[col] = [form_data[col]]
#             else:
#                 input_data[col] = [0]  # Default value if missing
        
#         df = pd.DataFrame(input_data)
        
#         # Convert numerical columns to numeric
#         for col in numerical_cols:
#             df[col] = pd.to_numeric(df[col], errors='coerce')
        
#         # Handle missing values in numerical columns
#         df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].mean())
        
#         # Encode categorical variables
#         for col in categorical_cols:
#             if col in label_encoders:
#                 # Handle unseen labels by using the most frequent category
#                 if df[col].iloc[0] not in label_encoders[col].classes_:
#                     df[col] = label_encoders[col].transform([label_encoders[col].classes_[0]])[0]
#                 else:
#                     df[col] = label_encoders[col].transform(df[col])
        
#         # Scale the numerical features
#         df_scaled = scaler.transform(df)
        
#         # Make prediction
#         prediction = model.predict(df_scaled)
#         probability = model.predict_proba(df_scaled)
        
#         # Prepare response
#         result = {
#             'prediction': int(prediction[0]),
#             'probability': float(probability[0][1]),
#             'message': 'Heart disease detected. Please consult a doctor.' if prediction[0] == 1 
#                       else 'No heart disease detected. Maintain a healthy lifestyle!'
#         }
        
#         return jsonify(result)
    
#     except Exception as e:
#         return jsonify({'error': str(e)})

# if __name__ == '__main__':
#     app.run(debug=True)
# app.py
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model, scaler, and encoders
model = joblib.load('heart_disease_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoders = joblib.load('label_encoders.pkl')
columns = joblib.load('columns.pkl')
categorical_cols = columns['categorical_cols']
numerical_cols = columns['numerical_cols']
feature_names = columns['feature_names']  # This maintains the correct order

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        form_data = request.form.to_dict()
        
        # Create a dataframe with the correct feature order
        input_data = {}
        for col in feature_names:
            if col in form_data:
                # Handle different data types
                if col in numerical_cols:
                    try:
                        input_data[col] = [float(form_data[col])]
                    except ValueError:
                        # Use mean value if conversion fails
                        input_data[col] = [scaler.mean_[feature_names.index(col)] if hasattr(scaler, 'mean_') else [0]]
                else:
                    input_data[col] = [form_data[col]]
            else:
                # Use default value if feature is missing
                if col in numerical_cols:
                    input_data[col] = [scaler.mean_[feature_names.index(col)] if hasattr(scaler, 'mean_') else [0]]
                else:
                    # Use the first category as default for categorical features
                    input_data[col] = [label_encoders[col].classes_[0] if col in label_encoders else '0']
        
        # Create DataFrame with correct column order
        df = pd.DataFrame(input_data, columns=feature_names)
        
        # Convert numerical columns to numeric (ensure they're numbers)
        for col in numerical_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Handle missing values in numerical columns using the same imputation strategy as training
        for col in numerical_cols:
            if df[col].isnull().any():
                # Use mean value for missing numerical values
                df[col] = df[col].fillna(scaler.mean_[feature_names.index(col)] if hasattr(scaler, 'mean_') else 0)
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in label_encoders:
                # Handle unseen labels by using the most frequent category
                if df[col].iloc[0] not in label_encoders[col].classes_:
                    df[col] = label_encoders[col].transform([label_encoders[col].classes_[0]])[0]
                else:
                    df[col] = label_encoders[col].transform(df[col])
        
        # Ensure the data is in the correct order for scaling
        df = df[feature_names]
        
        # Scale the numerical features
        df_scaled = scaler.transform(df)
        
        # Make prediction
        prediction = model.predict(df_scaled)
        
        # Check if the model supports probability estimates
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(df_scaled)
            prob_value = float(probability[0][1])
        else:
            prob_value = 0.5  # Default value if no probability available
        
        # Prepare response
        result = {
            'prediction': int(prediction[0]),
            'probability': prob_value,
            'message': 'Heart disease detected. Please consult a doctor.' if prediction[0] == 1 
                      else 'No heart disease detected. Maintain a healthy lifestyle!'
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)