from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler
ridge_model = pickle.load(open('models/ridge_model.pkl', 'rb'))
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            float(request.form['Temperature']),
            float(request.form['RH']),
            float(request.form['Ws']),
            float(request.form['Rain']),
            float(request.form['FFMC']),
            float(request.form['DMC']),
            float(request.form['ISI']),
            float(request.form['Classes']),
            float(request.form['Region'])
        ]

        input_data = np.array([features])
        scaled_data = scaler.transform(input_data)

        prediction = ridge_model.predict(scaled_data)[0]

        return render_template('index.html',
                               prediction_text=f"Predicted FWI: {round(prediction, 2)}")

    except Exception as e:
        return render_template('index.html',
                               prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)