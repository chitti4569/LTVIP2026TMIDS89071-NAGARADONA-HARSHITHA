import numpy as np
import os
import mysql.connector
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import preprocess_input
from flask import Flask, request, render_template, redirect, url_for

# -------------------- LOAD MODEL SAFELY --------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Updated-Xception-diabetic-retinopathy.h5")

if not os.path.exists(MODEL_PATH):
    print("❌ Model file not found at:", MODEL_PATH)
    exit()

model = load_model(MODEL_PATH)
print("✅ Model Loaded Successfully")

# -------------------- FLASK APP --------------------

app = Flask(__name__)

# -------------------- MYSQL CONNECTION --------------------

db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",   # 🔴 CHANGE THIS
    database="diabetic_app"
)

cursor = db.cursor()

# -------------------- HOME --------------------

@app.route('/')
def index():
    return render_template('index.html')

# -------------------- REGISTER --------------------

@app.route('/register')
def register():
    return render_template('register.html')


@app.route('/afterreg', methods=['POST'])
def afterreg():
    name = request.form['name']
    user_id = request.form['_id']
    password = request.form['psw']

    cursor.execute("SELECT * FROM users WHERE user_id = %s", (user_id,))
    user = cursor.fetchone()

    if user:
        return render_template(
            'register.html',
            pred="User already exists. Please login."
        )
    else:
        cursor.execute(
            "INSERT INTO users (user_id, name, password) VALUES (%s, %s, %s)",
            (user_id, name, password)
        )
        db.commit()

        return render_template(
            'register.html',
            pred="Registration successful! Please login."
        )

# -------------------- LOGIN --------------------

@app.route('/login')
def login():
    return render_template('login.html')


@app.route('/afterlogin', methods=['POST'])
def afterlogin():
    user_id = request.form['_id']
    password = request.form['psw']

    cursor.execute("SELECT * FROM users WHERE user_id = %s", (user_id,))
    user = cursor.fetchone()

    if user is None:
        return render_template('login.html',
                               pred="Username not found.")
    else:
        if password == user[3]:  # password column
            return redirect(url_for('prediction'))
        else:
            return render_template('login.html',
                                   pred="Invalid Password")

# -------------------- LOGOUT --------------------

@app.route('/logout')
def logout():
    return render_template('logout.html')

# -------------------- PREDICTION PAGE --------------------

@app.route('/prediction')
def prediction():
    return render_template('prediction.html')

# -------------------- RESULT --------------------

@app.route('/result', methods=["POST"])
def res():

    f = request.files['image']

    upload_folder = os.path.join(BASE_DIR, "uploads")
    if not os.path.exists(upload_folder):
        os.makedirs(upload_folder)

    filepath = os.path.join(upload_folder, f.filename)
    f.save(filepath)

    img = image.load_img(filepath, target_size=(299, 299))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)

    img_data = preprocess_input(x)

    prediction = np.argmax(model.predict(img_data), axis=1)

    classes = [
        'No Diabetic Retinopathy',
        'Mild DR',
        'Moderate DR',
        'Severe DR',
        'Proliferative DR'
    ]

    result = classes[prediction[0]]

    return render_template('prediction.html', prediction=result)

# -------------------- MAIN --------------------

if __name__ == "__main__":
    app.run(debug=True)
