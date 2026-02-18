from flask import Flask, render_template_string, request, jsonify
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# ------------------ TRAIN MODEL ------------------
np.random.seed(42)
n_samples = 200

temperature = np.random.uniform(5, 40, n_samples)
humidity = np.random.uniform(20, 90, n_samples)
wind_speed = np.random.uniform(0, 30, n_samples)
weather = np.random.randint(1, 4, n_samples)

bike_count = (
    50 + (temperature * 10)
    - (humidity * 2)
    - (wind_speed * 1.5)
    - (weather * 20)
    + np.random.normal(0, 30, n_samples)
)

data = pd.DataFrame({
    "Temperature": temperature,
    "Humidity": humidity,
    "WindSpeed": wind_speed,
    "Weather": weather,
    "BikeCount": bike_count
})

X = data.drop("BikeCount", axis=1)
y = data["BikeCount"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# ------------------ HTML TEMPLATE ------------------
HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Royal Enfield AI Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<style>
body{
    margin:0;
    font-family:'Poppins', sans-serif;
    background: linear-gradient(rgba(0,0,0,0.80), rgba(0,0,0,0.90)),
    url("https://img.indianautosblog.com/2019/08/28/royal-enfield-classic-2020-instrument-cluster-iab-aea6.jpg");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    background-repeat: no-repeat;
    color:white;
}

/* HEADER */
.dashboard-title{
    text-align:center;
    padding:25px;
    font-size:32px;
    font-weight:bold;
    letter-spacing:2px;
    background:rgba(0,0,0,0.6);
    backdrop-filter: blur(10px);
    border-bottom:2px solid #f39c12;
}

.dashboard-title span{
    color:#f39c12;
    text-shadow:0 0 15px #f39c12;
}

/* CONTAINER */
.container{
    width:90%;
    margin:auto;
    padding-bottom:40px;
}

/* CARD */
.card{
    background:rgba(30,41,59,0.85);
    padding:20px;
    margin:15px;
    border-radius:18px;
    backdrop-filter:blur(8px);
    box-shadow:0 0 20px rgba(0,0,0,0.6);
    transition:0.3s;
}

.card:hover{
    transform:translateY(-5px);
    box-shadow:0 0 25px rgba(243,156,18,0.6);
}

/* FLEX ROW */
.row{
    display:flex;
    flex-wrap:wrap;
    justify-content:space-around;
}

/* KPI */
.kpi{
    width:30%;
    text-align:center;
    font-size:22px;
    font-weight:600;
}

/* INPUT */
input,select{
    padding:8px;
    margin:5px;
    border-radius:8px;
    border:none;
}

/* BUTTON */
button{
    padding:10px 25px;
    background:#f39c12;
    border:none;
    border-radius:10px;
    cursor:pointer;
    font-weight:bold;
    transition:0.3s;
}

button:hover{
    background:#ffae00;
    transform:scale(1.05);
}

canvas{
    background:white;
    border-radius:10px;
}
</style>
</head>

<body>

<div class="dashboard-title">
    🏍 <span>Royal Enfield</span> 
</div>

<div class="container">

<div class="card">
<input type="number" id="temp" placeholder="Temperature">
<input type="number" id="humidity" placeholder="Humidity">
<input type="number" id="wind" placeholder="Wind Speed">
<select id="weather">
<option value="1">Clear</option>
<option value="2">Cloudy</option>
<option value="3">Rainy</option>
</select>
<button onclick="predict()">Predict</button>
</div>

<div class="row">
<div class="card kpi">🚴 Demand<br><span id="demand">-</span></div>
<div class="card kpi">🌡 Avg Temp<br>{{ avg_temp }}</div>
<div class="card kpi">📊 Model Score<br>{{ score }}</div>
</div>

<div class="row">
<div class="card" style="width:45%"><canvas id="barChart"></canvas></div>
<div class="card" style="width:45%"><canvas id="lineChart"></canvas></div>
</div>

</div>

<script>
let barChart,lineChart;

function predict(){
    fetch("/predict",{
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({
            temp:document.getElementById("temp").value,
            humidity:document.getElementById("humidity").value,
            wind:document.getElementById("wind").value,
            weather:document.getElementById("weather").value
        })
    })
    .then(res=>res.json())
    .then(data=>{
        document.getElementById("demand").innerText=data.prediction;
        updateCharts(data);
    });
}

function updateCharts(data){

    if(barChart) barChart.destroy();
    if(lineChart) lineChart.destroy();

    barChart=new Chart(document.getElementById("barChart"),{
        type:"bar",
        data:{
            labels:data.features,
            datasets:[{
                label:"Feature Importance",
                data:data.importance
            }]
        }
    });

    lineChart=new Chart(document.getElementById("lineChart"),{
        type:"line",
        data:{
            labels:data.labels,
            datasets:[
                {label:"Actual",data:data.actual},
                {label:"Predicted",data:data.predicted}
            ]
        }
    });
}
</script>

</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(
        HTML,
        avg_temp=round(data["Temperature"].mean(),2),
        score=round(model.score(X_test,y_test),2)
    )

@app.route('/predict',methods=['POST'])
def predict():
    req=request.get_json()
    temp=float(req["temp"])
    humidity=float(req["humidity"])
    wind=float(req["wind"])
    weather_val=int(req["weather"])

    prediction=int(model.predict([[temp,humidity,wind,weather_val]])[0])
    y_pred=model.predict(X_test)

    return jsonify({
        "prediction":prediction,
        "features":list(X.columns),
        "importance":list(model.coef_),
        "labels":list(range(50)),
        "actual":list(y_test.values[:50]),
        "predicted":list(y_pred[:50])
    })

if __name__=="__main__":
    app.run(debug=True)
