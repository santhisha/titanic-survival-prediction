from flask import Flask, request, jsonify, render_template_string, send_file
import joblib, pandas as pd, numpy as np, os, io, json
from datetime import datetime

app  = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))

# ── Load model artifacts ─────────────────────────────────────
pipeline = joblib.load(os.path.join(BASE, 'titanic_pipeline.pkl'))
features = joblib.load(os.path.join(BASE, 'titanic_feature_names.pkl'))

# ── Helper: auto-engineer features from raw inputs ───────────
def build_row(p):
    pclass = int(p.get('Pclass', 3))
    sex    = int(p.get('Sex',    1))
    age    = float(p.get('Age',  30))
    sibsp  = int(p.get('SibSp',  0))
    parch  = int(p.get('Parch',  0))
    fare   = float(p.get('Fare', 14))
    emb    = str(p.get('Embarked', 'S')).upper()
    family    = sibsp + parch + 1
    is_alone  = 1 if family == 1 else 0
    age_band  = 0 if age<=12 else 1 if age<=18 else 2 if age<=35 else 3 if age<=60 else 4
    fare_band = 0 if fare<=7 else 1 if fare<=14 else 2 if fare<=31 else 3
    return {
        'Pclass':pclass, 'Sex':sex, 'Age':age, 'SibSp':sibsp, 'Parch':parch,
        'Fare':fare, 'FamilySize':family, 'IsAlone':is_alone,
        'AgeBand':age_band, 'FareBand':fare_band,
        'Embarked_Q':1 if emb=='Q' else 0,
        'Embarked_S':1 if emb=='S' else 0,
    }

def run_pipeline(rows_dict_list):
    df  = pd.DataFrame(rows_dict_list)[features]
    pred = pipeline.predict(df).tolist()
    prob = pipeline.predict_proba(df)[:,1].tolist()
    return pred, prob

# ═══════════════════════════════════════════════════════════════
#  HTML — built-in UI with all 5 prediction methods
# ═══════════════════════════════════════════════════════════════
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Titanic Survival API</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;}
body{background:#0a1628;color:#c8dff0;font-family:'Segoe UI',sans-serif;min-height:100vh;padding:0 0 4rem;}
/* nav */
nav{background:#0d1f3c;border-bottom:1px solid rgba(200,223,240,.1);padding:1rem 2rem;display:flex;align-items:center;gap:1rem;position:sticky;top:0;z-index:99;}
.logo{font-size:1.3rem;font-weight:900;color:#fff;margin-right:auto;}
.nav-tab{padding:.45rem 1rem;border-radius:8px;cursor:pointer;font-size:.8rem;border:1px solid rgba(200,223,240,.15);background:transparent;color:#c8dff0;transition:all .2s;}
.nav-tab.active,.nav-tab:hover{background:#d4a843;color:#0a1628;border-color:#d4a843;font-weight:700;}
/* layout */
.container{max-width:820px;margin:0 auto;padding:2rem 1.5rem;}
.hero{text-align:center;padding:2.5rem 0 2rem;}
.hero h1{font-size:2.2rem;font-weight:900;color:#fff;}
.hero p{color:rgba(200,223,240,.45);font-size:.82rem;margin-top:.4rem;letter-spacing:.1em;}
/* badges */
.badges{display:flex;flex-wrap:wrap;gap:.5rem;justify-content:center;margin-top:1rem;}
.badge{padding:.3rem .8rem;border-radius:20px;font-size:.7rem;font-weight:700;letter-spacing:.05em;}
.badge.green{background:rgba(46,204,113,.15);border:1px solid rgba(46,204,113,.3);color:#2ecc71;}
.badge.blue{background:rgba(52,152,219,.15);border:1px solid rgba(52,152,219,.3);color:#3498db;}
.badge.gold{background:rgba(212,168,67,.15);border:1px solid rgba(212,168,67,.3);color:#d4a843;}
/* cards */
.card{background:rgba(200,223,240,.05);border:1px solid rgba(200,223,240,.1);border-radius:16px;padding:1.8rem;margin-bottom:1.2rem;}
.card-title{color:#d4a843;font-size:.85rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;margin-bottom:1.3rem;display:flex;align-items:center;gap:.5rem;}
.card-title::after{content:'';flex:1;height:1px;background:linear-gradient(to right,rgba(212,168,67,.3),transparent);}
/* tabs */
.section{display:none;} .section.active{display:block;}
/* form fields */
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:1rem;}
@media(max-width:560px){.grid2{grid-template-columns:1fr;}}
.field{margin-bottom:1rem;}
label{display:block;font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;color:rgba(200,223,240,.5);margin-bottom:.35rem;}
select,input[type=number],input[type=file],textarea{width:100%;background:rgba(255,255,255,.04);border:1px solid rgba(200,223,240,.14);border-radius:8px;color:#c8dff0;font-size:.88rem;padding:.55rem .85rem;outline:none;font-family:inherit;}
textarea{resize:vertical;min-height:130px;font-family:'Courier New',monospace;font-size:.78rem;}
input[type=file]{padding:.45rem .7rem;cursor:pointer;}
/* buttons */
.btn{padding:.75rem 1.5rem;border:none;border-radius:9px;font-size:.9rem;font-weight:700;cursor:pointer;transition:all .2s;}
.btn-primary{background:linear-gradient(135deg,#1a6faa,#0d3f6e);color:#fff;width:100%;margin-top:.3rem;}
.btn-primary:hover{opacity:.85;transform:translateY(-1px);}
.btn-sm{background:rgba(200,223,240,.08);border:1px solid rgba(200,223,240,.15);color:#c8dff0;font-size:.75rem;padding:.35rem .8rem;border-radius:6px;}
.btn-sm:hover{background:rgba(200,223,240,.15);}
/* result */
.result-box{display:none;margin-top:1.2rem;border-radius:12px;padding:1.5rem;text-align:center;border:1px solid;}
.result-box.survived{background:rgba(30,132,73,.12);border-color:rgba(30,132,73,.4);}
.result-box.perished{background:rgba(192,57,43,.1);border-color:rgba(192,57,43,.35);}
.r-icon{font-size:2.5rem;}
.r-verdict{font-size:1.5rem;font-weight:900;margin:.3rem 0;}
.survived .r-verdict{color:#4fc97b;} .perished .r-verdict{color:#e05c4b;}
.r-prob{font-size:.78rem;color:rgba(200,223,240,.5);}
.bar-track{height:7px;border-radius:4px;background:rgba(255,255,255,.08);margin:.8rem auto 0;max-width:300px;overflow:hidden;}
.bar-fill{height:100%;border-radius:4px;transition:width .7s ease;}
.survived .bar-fill{background:linear-gradient(to right,#1e8449,#4fc97b);}
.perished .bar-fill{background:linear-gradient(to right,#922b21,#e05c4b);}
/* code block */
.code{background:#061020;border:1px solid rgba(200,223,240,.08);border-radius:10px;padding:1rem;font-family:'Courier New',monospace;font-size:.76rem;color:#7ec8e3;white-space:pre-wrap;overflow-x:auto;position:relative;}
.copy-btn{position:absolute;top:.5rem;right:.5rem;}
/* table */
table{width:100%;border-collapse:collapse;font-size:.78rem;}
th{background:rgba(212,168,67,.12);color:#d4a843;padding:.6rem .8rem;text-align:left;font-weight:700;letter-spacing:.06em;}
td{padding:.55rem .8rem;border-bottom:1px solid rgba(200,223,240,.07);color:rgba(200,223,240,.75);}
tr:hover td{background:rgba(200,223,240,.03);}
/* batch results */
.batch-result{background:rgba(200,223,240,.04);border:1px solid rgba(200,223,240,.08);border-radius:8px;padding:.8rem;margin-bottom:.5rem;display:flex;align-items:center;justify-content:space-between;}
.surv-tag{padding:.2rem .7rem;border-radius:20px;font-size:.72rem;font-weight:700;}
.surv-tag.s{background:rgba(46,204,113,.15);color:#2ecc71;}
.surv-tag.p{background:rgba(231,76,60,.15);color:#e74c3c;}
/* endpoint pills */
.ep{display:inline-flex;align-items:center;gap:.4rem;margin-bottom:.6rem;}
.method{padding:.15rem .5rem;border-radius:4px;font-size:.68rem;font-weight:700;}
.get{background:#1e8449;color:#fff;} .post{background:#1a6faa;color:#fff;}
.url{font-family:'Courier New',monospace;font-size:.8rem;color:#7ec8e3;}
</style>
</head>
<body>

<nav>
  <span class="logo">🚢 Titanic API</span>
  <button class="nav-tab active" onclick="showTab('form',this)">① Web Form</button>
  <button class="nav-tab"        onclick="showTab('json',this)">② JSON</button>
  <button class="nav-tab"        onclick="showTab('batch',this)">③ Batch</button>
  <button class="nav-tab"        onclick="showTab('url',this)">④ URL Params</button>
  <button class="nav-tab"        onclick="showTab('csv',this)">⑤ CSV Upload</button>
  <button class="nav-tab"        onclick="showTab('docs',this)">📡 Docs</button>
</nav>

<div class="container">
  <div class="hero">
    <h1>Titanic Survival Predictor</h1>
    <p>FLASK REST API · ALL PREDICTION METHODS · SVM MODEL</p>
    <div class="badges">
      <span class="badge green">✅ Accuracy 82.1%</span>
      <span class="badge blue">📊 AUC 0.861</span>
      <span class="badge gold">⚡ 5 Prediction Methods</span>
    </div>
  </div>

  <!-- ① WEB FORM ─────────────────────────────────────── -->
  <div class="section active" id="sec-form">
    <div class="card">
      <div class="card-title">① Web Form Prediction</div>
      <div class="grid2">
        <div class="field"><label>Sex</label>
          <select id="f-sex"><option value="0">Female</option><option value="1">Male</option></select></div>
        <div class="field"><label>Passenger Class</label>
          <select id="f-pclass"><option value="1">1st Class</option><option value="2">2nd Class</option><option value="3">3rd Class</option></select></div>
        <div class="field"><label>Age</label>
          <input type="number" id="f-age" value="30" min="1" max="80"/></div>
        <div class="field"><label>Fare (£)</label>
          <input type="number" id="f-fare" value="32" min="0"/></div>
        <div class="field"><label>Siblings / Spouse</label>
          <select id="f-sibsp"><option value="0" selected>0</option><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></div>
        <div class="field"><label>Parents / Children</label>
          <select id="f-parch"><option value="0" selected>0</option><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></div>
        <div class="field"><label>Embarkation Port</label>
          <select id="f-emb"><option value="S">Southampton</option><option value="C">Cherbourg</option><option value="Q">Queenstown</option></select></div>
      </div>
      <button class="btn btn-primary" onclick="predictForm()">⚡ Predict Survival</button>
      <div class="result-box" id="r-form">
        <div class="r-icon" id="r-form-icon"></div>
        <div class="r-verdict" id="r-form-verdict"></div>
        <div class="r-prob"    id="r-form-prob"></div>
        <div class="bar-track"><div class="bar-fill" id="r-form-bar" style="width:0%"></div></div>
      </div>
    </div>
  </div>

  <!-- ② SINGLE JSON ──────────────────────────────────── -->
  <div class="section" id="sec-json">
    <div class="card">
      <div class="card-title">② Single JSON Prediction</div>
      <p style="font-size:.78rem;color:rgba(200,223,240,.5);margin-bottom:.8rem;">
        Paste or edit the JSON body below, then click Predict. Use this to test via Postman too.
      </p>
      <div class="field">
        <label>JSON Body <button class="btn-sm" onclick="loadSample('json')">Load Sample</button></label>
        <textarea id="j-body">{
  "Pclass": 1,
  "Sex": 0,
  "Age": 28,
  "SibSp": 0,
  "Parch": 0,
  "Fare": 80,
  "Embarked": "C"
}</textarea>
      </div>
      <button class="btn btn-primary" onclick="predictJSON()">⚡ POST /predict</button>
      <div class="result-box" id="r-json">
        <div class="r-icon" id="r-json-icon"></div>
        <div class="r-verdict" id="r-json-verdict"></div>
        <div class="r-prob"    id="r-json-prob"></div>
        <div class="bar-track"><div class="bar-fill" id="r-json-bar" style="width:0%"></div></div>
      </div>
    </div>
  </div>

  <!-- ③ BATCH JSON ───────────────────────────────────── -->
  <div class="section" id="sec-batch">
    <div class="card">
      <div class="card-title">③ Batch JSON Prediction</div>
      <p style="font-size:.78rem;color:rgba(200,223,240,.5);margin-bottom:.8rem;">
        Send multiple passengers at once. Returns predictions for all.
      </p>
      <div class="field">
        <label>JSON Body — passengers array <button class="btn-sm" onclick="loadSample('batch')">Load Sample</button></label>
        <textarea id="b-body" style="min-height:180px;">{
  "passengers": [
    {"Pclass":1,"Sex":0,"Age":28,"Fare":80,"Embarked":"C"},
    {"Pclass":3,"Sex":1,"Age":22,"Fare":7,"Embarked":"S"},
    {"Pclass":2,"Sex":0,"Age":45,"Fare":25,"Embarked":"S"},
    {"Pclass":1,"Sex":1,"Age":40,"Fare":120,"Embarked":"C"}
  ]
}</textarea>
      </div>
      <button class="btn btn-primary" onclick="predictBatch()">⚡ POST /predict/batch</button>
      <div id="r-batch" style="display:none;margin-top:1rem;"></div>
    </div>
  </div>

  <!-- ④ URL PARAMS ────────────────────────────────────── -->
  <div class="section" id="sec-url">
    <div class="card">
      <div class="card-title">④ URL Parameter Prediction (Postman / Thunder Client)</div>
      <p style="font-size:.78rem;color:rgba(200,223,240,.5);margin-bottom:1rem;">
        Build your URL below — copy it into Postman as a GET request.
      </p>
      <div class="grid2">
        <div class="field"><label>Sex</label>
          <select id="u-sex"><option value="0">Female (0)</option><option value="1">Male (1)</option></select></div>
        <div class="field"><label>Passenger Class</label>
          <select id="u-pclass"><option value="1">1st (1)</option><option value="2">2nd (2)</option><option value="3">3rd (3)</option></select></div>
        <div class="field"><label>Age</label>
          <input type="number" id="u-age" value="30" min="1" max="80"/></div>
        <div class="field"><label>Fare (£)</label>
          <input type="number" id="u-fare" value="32" min="0"/></div>
        <div class="field"><label>SibSp</label>
          <select id="u-sibsp"><option value="0" selected>0</option><option value="1">1</option><option value="2">2</option></select></div>
        <div class="field"><label>Parch</label>
          <select id="u-parch"><option value="0" selected>0</option><option value="1">1</option><option value="2">2</option></select></div>
        <div class="field"><label>Embarked</label>
          <select id="u-emb"><option value="S">S — Southampton</option><option value="C">C — Cherbourg</option><option value="Q">Q — Queenstown</option></select></div>
      </div>
      <div class="field" style="margin-top:.5rem;">
        <label>Generated URL <button class="btn-sm" onclick="copyURL()">Copy</button></label>
        <div class="code" id="u-url" style="color:#4fc97b;padding:.7rem 1rem;"></div>
      </div>
      <button class="btn btn-primary" onclick="predictURL()">⚡ GET /predict/url</button>
      <div class="result-box" id="r-url">
        <div class="r-icon" id="r-url-icon"></div>
        <div class="r-verdict" id="r-url-verdict"></div>
        <div class="r-prob"    id="r-url-prob"></div>
        <div class="bar-track"><div class="bar-fill" id="r-url-bar" style="width:0%"></div></div>
      </div>
    </div>
  </div>

  <!-- ⑤ CSV UPLOAD ───────────────────────────────────── -->
  <div class="section" id="sec-csv">
    <div class="card">
      <div class="card-title">⑤ CSV File Upload — Batch Predict All Rows</div>
      <p style="font-size:.78rem;color:rgba(200,223,240,.5);margin-bottom:.8rem;">
        Upload a CSV with columns: <code>Pclass, Sex, Age, SibSp, Parch, Fare, Embarked</code><br/>
        Sex: 0=Female 1=Male &nbsp;|&nbsp; Embarked: S / C / Q
      </p>
      <div class="field">
        <label>Sample CSV format</label>
        <div class="code">Pclass,Sex,Age,SibSp,Parch,Fare,Embarked
1,0,28,0,0,80,C
3,1,22,0,0,7,S
2,0,45,1,2,25,S</div>
      </div>
      <div class="field" style="margin-top:.8rem;">
        <label>Choose CSV file</label>
        <input type="file" id="csv-file" accept=".csv"/>
      </div>
      <button class="btn btn-primary" onclick="predictCSV()">⚡ POST /predict/csv</button>
      <div id="r-csv" style="display:none;margin-top:1rem;"></div>
    </div>
  </div>

  <!-- 📡 DOCS ─────────────────────────────────────────── -->
  <div class="section" id="sec-docs">
    <div class="card">
      <div class="card-title">📡 API Endpoints Reference</div>
      <table>
        <tr><th>Method</th><th>Endpoint</th><th>Description</th></tr>
        <tr><td><span class="surv-tag s">GET</span></td><td><code>/</code></td><td>Web UI (this page)</td></tr>
        <tr><td><span class="surv-tag p">POST</span></td><td><code>/predict</code></td><td>Single passenger JSON</td></tr>
        <tr><td><span class="surv-tag p">POST</span></td><td><code>/predict/batch</code></td><td>Multiple passengers JSON</td></tr>
        <tr><td><span class="surv-tag s">GET</span></td><td><code>/predict/url</code></td><td>URL query parameters</td></tr>
        <tr><td><span class="surv-tag p">POST</span></td><td><code>/predict/csv</code></td><td>CSV file upload</td></tr>
        <tr><td><span class="surv-tag s">GET</span></td><td><code>/health</code></td><td>API health check</td></tr>
        <tr><td><span class="surv-tag s">GET</span></td><td><code>/features</code></td><td>Feature info &amp; encoding guide</td></tr>
      </table>
    </div>

    <div class="card">
      <div class="card-title">① curl — Single Predict</div>
      <div class="code">curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"Pclass":1,"Sex":0,"Age":28,"SibSp":0,"Parch":0,"Fare":80,"Embarked":"C"}'</div>
    </div>

    <div class="card">
      <div class="card-title">② curl — Batch Predict</div>
      <div class="code">curl -X POST http://localhost:5000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"passengers":[
    {"Pclass":1,"Sex":0,"Age":28,"Fare":80,"Embarked":"C"},
    {"Pclass":3,"Sex":1,"Age":22,"Fare":7,"Embarked":"S"}
  ]}'</div>
    </div>

    <div class="card">
      <div class="card-title">③ curl — URL Params</div>
      <div class="code">curl "http://localhost:5000/predict/url?Pclass=1&Sex=0&Age=28&Fare=80&Embarked=C"</div>
    </div>

    <div class="card">
      <div class="card-title">④ curl — CSV Upload</div>
      <div class="code">curl -X POST http://localhost:5000/predict/csv \
  -F "file=@passengers.csv"</div>
    </div>

    <div class="card">
      <div class="card-title">⑤ Python — Use Saved Pipeline Directly</div>
      <div class="code">import joblib, pandas as pd

pipeline = joblib.load('titanic_pipeline.pkl')
features = joblib.load('titanic_feature_names.pkl')

row = pd.DataFrame([{
    'Pclass':1,'Sex':0,'Age':28,'SibSp':0,'Parch':0,'Fare':80,
    'FamilySize':1,'IsAlone':1,'AgeBand':2,'FareBand':3,
    'Embarked_Q':0,'Embarked_S':0
}])[features]

pred = pipeline.predict(row)[0]
prob = pipeline.predict_proba(row)[0][1]
print(f"{'Survived' if pred==1 else 'Perished'} — {prob:.1%}")</div>
    </div>
  </div>

</div><!-- /container -->

<script>
// ── Tab switching ──────────────────────────────────────────
function showTab(name, el) {
  document.querySelectorAll('.section').forEach(s=>s.classList.remove('active'));
  document.querySelectorAll('.nav-tab').forEach(t=>t.classList.remove('active'));
  document.getElementById('sec-'+name).classList.add('active');
  el.classList.add('active');
  if(name==='url') buildURL();
}

// ── Show result ────────────────────────────────────────────
function showResult(prefix, data) {
  const surv = data.prediction === 1;
  const box  = document.getElementById('r-'+prefix);
  box.style.display = 'block';
  box.className = 'result-box ' + (surv ? 'survived' : 'perished');
  document.getElementById('r-'+prefix+'-icon').textContent    = surv ? '✅' : '💀';
  document.getElementById('r-'+prefix+'-verdict').textContent = surv ? 'SURVIVED' : 'DID NOT SURVIVE';
  document.getElementById('r-'+prefix+'-prob').textContent    = 'Survival probability: ' + (data.probability*100).toFixed(1) + '%';
  setTimeout(()=>{ document.getElementById('r-'+prefix+'-bar').style.width=(data.probability*100).toFixed(1)+'%'; }, 60);
}

// ── ① Form predict ────────────────────────────────────────
async function predictForm() {
  const payload = {
    Pclass:   +document.getElementById('f-pclass').value,
    Sex:      +document.getElementById('f-sex').value,
    Age:      +document.getElementById('f-age').value,
    SibSp:    +document.getElementById('f-sibsp').value,
    Parch:    +document.getElementById('f-parch').value,
    
Fare:     +document.getElementById('f-fare').value,
    Embarked:  document.getElementById('f-emb').value,
  };
  const res  = await fetch('/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data = await res.json();
  showResult('form', data);
}

// ── ② JSON predict ────────────────────────────────────────
async function predictJSON() {
  try {
    const body = JSON.parse(document.getElementById('j-body').value);
    const res  = await fetch('/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const data = await res.json();
    showResult('json', data);
  } catch(e) { alert('Invalid JSON: ' + e.message); }
}

// ── ③ Batch predict ───────────────────────────────────────
async function predictBatch() {
  try {
    const body = JSON.parse(document.getElementById('b-body').value);
    const res  = await fetch('/predict/batch', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const data = await res.json();
    const div  = document.getElementById('r-batch');
    div.style.display = 'block';
    div.innerHTML = `<p style="font-size:.78rem;color:rgba(200,223,240,.5);margin-bottom:.7rem;">Results for ${data.total} passengers:</p>`;
    data.results.forEach((r,i) => {
      const s = r.prediction===1;
      div.innerHTML += `<div class="batch-result">
        <span style="font-size:.82rem;">Passenger ${i+1}</span>
        <span class="surv-tag ${s?'s':'p'}">${s?'✅ Survived':'❌ Perished'}</span>
        <span style="font-size:.78rem;color:rgba(200,223,240,.5);">${(r.probability*100).toFixed(1)}%</span>
      </div>`;
    });
  } catch(e) { alert('Invalid JSON: ' + e.message); }
}

// ── ④ URL predict ─────────────────────────────────────────
function buildURL() {
  const p = new URLSearchParams({
    Pclass:   document.getElementById('u-pclass')?.value || 1,
    Sex:      document.getElementById('u-sex')?.value    || 0,
    Age:      document.getElementById('u-age')?.value    || 30,
    SibSp:    document.getElementById('u-sibsp')?.value  || 0,
    Parch:    document.getElementById('u-parch')?.value  || 0,
    Fare:     document.getElementById('u-fare')?.value   || 32,
    Embarked: document.getElementById('u-emb')?.value    || 'S',
  });
  document.getElementById('u-url').textContent = `http://localhost:5000/predict/url?${p}`;
}
document.addEventListener('change', e => { if(e.target.id.startsWith('u-')) buildURL(); });
document.addEventListener('input',  e => { if(e.target.id.startsWith('u-')) buildURL(); });

async function predictURL() {
  const url = document.getElementById('u-url').textContent;
  const res  = await fetch('/predict/url?' + url.split('?')[1]);
  const data = await res.json();
  showResult('url', data);
}

function copyURL() {
  navigator.clipboard.writeText(document.getElementById('u-url').textContent);
  alert('URL copied to clipboard!');
}

// ── ⑤ CSV predict ─────────────────────────────────────────
async function predictCSV() {
  const file = document.getElementById('csv-file').files[0];
  if(!file){ alert('Please select a CSV file first.'); return; }
  const form = new FormData(); form.append('file', file);
  const res  = await fetch('/predict/csv', {method:'POST', body:form});
  const data = await res.json();
  const div  = document.getElementById('r-csv');
  div.style.display = 'block';
  if(data.status === 'failed'){ div.innerHTML = `<p style="color:#e74c3c">${data.error}</p>`; return; }
  let html = `<p style="font-size:.78rem;color:rgba(200,223,240,.5);margin-bottom:.7rem;">${data.total} rows predicted from <b>${file.name}</b>:</p>`;
  const survived = data.results.filter(r=>r.prediction===1).length;
  html += `<div style="display:flex;gap:.8rem;margin-bottom:.8rem;">
    <span class="badge green">✅ Survived: ${survived}</span>
    <span class="badge gold">❌ Perished: ${data.total-survived}</span>
  </div>`;
  data.results.forEach((r,i)=>{
    const s = r.prediction===1;
    html += `<div class="batch-result">
      <span style="font-size:.8rem;">Row ${i+1}</span>
      <span class="surv-tag ${s?'s':'p'}">${s?'✅ Survived':'❌ Perished'}</span>
      <span style="font-size:.76rem;color:rgba(200,223,240,.45);">${(r.probability*100).toFixed(1)}%</span>
    </div>`;
  });
  div.innerHTML = html;
}

// ── Sample loaders ────────────────────────────────────────
function loadSample(type) {
  if(type==='json') document.getElementById('j-body').value = JSON.stringify({Pclass:1,Sex:0,Age:28,SibSp:0,Parch:0,Fare:80,Embarked:"C"},null,2);
  if(type==='batch') document.getElementById('b-body').value = JSON.stringify({passengers:[
    {Pclass:1,Sex:0,Age:28,Fare:80,Embarked:"C"},
    {Pclass:3,Sex:1,Age:22,Fare:7,Embarked:"S"},
    {Pclass:2,Sex:0,Age:45,Fare:25,Embarked:"S"},
    {Pclass:1,Sex:1,Age:40,Fare:120,Embarked:"C"}
  ]},null,2);
}

// init URL builder
window.addEventListener('load', buildURL);
</script>
</body>
</html>
"""

# ═══════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def home():
    return render_template_string(HTML)


# ── 1. Single JSON predict ───────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        row  = pd.DataFrame([build_row(data)])[features]
        pred = int(pipeline.predict(row)[0])
        prob = float(pipeline.predict_proba(row)[0][1])
        return jsonify({
            'prediction' : pred,
            'result'     : 'Survived' if pred==1 else 'Did Not Survive',
            'probability': round(prob, 4),
            'confidence' : f'{prob*100:.1f}%',
            'model'      : 'SVM (RBF kernel)',
            'status'     : 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'failed'}), 400


# ── 2. Batch JSON predict ────────────────────────────────────
@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    try:
        passengers = request.get_json(force=True).get('passengers', [])
        rows  = [build_row(p) for p in passengers]
        preds, probs = run_pipeline(rows)
        results = [{'passenger_index': i,
                    'prediction': int(preds[i]),
                    'result': 'Survived' if preds[i]==1 else 'Did Not Survive',
                    'probability': round(probs[i], 4)}
                   for i in range(len(preds))]
        survived = sum(1 for p in preds if p==1)
        return jsonify({'results': results, 'total': len(results),
                        'survived': survived, 'perished': len(results)-survived,
                        'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'failed'}), 400


# ── 3. URL param predict ─────────────────────────────────────
@app.route('/predict/url', methods=['GET'])
def predict_url():
    try:
        row  = build_row(request.args)
        df   = pd.DataFrame([row])[features]
        pred = int(pipeline.predict(df)[0])
        prob = float(pipeline.predict_proba(df)[0][1])
        return jsonify({
            'prediction' : pred,
            'result'     : 'Survived' if pred==1 else 'Did Not Survive',
            'probability': round(prob, 4),
            'confidence' : f'{prob*100:.1f}%',
            'input_used' : row,
            'model'      : 'SVM (RBF kernel)',
            'status'     : 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e),
                        'usage': 'GET /predict/url?Pclass=1&Sex=0&Age=28&Fare=80&Embarked=C',
                        'status': 'failed'}), 400


# ── 4. CSV file upload predict ───────────────────────────────
@app.route('/predict/csv', methods=['POST'])
def predict_csv():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded. Use key "file"', 'status':'failed'}), 400
        file = request.files['file']
        df   = pd.read_csv(file)
        rows = [build_row(row) for _, row in df.iterrows()]
        preds, probs = run_pipeline(rows)
        results = [{'row': i+1,
                    'prediction': int(preds[i]),
                    'result': 'Survived' if preds[i]==1 else 'Did Not Survive',
                    'probability': round(probs[i], 4)}
                   for i in range(len(preds))]
        survived = sum(1 for p in preds if p==1)
        return jsonify({'results': results, 'total': len(results),
                        'survived': survived, 'perished': len(results)-survived,
                        'filename': file.filename, 'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'failed'}), 400


# ── 5. Health check ──────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status':'healthy', 'model':'SVM (RBF kernel)',
                    'accuracy':'82.1%', 'auc':'0.861',
                    'features': len(features),
                    'timestamp': datetime.now().isoformat(),
                    'api':'Titanic Survival Prediction v2.0'})


# ── 6. Feature guide ─────────────────────────────────────────
@app.route('/features', methods=['GET'])
def get_features():
    return jsonify({
        'features': features, 'count': len(features),
        'encoding': {
            'Sex'       : '0=Female, 1=Male',
            'Pclass'    : '1=First, 2=Second, 3=Third',
            'Embarked'  : 'S=Southampton, C=Cherbourg, Q=Queenstown',
            'AgeBand'   : '0=Child(≤12), 1=Teen(≤18), 2=Adult(≤35), 3=Middle(≤60), 4=Senior(60+)',
            'FareBand'  : '0=Budget(≤£7), 1=Economy(≤£14), 2=Standard(≤£31), 3=Premium(£31+)',
            'IsAlone'   : '1=Travelling alone, 0=With family',
            'FamilySize': 'SibSp + Parch + 1',
        },
        'auto_calculated': ['FamilySize','IsAlone','AgeBand','FareBand','Embarked_Q','Embarked_S'],
        'minimum_required': ['Pclass','Sex','Age']
    })


# ═══════════════════════════════════════════════════════════════
#  RUN
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=" * 58)
    print("  🚢  TITANIC SURVIVAL — COMPLETE FLASK API")
    print("=" * 58)
    print("  ① Web UI Form   → http://localhost:5000")
    print("  ② JSON POST     → POST /predict")
    print("  ③ Batch JSON    → POST /predict/batch")
    print("  ④ URL Params    → GET  /predict/url?Pclass=1&Sex=0&Age=28")
    print("  ⑤ CSV Upload    → POST /predict/csv")
    print("  ─────────────────────────────────────────────────────")
    print("  📡 Health       → GET  /health")
    print("  📋 Features     → GET  /features")
    print("=" * 58)
    app.run(debug=True, host='0.0.0.0', port=5000)