import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.set_page_config(page_title="ChurnRadar AI", page_icon="📡", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Righteous&family=Nunito:wght@300;400;600;800&display=swap');

* { margin:0; padding:0; box-sizing:border-box; }
html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
    background: #0d0520;
    color: #e8d5ff;
}
.main { background: #0d0520 !important; }
.block-container { padding-top: 1rem !important; }

/* Animated starfield background */
.stars {
    position: fixed; top:0; left:0; width:100%; height:100%;
    pointer-events:none; z-index:0;
    background: radial-gradient(ellipse at 20% 50%, #1a0a3e 0%, #0d0520 50%, #050210 100%);
}
.star {
    position: absolute; border-radius: 50%;
    background: white; animation: twinkle 3s infinite;
}
@keyframes twinkle {
    0%,100% { opacity:0.1; transform:scale(1); }
    50% { opacity:0.8; transform:scale(1.3); }
}

/* Hero Banner */
.hero {
    position: relative; z-index:10;
    background: linear-gradient(135deg, #1a0a3e 0%, #2d1065 50%, #1a0a3e 100%);
    border: 1px solid #ffd70033;
    border-radius: 24px;
    padding: 2.5rem 3rem;
    margin-bottom: 1.5rem;
    overflow: hidden;
    box-shadow: 0 0 60px #9b59b622, 0 8px 32px #0005;
}
.hero::before {
    content: '📡';
    position: absolute; right: 2.5rem; top: 50%;
    transform: translateY(-50%);
    font-size: 7rem; opacity: 0.1;
    animation: pulse 2s ease-in-out infinite;
}
.hero::after {
    content: '📱';
    position: absolute; right: 11rem; top: 25%;
    font-size: 3rem; opacity: 0.08;
    animation: float 4s ease-in-out infinite;
}
@keyframes pulse { 0%,100%{transform:translateY(-50%) scale(1);} 50%{transform:translateY(-50%) scale(1.1);} }
@keyframes float { 0%,100%{transform:translateY(0);} 50%{transform:translateY(-10px);} }

/* Gold shimmer title */
.hero-title {
    font-family: 'Righteous', cursive;
    font-size: 3rem;
    background: linear-gradient(90deg, #ffd700, #ffec6e, #ffd700, #ff9500);
    background-size: 300%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: goldShimmer 4s linear infinite;
    margin-bottom: 0.3rem;
}
@keyframes goldShimmer { 0%{background-position:0%;} 100%{background-position:300%;} }
.hero-sub { color: #9b7fc7; font-size: 1rem; letter-spacing: 1px; }

/* Metric pills */
.pill-row {
    position: relative; z-index:10;
    display: flex; gap: 1rem; margin-bottom: 1.5rem;
}
.pill {
    flex: 1;
    background: linear-gradient(135deg, #1a0a3e, #2d1065);
    border: 1px solid #ffd70033;
    border-radius: 50px;
    padding: 1rem 1.5rem;
    text-align: center;
    box-shadow: 0 4px 20px #9b59b611;
    transition: transform 0.2s, box-shadow 0.2s;
}
.pill:hover { transform: translateY(-3px); box-shadow: 0 8px 30px #ffd70022; }
.pill-icon { font-size: 1.6rem; }
.pill-val  { font-family: 'Righteous', cursive; font-size: 1.2rem; color: #ffd700; margin-top: 2px; }
.pill-lbl  { font-size: 0.68rem; color: #6a4a9a; text-transform: uppercase; letter-spacing: 1px; }

/* Big result card */
.result-card {
    position: relative; z-index:10;
    border-radius: 24px;
    padding: 2.5rem;
    text-align: center;
    overflow: hidden;
}
.result-safe {
    background: linear-gradient(135deg, #0a2e1a, #1a4a2e);
    border: 2px solid #00e676;
    box-shadow: 0 0 50px #00e67622;
}
.result-churn {
    background: linear-gradient(135deg, #2e0a1a, #4a1a2e);
    border: 2px solid #ff1744;
    box-shadow: 0 0 50px #ff174422;
}
.result-emoji { font-size: 4rem; margin-bottom: 0.5rem; }
.result-status-safe  { font-family:'Righteous',cursive; font-size:2.5rem; color:#00e676; }
.result-status-churn { font-family:'Righteous',cursive; font-size:2.5rem; color:#ff1744; }
.result-prob { font-size: 1rem; color: #9b7fc7; margin-top: 0.5rem; }

/* Risk meter */
.risk-section { position:relative; z-index:10; }

/* Info bubbles */
.bubble {
    position: relative; z-index:10;
    border-radius: 16px;
    padding: 0.9rem 1.2rem;
    margin-top: 0.7rem;
    font-size: 0.88rem;
    display: flex; gap: 0.8rem; align-items: flex-start;
    border: 1px solid;
    backdrop-filter: blur(10px);
}
.bubble-danger { background: #2e0a1a88; border-color: #ff174455; color: #ff8a80; }
.bubble-warn   { background: #2e1a0a88; border-color: #ff6d0055; color: #ffcc80; }
.bubble-gold   { background: #2e2a0a88; border-color: #ffd70055; color: #fff176; }
.bubble-good   { background: #0a2e1a88; border-color: #00e67655; color: #a5d6a7; }

/* Section title */
.sec-title {
    position: relative; z-index:10;
    font-family: 'Righteous', cursive;
    font-size: 1rem; color: #ffd700;
    letter-spacing: 2px; text-transform: uppercase;
    padding: 0.5rem 0;
    border-bottom: 1px solid #ffd70022;
    margin: 1.2rem 0 0.7rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0520, #1a0a3e) !important;
    border-right: 1px solid #ffd70022 !important;
}

/* Bottom bar */
.bottom-bar {
    position: relative; z-index:10;
    display: flex; gap: 1rem; margin-top: 1.5rem;
}
.b-tile {
    flex:1; background: linear-gradient(135deg, #1a0a3e, #2d1065);
    border: 1px solid #ffd70022; border-radius: 16px;
    padding: 1rem; text-align: center;
}
.b-val { font-family:'Righteous',cursive; font-size:1.4rem; color:#ffd700; }
.b-lbl { font-size:0.68rem; color:#6a4a9a; text-transform:uppercase; letter-spacing:1px; margin-top:3px; }

.stButton > button {
    background: linear-gradient(90deg, #9b59b6, #ffd700) !important;
    color: #0d0520 !important; border:none !important;
    font-family:'Righteous',cursive !important;
    font-weight:700 !important; border-radius:50px !important;
    letter-spacing:1px !important; font-size:1rem !important;
}
</style>

<!-- Starfield -->
<div class="stars">
  <div class="star" style="width:2px;height:2px;top:10%;left:20%;animation-delay:0s;"></div>
  <div class="star" style="width:3px;height:3px;top:25%;left:75%;animation-delay:0.5s;"></div>
  <div class="star" style="width:2px;height:2px;top:60%;left:40%;animation-delay:1s;"></div>
  <div class="star" style="width:2px;height:2px;top:80%;left:85%;animation-delay:1.5s;"></div>
  <div class="star" style="width:3px;height:3px;top:45%;left:10%;animation-delay:2s;"></div>
  <div class="star" style="width:2px;height:2px;top:15%;left:55%;animation-delay:2.5s;"></div>
  <div class="star" style="width:2px;height:2px;top:70%;left:30%;animation-delay:0.8s;"></div>
  <div class="star" style="width:3px;height:3px;top:35%;left:90%;animation-delay:1.2s;"></div>
</div>
""", unsafe_allow_html=True)

BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_assets():
    model       = joblib.load(os.path.join(BASE,'models','best_model.pkl'))
    le_contract = joblib.load(os.path.join(BASE,'models','le_contract.pkl'))
    le_internet = joblib.load(os.path.join(BASE,'models','le_internet.pkl'))
    le_payment  = joblib.load(os.path.join(BASE,'models','le_payment.pkl'))
    le_age      = joblib.load(os.path.join(BASE,'models','le_age.pkl'))
    return model, le_contract, le_internet, le_payment, le_age

model, le_contract, le_internet, le_payment, le_age = load_assets()

# Hero
st.markdown("""
<div class="hero">
  <div class="hero-title">📡 ChurnRadar AI</div>
  <div class="hero-sub">Telecom Customer Churn Predictor &nbsp;·&nbsp; Gradient Boosting ML &nbsp;·&nbsp; AUC = 0.77</div>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown('<div style="font-family:Righteous,cursive;color:#ffd700;font-size:1.1rem;letter-spacing:2px;padding:0.8rem 0;border-bottom:1px solid #ffd70022;margin-bottom:1rem;">👤 CUSTOMER PROFILE</div>', unsafe_allow_html=True)
    tenure          = st.slider("📅 Tenure (months)", 1, 72, 12)
    monthly_charges = st.slider("💰 Monthly Bill (Rs)", 300, 1500, 700)
    num_complaints  = st.slider("😤 Complaints Filed", 0, 10, 1)
    support_calls   = st.slider("📞 Support Calls", 0, 15, 2)
    contract_type   = st.selectbox("📋 Contract Type", ['Month-to-Month','One Year','Two Year'])
    internet_service= st.selectbox("🌐 Internet Service", ['Fiber Optic','DSL','None'])
    payment_method  = st.selectbox("💳 Payment Method", ['Electronic Check','Mailed Check','Bank Transfer','Credit Card'])
    age_group       = st.selectbox("👤 Age Group", ['Young','Middle','Senior'])
    has_dependents  = st.toggle("👨‍👩‍👧 Has Dependents", value=True)
    paperless       = st.toggle("📄 Paperless Billing", value=True)

def predict_churn(tenure, monthly, complaints, calls, contract, internet, payment, age, dependents, paperless):
    total = monthly * tenure
    ce = le_contract.transform([contract])[0]
    ie = le_internet.transform([internet])[0]
    pe = le_payment.transform([payment])[0]
    ae = le_age.transform([age])[0]
    X = pd.DataFrame([[tenure, monthly, total, complaints, calls,
                       int(dependents), int(paperless), ce, ie, pe, ae]],
                     columns=['tenure','monthly_charges','total_charges','num_complaints',
                              'support_calls','has_dependents','paperless_billing',
                              'contract_enc','internet_enc','payment_enc','age_enc'])
    prob  = float(model.predict_proba(X)[0][1])
    pred  = int(model.predict(X)[0])
    return pred, prob

pred, prob = predict_churn(tenure, monthly_charges, num_complaints, support_calls,
                           contract_type, internet_service, payment_method,
                           age_group, has_dependents, paperless)

risk_pct = int(prob * 100)

# Pills
st.markdown(f"""
<div class="pill-row">
  <div class="pill">
    <div class="pill-icon">📊</div>
    <div class="pill-val">{risk_pct}%</div>
    <div class="pill-lbl">Churn Risk</div>
  </div>
  <div class="pill">
    <div class="pill-icon">📅</div>
    <div class="pill-val">{tenure} mo</div>
    <div class="pill-lbl">Customer Age</div>
  </div>
  <div class="pill">
    <div class="pill-icon">💰</div>
    <div class="pill-val">Rs {monthly_charges:,.0f}</div>
    <div class="pill-lbl">Monthly Bill</div>
  </div>
  <div class="pill">
    <div class="pill-icon">😤</div>
    <div class="pill-val">{num_complaints}</div>
    <div class="pill-lbl">Complaints</div>
  </div>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    if pred == 0:
        st.markdown(f"""
        <div class="result-card result-safe">
          <div class="result-emoji">✅</div>
          <div class="result-status-safe">CUSTOMER SAFE</div>
          <div class="result-prob">Churn Probability: {risk_pct}% &nbsp;·&nbsp; Likely to Stay!</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card result-churn">
          <div class="result-emoji">⚠️</div>
          <div class="result-status-churn">WILL CHURN!</div>
          <div class="result-prob">Churn Probability: {risk_pct}% &nbsp;·&nbsp; Take Action Now!</div>
        </div>
        """, unsafe_allow_html=True)

    # Risk bar chart
    st.markdown('<div class="sec-title">📊 Risk Probability Meter</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(6, 1.8))
    fig.patch.set_facecolor('#0d0520'); ax.set_facecolor('#0d0520')
    bar_color = '#ff1744' if prob > 0.5 else '#00e676'
    ax.barh(0, 100, height=0.5, color='#2d1065', alpha=0.5)
    ax.barh(0, risk_pct, height=0.5, color=bar_color, alpha=0.85)
    ax.text(risk_pct/2, 0, f'{risk_pct}%', ha='center', va='center',
            color='white', fontsize=14, fontweight='bold')
    ax.set_xlim(0,100); ax.set_yticks([]); ax.set_xticks([0,25,50,75,100])
    ax.set_xticklabels(['0%','25%','50%','75%','100%'], color='#9b7fc7', fontsize=8)
    ax.spines[:].set_visible(False); ax.grid(False)
    ax.axvline(50, color='#ffd700', lw=1.5, ls='--', alpha=0.5)
    ax.text(51, 0.32, 'Threshold', color='#ffd700', fontsize=7)
    st.pyplot(fig, use_container_width=True); plt.close()

    # Contract comparison
    st.markdown('<div class="sec-title">📋 Contract Risk Comparison</div>', unsafe_allow_html=True)
    contracts = ['Month-to-Month', 'One Year', 'Two Year']
    c_probs = []
    for c in contracts:
        _, p = predict_churn(tenure, monthly_charges, num_complaints, support_calls,
                             c, internet_service, payment_method, age_group, has_dependents, paperless)
        c_probs.append(p*100)
    fig2, ax2 = plt.subplots(figsize=(5, 2.5))
    fig2.patch.set_facecolor('#0d0520'); ax2.set_facecolor('#1a0a3e')
    colors_bar = ['#ff1744' if p>50 else '#ffd700' if p>30 else '#00e676' for p in c_probs]
    bars = ax2.bar(['Monthly','1 Year','2 Year'], c_probs, color=colors_bar,
                   edgecolor='#0d0520', width=0.5, alpha=0.9)
    for bar, val in zip(bars, c_probs):
        ax2.text(bar.get_x()+bar.get_width()/2, val+1,
                 f'{val:.0f}%', ha='center', color='white', fontsize=10, fontweight='bold')
    ax2.axhline(50, color='#ffd700', lw=1.5, ls='--', alpha=0.6, label='Threshold')
    ax2.set_ylabel('Churn Risk %', color='#9b7fc7', fontsize=9)
    ax2.tick_params(colors='#9b7fc7', labelsize=8)
    ax2.spines[:].set_color('#2d1065'); ax2.grid(True, axis='y', alpha=0.2, color='#ffd700')
    ax2.set_title('Switching contract type can reduce churn!', color='#ffd700', fontsize=9)
    st.pyplot(fig2, use_container_width=True); plt.close()

with col2:
    st.markdown('<div class="sec-title">🔍 Risk Factor Analysis</div>', unsafe_allow_html=True)

    if contract_type == 'Month-to-Month':
        st.markdown('<div class="bubble bubble-danger">⚠️ <div><strong>Month-to-Month Contract!</strong><br>Highest churn risk. Offer 1-year plan with discount.</div></div>', unsafe_allow_html=True)
    if num_complaints >= 3:
        st.markdown(f'<div class="bubble bubble-danger">😤 <div><strong>{num_complaints} Complaints Filed!</strong><br>High dissatisfaction. Priority support needed.</div></div>', unsafe_allow_html=True)
    if tenure < 12:
        st.markdown(f'<div class="bubble bubble-warn">🆕 <div><strong>New Customer ({tenure} months)</strong><br>Early churn risk. Assign dedicated account manager.</div></div>', unsafe_allow_html=True)
    if monthly_charges > 1000:
        st.markdown(f'<div class="bubble bubble-warn">💰 <div><strong>High Bill: Rs{monthly_charges:,.0f}/month</strong><br>Consider loyalty discount or plan downgrade.</div></div>', unsafe_allow_html=True)
    if age_group == 'Senior':
        st.markdown('<div class="bubble bubble-gold">👴 <div><strong>Senior Customer</strong><br>Needs extra care. Assign priority support agent.</div></div>', unsafe_allow_html=True)
    if pred == 0:
        st.markdown('<div class="bubble bubble-good">✅ <div><strong>Low Risk Customer</strong><br>Maintain service quality to retain this customer.</div></div>', unsafe_allow_html=True)

    # Retention actions
    st.markdown('<div class="sec-title">🎯 Recommended Actions</div>', unsafe_allow_html=True)
    actions = []
    if pred == 1:
        if contract_type == 'Month-to-Month':
            actions.append("📋 Offer 1-Year contract with 20% discount")
        if num_complaints > 2:
            actions.append("📞 Assign priority support agent immediately")
        if monthly_charges > 900:
            actions.append("💰 Offer loyalty discount of Rs200/month")
        actions.append("🎁 Send retention offer — free data pack")
        actions.append("📱 Personal call from relationship manager")
    else:
        actions.append("✅ Send 'Thank You' loyalty reward")
        actions.append("⭐ Invite to premium loyalty program")
        actions.append("📊 Share personalized usage insights")

    for action in actions:
        bubble_class = "bubble-danger" if pred==1 else "bubble-good"
        st.markdown(f'<div class="bubble {bubble_class}">→ {action}</div>', unsafe_allow_html=True)

    # Tenure trend
    st.markdown('<div class="sec-title">📈 Tenure vs Churn Risk</div>', unsafe_allow_html=True)
    tenures = list(range(1, 73))
    t_probs = []
    for t in tenures:
        _, p = predict_churn(t, monthly_charges, num_complaints, support_calls,
                             contract_type, internet_service, payment_method,
                             age_group, has_dependents, paperless)
        t_probs.append(p*100)
    fig3, ax3 = plt.subplots(figsize=(5, 2.5))
    fig3.patch.set_facecolor('#0d0520'); ax3.set_facecolor('#1a0a3e')
    ax3.fill_between(tenures, t_probs, alpha=0.2, color='#9b59b6')
    ax3.plot(tenures, t_probs, color='#9b59b6', lw=2.5)
    ax3.axvline(tenure, color='#ffd700', lw=2, ls='--')
    ax3.scatter([tenure],[risk_pct], color='#ffd700', s=80, zorder=5)
    ax3.text(tenure+1, risk_pct, f'{risk_pct}%', color='#ffd700', fontsize=8)
    ax3.axhline(50, color='#ff1744', lw=1, ls='--', alpha=0.5)
    ax3.set_xlabel('Tenure (months)', color='#9b7fc7', fontsize=9)
    ax3.set_ylabel('Churn Risk %', color='#9b7fc7', fontsize=9)
    ax3.tick_params(colors='#9b7fc7', labelsize=8)
    ax3.spines[:].set_color('#2d1065'); ax3.grid(True, alpha=0.15, color='#9b59b6')
    st.pyplot(fig3, use_container_width=True); plt.close()

# Bottom bar
st.markdown("""
<div class="bottom-bar">
  <div class="b-tile"><div class="b-val">76%</div><div class="b-lbl">Best Accuracy</div></div>
  <div class="b-tile"><div class="b-val">0.769</div><div class="b-lbl">AUC-ROC Score</div></div>
  <div class="b-tile"><div class="b-val">3</div><div class="b-lbl">Models Compared</div></div>
  <div class="b-tile"><div class="b-val">2,000</div><div class="b-lbl">Training Samples</div></div>
  <div class="b-tile"><div class="b-val">11</div><div class="b-lbl">Features Used</div></div>
</div>
<div style="text-align:center;margin-top:1.5rem;color:#2d1065;font-size:0.75rem;
            font-family:Righteous,cursive;letter-spacing:2px;">
  CHURNRADAR AI · GRADIENT BOOSTING · SCIKIT-LEARN · STREAMLIT
</div>
""", unsafe_allow_html=True)
