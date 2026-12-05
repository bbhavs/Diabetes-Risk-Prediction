import gradio as gr
import joblib
import pandas as pd

# ============================================================
# SETTINGS - update these after the master analysis has been run
# ============================================================
MODEL_FILE = "xgboost_diabetes_model_calibrated.pkl"   # output of master_analysis.py
AUC_BADGE = "ROC-AUC 0.77"
SENS_BADGE = "Calibrated (Brier 0.11)"
NHANES_AUC = "0.66"
LOW_CUT, HIGH_CUT = 0.10, 0.30    # risk bands on the CALIBRATED probability (observed diabetes: 4.9% / 19% / 39%)

model = joblib.load(MODEL_FILE)
FEATURES = ["dm005", "dm003", "residence", "fm304s1", "fm304s2", "hb211", "hb213",
            "bm076", "IDRS", "crp", "hb", "bm017", "bm018", "hb101"]

# ============================================================
# LASI CODING (must match the training data exactly)
#   hb211 / hb213 : 1 = every day ... 5 = hardly ever or never
#   hb101         : 1 = yes, 2 = no
#   dm003         : 1 = male, 2 = female
#   residence     : 1 = rural, 2 = urban
#   fm304s1/s2    : 1 = yes, 0 = no
# ============================================================
ACTIVITY = {
    "Every day": 1,
    "More than once a week": 2,
    "Once a week": 3,
    "One to three times a month": 4,
    "Hardly ever or never": 5,
}
SEX = {"Male": 1, "Female": 2}
RESIDENCE = {"Rural": 1, "Urban": 2}


def compute_idrs(age, waist, sex_code, vig_code, mod_code, father, mother):
    """Same scoring as used to build the IDRS column in the training data."""
    s_age = 0 if age < 35 else 20 if age <= 49 else 30
    if sex_code == 1:   # male
        s_waist = 0 if waist < 90 else 10 if waist <= 99 else 20
    else:               # female
        s_waist = 0 if waist < 80 else 10 if waist <= 89 else 20
    s_pa = 0 if (vig_code == 1 or mod_code == 1) else 20
    s_fh = 20 if (father == 1 and mother == 1) else 10 if (father == 1 or mother == 1) else 0
    return s_age + s_waist + s_pa + s_fh


# ============================================================
# COLOR THEME
# ============================================================
GRAD_START = "#2F80F2"
GRAD_END   = "#1AC0E8"
ACCENT     = "#2F6FE4"
BG_COLOR   = "#EEF3FA"
CARD_COLOR = "#FFFFFF"
TEXT_DARK  = "#101820"   # near-black for all field labels / values


CSS = f"""
html, body, .gradio-container {{
    background: {BG_COLOR} !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
    overflow-y: auto !important;
}}

.gradio-container {{
    max-width: 100% !important;
    padding: 10px 18px !important;
}}

#main-col {{
    overflow: visible;
}}

/* ---------- Header ---------- */
#header-banner {{
    background: linear-gradient(120deg, {GRAD_START}, {GRAD_END});
    border-radius: 14px;
    padding: 14px 22px;
    color: white;
    margin-bottom: 10px;
}}
#header-banner .eyebrow {{
    font-size: 0.65rem;
    letter-spacing: 0.08em;
    font-weight: 700;
    opacity: 0.85;
}}
#header-banner h1 {{
    margin: 2px 0 4px 0;
    font-size: 1.35rem;
    color: white;
}}
#header-banner p {{
    margin: 0 0 8px 0;
    opacity: 0.92;
    font-size: 0.78rem;
}}
.badge {{
    display: inline-block;
    background: rgba(255,255,255,0.22);
    padding: 3px 10px;
    border-radius: 14px;
    font-size: 0.68rem;
    margin-right: 6px;
    color: white;
}}

/* ---------- Cards ---------- */
.section-card {{
    background: {CARD_COLOR} !important;
    border-radius: 12px !important;
    padding: 12px 18px !important;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    margin-bottom: 10px !important;
}}
.section-title {{
    font-weight: 800;
    font-size: 0.66rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {ACCENT};
    margin-bottom: 10px;
    border-bottom: 1px solid #e3e8f0;
    padding-bottom: 6px;
}}

/* ---------- Force ALL text dark ---------- */
label, .gr-box label, .block label span,
.gradio-container label,
.gradio-container span,
.gradio-container p,
.gradio-container input,
.gradio-container textarea,
input[type=number], input[type=text] {{
    color: {TEXT_DARK} !important;
}}
input::placeholder {{
    color: #889 !important;
}}

/* ---------- Force ALL backgrounds light ---------- */
.gradio-container .block,
.gradio-container .form,
.gradio-container fieldset,
.gradio-container .wrap,
.gradio-container .gap,
.gradio-container .gr-group,
.gradio-container .gr-box,
.gradio-container .gr-form,
.gradio-container .gr-input,
.gradio-container .container {{
    background: transparent !important;
    border-color: #dde3ec !important;
}}

.gradio-container input[type=number],
.gradio-container input[type=text],
.gradio-container textarea {{
    background: #F2F5F9 !important;
    border: 1px solid #dde3ec !important;
    padding: 6px 8px !important;
    font-size: 0.85rem !important;
    border-radius: 8px !important;
}}

/* Radio buttons -> light pill style */
.gradio-container .wrap.svelte-1p9xokt,
.gradio-container fieldset {{
    gap: 4px !important;
    background: transparent !important;
}}
.gradio-container label.svelte-1p9xokt {{
    background: #F2F5F9 !important;
    border: 1px solid #dde3ec !important;
    border-radius: 8px !important;
}}
.gradio-container label.svelte-1p9xokt span {{
    font-size: 0.8rem !important;
}}

/* Catch-all: any remaining dark-themed surfaces inside cards */
.section-card * {{
    background-color: transparent;
}}
.section-card input,
.section-card label {{
    background-color: #F2F5F9 !important;
}}
.section-card .section-title {{
    background-color: transparent !important;
}}

/* Comfortable vertical spacing */
.gradio-container .form, .gradio-container .gap {{
    gap: 8px !important;
}}
.gradio-container .block {{
    margin-bottom: 8px !important;
}}
.gradio-container .row {{
    gap: 18px !important;
}}

/* ---------- Radio buttons: clear selected state ---------- */
.section-card input[type=radio] {{
    display: none !important;
}}
.section-card label:has(input[type=radio]) {{
    cursor: pointer;
    padding: 7px 16px !important;
    border: 1.5px solid #c5cedc !important;
    border-radius: 8px !important;
}}
/* number and dropdown labels: no border or extra padding */
.section-card label:not(:has(input[type=radio])) {{
    border: none !important;
    padding: 0 !important;
    box-shadow: none !important;
}}
.section-card input[type=number] {{
    margin-bottom: 0 !important;
}}
.section-card label.selected,
.section-card label:has(input:checked) {{
    background-color: {ACCENT} !important;
    border-color: {ACCENT} !important;
}}
.section-card label.selected span,
.section-card label:has(input:checked) span {{
    color: #FFFFFF !important;
    font-weight: 700 !important;
}}

/* ---------- Button ---------- */
#assess-btn {{
    background: {ACCENT} !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    font-size: 0.95rem !important;
    padding: 10px !important;
    border: none !important;
    box-shadow: 0 3px 10px rgba(0,0,0,0.15);
}}
#assess-btn:hover {{ filter: brightness(1.06); }}

/* ---------- Dropdown option list: solid, readable ---------- */
.section-card, .section-card .block, .section-card .form {{
    overflow: visible !important;
}}
.gradio-container ul.options,
.gradio-container [role="listbox"] {{
    background: #FFFFFF !important;
    border: 1px solid #b8c4d6 !important;
    border-radius: 10px !important;
    box-shadow: 0 8px 24px rgba(16,24,32,0.22) !important;
    opacity: 1 !important;
    z-index: 99999 !important;
    padding: 4px !important;
}}
.gradio-container ul.options li,
.gradio-container [role="option"] {{
    background: #FFFFFF !important;
    color: {TEXT_DARK} !important;
    padding: 8px 12px !important;
    border-radius: 6px !important;
    opacity: 1 !important;
}}
.gradio-container ul.options li *,
.gradio-container [role="option"] * {{
    color: {TEXT_DARK} !important;
    background: transparent !important;
}}
.gradio-container ul.options li:hover,
.gradio-container ul.options li.active,
.gradio-container [role="option"]:hover {{
    background: #E3ECFB !important;
}}
.gradio-container ul.options li.selected,
.gradio-container [role="option"][aria-selected="true"] {{
    background: {ACCENT} !important;
}}
.gradio-container ul.options li.selected *,
.gradio-container [role="option"][aria-selected="true"] * {{
    color: #FFFFFF !important;
}}

footer {{ display: none !important; }}
"""


# ============================================================
# PREDICTION LOGIC
# ============================================================
def predict_diabetes(
    age, sex, residence, waist, systolic_bp, diastolic_bp, crp, hemoglobin,
    vigorous_activity, moderate_activity, alcohol, father_diabetes, mother_diabetes
):
    yn = lambda v: 1 if v == "Yes" else 0
    sex_code = SEX[sex]
    vig, mod = ACTIVITY[vigorous_activity], ACTIVITY[moderate_activity]
    father, mother = yn(father_diabetes), yn(mother_diabetes)
    idrs = compute_idrs(age, waist, sex_code, vig, mod, father, mother)

    input_data = pd.DataFrame([{
        "dm005": age,
        "dm003": sex_code,
        "residence": RESIDENCE[residence],
        "fm304s1": father,
        "fm304s2": mother,
        "hb211": vig,
        "hb213": mod,
        "bm076": waist,
        "IDRS": idrs,
        "crp": crp,
        "hb": hemoglobin,
        "bm017": systolic_bp,
        "bm018": diastolic_bp,
        "hb101": 1 if alcohol == "Yes" else 2,
    }])[FEATURES]
    prob = model.predict_proba(input_data)[0][1]

    if prob < LOW_CUT:
        risk_level, color, emoji, advice = (
            "Low Risk", "#1E9E5A", "🟢",
            "Predicted diabetes risk is low. Maintain regular physical activity, "
            "a balanced diet, and routine health check-ups."
        )
    elif prob < HIGH_CUT:
        risk_level, color, emoji, advice = (
            "Moderate Risk", "#D98A1F", "🟠",
            "Predicted diabetes risk is moderate. Further clinical assessment, "
            "including a confirmatory HbA1c test, is recommended."
        )
    else:
        risk_level, color, emoji, advice = (
            "High Risk", "#D14343", "🔴",
            "Predicted diabetes risk is high. Urgent referral for confirmatory "
            "HbA1c testing is recommended."
        )

    html = f"""
    <div style="background:{color}10; border:1px solid {color}55;
                border-radius:12px; padding:16px 20px;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <div style="font-weight:800; font-size:0.65rem; letter-spacing:0.06em;
                            text-transform:uppercase; color:{color};">
                    Assessment Result
                </div>
                <div style="font-size:1.05rem; font-weight:800; color:{color};">
                    {emoji} {risk_level}
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.65rem; color:#445; font-weight:700;">PREDICTED SCORE</div>
                <div style="font-size:1.4rem; font-weight:800; color:{color};">{prob*100:.1f}%</div>
            </div>
        </div>
        <div style="font-size:0.88rem; color:#101820 !important; line-height:1.5; margin-top:12px;">
            {advice}
        </div>
        <div style="font-size:0.8rem; color:#101820 !important; margin-top:10px;">
            IDRS score calculated from the entries:
            <span style="display:inline-block; background:#101820; color:#FFFFFF !important;
                         font-weight:800; padding:1px 9px; border-radius:10px; margin-left:4px;">{idrs}</span>
        </div>
        <div style="font-size:0.65rem; color:#666; margin-top:8px; border-top:1px solid #0002; padding-top:8px;">
            ⚠️ Research prototype trained on LASI Wave 1 data. Not a substitute for
            clinical diagnosis or professional medical advice.
        </div>
    </div>
    """
    return html


# ============================================================
# UI LAYOUT — single screen grid
# ============================================================
with gr.Blocks(css=CSS, title="Diabetes Risk Prediction Tool",
               theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate")) as demo:

    with gr.Column(elem_id="main-col"):

        gr.HTML(f"""
        <div id="header-banner">
            <div class="eyebrow">RESEARCH PROTOTYPE &nbsp;·&nbsp; NOT FOR CLINICAL USE</div>
            <h1>Diabetes Risk Prediction Tool</h1>
            <p>XGBoost model trained on LASI Wave 1 data (n = 62,957) for community-based diabetes screening.</p>
            <span class="badge">{AUC_BADGE}</span>
            <span class="badge">{SENS_BADGE}</span>
            <span class="badge">XGBoost Classifier</span>
            <span class="badge">LASI Wave 1 · India</span>
        </div>
        """)

        # Three balanced input cards side by side
        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=240):
                with gr.Group(elem_classes=["section-card"]):
                    gr.Markdown("<div class='section-title'>Demographic</div>")
                    age = gr.Number(label="Age (years)", value=55)
                    sex = gr.Radio(["Male", "Female"], value="Male", label="Sex")
                    residence = gr.Radio(["Rural", "Urban"], value="Rural", label="Residence")
                    waist = gr.Number(label="Waist Circ. (cm)", value=85)

            with gr.Column(scale=1, min_width=240):
                with gr.Group(elem_classes=["section-card"]):
                    gr.Markdown("<div class='section-title'>Blood Pressure & Laboratory Values</div>")
                    systolic_bp = gr.Number(label="Systolic (mmHg)", value=120)
                    diastolic_bp = gr.Number(label="Diastolic (mmHg)", value=80)
                    crp = gr.Number(label="CRP (mg/L)", value=2)
                    hemoglobin = gr.Number(label="Haemoglobin (g/dL)", value=13)

            with gr.Column(scale=1, min_width=240):
                with gr.Group(elem_classes=["section-card"]):
                    gr.Markdown("<div class='section-title'>Activity, Alcohol & Family History</div>")
                    vigorous_activity = gr.Dropdown(list(ACTIVITY), value="Hardly ever or never",
                                                    label="Vigorous activity")
                    moderate_activity = gr.Dropdown(list(ACTIVITY), value="Every day",
                                                    label="Moderate activity")
                    alcohol = gr.Radio(["Yes", "No"], value="No", label="Alcohol Consumption")
                    father_diabetes = gr.Radio(["Yes", "No"], value="No", label="Father with diabetes")
                    mother_diabetes = gr.Radio(["Yes", "No"], value="No", label="Mother with diabetes")

        # Button and result in one full-width row underneath
        with gr.Row():
            with gr.Column(scale=1, min_width=240):
                assess_btn = gr.Button("🔍 Assess Diabetes Risk", elem_id="assess-btn")
            with gr.Column(scale=3, min_width=360):
                result_html = gr.HTML(
                    value="<div style='color:#667; font-size:0.85rem; padding:10px;'>"
                          "Fill in the values and click <b>Assess Diabetes Risk</b> "
                          "to see the prediction here.</div>"
                )

        gr.HTML(f"""
        <div style="text-align:center; font-size:0.65rem; color:#778; margin-top:4px;">
            Developed using LASI Wave 1 (2017–18) · XGBoost classifier · External check on NHANES with a reduced six-variable model (AUC {NHANES_AUC})
        </div>
        """)

    assess_btn.click(
        fn=predict_diabetes,
        inputs=[age, sex, residence, waist, systolic_bp, diastolic_bp, crp, hemoglobin,
                vigorous_activity, moderate_activity, alcohol, father_diabetes, mother_diabetes],
        outputs=result_html
    )

if __name__ == "__main__":
    demo.launch(
        share=True
    )