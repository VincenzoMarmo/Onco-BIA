"""
Modulo: app.py
Descrizione: Presentation Layer (Dashboard Clinica Interattiva in Streamlit & Plotly)
per il telemonitoraggio bioimpedenziometrico (BIA), supporto decisionale in oncologia
e Assistente Conversazionale Clinico (Clinical Co-Pilot) integrato.
"""

import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests

from preprocessing import run_pipeline, load_patient_dataset
from model import evaluate_patient_risk

OLLAMA_API_URL = "http://localhost:11434/api/chat"
# --- CONFIGURAZIONE PAGINA STREAMLIT ---
st.set_page_config(
    page_title="ONCO-BIA Monitor | CDSS Oncologico",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DISABILITAZIONE EFFETTO DISSOLVENZA (FADE-OUT) DURANTE IL RERUN ---
st.markdown(
    """
    <style>
        /* Impedisce l'opacizzazione (dissolvenza) dei componenti durante il ricalcolo */
        [data-stale="true"] {
            opacity: 1 !important;
            transition: none !important;
            filter: none !important;
        }
        .stApp [data-testid="stAppViewBlockContainer"] * {
            transition: opacity 0s !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# --- INDIVIDUAZIONE FILE DATI ---
DEFAULT_DATA_PATH = "data/sample_patient.json"
if not os.path.exists(DEFAULT_DATA_PATH) and os.path.exists("sample_patient.json"):
    DEFAULT_DATA_PATH = "sample_patient.json"


# =====================================================================
# --- MOTORE INTELLIGENTE DI RISPOSTA CLINICA (CLINICAL CO-PILOT) ---
# =====================================================================





OLLAMA_API_URL = "http://localhost:11434/api/chat"
OLLAMA_DEFAULT_MODEL = "llama3.2:3b"  # Modello SLM quantizzato a 4-bit (oppure "llama3.2:1b")


def generate_clinical_assistant_response(
    user_query: str,
    patient_id: str,
    metadata: dict,
    df_clean,
    risk_result: dict,
    cole_data: dict,
) -> str:
    
    # 1. ESTRAZIONE SICURA DEI DATI (A prova di errore)
    latest = df_clean.iloc[-1].to_dict() if not df_clean.empty else {}

    print("--- LE MIE COLONNE SONO ---", latest.keys())
    
    pha = float(latest.get("phase_angle_deg", 0.0))
    delta_pha = float(latest.get("pha_delta_7d", 0.0))
    ecw_tbw = float(latest.get("ecw_tbw_ratio", 0.0))
    weight = float(latest.get("weight_kg", metadata.get("baseline_weight_kg", 0.0)))
    delta_w = float(latest.get("weight_delta_7d", 0.0))
    r_50 = float(latest.get("resistance_ohm", 0.0))
    xc_50 = float(latest.get("reactance_ohm", 0.0))
    z_mod = float(latest.get("impedance_z_ohm", 0.0))
    steps = int(latest.get("daily_steps", 0))
    hr = int(latest.get("heart_rate_bpm", 0))

    risk_class = int(risk_result.get("risk_class", 0))
    risk_label = risk_result.get("risk_label", "Stabile")
    confidence = float(risk_result.get("confidence_pct", 90.0))
    adherence = float(risk_result.get("adherence_pct", 100.0))
    alerts_list = risk_result.get("active_alerts", [])
    alerts_str = "; ".join(alerts_list) if alerts_list else "Nessuna anomalia rilevata"

    r0 = float(cole_data.get("r0_ohm", 0.0))
    r_inf = float(cole_data.get("r_inf_ohm", 0.0))
    fc = float(cole_data.get("fc_khz", 0.0))
    alpha = float(cole_data.get("alpha", 0.0))

    diagnosis = metadata.get("diagnosis", "Patologia Oncologica")
    stage = metadata.get("clinical_stage", "N/D")
    age = metadata.get("age", "N/D")
    sex = metadata.get("sex", "N/D")

    # 2. TENTATIVO CON OLLAMA (LLM LOCALE 4-BIT)
    system_prompt = f"""Sei il 'Co-Pilot Clinico AI' della piattaforma medicale ONCO-BIA Monitor (HealthCare 5.0).
Rispondi SEMPRE in italiano. NON INVENTARE MAI numeri o parametri: usa solo i dati reali forniti qui sotto (Data-Grounded).

PROFILO E BIOMARCATORI ATTUALI DEL PAZIENTE ({patient_id}):
- Anagrafica e Diagnosi: Sesso {sex}, {age} anni | {diagnosis} (Stadio {stage})
- Classificazione Machine Learning Random Forest (esclusivamente per Rischio Sarcopenia/Malnutrizione da BIA): {risk_label} (Classe {risk_class}, Confidenza: {confidence:.1f}%, Aderenza sensore: {adherence:.0f}%)
- Motivazioni XAI attive: {alerts_str}
- Bioimpedenza 50 kHz: Angolo di Fase PhA = {pha:.2f}° (Delta 7gg: {delta_pha:+.2f}°), Resistenza R = {r_50:.1f} Ω, Reattanza Xc = {xc_50:.1f} Ω, Modulo |Z| = {z_mod:.1f} Ω
- Stato Idrico e Ponderale: Rapporto ECW/TBW = {ecw_tbw:.3f} (Soglia edema > 0.420), Peso = {weight:.1f} kg (Delta 7gg: {delta_w:+.2f} kg)
- Fitting Cole-Cole (5-250 kHz): R0 (ECW) = {r0:.1f} Ω, R_inf (TBW) = {r_inf:.1f} Ω, fc = {fc:.1f} kHz, alpha = {alpha:.3f}
- Parametri Vitali: Passi = {steps} passi/giorno, Frequenza Cardiaca = {hr} bpm.

ISTRUZIONI SUL REGISTRO COMUNICATIVO (DOPPIO REGISTRO AUTOMATICO):
1. SE QUESITO CLINICO/TECNICO (medico/nutrizionista su sintesi stato, terapia, nutrizione, fluidi, PhA, Cole-Cole):
   Adotta un registro medico-oncologico rigoroso. Cita i valori numerici esatti. Se PhA < 5.0° raccomanda supporto nutrizionale orale (ONS) ad alto contenuto proteico, EPA/Omega-3 (2g/die), leucina e valutazione di dose-adaptation; se ECW/TBW > 0.420 segnala ritenzione idrica extracellulare/terzo spazio e controllo albuminemia.
2. SE QUESITO EMOTIVO, QUOTIDIANO O SALUTO (paziente/caregiver: paura, sconforto, stanchezza, alimentazione pratica, come spiegare al paziente):
   Adotta un tono empatico, caloroso, chiaro e rassicurante (Data-Grounded Empathy). Ancora il supporto ai dati reali e ricorda che il telemonitoraggio continuo garantisce la supervisione costante dell'équipe medica.
3. SE LA DOMANDA TOCCA PIU' TEMATICHE (es. nausea/alimentazione + attività motoria/passi):
   Devi fornire una risposta strutturata in sezioni distinte, affrontando SEMPRE sia la gestione pratica dei pasti/sintomi sia il consiglio calibrato sull'attività motoria basato sui passi ({steps}) e sull'Angolo di Fase ({pha:.2f}°).
Usa elenchi puntati chiari e mantieni la risposta concisa."""

    payload = {
        "model": OLLAMA_DEFAULT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ],
        "stream": False,
            "options": {
         "temperature": 0.25,
            "top_p": 0.9,
            "num_predict": 800,  # <-- ALZA QUESTO VALORE (prima era 320)
        
        },
    }

    try:
        # Aumentiamo il timeout a 45 secondi per il caricamento a freddo
        # e cambiamo localhost in 127.0.0.1 (a volte su Windows risolve i conflitti di rete)
        OLLAMA_API_URL = "http://127.0.0.1:11434/api/chat"
        
        resp = requests.post(OLLAMA_API_URL, json=payload, timeout=45)
        if resp.status_code == 200:
            llm_text = resp.json().get("message", {}).get("content", "").strip()
            if llm_text:
                return f"*(🧠 Motore SLM Locale Ollama `{OLLAMA_DEFAULT_MODEL}` - Quantizzazione 4-bit)*\n\n{llm_text}"
        else:
            print(f"Errore da Ollama: {resp.status_code} - {resp.text}")
    except Exception as e:
        print(f"Connessione a Ollama fallita: {e}")
        pass  # Passa in modo invisibile al fallback

    # 3. FALLBACK DETERMINISTICO (SE OLLAMA E' SPENTO O NON INSTALLATO)
    q = user_query.lower().strip()

    if any(w in q for w in ["paura", "ansia", "scoraggiat", "triste", "farò", "preoccupat", "morir", "aiut", "solo", "spavent"]):
        if risk_class == 0:
            return f"💚 **Spazio di Ascolto e Supporto Basato sui Dati ({patient_id}):**\n\nÈ del tutto naturale provare momenti di timore durante il percorso oncologico, ma i tuoi parametri oggettivi di oggi offrono una **solida rassicurazione**: il tuo Angolo di Fase è pari a **{pha:.2f}°** (ampiamente sopra la soglia di sicurezza) e il bilancio idrico è in perfetto equilibrio (**ECW/TBW = {ecw_tbw:.3f}**).\n\nQuesti numeri dimostrano che le tue membrane cellulari sono integre e che il tuo organismo sta reagendo con grande forza alle terapie. Non sei mai solo: siamo al tuo fianco ogni giorno."
        return f"💛 **Una prospettiva basata sui tuoi dati ({patient_id}):**\n\nAnche se i sensori evidenziano una fase delicata (**{risk_label}**, con Angolo di Fase a **{pha:.2f}°**), ricorda che questa tecnologia di telemonitoraggio è qui proprio per **non farti sentire mai solo**: ogni singola variazione viene seguita giorno per giorno per darti il massimo supporto medico e calibrare tempestivamente la nutrizione.\n\nConfrontati apertamente con il tuo oncologo o con l'équipe di reparto ogni volta che senti il peso dell'ansia."

    if any(w in q for w in ["spieg", "comunicar", "famili", "parole semplici", "caregiver"]):
        return f"🗣️ **Suggerimento di Comunicazione Empatica per il Paziente ({patient_id}):**\n\n*«Dai controlli del sensore di questa settimana vediamo che le cellule muscolari hanno bisogno di un po' di energia extra (il valore di riserva cellulare è a {pha:.2f}°) e che il corpo sta trattenendo un po' di liquidi ({ecw_tbw:.3f}). Proprio grazie al fatto che ti seguiamo da casa in tempo reale, possiamo modificare subito l'alimentazione con degli integratori mirati per ridarti forza senza aspettare la prossima visita in ospedale.»*"

    if any(w in q for w in ["mangi", "aliment", "cibo", "nausea", "appetito", "dieta", "ricett", "gusto"]):
        return f"🍲 **Consigli Alimentari Pratici a Domicilio ({patient_id} - PhA {pha:.2f}°):**\n\n1. **Frazionamento:** Consuma 5-6 piccoli spuntini energetici durante la giornata anziché 2 pasti abbondanti.\n2. **Arricchimento Proteico-Calorico:** Aggiungi parmigiano stagionato, olio EVO a crudo, uova o crema di mandorle alle pietanze per aumentare le calorie senza appesantire lo stomaco.\n3. **Gestione Nausea:** Preferisci cibi asciutti a temperatura ambiente o freschi, assumi i liquidi lontano dai pasti."

    if any(w in q for w in ["stanc", "fatig", "sonno", "forza", "debol", "passi", "cammin", "attiv"]):
        return f"⚡ **Gestione della Fatigue e Attività Motoria ({patient_id}):**\n\nIl conteggio attuale registra **{steps} passi/giorno** con un Angolo di Fase di **{pha:.2f}°** e variazione ponderale di **{delta_w:+.2f} kg** negli ultimi 7 giorni.\n- **Indicazione:** {'In presenza di calo della massa cellulare, evita sforzi intensi e privilegia brevi passeggiate leggere di 10-15 minuti abbinate a riposo programmato.' if pha < 5.0 else 'La buona tenuta cellulare consente di mantenere una camminata aerobica leggera quotidiana, fondamentale per contrastare la fatigue oncologica e preservare il tono muscolare.'}"

    if any(w in q for w in ["terap", "nutriz", "protei", "integra", "ons", "epa", "cachess", "sarcopen", "piano"]):
        if risk_class == 2 or pha < 5.0:
            return f"🩺 **Protocollo Nutrizionale e Terapeutico Oncologico ({patient_id} - STATO CRITICO):**\n\n- **Quadro Bioelettrico:** Angolo di Fase severamente ridotto (**{pha:.2f}°**, trend 7gg **{delta_pha:+.2f}°**) associato a calo ponderale (**{delta_w:+.2f} kg**), suggestivo di catabolismo cellulare.\n- **Intervento Nutrizionale:** Avviare immediatamente Supplementazione Nutrizionale Orale (**ONS**) ipercalorica-iperproteica arricchita con **EPA/Omega-3 (2.0-2.2 g/die)** e **L-Leucina** (target proteico **1.5 g/kg/die**).\n- **Valutazione Oncologica:** Considerare dose-adaptation chemioterapica per ridurre il rischio di tossicità (DLT)."
        return f"🩺 **Indicazioni Nutrizionali Preventive ({patient_id} - {risk_label}):**\n\n- **Quadro Bioelettrico:** PhA pari a **{pha:.2f}°** (trend 7gg: **{delta_pha:+.2f}°**), peso **{weight:.1f} kg** (**{delta_w:+.2f} kg**).\n- **Target Nutrizionale:** Mantenere apporto proteico preventivo di **1.2-1.5 g/kg/die** e monitoraggio longitudinale."

    if any(w in q for w in ["edem", "fluid", "idric", "ecw", "tbw", "ritenz", "gonfi", "ascit"]):
        return f"💧 **Analisi del Bilancio Idrico e Compartimenti Fluidi ({patient_id}):**\n\n- **Rapporto ECW/TBW:** **{ecw_tbw:.3f}** (Cut-off clinico allerta edema: **0.420**).\n- **Resistenze Asintotiche Cole-Cole:** **R0 (ECW) = {r0:.1f} Ω** | **R_inf (TBW) = {r_inf:.1f} Ω**.\n- **Interpretazione:** {'Si rileva espansione patologica del compartimento extracellulare (ECW/TBW > 0.418). Quadro compatibile con shift idrico nel terzo spazio o ipoalbuminemia. Si raccomanda controllo sierico.' if ecw_tbw >= 0.418 else 'Equilibrio idrico intra/extracellulare conservato, in assenza di segni bioelettrici di ritenzione sub-clinica.'}"

    if any(w in q for w in ["cole", "spettr", "nyquist", "pha", "angolo", "impedenz", "reattanz", "parametr"]):
        return f"📈 **Analisi Biofisica Spettrale di Cole-Cole e BIVA ({patient_id}):**\n\n- **Vettore BIA a 50 kHz:** **R = {r_50:.1f} Ω**, **Xc = {xc_50:.1f} Ω**, **|Z| = {z_mod:.1f} Ω**, **PhA = {pha:.2f}°**.\n- **Parametri Fitting Non Lineare (5-250 kHz):** **R0 = {r0:.1f} Ω**, **R_inf = {r_inf:.1f} Ω**, Frequenza caratteristica **fc = {fc:.1f} kHz**, Esponente di dispersione **α = {alpha:.3f}**.\n- **Significato:** La reattanza Xc e il valore di α riflettono la capacità dielettrica e l'omogeneità delle membrane cellulari."

    # Ritorno di default assoluto se nessuna parola chiave corrisponde

# 2. Traduzione Empatica per il Paziente / Caregiver
    if any(
        w in q for w in ["spieg", "comunicar", "famili", "parole semplici", "caregiver"]
    ):
        return (
            f"🗣️ **Suggerimento di Comunicazione Empatica per il Paziente ({patient_id}):**\n\n"
            f"*«Dai controlli del sensore di questa settimana vediamo che le cellule muscolari hanno bisogno di un po' di energia extra (il valore di riserva cellulare è a {pha:.2f}°) "
            f"e che il corpo sta trattenendo un po' di liquidi ({ecw_tbw:.3f}). Proprio grazie al fatto che ti seguiamo da casa in tempo reale, possiamo modificare subito l'alimentazione con degli integratori mirati per ridarti forza senza aspettare la prossima visita in ospedale.»*"
        )


# =====================================================================
# --- INIZIALIZZAZIONE STATO SESSIONE PER LA CHAT ---
# =====================================================================
if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}
if "fullscreen_chat" not in st.session_state:
    st.session_state.fullscreen_chat = False


# =====================================================================
# --- BARRA LATERALE DI CONTROLLO (SIDEBAR) ---
# =====================================================================
st.sidebar.title("🏥 ONCO-BIA Monitor")
st.sidebar.caption("Clinical Decision Support System (HealthCare 5.0)")

dataset_init = load_patient_dataset(DEFAULT_DATA_PATH)
patients_list = dataset_init.get("patients", [dataset_init]) if "patients" in dataset_init else [dataset_init]
patient_ids = [p["patient_metadata"]["patient_id"] for p in patients_list]

if "current_patient" not in st.session_state:
    st.session_state.current_patient = patient_ids[0]

# --- 1. BOX MINI-CHAT CO-PILOT (SUBITO SOTTO IL TITOLO ONCO-BIA MONITOR) ---
with st.sidebar.container(border=True):
    st.markdown("##### 🤖 Co-Pilot Clinico AI")
    
    fullscreen_mode = st.toggle(
        "🖥️ Espandi Chat a Schermo Intero",
        value=st.session_state.fullscreen_chat,
        help="Attiva per aprire la console conversazionale clinica a tutto schermo nell'area principale."
    )
    if fullscreen_mode != st.session_state.fullscreen_chat:
        st.session_state.fullscreen_chat = fullscreen_mode
        st.rerun()

    active_pid_for_chat = st.session_state.current_patient
    if active_pid_for_chat not in st.session_state.chat_histories:
        st.session_state.chat_histories[active_pid_for_chat] = [
            {
                "role": "assistant",
                "content": f"Salve Dottore. Sono l'assistente per il paziente **{active_pid_for_chat}**. Chiedimi pure su **terapie, nutrizione, PhA o fluidi**."
            }
        ]

    mini_chat_box = st.container(height=190)
    with mini_chat_box:
        for msg in st.session_state.chat_histories[active_pid_for_chat][-4:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    with st.form(key="mini_chat_form", clear_on_submit=True, border=False):
        user_mini_q = st.text_input(
            "Domanda rapida al Co-Pilot:",
            placeholder="Es. Quale terapia nutrizionale?",
            label_visibility="collapsed"
        )
        submit_mini = st.form_submit_button("Invia Domanda 💬", use_container_width=True)
        if submit_mini and user_mini_q.strip():
            meta_c, df_c, cole_c = run_pipeline(patient_id=active_pid_for_chat, filepath=DEFAULT_DATA_PATH)
            risk_c = evaluate_patient_risk(df_c, meta_c, critical_pha_threshold=5.0)
            reply = generate_clinical_assistant_response(user_mini_q, active_pid_for_chat, meta_c, df_c, risk_c, cole_c)
            
            st.session_state.chat_histories[active_pid_for_chat].append({"role": "user", "content": user_mini_q})
            st.session_state.chat_histories[active_pid_for_chat].append({"role": "assistant", "content": reply})
            st.rerun()

st.sidebar.markdown("---")

# --- 2. SELETTORI DATI E PAZIENTE NELLA SIDEBAR ---
data_source = st.sidebar.radio(
    "Sorgente Flusso Dati:",
    ["Dataset Locale (data/)", "Carica Payload JSON Esterno"]
)

active_filepath = DEFAULT_DATA_PATH
if data_source == "Carica Payload JSON Esterno":
    uploaded_file = st.sidebar.file_uploader("Carica file JSON paziente", type=["json"])
    if uploaded_file is not None:
        os.makedirs("data", exist_ok=True)
        temp_path = "data/uploaded_patient.json"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        active_filepath = temp_path

selected_patient_id = st.sidebar.selectbox("👨‍⚕️ Seleziona Paziente:", patient_ids)
if selected_patient_id != st.session_state.current_patient:
    st.session_state.current_patient = selected_patient_id
    st.rerun()

window_choice = st.sidebar.selectbox(
    "📅 Finestra Temporale:",
    ["Ultimi 30 giorni (Completo)", "Ultimi 14 giorni", "Ultimi 7 giorni"]
)

critical_threshold = st.sidebar.slider(
    "⚙️ Soglia Critica PhA (°):",
    min_value=4.0,
    max_value=6.0,
    value=5.0,
    step=0.1,
    help="Valore soglia prognostico dell'Angolo di Fase in oncologia (default: 5.0°)."
)

metadata_preview, df_preview, cole_preview = run_pipeline(patient_id=selected_patient_id, filepath=active_filepath)
st.sidebar.markdown("---")
st.sidebar.subheader("📋 Anagrafica Sintetica")
st.sidebar.markdown(
    f"""
    - **ID Paziente:** `{metadata_preview.get('patient_id')}`
    - **Diagnosi:** {metadata_preview.get('diagnosis', 'N/D')}
    - **Stadio Clinico:** {metadata_preview.get('clinical_stage', 'N/D')}
    - **Età / Sesso:** {metadata_preview.get('age')} anni ({metadata_preview.get('sex')})
    - **Altezza:** {metadata_preview.get('height_cm')} cm
    - **Peso Baseline:** {metadata_preview.get('baseline_weight_kg')} kg
    """
)


# =====================================================================
# --- VISTA 1: MODALITÀ CHAT CLINICA A SCHERMO INTERO ---
# =====================================================================
def render_fullscreen_chat_view(patient_id, filepath, thresh):
    metadata, df_full, cole_data = run_pipeline(patient_id=patient_id, filepath=filepath)
    risk_result = evaluate_patient_risk(df_full, metadata, critical_pha_threshold=thresh)
    kpis = risk_result["kpis"]

    col_title, col_btn = st.columns([4, 1])
    with col_title:
        st.title(f"🤖 Co-Pilot Clinico Oncologico — Paziente `{patient_id}`")
        st.caption(
            f"**Diagnosi:** {metadata.get('diagnosis')} (Stadio {metadata.get('clinical_stage')}) | "
            f"**PhA Attuale:** `{kpis['current_pha']:.2f}°` | **ECW/TBW:** `{kpis['current_ecw_tbw']:.3f}` | "
            f"**Peso:** `{kpis['current_weight']:.1f} kg`"
        )
    with col_btn:
        if st.button("🔙 Torna ai Grafici", use_container_width=True, type="primary"):
            st.session_state.fullscreen_chat = False
            st.rerun()

    st.markdown("---")

    st.markdown("**💡 Domande Cliniche Rapide (Clicca per chiedere):**")
    q_col1, q_col2, q_col3, q_col4 = st.columns(4)
    quick_prompt = None
    with q_col1:
        if st.button("📋 Sintesi Stato Paziente", use_container_width=True):
            quick_prompt = "Forniscimi una sintesi completa dello stato clinico del paziente."
    with q_col2:
        if st.button("💊 Terapia e Nutrizione", use_container_width=True):
            quick_prompt = "Quali soluzioni terapeutiche e di supporto nutrizionale consigli per questo paziente?"
    with q_col3:
        if st.button("💧 Rischio Edema / Fluidi", use_container_width=True):
            quick_prompt = "Come valuti il bilancio idrico, il rapporto ECW/TBW e il rischio di ritenzione?"
    with q_col4:
        if st.button("🔬 Analisi PhA & Cole-Cole", use_container_width=True):
            quick_prompt = "Analizza nel dettaglio l'Angolo di Fase e i parametri dello spettro di Cole-Cole."

    chat_container = st.container(height=430, border=True)
    with chat_container:
        for msg in st.session_state.chat_histories[patient_id]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_full_q = st.chat_input("Scrivi qui una domanda clinica sul paziente, dubbi diagnostici o indicazioni terapeutiche...")
    
    active_query = quick_prompt if quick_prompt else user_full_q
    if active_query:
        reply = generate_clinical_assistant_response(
            active_query,
            patient_id,
            metadata,
            df_full,
            risk_result,
            cole_data
        )
        st.session_state.chat_histories[patient_id].append({"role": "user", "content": active_query})
        st.session_state.chat_histories[patient_id].append({"role": "assistant", "content": reply})
        st.rerun()

    if st.button("🗑️ Svuota Cronologia Conversazione"):
        st.session_state.chat_histories[patient_id] = [
            {
                "role": "assistant",
                "content": f"Cronologia azzerata. Sono pronto per nuove domande cliniche sul paziente **{patient_id}**."
            }
        ]
        st.rerun()


# =====================================================================
# --- VISTA 2: DASHBOARD CLINICA PRINCIPALE (SENZA FRAGMENT AUTOMATICO) ---
# =====================================================================
def render_main_dashboard(patient_id, filepath, window, thresh):
    metadata, df_full, cole_data = run_pipeline(patient_id=patient_id, filepath=filepath)

    if window == "Ultimi 14 giorni":
        df = df_full.tail(14).reset_index(drop=True)
    elif window == "Ultimi 7 giorni":
        df = df_full.tail(7).reset_index(drop=True)
    else:
        df = df_full.copy()

    risk_result = evaluate_patient_risk(df, metadata, critical_pha_threshold=thresh)
    kpis = risk_result["kpis"]

    st.title("📊 Sistema di Supporto Decisionale e Telemonitoraggio BIA Oncologico")
    st.markdown(
        "Piattaforma prototipale per l'analisi longitudinale della composizione corporea, "
        "la pre-elaborazione *AI-Ready* dei flussi IoT e la mitigazione dell'*Alert Fatigue*."
    )

    if risk_result["risk_class_id"] == 2:
        st.error(
            f"{risk_result['banner_text']}  \n"
            f"**Confidenza Modello ML (Random Forest):** {risk_result['confidence_score']}% | "
            f"**Aderenza Sensore Domiciliare:** {risk_result['adherence_pct']}%"
        )
    elif risk_result["risk_class_id"] == 1:
        st.warning(
            f"{risk_result['banner_text']}  \n"
            f"**Confidenza Modello ML (Random Forest):** {risk_result['confidence_score']}% | "
            f"**Aderenza Sensore Domiciliare:** {risk_result['adherence_pct']}%"
        )
    else:
        st.success(
            f"{risk_result['banner_text']}  \n"
            f"**Confidenza Modello ML (Random Forest):** {risk_result['confidence_score']}% | "
            f"**Aderenza Sensore Domiciliare:** {risk_result['adherence_pct']}%"
        )

    with st.expander("🔍 Dettaglio Motivazioni Cliniche e Logica di Alerting (Prevenzione Alert Fatigue)", expanded=True):
        for alert_msg in risk_result["active_alerts"]:
            st.markdown(f"- {alert_msg}")

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Angolo di Fase (PhA @ 50kHz)",
            value=f"{kpis['current_pha']:.2f} °",
            delta=f"{kpis['pha_delta_7d']:+.2f}° (vs 7gg)",
            delta_color="normal"
        )

    with col2:
        st.metric(
            label="Rapporto Fluidi ECW / TBW",
            value=f"{kpis['current_ecw_tbw']:.3f}",
            delta=f"{kpis['ecw_tbw_delta']:+.3f} (Soglia edema: 0.42)",
            delta_color="inverse"
        )

    with col3:
        st.metric(
            label="Peso Corporeo Attuale",
            value=f"{kpis['current_weight']:.1f} kg",
            delta=f"{kpis['weight_delta_7d']:+.1f} kg (vs 7gg)",
            delta_color="normal"
        )

    with col4:
        st.metric(
            label="Modulo Impedenza |Z|",
            value=f"{kpis['current_z']:.1f} Ω",
            delta=f"{kpis['current_steps']} passi/die",
            delta_color="off"
        )

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs([
        "📈 Trend Longitudinali & AI-Readiness",
        "🔬 Spettro Impedenza (Cole-Cole & BIVA)",
        "📋 Ispezione Dati, Preprocessing & Export"
    ])

    # === TAB 1: TREND LONGITUDINALI ===
    with tab1:
        st.subheader("Evoluzione Temporale dell'Angolo di Fase (PhA) e Soglia Prognostica")
        
        fig_pha = go.Figure()
        
        fig_pha.add_trace(go.Scatter(
            x=df["timestamp"],
            y=df["phase_angle_deg"],
            mode="lines+markers",
            name="PhA Giornaliero (°)",
            line=dict(color="#1f77b4", width=2.5),
            marker=dict(size=7)
        ))
        
        fig_pha.add_trace(go.Scatter(
            x=df["timestamp"],
            y=df["pha_rolling_7d"],
            mode="lines",
            name="Media Mobile 7gg (Trend)",
            line=dict(color="#ff7f0e", width=2, dash="dot")
        ))
        
        imputed_pts = df[df["data_quality_flag"] == "Imputato (Gap Breve)"]
        if not imputed_pts.empty:
            fig_pha.add_trace(go.Scatter(
                x=imputed_pts["timestamp"],
                y=imputed_pts["phase_angle_deg"],
                mode="markers",
                name="Dato Imputato (Gap <= 2gg)",
                marker=dict(color="#f1c40f", size=11, symbol="diamond", line=dict(width=1.5, color="black"))
            ))

        fig_pha.add_hline(
            y=thresh,
            line_dash="dash",
            line_color="#d62728",
            annotation_text=f"Soglia Critica Clinica ({thresh:.1f}°)",
            annotation_position="top right"
        )
        
        fig_pha.update_layout(
            xaxis_title="Data Rilevazione",
            yaxis_title="Angolo di Fase PhA (°)",
            hovermode="x unified",
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_pha, use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### Componenti Bioelettriche Grezze ($R$ e $X_c$ a 50 kHz)")
            fig_rxc = go.Figure()
            fig_rxc.add_trace(go.Scatter(
                x=df["timestamp"], y=df["resistance_ohm"],
                mode="lines+markers", name="Resistenza R (Ω)", line=dict(color="#2ca02c")
            ))
            fig_rxc.add_trace(go.Scatter(
                x=df["timestamp"], y=df["reactance_ohm"],
                mode="lines+markers", name="Reattanza Xc (Ω)", yaxis="y2", line=dict(color="#9467bd")
            ))
            fig_rxc.update_layout(
                xaxis_title="Data",
                yaxis=dict(title="Resistenza R (Ω)"),
                yaxis2=dict(title="Reattanza Xc (Ω)", overlaying="y", side="right"),
                hovermode="x unified",
                height=350,
                legend=dict(orientation="h", y=1.15)
            )
            st.plotly_chart(fig_rxc, use_container_width=True)

        with c_right:
            st.markdown("##### Andamento Rapporto ECW/TBW e Soglia Ritenzione")
            fig_ecw = go.Figure()
            fig_ecw.add_trace(go.Scatter(
                x=df["timestamp"], y=df["ecw_tbw_ratio"],
                mode="lines+markers", name="Rapporto ECW/TBW", line=dict(color="#e377c2")
            ))
            fig_ecw.add_hline(
                y=0.42, line_dash="dot", line_color="red",
                annotation_text="Soglia Ritenzione Idrica (0.42)"
            )
            fig_ecw.update_layout(
                xaxis_title="Data",
                yaxis_title="Rapporto ECW / TBW",
                hovermode="x unified",
                height=350,
                legend=dict(orientation="h", y=1.15)
            )
            st.plotly_chart(fig_ecw, use_container_width=True)

    # === TAB 2: SPETTRO COLE-COLE & FEATURE IMPORTANCE ===
    with tab2:
        col_cole, col_ml = st.columns([3, 2])
        
        with col_cole:
            st.subheader("Diagramma di Nyquist / Fitting Circuito di Cole-Cole")
            if cole_data:
                fig_cole = go.Figure()
                fig_cole.add_trace(go.Scatter(
                    x=cole_data["r_curve"],
                    y=cole_data["xc_curve"],
                    mode="lines",
                    name="Curva Fitting Cole-Cole",
                    line=dict(color="#1f77b4", width=2.5, dash="dash")
                ))
                fig_cole.add_trace(go.Scatter(
                    x=cole_data["r_exp"],
                    y=cole_data["xc_exp"],
                    mode="markers+text",
                    name="Spettro Misurato (kHz)",
                    text=[f"{f} kHz" for f in cole_data["freq_exp"]],
                    textposition="top center",
                    marker=dict(color="#d62728", size=10)
                ))
                fig_cole.update_layout(
                    xaxis_title="Resistenza R (Ω)",
                    yaxis_title="Reattanza -Xc (Ω)",
                    height=420,
                    legend=dict(orientation="h", y=1.12)
                )
                st.plotly_chart(fig_cole, use_container_width=True)
                
                st.info(
                    f"**Parametri Estratti dal Modello di Cole-Cole:**  \n"
                    f"- Resistenza a frequenza zero ($R_0$ - Fluidi Extracellulari): **{cole_data['r0_ohm']} Ω**  \n"
                    f"- Resistenza a frequenza infinita ($R_\\infty$ - Acqua Totale): **{cole_data['r_inf_ohm']} Ω**  \n"
                    f"- Frequenza caratteristica di picco ($f_c$): **{cole_data['fc_khz']} kHz** (Coeff. $\\alpha = {cole_data['alpha']}$)"
                )
            else:
                st.warning("Dati multifrequenza non disponibili per questa misurazione.")

        with col_ml:
            st.subheader("Importanza delle Feature (Random Forest)")
            fi_df = pd.DataFrame({
                "Feature": list(risk_result["feature_importance"].keys()),
                "Importanza (%)": list(risk_result["feature_importance"].values())
            }).sort_values("Importanza (%)", ascending=True)
            
            fig_fi = px.bar(
                fi_df,
                x="Importanza (%)",
                y="Feature",
                orientation="h",
                text="Importanza (%)",
                color="Importanza (%)",
                color_continuous_scale="Blues"
            )
            fig_fi.update_layout(height=420, showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)

    # === TAB 3: ISPEZIONE DATI, AUDIT PREPROCESSING & EXPORT ===
    with tab3:
        st.subheader("Log Qualità Dati (AI-Readiness) e Tabella Serie Storica")
        
        flag_counts = df["data_quality_flag"].value_counts().reset_index()
        flag_counts.columns = ["Stato Qualità Record", "Numero Rilevazioni"]
        st.dataframe(flag_counts, use_container_width=False, hide_index=True)

        display_cols = [
            "timestamp", "data_quality_flag", "weight_kg",
            "resistance_ohm", "reactance_ohm", "impedance_z_ohm",
            "phase_angle_deg", "pha_rolling_7d", "ecw_tbw_ratio",
            "heart_rate_bpm", "spo2_pct", "daily_steps"
        ]
        st.dataframe(df[display_cols], use_container_width=True)

        csv_export = df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Scarica Report Dati Elaborati (CSV)",
            data=csv_export,
            file_name=f"report_bia_{patient_id}.csv",
            mime="text/csv"
        )


# =====================================================================
# --- ROUTING PRINCIPALE DELLA VISTA ---
# =====================================================================
if st.session_state.fullscreen_chat:
    render_fullscreen_chat_view(selected_patient_id, active_filepath, critical_threshold)
else:
    render_main_dashboard(selected_patient_id, active_filepath, window_choice, critical_threshold)# IOT_SYNC: 2026-10-22T17:49:35Z
# IOT_SYNC: 2026-10-30T12:22:49Z
