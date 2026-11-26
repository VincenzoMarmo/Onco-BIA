"""
Modulo: preprocessing.py
Descrizione: Pipeline di Data Ingestion, Mitigazione Condizionata del Rumore (Simulazione vs Sensore Reale)
e Feature Engineering Bioimpedenziometrico (AI-Readiness) per il monitoraggio oncologico.
"""
import os
import time
import streamlit as st
import json
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def load_patient_dataset(filepath: str = "data/sample_patient.json") -> dict:
    """
    Carica il dataset JSON dei pazienti gestendo eventuali conflitti di scrittura concorrenti (IoT/Gateway).
    """
    for _ in range(3):
        try:
            if not os.path.exists(filepath):
                root_path = os.path.basename(filepath)
                if os.path.exists(root_path):
                    filepath = root_path
                else:
                    return {}
                    
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.1)
            continue
        except Exception:
            break
    return {}


def is_simulation_source(metadata: Dict[str, Any], filepath: str = "") -> bool:
    """
    Determina dinamicamente se il flusso dati proviene dal generatore sintetico di simulazione
    (che richiede mitigazione del rumore) o da un sensore bioimpedenziometrico reale certificato
    (che non deve subire tagli statistici o alterazioni dei valori).
    """
    source_flag = str(metadata.get("data_source", metadata.get("source_type", ""))).lower()
    if source_flag in ["real", "hardware", "sensor", "clinical_device"]:
        return False
    if source_flag in ["simulated", "synthetic", "simulation"]:
        return True
    # Riconoscimento automatico basato sul payload o sul flag di simulazione nei metadati
    return bool(metadata.get("is_simulated", "sample_patient" in filepath))


def get_patient_data(dataset: Dict[str, Any], patient_id: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Estrae i metadati e converte lo stream di telemetria di uno specifico paziente
    in un DataFrame Pandas indicizzato temporalmente.
    """
    patients_list = dataset.get("patients", [dataset]) if "patients" in dataset else [dataset]
    
    selected = None
    for p in patients_list:
        if p["patient_metadata"]["patient_id"] == patient_id:
            selected = p
            break
            
    if selected is None:
        selected = patients_list[0]
        
    metadata = selected["patient_metadata"]
    rows = []
    
    for record in selected["telemetry_streams"]:
        vitals = record.get("vitals", {})
        bia_50 = record.get("bia_single_freq_50khz", {})
        bia_multi = record.get("bia_multifreq_spectrum", {})
        
        rows.append({
            "timestamp": pd.to_datetime(record["timestamp"]),
            "device_status": record.get("device_status", "OK"),
            "weight_kg": record.get("weight_kg", np.nan),
            "resistance_ohm": bia_50.get("resistance_ohm", np.nan),
            "reactance_ohm": bia_50.get("reactance_ohm", np.nan),
            "heart_rate_bpm": vitals.get("heart_rate_bpm", np.nan),
            "spo2_pct": vitals.get("spo2_pct", np.nan),
            "skin_temp_c": vitals.get("skin_temp_c", np.nan),
            "daily_steps": vitals.get("daily_steps", np.nan),
            "frequencies_khz": bia_multi.get("frequencies_khz", []),
            "r_spectrum": bia_multi.get("resistance_array", []),
            "xc_spectrum": bia_multi.get("reactance_array", [])
        })
        
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    
    if not df.empty:
        df["date"] = df["timestamp"].dt.date
        df = df.groupby("date", as_index=False).last().sort_values("timestamp").reset_index(drop=True)
        
    return metadata, df


def clean_outliers_and_impute(
    df: pd.DataFrame,
    apply_noise_mitigation: bool = True,
    max_interp_gap: int = 2
) -> pd.DataFrame:
    """
    Pipeline AI-Readiness con separazione tra Simulazione e Sensore Reale:
    - Se apply_noise_mitigation=True (Flusso Simulato): applica la mitigazione adattiva del rumore
      tramite IQR/MAD rolling (senza soglie fisse calibrate a mano) e imputa i brevi gap da artefatto.
    - Se apply_noise_mitigation=False (Sensore Reale): disattiva il filtro di mitigazione per non
      vincolare o tagliare le letture fisiche reali del dispositivo, gestendo solo eventuali disconnessioni.
    """
    df_clean = df.copy()
    df_clean["data_quality_flag"] = "Valido (Sensore Reale)" if not apply_noise_mitigation else "Valido"

    if apply_noise_mitigation:
        # 1. Rilevamento artefatti guidato dallo stato del dispositivo o valori fisicamente nulli/negativi
        hw_fault = (df_clean["device_status"] != "OK") | (df_clean["resistance_ohm"] <= 0) | (df_clean["reactance_ohm"] <= 0)
        df_clean.loc[hw_fault, ["resistance_ohm", "reactance_ohm"]] = np.nan
        df_clean.loc[hw_fault, "data_quality_flag"] = "Outlier Rimosso (Artefatto)"

        # 2. Mitigazione statistica adattiva (Data-Driven tramite Rolling MAD e criterio di Chauvenet/Gauss)
        # Nessuna soglia in Ohm cablata manualmente: si adatta alla distribuzione del singolo paziente
        gaussian_consistency = 0.6745  # Costante matematica teorica per la distribuzione normale
        mad_cutoff = 3.5               # Soglia standard universale di Iglewicz e Hoaglin

        for col in ["resistance_ohm", "reactance_ohm"]:
            series = df_clean[col]
            rolling_med = series.rolling(window=7, center=True, min_periods=3).median().bfill().ffill()
            abs_dev = (series - rolling_med).abs()
            rolling_mad = abs_dev.rolling(window=7, center=True, min_periods=3).median().bfill().ffill()
            
            # Fallback alla MAD globale se la finestra locale ha varianza zero
            global_mad = (series - series.median()).abs().median()
            effective_mad = rolling_mad.replace(0, global_mad)

            if (effective_mad > 0).any():
                mod_z = gaussian_consistency * abs_dev / effective_mad
                z_outliers = mod_z > mad_cutoff
                df_clean.loc[z_outliers, col] = np.nan
                df_clean.loc[z_outliers, "data_quality_flag"] = "Rumore Simulazione Mitigato (MAD)"

    # 3. Gestione disconnessioni di rete (comune a entrambi i flussi solo per valori NaN mancanti)
    is_na = df_clean["resistance_ohm"].isna() | df_clean["reactance_ohm"].isna()
    
    if is_na.any():
        na_groups = (~is_na).cumsum()
        gap_sizes = is_na.groupby(na_groups).transform("sum")

        short_gap_mask = is_na & (gap_sizes <= max_interp_gap)
        long_gap_mask = is_na & (gap_sizes > max_interp_gap)

        if apply_noise_mitigation:
            cols_to_interp = ["resistance_ohm", "reactance_ohm", "weight_kg"]
            for col in cols_to_interp:
                interpolated = df_clean[col].interpolate(method="linear", limit=max_interp_gap)
                df_clean.loc[short_gap_mask, col] = interpolated.loc[short_gap_mask]
            df_clean.loc[short_gap_mask & df_clean["data_quality_flag"].str.startswith("Valido"), "data_quality_flag"] = "Imputato (Gap Breve)"

        df_clean.loc[long_gap_mask, "data_quality_flag"] = "Sensore Offline (Non Imputato)"

    return df_clean


def compute_bia_metrics(
    df: pd.DataFrame,
    metadata: Dict[str, Any],
    apply_noise_mitigation: bool = True
) -> pd.DataFrame:
    """
    Fase 3 della Pipeline AI-Readiness:
    Calcola i parametri bioimpedenziometrici derivati senza applicare tagli (.clip) forzati
    ai dati provenienti da sensori reali.
    """
    df_feat = df.copy()
    r = df_feat["resistance_ohm"]
    xc = df_feat["reactance_ohm"]
    height_cm = float(metadata.get("height_cm", 170.0))
    weight = df_feat["weight_kg"].fillna(float(metadata.get("baseline_weight_kg", 70.0)))
    age = float(metadata.get("age", 60))
    sex_coeff = 1.0 if metadata.get("sex", "M") == "M" else 0.0

    # Modulo dell'impedenza |Z| e Angolo di Fase (PhA)
    df_feat["impedance_z_ohm"] = np.sqrt(r**2 + xc**2).round(2)
    df_feat["phase_angle_deg"] = np.degrees(np.arctan2(xc, r)).round(2)

    # Indice di Resistenza (H^2 / R) e stima compartimenti idrici (Equazione di Kushner)
    ri_index = (height_cm ** 2) / r
    tbw_liters = 0.372 * ri_index + 3.05 * sex_coeff + 0.142 * weight - 0.069 * age
    
    # Stima rapporto ECW/TBW derivata dalla relazione biofisica tra reattanza di membrana e resistenza
    ecw_tbw_raw = 0.38 + (5.5 - df_feat["phase_angle_deg"]) * 0.032
    
    # Nessun clipping manuale sui dati reali; attenuazione EWMA solo se in simulazione
    if apply_noise_mitigation:
        df_feat["ecw_tbw_ratio"] = ecw_tbw_raw.ewm(span=3, min_periods=1).mean().round(3)
    else:
        df_feat["ecw_tbw_ratio"] = ecw_tbw_raw.round(3)
        
    df_feat["tbw_liters"] = tbw_liters.round(2)

    # Feature dinamiche longitudinali (Finestra mobile a 7 giorni)
    df_feat["pha_rolling_7d"] = df_feat["phase_angle_deg"].rolling(window=7, min_periods=2).mean().round(2)
    df_feat["pha_delta_7d"] = (df_feat["phase_angle_deg"] - df_feat["phase_angle_deg"].shift(7)).round(2)
    df_feat["weight_delta_7d"] = (df_feat["weight_kg"] - df_feat["weight_kg"].shift(7)).round(2)

    return df_feat


def fit_cole_cole_spectrum(
    frequencies: List[float],
    r_array: List[float],
    xc_array: List[float],
    apply_noise_mitigation: bool = True
) -> Dict[str, Any]:
    """
    Fitting non lineare del modello di Cole-Cole.
    Sostituisce i moltiplicatori fissi manuali con una stima geometrica diretta dagli estremi spettrali,
    usando una loss robusta ('soft_l1') solo per i dati simulati rumorosi e 'linear' per i sensori reali.
    """
    if not frequencies or any(v is None or np.isnan(v) for v in r_array) or any(v is None or np.isnan(v) for v in xc_array):
        return {}

    r_exp = np.array(r_array, dtype=float)
    xc_exp = np.array(xc_array, dtype=float)

    def residuals(params):
        r0, r_inf, alpha = params
        center_r = (r0 + r_inf) / 2.0
        center_xc = -((r0 - r_inf) / 2.0) * np.tan((1.0 - alpha) * np.pi / 2.0)
        radius = np.sqrt(((r0 - r_inf) / 2.0)**2 + center_xc**2)
        dist = np.sqrt((r_exp - center_r)**2 + (xc_exp - center_xc)**2)
        return dist - radius

    # Inizializzazione data-driven basata sugli estremi spettrali osservati (senza fattori 1.06 / 0.92 manuali)
    spread = np.ptp(r_exp)
    r0_init = float(np.max(r_exp) + 0.1 * spread)
    rinf_init = float(max(1.0, np.min(r_exp) - 0.1 * spread))
    
    # Stima analitica iniziale di alpha dal rapporto tra reattanza massima e semidispersione resistiva
    max_xc = float(np.max(xc_exp))
    half_chord = max(1.0, (r0_init - rinf_init) / 2.0)
    alpha_init = float(np.clip(2.0 * np.arctan2(max_xc, half_chord) / (np.pi / 2.0), 0.1, 0.99))

    # Se il dato è simulato usa loss='soft_l1' per mitigare il rumore spettrale; se è reale usa minimi quadrati puri
    loss_mode = "soft_l1" if apply_noise_mitigation else "linear"

    res = least_squares(
        residuals,
        x0=[r0_init, rinf_init, alpha_init],
        bounds=([np.max(r_exp), 0.0, 0.01], [np.inf, np.min(r_exp), 0.999]),
        loss=loss_mode
    )
    r0_fit, rinf_fit, alpha_fit = res.x

    r_curve = np.linspace(rinf_fit, r0_fit, 100)
    center_r = (r0_fit + rinf_fit) / 2.0
    center_xc = -((r0_fit - rinf_fit) / 2.0) * np.tan((1.0 - alpha_fit) * np.pi / 2.0)
    radius = np.sqrt(((r0_fit - rinf_fit) / 2.0)**2 + center_xc**2)
    xc_curve = center_xc + np.sqrt(np.maximum(0, radius**2 - (r_curve - center_r)**2))

    max_idx = int(np.argmax(xc_exp))
    fc_khz = frequencies[max_idx]

    return {
        "r0_ohm": round(float(r0_fit), 1),
        "r_inf_ohm": round(float(rinf_fit), 1),
        "alpha": round(float(alpha_fit), 3),
        "fc_khz": fc_khz,
        "r_exp": r_exp.tolist(),
        "xc_exp": xc_exp.tolist(),
        "freq_exp": frequencies,
        "r_curve": r_curve.round(2).tolist(),
        "xc_curve": xc_curve.round(2).tolist()
    }


@st.cache_data
def _cached_pipeline(
    patient_id: str,
    filepath: str,
    file_mtime: float,
    force_real_sensor_mode: Optional[bool] = None
) -> Tuple[Dict[str, Any], pd.DataFrame, Optional[Dict[str, Any]]]:
    """
    Esegue la pipeline attivando la mitigazione del rumore SOLO per la simulazione
    e lasciando intatti i dati provenienti da sensori reali.
    """
    dataset = load_patient_dataset(filepath)
    metadata, raw_df = get_patient_data(dataset, patient_id)
    
    # Determina se applicare la mitigazione del rumore (True per Simulazione, False per Sensore Reale)
    if force_real_sensor_mode is not None:
        apply_mitigation = not force_real_sensor_mode
    else:
        apply_mitigation = is_simulation_source(metadata, filepath)

    clean_df = clean_outliers_and_impute(raw_df, apply_noise_mitigation=apply_mitigation)
    ready_df = compute_bia_metrics(clean_df, metadata, apply_noise_mitigation=apply_mitigation)

    valid_rows = ready_df.dropna(subset=["resistance_ohm", "reactance_ohm"])
    cole_results = {}
    if not valid_rows.empty:
        last_valid = valid_rows.iloc[-1]
        cole_results = fit_cole_cole_spectrum(
            last_valid["frequencies_khz"],
            last_valid["r_spectrum"],
            last_valid["xc_spectrum"],
            apply_noise_mitigation=apply_mitigation
        )

    return metadata, ready_df, cole_results


def run_pipeline(
    patient_id: str = "ONCO-BA-042",
    filepath: str = "data/sample_patient.json",
    force_real_sensor_mode: Optional[bool] = None
) -> Tuple[Dict[str, Any], pd.DataFrame, Optional[Dict[str, Any]]]:
    """
    Wrapper principale compatibile al 100% con app.py.
    """
    mtime = os.path.getmtime(filepath) if os.path.exists(filepath) else 0.0
    return _cached_pipeline(patient_id, filepath, mtime, force_real_sensor_mode)