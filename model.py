"""
Modulo: model.py
Descrizione: Motore di Supporto alle Decisioni Cliniche (CDSS) basato su Machine Learning
(Random Forest Classifier di Scikit-Learn) integrato con regole cliniche oncologiche
per la valutazione del rischio di cachessia e la prevenzione dell'Alert Fatigue.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


class OncologyRiskModel:
    """
    Classificatore ibrido (Random Forest + Regole Cliniche NCCN/ESPEN)
    per stimare la classe di rischio del paziente oncologico.
    Classi:
    - 0: STABILE (Verde)
    - 1: ATTENZIONE CLINICA (Giallo)
    - 2: RISCHIO ELEVATO / CACHESSIA (Rosso)
    """

    def __init__(self, critical_pha_threshold: float = 5.0):
        self.critical_pha_threshold = critical_pha_threshold
        self.scaler = StandardScaler()
        self.clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
        self._is_trained = False
        self._train_reference_cohort()

    def _train_reference_cohort(self) -> None:
        """
        Addestra il modello Random Forest su una coorte sintetica di riferimento
        basata sui parametri di letteratura oncologica (Diniz et al., 2025):
        Features: [phase_angle_deg, pha_delta_7d, ecw_tbw_ratio, weight_delta_7d, daily_steps]
        """
        np.random.seed(42)

        # Coorte 0: Pazienti Stabili (PhA >= 5.4, ECW/TBW ~0.38, peso stabile)
        X_stable = np.column_stack([
            np.random.normal(5.9, 0.35, 150),
            np.random.normal(0.0, 0.12, 150),
            np.random.normal(0.38, 0.015, 150),
            np.random.normal(0.0, 0.25, 150),
            np.random.normal(5200, 600, 150)
        ])
        y_stable = np.zeros(150, dtype=int)

        # Coorte 1: Pazienti in Attenzione / Pre-cachessia
        X_warn = np.column_stack([
            np.random.normal(5.1, 0.25, 150),
            np.random.normal(-0.28, 0.12, 150),
            np.random.normal(0.41, 0.015, 150),
            np.random.normal(-0.7, 0.25, 150),
            np.random.normal(3300, 500, 150)
        ])
        y_warn = np.ones(150, dtype=int)

        # Coorte 2: Pazienti ad Alto Rischio / Cachessia (PhA < 4.8, forte calo, ritenzione idrica)
        X_crit = np.column_stack([
            np.random.normal(4.3, 0.30, 150),
            np.random.normal(-0.55, 0.18, 150),
            np.random.normal(0.44, 0.02, 150),
            np.random.normal(-1.5, 0.35, 150),
            np.random.normal(1800, 400, 150)
        ])
        y_crit = np.full(150, 2, dtype=int)

        X_train = np.vstack([X_stable, X_warn, X_crit])
        y_train = np.concatenate([y_stable, y_warn, y_crit])

        X_scaled = self.scaler.fit_transform(X_train)
        self.clf.fit(X_scaled, y_train)
        self._is_trained = True

    def evaluate(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Valuta lo stato attuale del paziente e restituisce un dizionario strutturato
        con livello di rischio, probabilità ML, KPI sintetici e spiegazioni interpretabili.
        """
        valid_df = df.dropna(subset=["phase_angle_deg"]).copy()
        total_days = len(df)
        valid_days = len(valid_df)
        adherence_pct = round((valid_days / total_days) * 100, 1) if total_days > 0 else 0.0

        if valid_df.empty:
            return {
                "risk_level": "DATI INSUFFICIENTI",
                "color_code": "gray",
                "confidence_score": 0.0,
                "adherence_pct": adherence_pct,
                "active_alerts": ["Nessuna misurazione BIA valida disponibile nel periodo selezionato."]
            }

        latest = valid_df.iloc[-1]
        first = valid_df.iloc[0]

        current_pha = float(latest["phase_angle_deg"])
        pha_delta_7d = float(latest["pha_delta_7d"]) if not np.isnan(latest["pha_delta_7d"]) else 0.0
        current_ecw_tbw = float(latest["ecw_tbw_ratio"])
        current_weight = float(latest["weight_kg"])
        weight_delta_7d = float(latest["weight_delta_7d"]) if not np.isnan(latest["weight_delta_7d"]) else 0.0
        current_steps = float(latest["daily_steps"]) if not np.isnan(latest["daily_steps"]) else 3500.0

        pha_pct_change = round(((current_pha - float(first["phase_angle_deg"])) / float(first["phase_angle_deg"])) * 100, 1)

        # Predizione tramite Random Forest
        features = np.array([[current_pha, pha_delta_7d, current_ecw_tbw, weight_delta_7d, current_steps]])
        features_scaled = self.scaler.transform(features)
        pred_class = int(self.clf.predict(features_scaled)[0])
        proba = self.clf.predict_proba(features_scaled)[0]
        confidence = round(float(np.max(proba)) * 100, 1)

        # Generazione di Alert Contestualizzati (Spiegabilità Clinica contro l'Alert Fatigue)
        alerts: List[str] = []
        if current_pha < self.critical_pha_threshold:
            alerts.append(
                f"Angolo di Fase sotto la soglia critica oncologica ({current_pha:.2f}° < {self.critical_pha_threshold:.1f}°): "
                "indicativo di ridotta integrità cellulare e possibile sarcopenia/cachessia."
            )
            pred_class = max(pred_class, 2)

        if pha_delta_7d <= -0.30:
            alerts.append(
                f"Declino rapido dell'Angolo di Fase negli ultimi 7 giorni ({pha_delta_7d:+.2f}°; {pha_pct_change:+.1f}% nel mese)."
            )
            pred_class = max(pred_class, 1)

        if current_ecw_tbw >= 0.42:
            alerts.append(
                f"Squilibrio idrico rilevato (Rapporto ECW/TBW = {current_ecw_tbw:.3f} >= 0.42): "
                "espansione dei fluidi extracellulari / stato infiammatorio o edema subclinico."
            )

        if weight_delta_7d <= -1.0:
            alerts.append(
                f"Calo ponderale significativo negli ultimi 7 giorni ({weight_delta_7d:+.1f} kg)."
            )

        offline_count = int((df["data_quality_flag"] == "Sensore Offline (Non Imputato)").sum())
        if offline_count > 0:
            alerts.append(
                f"Rilevati {offline_count} giorni di disconnessione prolungata del sensore (non imputati per sicurezza clinica)."
            )

        if not alerts:
            alerts.append("Parametri bioimpedenziometrici e vitali stabili entro i range fisiologici di riferimento.")

        status_map = {
            0: ("STABILE", "green", "🟢 STATO: STABILE — Quadro bioelettrico e nutrizionale in equilibrio."),
            1: ("ATTENZIONE", "orange", "🟡 STATO: ATTENZIONE CLINICA — Rilevate fluttuazioni meritevoli di monitoraggio ravvicinato."),
            2: ("RISCHIO ELEVATO", "red", "🔴 STATO: ATTENZIONE CRITICA / RISCHIO CACHESSIA — Rilevato deterioramento progressivo PhA.")
        }

        level_label, color_code, banner_text = status_map.get(pred_class, status_map[1])

        feature_names = ["Angolo di Fase (PhA)", "Trend PhA (7gg)", "Rapporto ECW/TBW", "Variazione Peso (7gg)", "Attività Fisica (Passi)"]
        importances = np.round(self.clf.feature_importances_ * 100, 1).tolist()

        return {
            "risk_class_id": pred_class,
            "risk_level": level_label,
            "color_code": color_code,
            "banner_text": banner_text,
            "confidence_score": confidence,
            "adherence_pct": adherence_pct,
            "kpis": {
                "current_pha": current_pha,
                "pha_delta_7d": pha_delta_7d,
                "pha_pct_change": pha_pct_change,
                "current_ecw_tbw": current_ecw_tbw,
                "ecw_tbw_delta": round(current_ecw_tbw - float(first["ecw_tbw_ratio"]), 3),
                "current_weight": current_weight,
                "weight_delta_7d": weight_delta_7d,
                "current_z": float(latest["impedance_z_ohm"]),
                "current_steps": int(current_steps)
            },
            "active_alerts": alerts,
            "feature_importance": dict(zip(feature_names, importances))
        }


def evaluate_patient_risk(df: pd.DataFrame, metadata: Dict[str, Any], critical_pha_threshold: float = 5.0) -> Dict[str, Any]:
    """Funzione helper di interfaccia richiamata direttamente da app.py."""
    model = OncologyRiskModel(critical_pha_threshold=critical_pha_threshold)
    return model.evaluate(df, metadata)