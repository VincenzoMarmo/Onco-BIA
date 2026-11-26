"""
Modulo: wearable_sensor_node.py
Descrizione: Simulatore di Dispositivo IoT Periferico (Wearable BIA Patch)
Implementa la fase di SENSE e TRANSMIT del paradigma HealthCare 5.0.
Invia payload JSON strutturati via HTTP POST verso il Gateway IoT centrale.
"""

import time
from datetime import datetime
import random
import requests

GATEWAY_URL = "http://localhost:8000/api/v1/telemetry"

# Variabile globale di stato per mantenere una coerenza temporale nel sensore
_last_weight = 70.0
_last_resistance = 540.0
_last_reactance = 42.0

def generate_sensor_payload(patient_id: str) -> dict:
    """Genera una rilevazione biometrica simulata con deriva graduale (senza sbalzi repentini)."""
    global _last_weight, _last_resistance, _last_reactance
    
    # Variazioni microscopiche e realistiche tra un invio e l'altro (es. ogni 5 secondi)
    _last_weight = round(max(50.0, min(120.0, _last_weight + random.uniform(-0.02, 0.02))), 1)
    _last_resistance = round(max(300.0, min(800.0, _last_resistance + random.uniform(-0.5, 0.5))), 1)
    _last_reactance = round(max(20.0, min(90.0, _last_reactance + random.uniform(-0.1, 0.1))), 1)
    
    payload = {
        "patient_metadata": {
            "patient_id": patient_id,
            "device_node_id": "BIA-PATCH-BLE-09",
            "battery_pct": random.randint(85, 99)
        },
        "telemetry_stream": {
            "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "device_status": "OK",
            "weight_kg": _last_weight,
            "vitals": {
                "heart_rate_bpm": random.randint(75, 82),
                "spo2_pct": round(random.uniform(97.0, 99.0), 1),
                "skin_temp_c": round(random.uniform(36.4, 36.7), 1),
                "daily_steps": random.randint(2000, 3000)
            },
            "bia_single_freq_50khz": {
                "resistance_ohm": _last_resistance,
                "reactance_ohm": _last_reactance
            },
            "bia_multifreq_spectrum": {
                "frequencies_khz": [5.0, 10.0, 50.0, 100.0, 250.0],
                "resistance_array": [round(_last_resistance*1.15, 1), round(_last_resistance*1.08, 1), _last_resistance, round(_last_resistance*0.93, 1), round(_last_resistance*0.88, 1)],
                "reactance_array": [round(_last_reactance*0.48, 1), round(_last_reactance*0.73, 1), _last_reactance, round(_last_reactance*0.86, 1), round(_last_reactance*0.61, 1)]
            }
        }
    }
    return payload

def run_wearable_simulation(patient_id: str = "ONCO-BA-042", interval_seconds: int = 5):
    """Avvia il loop di trasmissione continua dei dati IoT."""
    print(f"📡 Avvio Sensore Wearable IoT per il paziente {patient_id}...")
    print(f"🔗 Trasmissione attiva verso il Gateway: {GATEWAY_URL}\n")
    
    try:
        while True:
            payload = generate_sensor_payload(patient_id)
            try:
                response = requests.post(GATEWAY_URL, json=payload, timeout=3)
                if response.status_code == 200:
                    print(f"[{payload['telemetry_stream']['timestamp']}] Trasmissione IoT OK - R (Ω): {payload['telemetry_stream']['bia_single_freq_50khz']['resistance_ohm']} | Xc (Ω): {payload['telemetry_stream']['bia_single_freq_50khz']['reactance_ohm']}")
                else:
                    print(f"⚠️ Errore Gateway: Risposta {response.status_code}")
            except requests.exceptions.ConnectionError:
                print("❌ Connessione fallita: Il Gateway IoT (iot_gateway.py) non è attivo su localhost:8000.")
            
            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        print("\n🛑 Simulazione sensore interrotta dall'utente.")

if __name__ == "__main__":
    run_wearable_simulation()