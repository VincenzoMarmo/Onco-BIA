"""
Modulo: iot_gateway.py
Descrizione: Gateway IoT e Server di Ingestion (REST API con FastAPI)
Implementa il layer di ricezione e validazione dei pacchetti JSON provenienti
dai dispositivi indossabili periferici, aggiornando la persistenza locale.
"""

import os
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(
    title="ONCO-BIA IoT Ingestion Gateway",
    description="Gateway di telemedicina per la ricezione di flussi bioelettrici IoT in tempo reale (HealthCare 5.0)",
    version="1.0.0"
)

DB_FILEPATH = "data/sample_patient.json"

class VitalsModel(BaseModel):
    heart_rate_bpm: int
    spo2_pct: float
    skin_temp_c: float
    daily_steps: int

class BIA50kHzModel(BaseModel):
    resistance_ohm: float
    reactance_ohm: float

class BIAMultiModel(BaseModel):
    frequencies_khz: List[float]
    resistance_array: List[Optional[float]]
    reactance_array: List[Optional[float]]

class TelemetryStreamModel(BaseModel):
    timestamp: str
    device_status: str
    weight_kg: float
    vitals: VitalsModel
    bia_single_freq_50khz: BIA50kHzModel
    bia_multifreq_spectrum: BIAMultiModel

class PatientMetadataModel(BaseModel):
    patient_id: str
    device_node_id: Optional[str] = "UNKNOWN"
    battery_pct: Optional[int] = 100

class IoTTelemetryPayload(BaseModel):
    patient_metadata: PatientMetadataModel
    telemetry_stream: TelemetryStreamModel

@app.post("/api/v1/telemetry")
def receive_iot_telemetry(payload: IoTTelemetryPayload):
    """
    Endpoint REST POST per la ricezione dei flussi IoT.
    Confronta in tempo reale i valori clinici ricevuti con lo stato attuale:
    se non ci sono variazioni, ignora l'aggiornamento evitando rerun inutili.
    """
    data_dict = payload.dict() if hasattr(payload, "dict") else payload.model_dump()
    patient_id = data_dict["patient_metadata"]["patient_id"]
    incoming_stream = data_dict["telemetry_stream"]
    incoming_date = incoming_stream["timestamp"].split("T")[0]

    if not os.path.exists(DB_FILEPATH):
        raise HTTPException(status_code=404, detail="Database locale dei pazienti non trovato.")

    with open(DB_FILEPATH, "r", encoding="utf-8") as f:
        db = json.load(f)

    patient_found = False
    data_changed = False

    # Funzione ausiliaria per estrarre solo i valori clinici (ignorando il timestamp)
    def extract_clinical_values(s: dict) -> dict:
        return {
            "device_status": s.get("device_status"),
            "weight_kg": s.get("weight_kg"),
            "vitals": s.get("vitals"),
            "bia_single_freq_50khz": s.get("bia_single_freq_50khz"),
            "bia_multifreq_spectrum": s.get("bia_multifreq_spectrum")
        }

    for p in db.get("patients", []):
        if p["patient_metadata"]["patient_id"] == patient_id:
            patient_found = True
            updated_today = False
            for stream in p["telemetry_streams"]:
                stream_date = stream["timestamp"].split("T")[0]
                if stream_date == incoming_date:
                    # Confronta i valori clinici attuali con quelli appena arrivati
                    if extract_clinical_values(stream) != extract_clinical_values(incoming_stream):
                        stream.update(incoming_stream)
                        data_changed = True
                    updated_today = True
                    break
            
            if not updated_today:
                p["telemetry_streams"].append(incoming_stream)
                data_changed = True
            break

    if not patient_found:
        raise HTTPException(status_code=404, detail=f"Paziente {patient_id} non registrato nel sistema.")

    # Se i valori clinici sono rimasti identici, non tocca il disco e non fa scattare "File change / Rerun"
    if not data_changed:
        return {
            "status": "NO_CHANGE",
            "message": f"Valori invariati per {patient_id}: nessun rerun necessario.",
            "timestamp": incoming_stream["timestamp"]
        }

    # Scrittura ATOMICA tramite file temporaneo (impedisce JSONDecodeError a riga 73002)
    temp_filepath = DB_FILEPATH + ".tmp"
    with open(temp_filepath, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)
    os.replace(temp_filepath, DB_FILEPATH)

    # Notifica Streamlit SOLO perché i dati clinici sono realmente cambiati
    app_path = "app.py"
    if os.path.exists(app_path):
        with open(app_path, "r", encoding="utf-8") as f_app:
            lines = f_app.readlines()
        if lines and lines[-1].startswith("# IOT_SYNC:"):
            lines.pop()
        lines.append(f"# IOT_SYNC: {incoming_stream['timestamp']}\n")
        with open(app_path, "w", encoding="utf-8") as f_app:
            f_app.writelines(lines)

    return {
        "status": "UPDATED",
        "message": f"Nuove variazioni registrate e sincronizzate per {patient_id}",
        "timestamp": incoming_stream["timestamp"]
    }

if __name__ == "__main__":
    import uvicorn
    print("🚀 Avvio del Gateway IoT su http://localhost:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000)