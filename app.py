import random
from datetime import datetime
from collections import deque
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from dataset_generator import generate_flow_batch, FEATURE_COLUMNS
from ids_engine import RealtimeIDS

app = FastAPI(title="ML-IDS Real-Time Monitor")
templates = Jinja2Templates(directory="templates")
ids_engine = RealtimeIDS()

# Bufor ostatnich 50 zdarzeń oraz liczniki statystyk
recent_events = deque(maxlen=50)
stats = {
    "total_inspected": 0,
    "Normal": 0,
    "DDoS_SYN_Flood": 0,
    "Port_Scan": 0,
    "Brute_Force": 0,
    "avg_inference_ms": 0.0
}
latencies = deque(maxlen=200)

def random_ip(internal: bool = True) -> str:
    if internal:
        return f"192.168.1.{random.randint(10, 240)}"
    return f"{random.randint(45, 210)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}"

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/tick")
async def simulate_realtime_tick():
    # Generuje paczkę 1-4 przepływów sieciowych na sekundę i analizuje je w czasie rzeczywistym
    batch = generate_flow_batch(n_samples=random.randint(1, 4))
    new_records = []

    for _, row in batch.iterrows():
        features = {col: row[col] for col in FEATURE_COLUMNS}
        result = ids_engine.inspect_flow(features)

        src_ip = random_ip(internal=not result["is_attack"])
        dst_ip = "192.168.1.10" if result["is_attack"] else random_ip(internal=False)

        event = {
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "dst_port": int(row["dst_port"]),
            "pkts_s": round(float(row["flow_packets_per_s"]), 1),
            "attack_type": result["attack_type"],
            "is_attack": result["is_attack"],
            "confidence": result["confidence"],
            "inference_ms": result["inference_time_ms"]
        }

        stats["total_inspected"] += 1
        stats[result["attack_type"]] += 1
        latencies.append(result["inference_time_ms"])
        stats["avg_inference_ms"] = round(sum(latencies) / len(latencies), 3)

        recent_events.appendleft(event)
        new_records.append(event)

    return JSONResponse({
        "stats": stats,
        "events": list(recent_events)
    })
