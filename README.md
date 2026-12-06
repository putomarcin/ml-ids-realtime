# ML-IDS: System Wykrywania Włamań i Anomalii Sieciowych w Czasie Rzeczywistym

Projekt inżynierski realizowany na Wydziale Informatyki (specjalność: Sieci Komputerowe). 
System dokonuje inspekcji cech przepływów sieciowych (warstwy L4–L7 modelu ISO/OSI) w czasie rzeczywistym z wykorzystaniem klasyfikatora **Random Forest**, umożliwiając detekcję ataków typu *DDoS (SYN Flood)*, *Port Scan* oraz *Brute Force*.

## Architektura projektu
* `dataset_generator.py` – generator syntetycznych wektorów przepływów sieciowych (wzorowanych na standardzie CIC-IDS2017).
* `ids_engine.py` – potok przetwarzania danych (`StandardScaler` + `RandomForestClassifier`) oraz silnik predykcji *real-time*.
* `evaluate.py` – moduł weryfikacji badawczej generujący macierz pomyłek, raport klasyfikacji oraz wykres istotności cech.
* `app.py` & `templates/index.html` – interfejs webowy (FastAPI) monitorujący ruch sieciowy i alerty bezpieczeństwa na żywo.

## Uruchomienie lokalne

1. Instalacja zależności:
   ```bash
   pip install -r requirements.txt
   ```
2. Trening modelu oraz wygenerowanie raportów i wykresów do katalogu `results/`:
   ```bash
   python ids_engine.py && python evaluate.py
   ```
3. Uruchomienie dashboardu monitorującego:
   ```bash
   uvicorn app:app --reload
   ```
   Panel dostępny jest pod adresem: `http://127.0.0.1:8000`.
