import numpy as np
import pandas as pd

ATTACK_LABELS = {
    0: "Normal",
    1: "DDoS_SYN_Flood",
    2: "Port_Scan",
    3: "Brute_Force"
}

FEATURE_COLUMNS = [
    "flow_duration_ms",
    "total_fwd_packets",
    "total_bwd_packets",
    "packet_length_mean",
    "packet_length_std",
    "flow_bytes_per_s",
    "flow_packets_per_s",
    "syn_flag_count",
    "ack_flag_count",
    "rst_flag_count",
    "dst_port"
]

def generate_flow_batch(n_samples: int = 1000, random_state: int = None) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    # Rozkład klas: 65% ruch normalny, 15% DDoS, 12% Port Scan, 8% Brute Force
    labels = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.65, 0.15, 0.12, 0.08])
    records = []

    for label in labels:
        if label == 0:  # Normalny ruch (HTTP/HTTPS, DNS, SSH)
            duration = rng.uniform(50, 5000)
            fwd_pkts = rng.integers(5, 60)
            bwd_pkts = rng.integers(4, 65)
            pkt_mean = rng.uniform(200, 1100)
            pkt_std = rng.uniform(50, 400)
            bytes_s = (fwd_pkts + bwd_pkts) * pkt_mean / (duration / 1000.0)
            pkts_s = (fwd_pkts + bwd_pkts) / (duration / 1000.0)
            syn_cnt = rng.choice([0, 1], p=[0.7, 0.3])
            ack_cnt = rng.integers(2, fwd_pkts + bwd_pkts)
            rst_cnt = 0
            dst_port = rng.choice([80, 443, 53, 22, 8080])

        elif label == 1:  # DDoS / SYN Flood
            duration = rng.uniform(1, 120)
            fwd_pkts = rng.integers(80, 500)
            bwd_pkts = rng.integers(0, 3)
            pkt_mean = rng.uniform(40, 74)
            pkt_std = rng.uniform(0, 10)
            bytes_s = (fwd_pkts * pkt_mean) / (duration / 1000.0)
            pkts_s = fwd_pkts / (duration / 1000.0)
            syn_cnt = rng.integers(50, fwd_pkts)
            ack_cnt = rng.integers(0, 2)
            rst_cnt = rng.integers(0, 5)
            dst_port = rng.choice([80, 443])

        elif label == 2:  # Port Scan (Nmap SYN/Connect scan)
            duration = rng.uniform(0.5, 30)
            fwd_pkts = rng.integers(1, 4)
            bwd_pkts = rng.integers(0, 2)
            pkt_mean = rng.uniform(40, 68)
            pkt_std = rng.uniform(0, 8)
            bytes_s = (fwd_pkts * pkt_mean) / (duration / 1000.0)
            pkts_s = fwd_pkts / (duration / 1000.0)
            syn_cnt = 1
            ack_cnt = 0
            rst_cnt = rng.choice([1, 2], p=[0.8, 0.2])
            dst_port = rng.integers(1, 65535)

        else:  # Brute Force (SSH / FTP / Panel logowania)
            duration = rng.uniform(200, 1500)
            fwd_pkts = rng.integers(12, 35)
            bwd_pkts = rng.integers(10, 30)
            pkt_mean = rng.uniform(90, 220)
            pkt_std = rng.uniform(15, 45)
            bytes_s = (fwd_pkts + bwd_pkts) * pkt_mean / (duration / 1000.0)
            pkts_s = (fwd_pkts + bwd_pkts) / (duration / 1000.0)
            syn_cnt = 1
            ack_cnt = rng.integers(8, 25)
            rst_cnt = rng.choice([0, 1], p=[0.6, 0.4])
            dst_port = rng.choice([22, 21, 3389, 443])

        records.append([
            round(duration, 2), int(fwd_pkts), int(bwd_pkts),
            round(pkt_mean, 2), round(pkt_std, 2),
            round(bytes_s, 2), round(pkts_s, 2),
            int(syn_cnt), int(ack_cnt), int(rst_cnt), int(dst_port)
        ])

    df = pd.DataFrame(records, columns=FEATURE_COLUMNS)
    df["label"] = labels
    df["attack_name"] = df["label"].map(ATTACK_LABELS)
    return df

if __name__ == "__main__":
    df_train = generate_flow_batch(15000, random_state=42)
    df_train.to_csv("network_flows_dataset.csv", index=False)
    print(f"Wygenerowano zbiór danych: {len(df_train)} rekordów -> network_flows_dataset.csv")
