#!/usr/bin/env bash
set -euo pipefail

OUT=${1:?usage: link_probe.sh <out_dir> <label> [host] [iperf_port]}
LABEL=${2:?label}
HOST=${3:-192.168.250.2}
PORT=${4:-5201}
TCP_RUNS=${LINK_TCP_RUNS:-5}
TCP_SECS=${LINK_TCP_SECS:-30}
UDP_SECS=${LINK_UDP_SECS:-30}
PINGS=${LINK_PINGS:-600}

mkdir -p "$OUT"
PREFIX="$OUT/$LABEL"
for existing in "${PREFIX}_summary.json" "${PREFIX}_tcp1.json"; do
  [[ -e "$existing" ]] && { echo "STOP: $existing already exists; probes are never overwritten" >&2; exit 1; }
done

DEV=$(ip -o route get "$HOST" | sed -n 's/.* dev \([^ ]*\).*/\1/p')
ip -o route get "$HOST" > "${PREFIX}_route.txt"
WIFI=0
[[ -d /sys/class/net/$DEV/wireless ]] && WIFI=1

radio() {
  { echo "time: $(date -Is)"; echo "dev: $DEV wifi=$WIFI"
    if [[ $WIFI == 1 ]]; then iw dev "$DEV" link; iw dev "$DEV" info; iw dev "$DEV" get power_save; fi
    ip -s link show "$DEV"; } > "$1" 2>&1 || true
}

radio "${PREFIX}_radio_before.txt"
for run_index in $(seq 1 "$TCP_RUNS"); do
  iperf3 -c "$HOST" -p "$PORT" -t "$TCP_SECS" -J > "${PREFIX}_tcp$run_index.json"
  sleep 2
done

B=$(python3 - "$PREFIX" "$TCP_RUNS" <<'EOF'
import json, statistics, sys
prefix, run_count = sys.argv[1], int(sys.argv[2])
goodputs = [json.load(open(f"{prefix}_tcp{run_index}.json"))["end"]["sum_received"]["bits_per_second"] / 1e6
            for run_index in range(1, run_count + 1)]
print(f"{statistics.median(goodputs):.3f}")
EOF
)
UDP_RATE=$(python3 -c "print(f'{0.9*float(\"$B\"):.3f}')")
iperf3 -c "$HOST" -p "$PORT" -u -b "${UDP_RATE}M" -t "$UDP_SECS" -J > "${PREFIX}_udp.json" || echo "udp probe failed" >&2
sleep 2
ping -c "$PINGS" -i 0.2 -n "$HOST" > "${PREFIX}_ping.txt" || true
radio "${PREFIX}_radio_after.txt"

python3 - "$PREFIX" "$TCP_RUNS" "$DEV" "$WIFI" "$LABEL" <<'EOF'
import json, re, statistics, sys, time
prefix, run_count, device, wifi, label = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4] == "1", sys.argv[5]
tcp = []
for run_index in range(1, run_count + 1):
    end = json.load(open(f"{prefix}_tcp{run_index}.json"))["end"]
    tcp.append({"goodput_mbps": end["sum_received"]["bits_per_second"] / 1e6,
                "sent_mbps": end["sum_sent"]["bits_per_second"] / 1e6,
                "retransmits": end["sum_sent"].get("retransmits")})
udp = None
try:
    udp_sum = json.load(open(f"{prefix}_udp.json"))["end"]["sum"]
    udp = {"mbps": udp_sum["bits_per_second"] / 1e6, "jitter_ms": udp_sum["jitter_ms"],
           "lost_percent": udp_sum["lost_percent"]}
except Exception as exc:
    udp = {"error": str(exc)}
ping_text = open(f"{prefix}_ping.txt").read()
rtt = [float(value) for value in re.findall(r"time=([\d.]+) ms", ping_text)]
loss = re.search(r"([\d.]+)% packet loss", ping_text)
def radio(path):
    radio_text = open(path).read()

    def first_match(pattern):
        match = re.search(pattern, radio_text)
        return match.group(1) if match else None

    return {"signal_dbm": first_match(r"signal: (-?\d+) dBm"), "freq_mhz": first_match(r"freq: ([\d.]+)"),
            "tx_bitrate": first_match(r"tx bitrate: ([^\n]+)"), "channel": first_match(r"channel (\d+)"),
            "ssid": first_match(r"SSID: ([^\n]+)"), "bssid": first_match(r"Connected to ([0-9a-f:]{17})"),
            "power_save": first_match(r"Power save: (\w+)")}


def percentile_nearest_rank(values, percent):
    if not values:
        return None
    return sorted(values)[max(0, -(-percent * len(values) // 100) - 1)]


goodputs = [run["goodput_mbps"] for run in tcp]
summary = {"label": label, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "dev": device, "wifi": wifi,
     "B_mbps": statistics.median(goodputs), "tcp": tcp,
     "tcp_spread": max(goodputs) - min(goodputs),
     "udp": udp,
     "ping": {"n": len(rtt), "loss_percent": float(loss.group(1)) if loss else None,
              "rtt_median_ms": statistics.median(rtt) if rtt else None, "rtt_p95_ms": percentile_nearest_rank(rtt, 95),
              "rtt_min_ms": min(rtt) if rtt else None},
     "radio_before": radio(f"{prefix}_radio_before.txt") if wifi else None,
     "radio_after": radio(f"{prefix}_radio_after.txt") if wifi else None}
json.dump(summary, open(f"{prefix}_summary.json", "w"), indent=2)
EOF
echo "B_MBPS=$B"
