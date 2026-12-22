from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def run_command(command: list[str], timeout: int = 600, check: bool = True) -> str:
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if check and completed.returncode:
        raise RuntimeError(f"{' '.join(command)} -> {completed.returncode}\n{completed.stdout}\n{completed.stderr}")
    return completed.stdout + completed.stderr


class Board:
    def __init__(self, config: dict):
        self.board_config = config["board"]

    def ssh(self, command: str, timeout: int = 600, check: bool = True) -> str:
        return run_command(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.board_config["ssh"], command], timeout, check)

    def shaper(self, *args: str) -> str:
        return self.ssh(f"LINK_IF={self.board_config['link_if']} bash {self.board_config['repo']}/scripts/link_shaper.sh " + " ".join(args))

    def link_mac(self) -> str:
        return self.ssh(f"cat /sys/class/net/{self.board_config['link_if']}/address", timeout=20).strip().lower()

    def link_speed(self) -> int | None:
        return link_speed_mbit(self.ssh(f"cat /sys/class/net/{self.board_config['link_if']}/speed 2>/dev/null || echo -1", timeout=20))

    def neighbor_mac(self, address: str) -> str | None:
        self.ssh(f"ping -c 2 -W 1 {address} >/dev/null || true", timeout=20, check=False)
        return neighbor_from_json(self.ssh(f"ip -j neigh show {address}", timeout=20))

    def ensure_iperf(self) -> None:
        self.ssh(f"pgrep -f 'iperf3 -s -p {self.board_config['iperf_port']}' >/dev/null || "
                 f"(nohup iperf3 -s -p {self.board_config['iperf_port']} </dev/null >/dev/null 2>&1 &)")

    def start_receiver(self, receiver: dict, warmup_dir: str) -> None:
        self.stop_receiver()
        log = f"{self.board_config['log_dir']}/receiver.log"
        # Only the receiver goes to the background, with every stream redirected, so the ssh session can close.
        command = (f"cd {self.board_config['repo']} && mkdir -p {self.board_config['log_dir']} && "
               f"{{ PYTHONPATH=src nohup setsid {self.board_config['python']} -m "
               f"sarbench.link.receiver --model {receiver['model']} --engine {receiver['engine']} --strategy {receiver['strategy']} "
               f"--batch {receiver['batch']} --warmup-images {warmup_dir} --port {self.board_config['port']} "
               f"--out-dir {self.board_config['out_dir']} </dev/null > {log} 2>&1 & echo $! > {self.board_config['log_dir']}/receiver.pid; }}")
        self.ssh(command)
        time_start = time.time()
        while time.time() - time_start < 900:
            log_head = self.ssh(f"grep -m1 -E '^READY|Traceback|STOP' {log} || true", check=False)
            if log_head.startswith("READY"):
                return
            if "Traceback" in log_head or "STOP" in log_head:
                raise RuntimeError("receiver failed to start:\n" + self.ssh(f"tail -n 30 {log}", check=False))
            time.sleep(5)
        raise RuntimeError("receiver not READY after 900 s")

    def stop_receiver(self) -> None:
        pid = f"{self.board_config['log_dir']}/receiver.pid"
        # Also ends receivers left behind by an interrupted run, which would keep the port busy.
        self.ssh(f"[ -f {pid} ] && kill $(cat {pid}) 2>/dev/null; rm -f {pid}; pkill -f '[s]arbench.link.receiver'; sleep 2; "
                 f"pkill -9 -f '[s]arbench.link.receiver'; true", check=False)


def neighbor_from_json(text: str) -> str | None:
    entries = [entry for entry in json.loads(text or "[]") if entry.get("lladdr")]
    return entries[0]["lladdr"].lower() if entries else None


def link_speed_mbit(text: str) -> int | None:
    try:
        speed = int(text.strip())
    except ValueError:
        return None
    return speed if speed > 0 else None


def local_link_speed(device: str) -> int | None:
    try:
        return link_speed_mbit(Path(f"/sys/class/net/{device}/speed").read_text())
    except OSError:
        return None


def local_mac(device: str) -> str:
    return Path(f"/sys/class/net/{device}/address").read_text().strip().lower()


def local_ipv4(device: str) -> str | None:
    entries = json.loads(run_command(["ip", "-j", "-4", "addr", "show", "dev", device]) or "[]")
    addresses = [info["local"] for entry in entries for info in entry.get("addr_info", [])]
    return addresses[0] if addresses else None


def verify_path(config: dict, board: Board, medium: str) -> dict:
    device = config["laptop"]["devices"][medium]
    board_ip = config["board"]["ip"]
    route = json.loads(run_command(["ip", "-j", "route", "get", board_ip]))[0]
    run_command(["ping", "-c", "3", "-W", "1", board_ip], check=False)
    laptop_sees = neighbor_from_json(run_command(["ip", "-j", "neigh", "show", board_ip]))
    board_link_mac = board.link_mac()
    laptop_ip = local_ipv4(device)
    board_sees = board.neighbor_mac(laptop_ip) if laptop_ip else None
    expected_laptop_mac = local_mac(device)
    minimum_mbit = config.get("min_link_mbit", 1000)
    board_speed = board.link_speed()
    laptop_speed = local_link_speed(device) if medium == "cable" else None
    path = {"medium": medium, "laptop_device": device, "route_device": route.get("dev"), "laptop_ip": laptop_ip,
            "laptop_sees_board_mac": laptop_sees, "board_link_mac": board_link_mac,
            "board_sees_laptop_mac": board_sees, "laptop_device_mac": expected_laptop_mac,
            "board_link_mbit": board_speed, "laptop_link_mbit": laptop_speed}
    problems = []
    # A loose connector can renegotiate at 10 Mbit/s ("downshift"), which silently caps the unshaped condition.
    if board_speed is None or board_speed < minimum_mbit:
        problems.append(f"board cable link at {board_speed} Mbit/s, below {minimum_mbit} (bad cable or port?)")
    if medium == "cable" and (laptop_speed is None or laptop_speed < minimum_mbit):
        problems.append(f"laptop cable link at {laptop_speed} Mbit/s, below {minimum_mbit} (bad cable or port?)")
    if route.get("dev") != device:
        problems.append(f"route to {board_ip} leaves through {route.get('dev')}, expected {device}")
    if laptop_sees != board_link_mac:
        problems.append(f"laptop reaches the board at MAC {laptop_sees}, not at the shaped interface {board_link_mac} (ARP flux?)")
    if board_sees != expected_laptop_mac:
        problems.append(f"board answers to MAC {board_sees}, not to the laptop {device} MAC {expected_laptop_mac} (ARP flux?)")
    if problems:
        raise RuntimeError("path check failed: " + "; ".join(problems) + f"\n{json.dumps(path)}")
    return path


def free_probe_label(out_dir: Path, base: str) -> str:
    """Probe files are never overwritten, so a campaign resumed after a crash takes the next unused label."""
    label, retry = base, 1
    while (out_dir / "probes" / f"{label}_start_summary.json").exists():
        retry += 1
        label = f"{base}r{retry}"
    return label


def probe(config: dict, label: str, out_dir: Path) -> float:
    output = run_command(["bash", str(REPO / "scripts" / "link_probe.sh"), str(out_dir / "probes"), label, config["board"]["ip"],
              str(config["board"]["iperf_port"])], timeout=1200)
    line = [row for row in output.splitlines() if row.startswith("B_MBPS=")]
    if not line:
        raise RuntimeError("probe gave no B_MBPS:\n" + output[-2000:])
    return float(line[-1].split("=")[1])


def set_path(config: dict, board: Board, condition: dict) -> None:
    profiles = config["laptop"]["profiles"]
    medium = condition.get("medium", "cable")
    profile_up, profile_down = (profiles["wifi"], profiles["cable"]) if medium == "wifi" else (profiles["cable"], profiles["wifi"])
    run_command(["nmcli", "connection", "down", profile_down], check=False)
    run_command(["nmcli", "connection", "up", profile_up])
    time.sleep(5)
    print(json.dumps(verify_path(config, board, medium)), flush=True)
    board.shaper("clear")
    if condition["kind"] == "emulated":
        print(board.shaper("apply", str(condition["rate_mbit"])).strip(), flush=True)


def closed_runs(config: dict) -> list[dict]:
    random_generator = random.Random(config["seed"])
    items = []
    for block in range(1, config["blocks"] + 1):
        conditions = config["conditions"][:]
        random_generator.shuffle(conditions)
        for condition in conditions:
            for receiver in config["receivers"]:
                for payload in config["payloads"]:
                    items.append({"block": block, "cond": condition["name"], "model": receiver["model"], "payload": payload,
                                  "run_id": f"b{block}_{condition['name']}_{receiver['model']}_{payload}"})
    return items


def open_runs(config: dict) -> list[dict]:
    import yaml

    from ..scenario import load_cases
    _, cases = load_cases(yaml.safe_load((REPO / "configs" / "scenario.yaml").read_text()))
    items = []
    open_config = config["open_loop"]
    for wanted in open_config["cases"]:
        case = next(candidate for candidate in cases if candidate.altitude_m == wanted["altitude_m"] and candidate.speed_mps == wanted["speed_mps"])
        for factor in (1.0, open_config["overload_factor"]):
            rate = factor / case.interval_s
            for condition_name in open_config["conditions"]:
                for receiver in config["receivers"]:
                    for payload in config["payloads"]:
                        tag = f"h{int(case.altitude_m)}v{int(case.speed_mps)}x{int(factor * 100):03d}"
                        items.append({"cond": condition_name, "model": receiver["model"], "payload": payload, "rate": round(rate, 5),
                                      "run_id": f"open_{condition_name}_{receiver['model']}_{payload}_{tag}"})
    return items


def send(config: dict, item: dict, out_dir: Path, mode: str, extra: list[str]) -> dict:
    payload_dir = REPO / config["laptop"]["payload_dir"]
    command = [sys.executable, "-m", "sarbench.link.sender", "--host", config["board"]["ip"], "--port", str(config["board"]["port"]),
           "--images", str(payload_dir / item["payload"]), "--payload", item["payload"], "--manifest", str(payload_dir / "manifest.csv"),
           "--run-id", item["run_id"], "--mode", mode, "--warmup", str(config["warmup"]), "--out-dir", str(out_dir / "sender"),
           "--meta", *[f"{key}={value}" for key, value in item.items() if key != "run_id"], *extra]
    completed = subprocess.run(command, capture_output=True, text=True, cwd=REPO, env={"PYTHONPATH": str(REPO / "src"),
                                                                             "PATH": "/usr/bin:/bin"})
    if completed.returncode:
        raise RuntimeError(completed.stderr[-2000:])
    return json.loads(completed.stdout.strip().splitlines()[-1])


def load_state(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"done": {}, "discarded": [], "probes": []}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(path)


def run(config: dict) -> None:
    out_dir = REPO / config["laptop"]["out_dir"]
    state_path = out_dir / "state.json"
    state = load_state(state_path)
    board = Board(config)
    board.ensure_iperf()
    conditions = {entry["name"]: entry for entry in config["conditions"]}
    receivers = {run_id["model"]: run_id for run_id in config["receivers"]}
    warmup_dir = f"{config['board']['repo']}/{config['laptop']['payload_dir']}/{config['payloads'][0]}"
    items = closed_runs(config)
    groups: dict[tuple, list] = {}
    for item in items:
        groups.setdefault((item["block"], item["cond"]), []).append(item)
    try:
        for (block, condition_name), group_items in groups.items():
            for attempt in range(1, 3):
                pending = [pending_item for pending_item in group_items if pending_item["run_id"] not in state["done"]]
                if not pending:
                    break
                condition = conditions[condition_name]
                set_path(config, board, condition)
                label = free_probe_label(out_dir, f"b{block}_{condition_name}_a{attempt}")
                goodput_start = probe(config, label + "_start", out_dir)
                done_now = []
                for model in dict.fromkeys(pending_item["model"] for pending_item in pending):
                    board.start_receiver(receivers[model], warmup_dir)
                    for item in [pending_item for pending_item in pending if pending_item["model"] == model]:
                        for attempt_index in range(config["max_tries"]):
                            result = send(config, {**item, "run_id": item["run_id"] + (f"_t{attempt_index}" if attempt_index else "")}, out_dir, "closed",
                                       ["--frames", str(config["closed_frames"])])
                            if result["n_errors"] == 0 and result["n_measured"] == config["closed_frames"]:
                                break
                        done_now.append((item["run_id"], result))
                        print(f"{item['run_id']}: response median {result['response_ms']['median']:.0f} ms", flush=True)
                    board.stop_receiver()
                goodput_end = probe(config, label + "_end", out_dir)
                change = abs(goodput_end - goodput_start) / max(goodput_start, 1e-9)
                state["probes"].append({"label": label, "B_start": goodput_start, "B_end": goodput_end, "change": change})
                if change <= config["d8_max_change"]:
                    for run_id, result in done_now:
                        state["done"][run_id] = {"B_start": goodput_start, "B_end": goodput_end, "summary": result}
                    save_state(state_path, state)
                    break
                state["discarded"].append({"label": label, "change": change, "runs": [run_id for run_id, _ in done_now]})
                save_state(state_path, state)
                print(f"D8: B moved {change:.0%} in {label}; repeating", flush=True)
        for item in open_runs(config):
            if item["run_id"] in state["done"]:
                continue
            set_path(config, board, conditions[item["cond"]])
            board.start_receiver(receivers[item["model"]], warmup_dir)
            result = send(config, item, out_dir, "open", ["--rate", str(item["rate"]), "--duration", str(config["open_duration_s"])])
            board.stop_receiver()
            state["done"][item["run_id"]] = {"summary": result}
            save_state(state_path, state)
    finally:
        board.stop_receiver()
        board.shaper("clear")


def check(config: dict) -> int:
    problems = []
    for tool in ("iperf3", "nmcli", "ssh", "ping"):
        if subprocess.run(["which", tool], capture_output=True).returncode:
            problems.append(f"missing {tool} on the laptop")
    board = Board(config)
    try:
        print(board.ssh("hostname; cat /etc/nv_tegra_release | head -1", timeout=20))
        print(board.shaper("check"))
        active = run_command(["nmcli", "-t", "-f", "NAME", "connection", "show", "--active"]).split()
        for name, profile in config["laptop"]["profiles"].items():
            if profile in active:
                print(json.dumps(verify_path(config, board, name)))
        for name, profile in config["laptop"]["profiles"].items():
            if subprocess.run(["nmcli", "-g", "connection.id", "connection", "show", "id", profile], capture_output=True).returncode:
                problems.append(f"laptop NetworkManager profile {profile} ({name}) missing; run scripts/laptop_setup.sh")
        for key in ("arp_ignore", "arp_announce"):
            laptop_value = Path(f"/proc/sys/net/ipv4/conf/all/{key}").read_text().strip()
            board_value = board.ssh(f"cat /proc/sys/net/ipv4/conf/all/{key}", timeout=20).strip()
            wanted = {"arp_ignore": "1", "arp_announce": "2"}[key]
            if laptop_value != wanted or board_value != wanted:
                problems.append(f"{key} must be {wanted} on both sides (laptop {laptop_value}, board {board_value})")
        laptop_commit = run_command(["git", "rev-parse", "HEAD"]).strip()
        board_state = board.ssh(f"cd {config['board']['repo']} && git rev-parse HEAD && git status --porcelain | wc -l").split()
        if board_state[0] != laptop_commit or board_state[1] != "0":
            problems.append(f"board repo {board_state} differs from laptop {laptop_commit} or is dirty")
    except Exception as error:
        problems.append(f"board: {error}")
    if subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=REPO).stdout.strip():
        problems.append("laptop repo has uncommitted changes")
    for problem in problems:
        print("PROBLEM:", problem)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "link.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.check:
        return check(config)
    if args.plan:
        for item in closed_runs(config) + open_runs(config):
            print(item["run_id"], item.get("rate", ""))
        return 0
    run(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
