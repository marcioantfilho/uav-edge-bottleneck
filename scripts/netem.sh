#!/usr/bin/env bash
set -euo pipefail

LINK_DEV=${LINK_IF:-enP8p1s0}
IFB_DEV=ifb0
QUEUE_LIMIT=1000
LOG_FILE=${LINK_NETEM_LOG:-/var/log/sarbench/netem_log.txt}

log() { mkdir -p "$(dirname "$LOG_FILE")"; echo "$(date -Is) $*" >> "$LOG_FILE"; }
run() { log "+ $*"; "$@"; }

clear_all() {
  tc qdisc del dev "$LINK_DEV" ingress 2>/dev/null || true
  tc qdisc del dev "$IFB_DEV" root 2>/dev/null || true
  ip link set "$IFB_DEV" down 2>/dev/null || true
}

check_clear() {
  if tc qdisc show dev "$LINK_DEV" | grep -q ingress || tc qdisc show dev "$IFB_DEV" 2>/dev/null | grep -q netem; then
    echo "FAIL: emulation still present after clear" >&2; tc qdisc show dev "$LINK_DEV"; exit 1
  fi
}

case "${1:-}" in
  apply)
    RATE=${2:?usage: netem.sh apply <rate_mbit> [delay_ms] [loss_pct]}
    DELAY=${3:-0}
    LOSS=${4:-0}
    [[ "$RATE" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "rate must be a number of Mbit/s" >&2; exit 2; }
    clear_all
    modprobe ifb numifbs=1
    ip link show "$IFB_DEV" >/dev/null 2>&1 || run ip link add "$IFB_DEV" type ifb
    run ip link set "$IFB_DEV" up
    run tc qdisc add dev "$LINK_DEV" handle ffff: ingress
    run tc filter add dev "$LINK_DEV" parent ffff: protocol all matchall action mirred egress redirect dev "$IFB_DEV"
    IMPAIRMENTS=()
    [[ "$DELAY" != 0 ]] && IMPAIRMENTS+=(delay "${DELAY}ms")
    [[ "$LOSS" != 0 ]] && IMPAIRMENTS+=(loss "${LOSS}%")
    run tc qdisc add dev "$IFB_DEV" root netem rate "${RATE}mbit" limit "$QUEUE_LIMIT" "${IMPAIRMENTS[@]}"
    tc qdisc show dev "$LINK_DEV" | grep -q "ingress ffff:" || { echo "FAIL: no ingress on $LINK_DEV" >&2; exit 1; }
    tc filter show dev "$LINK_DEV" parent ffff: | grep -q "redirect to device $IFB_DEV\|Redirect to device $IFB_DEV" \
      || { echo "FAIL: no redirect to $IFB_DEV" >&2; exit 1; }
    QDISC=$(tc qdisc show dev "$IFB_DEV")
    echo "$QDISC" | grep -q "netem" || { echo "FAIL: no netem on $IFB_DEV" >&2; exit 1; }
    log "applied: $QDISC"
    echo "OK $LINK_DEV -> $IFB_DEV: $QDISC"
    ;;
  check)
    ALL_PRESENT=1
    for kernel_module in ifb sch_netem act_mirred cls_matchall; do
      if modprobe -n "$kernel_module" 2>/dev/null || grep -qw "$kernel_module" /proc/modules || [[ -d /sys/module/$kernel_module ]]; then
        echo "ok   $kernel_module"
      else
        echo "MISSING $kernel_module"; ALL_PRESENT=0
      fi
    done
    [[ $ALL_PRESENT == 1 ]] && echo "OK: ingress emulation available on $LINK_DEV" || { echo "FAIL: use laptop-side shaping"; exit 1; }
    ;;
  clear)
    clear_all
    check_clear
    log "cleared"
    echo "OK cleared: $LINK_DEV has no emulation"
    ;;
  status)
    echo "== $LINK_DEV";  tc qdisc show dev "$LINK_DEV"; tc filter show dev "$LINK_DEV" parent ffff: 2>/dev/null || true
    echo "== $IFB_DEV"; tc -s qdisc show dev "$IFB_DEV" 2>/dev/null || echo "(no $IFB_DEV)"
    ;;
  *)
    echo "usage: netem.sh apply <rate_mbit> [delay_ms] [loss_pct] | check | clear | status" >&2; exit 2 ;;
esac
