#!/usr/bin/env bash
set -euo pipefail

LINK_DEV=${LINK_IF:-enP8p1s0}
IFB_DEV=ifb0
QUEUE_PACKETS=1000
LOG_FILE=${LINK_SHAPER_LOG:-/var/log/sarbench/link_shaper_log.txt}
USAGE="usage: link_shaper.sh apply <rate_mbit> | check | clear | status"

log() { mkdir -p "$(dirname "$LOG_FILE")"; echo "$(date -Is) $*" >> "$LOG_FILE"; }
run() { log "+ $*"; "$@"; }

kernel_has() {
  local feature=$1
  modprobe -n "$feature" >/dev/null 2>&1 && return 0
  [[ -d /sys/module/$feature ]] && return 0
  grep -q "/$feature.ko" "/lib/modules/$(uname -r)/modules.builtin" 2>/dev/null
}

clear_all() {
  ethtool -K "$LINK_DEV" gro on 2>/dev/null || true
  tc qdisc del dev "$LINK_DEV" ingress 2>/dev/null || true
  tc qdisc del dev "$IFB_DEV" root 2>/dev/null || true
  ip link set "$IFB_DEV" down 2>/dev/null || true
}

check_clear() {
  if tc qdisc show dev "$LINK_DEV" | grep -q ingress || tc qdisc show dev "$IFB_DEV" 2>/dev/null | grep -q htb; then
    echo "FAIL: shaping still present after clear" >&2; tc qdisc show dev "$LINK_DEV"; exit 1
  fi
}

case "${1:-}" in
  apply)
    RATE=${2:?$USAGE}
    [[ "$RATE" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "rate must be a number of Mbit/s" >&2; exit 2; }
    [[ $# -le 2 ]] || { echo "only rate shaping is supported (the L4T kernel has no netem); $USAGE" >&2; exit 2; }
    clear_all
    run ethtool -K "$LINK_DEV" gro off
    modprobe ifb numifbs=1
    modprobe act_mirred
    ip link show "$IFB_DEV" >/dev/null 2>&1 || run ip link add "$IFB_DEV" type ifb
    run ip link set "$IFB_DEV" up
    run tc qdisc add dev "$LINK_DEV" handle ffff: ingress
    run tc filter add dev "$LINK_DEV" parent ffff: protocol all u32 match u32 0 0 action mirred egress redirect dev "$IFB_DEV"
    run tc qdisc add dev "$IFB_DEV" root handle 1: htb default 10
    run tc class add dev "$IFB_DEV" parent 1: classid 1:10 htb rate "${RATE}mbit" ceil "${RATE}mbit" quantum 1514
    run tc qdisc add dev "$IFB_DEV" parent 1:10 handle 10: pfifo limit "$QUEUE_PACKETS"
    tc qdisc show dev "$LINK_DEV" | grep -q "ingress ffff:" || { echo "FAIL: no ingress on $LINK_DEV" >&2; exit 1; }
    tc filter show dev "$LINK_DEV" parent ffff: | grep -qi "redirect to device $IFB_DEV" \
      || { echo "FAIL: no redirect to $IFB_DEV" >&2; exit 1; }
    CLASS=$(tc class show dev "$IFB_DEV")
    echo "$CLASS" | grep -q "htb 1:10" || { echo "FAIL: no htb class on $IFB_DEV" >&2; exit 1; }
    log "applied: $CLASS"
    echo "OK $LINK_DEV ingress -> $IFB_DEV htb ${RATE}mbit, queue $QUEUE_PACKETS packets: $CLASS"
    ;;
  check)
    ALL_PRESENT=1
    command -v ethtool >/dev/null || { echo "MISSING ethtool"; ALL_PRESENT=0; }
    for feature in ifb act_mirred sch_ingress cls_u32 sch_htb; do
      if kernel_has "$feature"; then
        echo "ok      $feature"
      else
        echo "MISSING $feature"; ALL_PRESENT=0
      fi
    done
    [[ $ALL_PRESENT == 1 ]] && echo "OK: ingress rate shaping available on $LINK_DEV" || { echo "FAIL: ingress rate shaping unavailable"; exit 1; }
    ;;
  clear)
    clear_all
    check_clear
    log "cleared"
    echo "OK cleared: $LINK_DEV has no shaping"
    ;;
  status)
    echo "== $LINK_DEV"; tc qdisc show dev "$LINK_DEV"; tc filter show dev "$LINK_DEV" parent ffff: 2>/dev/null || true
    echo "== $IFB_DEV"; tc -s qdisc show dev "$IFB_DEV" 2>/dev/null || echo "(no $IFB_DEV)"; tc -s class show dev "$IFB_DEV" 2>/dev/null || true
    ;;
  *)
    echo "$USAGE" >&2; exit 2 ;;
esac
