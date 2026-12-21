#!/usr/bin/env bash
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
LAPTOP_KEY=${1:?usage: jetson_link_setup.sh <laptop public key file>}
LINK_DEV=${SAR_LINK_IF:-enP8p1s0}
EDGE_ADDRESS=${SAR_EDGE_ADDRESS:-192.168.250.2/24}
SYSCTL_FILE=/etc/sysctl.d/90-sarbench-link.conf

[[ -r "$LAPTOP_KEY" ]] || { echo "STOP: cannot read $LAPTOP_KEY" >&2; exit 1; }
grep -qE '^(ssh-|ecdsa-|sk-)' "$LAPTOP_KEY" || { echo "STOP: $LAPTOP_KEY is not an OpenSSH public key" >&2; exit 1; }

echo "== 1. sar-edge profile on $LINK_DEV ($EDGE_ADDRESS)"
nmcli -g connection.id con show id sar-edge >/dev/null 2>&1 && nmcli con delete id sar-edge
nmcli con add type ethernet ifname "$LINK_DEV" con-name sar-edge \
  ipv4.method manual ipv4.addresses "$EDGE_ADDRESS" ipv4.never-default yes ipv4.ignore-auto-dns yes \
  ipv6.method disabled connection.autoconnect yes

echo "== 2. DHCP autoconnect off for other wired profiles on $LINK_DEV"
nmcli -t -f NAME,TYPE con show | awk -F: '$2=="802-3-ethernet"{print $1}' | while read -r profile_name; do
  [[ "$profile_name" == sar-edge ]] && continue
  nmcli con modify id "$profile_name" connection.autoconnect no && echo "   $profile_name: autoconnect off"
done

echo "== 3. ARP answered only by the interface that owns the address"
printf 'net.ipv4.conf.all.arp_ignore = 1\nnet.ipv4.conf.all.arp_announce = 2\n' > "$SYSCTL_FILE"
sysctl -q -p "$SYSCTL_FILE"
sysctl net.ipv4.conf.all.arp_ignore net.ipv4.conf.all.arp_announce

echo "== 4. laptop key for root (the campaign runs the shaper and the receiver as root)"
install -d -m 700 /root/.ssh
touch /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
KEY_LINE=$(head -1 "$LAPTOP_KEY")
grep -qxF "$KEY_LINE" /root/.ssh/authorized_keys && echo "   key already present" || { echo "$KEY_LINE" >> /root/.ssh/authorized_keys; echo "   key added"; }

cat <<DONE

Done. With the cable in a router LAN port, 'nmcli con up sar-edge' brings $EDGE_ADDRESS up.
Undo:
  sudo nmcli con delete id sar-edge; sudo nmcli con modify id "Wired connection 1" connection.autoconnect yes
  sudo rm $SYSCTL_FILE && sudo sysctl -w net.ipv4.conf.all.arp_ignore=0 net.ipv4.conf.all.arp_announce=0
  remove the key line from /root/.ssh/authorized_keys
DONE
