#!/usr/bin/env bash
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
SSID=${1:-S8_5Ghz}
WIRED_IF=${SAR_WIRED_IF:-enp1s0}
WIFI_IF=${SAR_WIFI_IF:-wlp0s20f3}
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_OUT="$REPO/results/link/laptop_env.txt"
OWNER=${SUDO_USER:-root}

echo "== 1. packages"
DEBIAN_FRONTEND=noninteractive apt-get install -y iperf3 iw ethtool rsync
mkdir -p "$(dirname "$ENV_OUT")"

echo "== 2. sar-wired"
nmcli -g connection.id con show id sar-wired >/dev/null 2>&1 && nmcli con delete id sar-wired
nmcli con add type ethernet ifname "$WIRED_IF" con-name sar-wired \
  ipv4.method manual ipv4.addresses 192.168.250.10/24 ipv4.never-default yes ipv4.ignore-auto-dns yes \
  ipv6.method disabled connection.autoconnect no

echo "== 3. sar-wifi ($SSID)"
nmcli -g connection.id con show id sar-wifi >/dev/null 2>&1 && nmcli con delete id sar-wifi
SAVED_PROFILE=$(nmcli -t -f NAME,TYPE con show | awk -F: -v ssid="$SSID" '$2=="802-11-wireless" && $1==ssid {print $1; exit}')
if [[ -n "$SAVED_PROFILE" ]]; then
  nmcli con clone id "$SAVED_PROFILE" sar-wifi
else
  nmcli con add type wifi ifname "$WIFI_IF" con-name sar-wifi ssid "$SSID"
  echo "   no saved profile for $SSID: set the password with"
  echo "   sudo nmcli con modify sar-wifi wifi-sec.key-mgmt wpa-psk wifi-sec.psk '<password>'"
fi
nmcli con modify sar-wifi connection.interface-name "$WIFI_IF" 802-11-wireless.band a \
  802-11-wireless.powersave 2 ipv4.method manual ipv4.addresses 192.168.250.11/24 \
  ipv4.gateway "" ipv4.never-default yes ipv4.ignore-auto-dns yes ipv6.method disabled \
  connection.autoconnect no

echo "== 4. autoconnect off for other profiles of this router"
SSID_BASE=${SSID%_5G*}
nmcli -t -f NAME,TYPE con show | awk -F: '$2=="802-11-wireless"{print $1}' | while read -r profile_name; do
  [[ "$profile_name" == sar-wifi ]] && continue
  profile_ssid=$(nmcli -g 802-11-wireless.ssid con show id "$profile_name")
  if [[ "$profile_ssid" == "$SSID_BASE" || "$profile_ssid" == "$SSID_BASE"_* || "$profile_ssid" == "$SSID" ]]; then
    nmcli con modify id "$profile_name" connection.autoconnect no && echo "   $profile_name: autoconnect off"
  fi
done

echo "== 4b. DHCP autoconnect off for other wired profiles (the cable must carry only sar-wired)"
nmcli -t -f NAME,TYPE con show | awk -F: '$2=="802-3-ethernet"{print $1}' | while read -r profile_name; do
  [[ "$profile_name" == sar-wired ]] && continue
  nmcli con modify id "$profile_name" connection.autoconnect no && echo "   $profile_name: autoconnect off"
done

echo "== 5. ARP answered only by the interface that owns the address"
printf 'net.ipv4.conf.all.arp_ignore = 1\nnet.ipv4.conf.all.arp_announce = 2\n' > /etc/sysctl.d/90-sarbench-link.conf
sysctl -q -p /etc/sysctl.d/90-sarbench-link.conf

echo "== 6. CPU governor"
for governor in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do echo performance > "$governor"; done
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c

{
  echo "date: $(date -Is)"
  echo "host: $(hostname)  kernel: $(uname -r)"
  . /etc/os-release && echo "os: $PRETTY_NAME"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  for package in iperf3 iw ethtool rsync network-manager; do dpkg-query -W -f='${Package} ${Version}\n' "$package" 2>/dev/null || true; done
  python3 --version
  echo "wifi: $(lspci 2>/dev/null | grep -i -m1 network || true)"
  ethtool -i "$WIFI_IF" 2>/dev/null | head -3
  ethtool -i "$WIRED_IF" 2>/dev/null | head -3
  echo "sar-wifi: ssid=$SSID band=a powersave=$(nmcli -g 802-11-wireless.powersave con show id sar-wifi)"
} > "$ENV_OUT"
chown "$OWNER": "$REPO/results" && chown -R "$OWNER": "$REPO/results/link"
echo "== environment written to $ENV_OUT"

cat <<EOF

Done. To undo:
  sudo nmcli con delete id sar-wired; sudo nmcli con delete id sar-wifi
  sudo nmcli con modify id <profile> connection.autoconnect yes      (profiles listed in step 4)
  sudo rm /etc/sysctl.d/90-sarbench-link.conf; reboot (the ARP settings and the governor return to their defaults)
Next: on the Jetson, sudo bash scripts/jetson_link_setup.sh <copy of this laptop's ~/.ssh/id_*.pub>; then  PYTHONPATH=src python3 -m sarbench.link.campaign --check
EOF
