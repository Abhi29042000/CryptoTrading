#!/usr/bin/env bash
# Run on the Oracle VM (Ubuntu 22.04/24.04, ARM or x86) as the default 'ubuntu' user:
#   sudo mkdir -p /opt/tradedesk && sudo chown ubuntu: /opt/tradedesk
#   git clone <your repo url> /opt/tradedesk && bash /opt/tradedesk/deploy/setup.sh
set -euo pipefail
cd /opt/tradedesk

sudo timedatectl set-timezone Asia/Kolkata
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git caddy

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
mkdir -p logs cache reports data/snapshots data/crypto

[ -f .env ] || { cp deploy/env.example .env; chmod 600 .env; echo ">> edit /opt/tradedesk/.env"; }

sudo cp deploy/tradedesk-app.service deploy/tradedesk-worker.service /etc/systemd/system/
sudo cp scheduling/tradedesk-morning.service scheduling/tradedesk-morning.timer /etc/systemd/system/
# morning job should use the venv python
sudo sed -i 's#/usr/bin/python3#/opt/tradedesk/.venv/bin/python#; s#^\[Service\]#[Service]\nUser=ubuntu#' /etc/systemd/system/tradedesk-morning.service
sudo systemctl daemon-reload
sudo systemctl enable --now tradedesk-app tradedesk-worker tradedesk-morning.timer

# Ubuntu images on Oracle ship restrictive iptables rules: open 80/443 (also open them in the VCN security list).
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save 2>/dev/null || sudo apt-get install -y iptables-persistent

echo "Next: edit deploy/Caddyfile (IP + password hash), then:"
echo "  sudo cp deploy/Caddyfile /etc/caddy/Caddyfile && sudo systemctl restart caddy"
