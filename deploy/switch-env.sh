#!/usr/bin/env bash
# Switch the whole deployment (Streamlit app + worker) between Delta production and testnet:
#   bash /opt/tradedesk/deploy/switch-env.sh production|testnet [--live]
# --live (production only) sets TRADEDESK_LIVE_ORDERS=1: the UI may then send REAL-MONEY orders (manual confirm, contract cap).
# Without --live, production is data/signals/paper only.
set -euo pipefail
ENV_FILE=/opt/tradedesk/.env
target="${1:-}"
case "$target" in production|testnet) ;; *) echo "usage: $0 production|testnet [--live]"; exit 1;; esac
up=$(echo "$target" | tr a-z A-Z)

get() { grep -E "^$1=" "$ENV_FILE" | tail -1 | cut -d= -f2-; }
set_kv() { grep -qE "^$1=" "$ENV_FILE" && sed -i "s|^$1=.*|$1=$2|" "$ENV_FILE" || echo "$1=$2" >> "$ENV_FILE"; }

key=$(get "DELTA_API_KEY_$up"); secret=$(get "DELTA_API_SECRET_$up")
[ -n "$key" ] || echo "note: no DELTA_API_KEY_$up set - running keyless (public market data only)"

set_kv DELTA_ENV "$target"
if [ "$target" = production ] && [ "${2:-}" = "--live" ]; then
  set_kv TRADEDESK_LIVE_ORDERS 1
  grep -qE "^TRADEDESK_LIVE_MAX_CONTRACTS=" "$ENV_FILE" || echo "TRADEDESK_LIVE_MAX_CONTRACTS=1" >> "$ENV_FILE"
  echo "!! LIVE ORDERS ENABLED (max $(get TRADEDESK_LIVE_MAX_CONTRACTS) contract(s)). Kill switch: touch /opt/tradedesk/data/crypto/KILL"
else
  set_kv TRADEDESK_LIVE_ORDERS 0
fi
set_kv DELTA_API_KEY "$key"
set_kv DELTA_API_SECRET "$secret"

sudo systemctl restart tradedesk-app tradedesk-worker
echo "Now on Delta $target. Worker log:"; sleep 3; journalctl -u tradedesk-worker -n 5 --no-pager
