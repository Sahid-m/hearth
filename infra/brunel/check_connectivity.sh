#!/usr/bin/env bash
# Checks whether Hearth's topology works on brunel-gpu:
#   A) direct inbound over Tailscale to a user-space port
#   B) SSH local port-forward (Mac -> brunel, uses only the existing SSH connection)
#   C) outbound HTTPS from brunel to the APIs/model hubs we need
#   D) GPU visibility for an unprivileged process
set -u
HOST=${HOST:-brunel-gpu}
IP=${IP:-100.104.21.56}
PORT=${PORT:-8787}
LPORT=${LPORT:-18787}
pass(){ printf "  \033[32mPASS\033[0m %s\n" "$1"; }
fail(){ printf "  \033[31mFAIL\033[0m %s\n" "$1"; }

echo "== 0. SSH reachability"
ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" true && pass "ssh $HOST" || { fail "ssh $HOST"; exit 1; }

echo "== start a throwaway HTTP server on brunel :$PORT (auto-exits after 90s)"
ssh -o BatchMode=yes "$HOST" "cd /tmp && (timeout 90 python3 -m http.server $PORT --bind 0.0.0.0 >/tmp/hearth_conn_test.log 2>&1 &) ; sleep 1; ss -ltn 2>/dev/null | grep -q ':$PORT ' && echo listening || echo not-listening"

echo "== A. direct inbound via Tailscale ($IP:$PORT)"
if curl -s -m 6 -o /dev/null -w "%{http_code}" "http://$IP:$PORT/" | grep -q 200; then pass "direct Tailscale inbound works"; DIRECT=1; else fail "direct Tailscale inbound blocked"; DIRECT=0; fi

echo "== B. SSH tunnel (localhost:$LPORT -> brunel:127.0.0.1:$PORT)"
ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -f -N -L "$LPORT:127.0.0.1:$PORT" "$HOST"
sleep 1
if curl -s -m 6 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$LPORT/" | grep -q 200; then pass "SSH tunnel works"; TUNNEL=1; else fail "SSH tunnel failed"; TUNNEL=0; fi
pkill -f "ssh .* -L $LPORT:127.0.0.1:$PORT" 2>/dev/null

echo "== C. outbound HTTPS from brunel"
ssh -o BatchMode=yes "$HOST" 'for u in https://api.openai.com/v1/models https://api.anthropic.com/v1/messages https://generativelanguage.googleapis.com https://huggingface.co https://pypi.org/simple/ https://download.pytorch.org/whl/ https://github.com; do c=$(curl -s -m 8 -o /dev/null -w "%{http_code}" "$u"); [ "$c" != "000" ] && echo "  PASS $u ($c)" || echo "  FAIL $u (no connection)"; done'

echo "== D. GPU visibility (unprivileged)"
ssh -o BatchMode=yes "$HOST" 'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader | head -8'

echo "== cleanup"
ssh -o BatchMode=yes "$HOST" "pkill -u \$USER -f '[h]ttp.server $PORT' 2>/dev/null; echo done"

echo
echo "== VERDICT"
if [ "$DIRECT" = 1 ]; then echo "  Clients can hit http://$IP:<port> directly over Tailscale."
elif [ "$TUNNEL" = 1 ]; then echo "  No direct inbound. Use an SSH tunnel: ssh -N -L 8787:127.0.0.1:8787 -L 8080:127.0.0.1:8080 $HOST"; echo "  then point Claude Code at http://127.0.0.1:8787"
else echo "  Neither path works. Run the gateway on the Mac and call brunel only via outbound SSH."; fi
