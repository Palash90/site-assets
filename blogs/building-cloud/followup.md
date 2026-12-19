# Post-deployment Alerts & Housekeeping

Things to keep an eye on after the initial setup.

## IPv6 prefix changes

- **Risk:** Your ISP may refresh the native IPv6 prefix. The GoDaddy AAAA record will update via the DDNS script, but the router’s IPv6 firewall rules (PART-3.md) remain pinned to the old address, breaking inbound HTTPS over IPv6.
- **Alert mechanism:**
  - Schedule a monthly check (cron or task) that compares the current Pi IPv6 address against the value stored in the GoDaddy DNS record.
  - If they differ, trigger a notification (email/Slack) and automatically re-apply the router IPv6 Allow rules for HTTP/HTTPS with the new prefix.
  - Example skeleton script:

    ```shell
    #!/shell
    current_ip=$(/sbin/ip -6 addr show dev <WAN-iface> | grep inet6 | grep -v fd | awk '{print $2}' | cut -d/ -f1)
    dns_ip=$(curl -s "https://api.godaddy.com/v1/domains/home.palashkantikundu.in/records/AAAA/home" -H "Authorization: sso-key $GD_KEY:$GD_SECRET" | jq -r '.[0].data')
    if [ "$current_ip" != "$dns_ip" ]; then
      echo "IPv6 prefix changed: $current_ip -> $dns_ip" | mail -s "IPv6 alert" palash@example.com
      # TODO: re-apply router firewall rules API call here
    fi
    ```

- **Action items:**
  - [ ] Add a cron job (`0 9 1 * * /path/to/ipv6-check.sh`) to run on the 1st of each month.
  - [ ] Document the script in this repo and store any required API keys in a secrets manager (not in plain sight).
  - [ ] Consider a more robust solution (e.g., Dynamic DNS provider that supports prefix delegation tracking) for the future.

## Certificate changes / renewal

- **Risk:** The manually copied `fullchain.pem` / `privkey.pem` on GCP will not auto-renew. If the certificate expires, HTTPS traffic over IPv4 will break.
- **Alert mechanism:**
  - Set up a monitoring check that validates the certificate's expiry date and fires an alert well before expiry (e.g., 30 days out).
  - Example skeleton script:

    ```shell
    #!/shell
    expires=$(openssl x509 -in /etc/letsencrypt/live/home.palashkantikundu.in/fullchain.pem -noout -enddate | cut -d= -f2)
    now=$(date +%s)
    expiry_epoch=$(date -d "$expires" +%s)
    days_left=$(( (expiry_epoch - now) / 86400 ))
    if [ "$days_left" -lt 30 ]; then
      echo "GCP certificate expires in $days_left days" | mail -s "SSL alert" palash@example.com
    fi
    ```

- **Action items:**
  - [ ] Add a cron job (`0 8 * * * /path/to/cert-check.sh`) to run daily.
  - [ ] If automatic renewal ever becomes required, migrate to a ACME-friendly DNS provider or a certificate vendor that supports scheduled renewal.
  - [ ] Record the manual copy procedure in this file so a future operator can repeat it if needed.

## Front-Door Failure Witness (GCP Down, No IPv6 Path)

- **Risk:** If GCP is down *and* the phone has no usable IPv6 path (carrier/Wi-Fi without IPv6, or the stale router-prefix case above), all remote access fails silently: the Immich app stalls its sync, the domain won't load. No data is lost — uploads resume when a path returns — but nothing proactively says so. The same blindness applies if `blr-pi`'s own internet or power dies: the inside-out view disappears with it.
- **Guiding rule:** the notification path must not share the failure domain of what it monitors. Anything alerted via GCP, the WireGuard mesh, or the IPv6-only home path goes blind exactly when it is needed.
- **Alert mechanism (two independent witnesses):**
  1. **Outside-in:** a free external uptime monitor (UptimeRobot / healthchecks.io / Betha) checks `https://home.palashkantikundu.in` from the public internet and pushes to the phone. Two checks: one that exercises the IPv4 path (A record → GCP) and one for the IPv6 path (AAAA → `blr-pi`). Caveat: many shared monitors resolve over IPv4 by default — verify the IPv6 check actually traverses IPv6 (e.g. Betha, or a probe from an IPv6-capable vantage point).
  2. **Inside-out:** `blr-pi` detects "hub not answering" locally and alerts through an external channel (Telegram Bot API, email, or ntfy.sh). The Pi already has an independent outbound path — the DDNS service calls GoDaddy directly (PART-3). Skeleton:

     ```shell
     #!/shell
     # Alert if the GCP hub's last WireGuard handshake goes stale
     peer_gcp="10.66.66.1"
     stale_after=90   # seconds; well above a normal keepalive interval
     last=$(wg show wg0 latest-handshakes | awk -v p="$peer_gcp" '$1 ~ p {print $2}')
     now=$(date +%s)
     if [ -z "$last" ] || [ $((now - last)) -gt "$stale_after" ]; then
       curl -s -d "blr-pi: WG hub stale (last handshake ${last:-never}s ago)" \
         "ntfy.sh/$NTFY_TOPIC"
     fi
     ```

     This dovetails with PART-7: once heartbeats exist, the same detection becomes "no ACK from the hub" semantics.
- **Action items:**
  - [ ] Set up the external uptime monitor with push to the phone — target: before vacation, alongside the Immich go-live
  - [ ] Add both path checks (IPv4 → GCP, IPv6 → `blr-pi`); confirm the IPv6 check really uses IPv6
  - [ ] Implement the hub-stale detector on `blr-pi` as a systemd timer (or fold it into the PART-7 heartbeat)
  - [ ] Test both alerts end-to-end: stop nginx on GCP (or drop the `allow-https-gcp` firewall rule) → confirm the push arrives; temporarily block the router's IPv6 allow rule → confirm the IPv6 check fails over
  - [ ] Keep alert topics/credentials out of the repo (env-file substitution, same as the DDNS keys)

---

*These checks keep the infrastructure robust without exposing any new public‑facing services. They are pure alert/watchtower duties.*