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

---

*Both of these checks keep the infrastructure robust without exposing any new public‑facing services. They are pure alert/watchtower duties.*