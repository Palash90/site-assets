# Making GCP the Front Door: Automatic Failover Between blr-pi and bwn-pi

_In this post, GCP stops serving its own page and starts forwarding all public traffic to my home servers — `blr-pi` first, `bwn-pi` as the backup._

In the earlier posts, every endpoint served the same domain on its own road: IPv6 went direct to `blr-pi`, IPv4 went to GCP, and the Burdwan LAN took a local shortcut. GCP answered for itself.

Continuing the PART-4 analogy: GCP is the public gatehouse on the IPv4 road. But a gatehouse that only stands there is useless. When a visitor arrives, it should walk them to the right house — and if the first house is dark, to the second one instead.

That is what this post builds: GCP becomes a reverse proxy. All public IPv4 traffic lands on GCP, travels over WireGuard, and is served by `blr-pi`. If `blr-pi` is down, `bwn-pi` takes over automatically.

## The Plan

- GCP's nginx keeps terminating TLS for `home.palashkantikundu.in` on port 443.
- Instead of serving `/var/www/html`, it proxies to an `upstream` group of two WireGuard peers:
  - `blr-pi` (`10.66.66.5`) — primary.
  - `bwn-pi` (`10.66.66.6`) — `backup`.
- No new ports are opened. The Pis are only reachable over WireGuard, so this adds zero public attack surface.

## The Configuration

On the GCP VM, the vhost for the domain ends up looking like this:

```nginx
upstream home_backend {
    server 10.66.66.5:443 max_fails=2 fail_timeout=15s;   # blr-pi (primary)
    server 10.66.66.6:443 backup;                          # bwn-pi (fallback)
}

server {
    listen 80;
    listen 443 ssl;
    server_name home.palashkantikundu.in;

    ssl_certificate     /etc/letsencrypt/live/home.palashkantikundu.in/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/home.palashkantikundu.in/privkey.pem;

    location / {
        proxy_pass https://home_backend;
        proxy_ssl_server_name on;
        proxy_ssl_name home.palashkantikundu.in;
        proxy_ssl_verify off;              # the WireGuard tunnel is the trust boundary
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
```

Two details that are easy to get wrong:

- **The explicit `:443` on both `server` lines.** Without a port, nginx defaults the upstream to `:80`, and you end up speaking TLS to a plain-HTTP port. The symptom is an unhelpful `wrong version number` SSL error in the log — check the port nginx prints there before anything else.
- **`proxy_ssl_server_name` + `proxy_ssl_name`.** These send the hostname as SNI so the Pi serves the correct certificate for `home.palashkantikundu.in` instead of its default site.

How the failover behaves:

- Normal traffic goes to `blr-pi`.
- If a connection to `blr-pi` fails, that request is retried against `bwn-pi` transparently — the visitor never sees an error.
- After 2 failures within 15 seconds, nginx marks `blr-pi` down and sends everything straight to `bwn-pi`. When the window expires, it probes `blr-pi` again. Recovery is automatic; no one has to do anything.

## Verification

The Pis already carry `sub_filter` badges (`BLR PI` / `BWN PI`) from the previous post, so the served endpoint is visible in the page itself.

Primary path:

```shell
$ curl -4 https://home.palashkantikundu.in
<h1>BLR Pi</h1>
```

Failover test — stop nginx on `blr-pi` and request again:

```shell
$ ssh blr-pi 'sudo systemctl stop nginx'
$ curl -4 https://home.palashkantikundu.in
<h1>BWN Pi</h1>
```

Restore and confirm the probe brings `blr-pi` back after the `fail_timeout` window:

```shell
$ ssh blr-pi 'sudo systemctl start nginx'
$ curl -4 https://home.palashkantikundu.in
<h1>BLR Pi</h1>
```

GCP is now a true front door with automatic fallback.

## Honest Caveats

- **These are passive health checks.** Open-source nginx learns a backend is dead only from a failed *user* request. During an outage, one unlucky visitor may absorb the first failure before the retry to `bwn-pi` kicks in. Active, heartbeat-driven routing is the next step in this series.
- **Egress accounting.** Proxied traffic consumes GCP egress — as it always has on the IPv4 path. The planned file sync between the Pis will add a second, bulk stream on the same budget (Burdwan is CGNAT-only, so `blr-pi` ↔ `bwn-pi` replication must transit the GCP hub). Measure against the free-tier allowance before putting large services behind this.
- **The certificate on GCP is still a manual copy** (from the earlier post). It will not auto-renew; only the `blr-pi` copy does.

Next up: a heartbeat from each Pi to GCP over WireGuard, so GCP knows which home is alive *before* a visitor knocks — and can flip the routing without waiting for a failed request.