# Split-Horizon DNS on a Home LAN to Avoid Cloud Egress

_In this post I set up a small DNS override on `bwn-pi` so the Burdwan LAN can resolve `home.palashkantikundu.in` to the local Pi, while keeping the public AAAA record intact._

After setting up GCP, the public side was in place: IPv6 (AAAA) went to BLR Pi and IPv4 (A) went to GCP.

However, when I am in Burdwan Network (where IPv6 is not available), the IPv4 traffic routes through GCP VM, which would cause network EGRESS. I wanted `home.palashkantikundu.in` to resolve to the local Pi (`bwn-pi`) for devices on that LAN, without changing the public DNS behavior.

Continuing the PART-4 analogy: this was the local shortcut. People already inside the Burdwan network get directions to the local door (`bwn-pi`) instead of going out to the public road.

This needed split-horizon DNS.

## The Constraint

The Burdwan router is a TP-Link Archer C6 for home use, which does not support custom DNS records out of the box. It can handle basic DHCP/DNS settings, but it does not provide real split-horizon DNS (different answers for the same domain based on network context). There are options to do so with `OpenWrt`, but I did not want to mess up with the router.

So, I chose a simpler path; to run DNS on `bwn-pi` and make Burdwan LAN clients use it.

## Step 1: Check the Current State on `bwn-pi`

First I checked where I was and what was already listening on port 53:

```shell
# On bwn-pi — confirm host and network
palash@bwn-pi:~ $ hostname
bwn-pi
palash@bwn-pi:~ $ ip -br addr
lo               UNKNOWN        127.0.0.1/8 ::1/128 
eth0             DOWN           
wlan0            UP             192.168.0.108/24 fe80::82f:4adc:89c5:1b8b/64 
wg0              UNKNOWN        10.66.66.6/32 fd42:42:42::6/128 
palash@bwn-pi:~ $ ip route
default via 192.168.0.1 dev wlan0 proto dhcp src 192.168.0.108 metric 600 
10.66.66.0/24 dev wg0 scope link 
192.168.0.0/24 dev wlan0 proto kernel scope link src 192.168.0.108 metric 600 
palash@bwn-pi:~ $ grep -v '^#' /etc/resolv.conf
nameserver 192.168.0.1
palash@bwn-pi:~ $ ss -ltnup | grep ':53 ' || echo "no listener on :53"
no listener on :53
```

So `bwn-pi` was on `192.168.0.108`, the router/gateway was `192.168.0.1`, and nothing was serving DNS on port 53.

## Step 2: Reserve the Pi's LAN IP

The DNS override should point to `192.168.0.108`. However, with DHCP that address might get changed, so I reserved it on the router first.

I took the `wlan0` MAC address from the Pi and added a DHCP reservation on the Burdwan router:

- **Device Name:** `bwn-pi`
- **MAC Address:** `XX-XX-XX-XX-XX-XX`
- **Reserved IP Address:** `192.168.0.108`

This made the target IP stable.

## Step 3: Host a Simple Test Page on `bwn-pi`

Like BLR Pi and GCP, I wanted `bwn-pi` to serve a small marker page so the local DNS override had something obvious to return.

I installed NGINX:

```shell
# On bwn-pi — install nginx
$ sudo apt update
$ sudo apt install -y nginx
```

Then I wrote a simple page and verified it locally:

```shell
# On bwn-pi — write and test the page
$ echo '<h1>BWN Pi</h1>' | sudo tee /var/www/html/index.html
<h1>BWN Pi</h1>
$ curl -sS http://127.0.0.1/
<h1>BWN Pi</h1>
```

`tee` prints the content back to the terminal, which is why the line appears before the `curl` output too.

## Step 4: Install `dnsmasq`

Then I installed `dnsmasq` on `bwn-pi`:

```shell
# On bwn-pi — install dnsmasq
$ sudo apt update
$ sudo apt install -y dnsmasq
```

After install, I checked that it started and was listening on port 53:

```shell
# On bwn-pi — confirm dnsmasq is running
$ sudo systemctl status dnsmasq --no-pager -l
...
Dec 15 23:54:00 bwn-pi systemd[1]: Started dnsmasq.service - dnsmasq - A lightweight DHCP and caching DNS server.

$ ss -ltnup | grep ':53 '
udp   UNCONN 0      0            0.0.0.0:53         0.0.0.0:*          
udp   UNCONN 0      0                  *:53               *:*          
tcp   LISTEN 0      32           0.0.0.0:53         0.0.0.0:*          
tcp   LISTEN 0      32              [::]:53            [::]:*  
```

It was running. No Burdwan LAN client was using it yet, because the router DHCP still pointed clients to `192.168.0.1`.

## Step 5: Configure a DNS-Only Override

I wanted `dnsmasq` to do only one job: answer DNS. It must not serve DHCP.

I also wanted the override to be explicit:

- forward normal DNS queries upstream to the router (`192.168.0.1`)
- resolve `home.palashkantikundu.in` to `192.168.0.108` on this network
- keep AAAA behavior as-is (do not force an empty IPv6 answer)

So I created a small config file:

```shell
# On bwn-pi — create a DNS-only split-horizon config
$ sudo tee /etc/dnsmasq.d/split-horizon.conf >/dev/null <<'EOF'
# DNS only (never serve DHCP)
no-dhcp-interface=*

# Explicit upstream (avoid loops/resolv.conf surprises)
no-resolv
server=192.168.0.1

# Split-horizon override
address=/home.palashkantikundu.in/192.168.0.108
EOF
```

The important detail is `address=/home.palashkantikundu.in/192.168.0.108`. It gives the local A record for Burdwan. This rule also matches subdomains of `home.palashkantikundu.in`. I intentionally did **not** block AAAA, because the public IPv6 path is still part of the design.

## Step 6: Validate and Test Locally

Before touching the router, I validated the config and restarted `dnsmasq`:

```shell
# On bwn-pi — validate and restart
$ sudo dnsmasq --test
$ sudo systemctl restart dnsmasq
$ sudo systemctl status dnsmasq --no-pager -l
```

Then I tested both the override and normal upstream resolution:

```shell
# On bwn-pi — test DNS locally
$ sudo apt install -y dnsutils
$ dig @127.0.0.1 home.palashkantikundu.in +short
192.168.0.108
$ dig @127.0.0.1 google.com +short
142.250.146.138
142.250.146.100
142.250.146.102
142.250.146.139
142.250.146.101
142.250.146.113
```

The local name resolved to the Pi's LAN IP, and normal domains still resolved through upstream DNS.

I also confirmed `dnsmasq` answered on the Pi's LAN and WireGuard addresses:

```shell
# On bwn-pi — confirm it answers on non-loopback addresses
$ dig @192.168.0.108 home.palashkantikundu.in +short
192.168.0.108
$ dig @10.66.66.6 home.palashkantikundu.in +short
192.168.0.108
```

## Step 7: Point the Router DHCP DNS to `bwn-pi`

Once local tests passed, I changed the Burdwan router's DHCP DNS settings:

- **Primary DNS:** `192.168.0.108` (`bwn-pi`)
- **Secondary DNS:** `1.1.1.1`

This means new/renewed LAN clients will use `bwn-pi` for DNS.

There is a tradeoff here. With a public secondary DNS, some clients may occasionally query `1.1.1.1` and receive the public answer for `home.palashkantikundu.in` instead of the local one. That can make split-horizon behavior intermittent. The cleaner setup would be to use only the Pi as DNS (or make the secondary the Pi as well, if the router allows it). For this first pass, I kept the router change small and noted the caveat.

## Step 8: Renew DHCP on `bwn-pi`

I had no other Burdwan LAN device available to test from. The only machine I could use was `bwn-pi` itself (accessed over WireGuard).

Before renewing, I checked which service managed Wi-Fi:

```shell
# On bwn-pi — check network manager
$ ps aux | grep -E 'dhcpcd|NetworkManager|dhclient|systemd-networkd' | grep -v grep
root       13447  0.0  1.0 342092 19944 ?        Ssl  Dec15   0:01 /usr/sbin/NetworkManager --no-daemon
$ nmcli dev status 2>/dev/null || true
DEVICE         TYPE       STATE                   CONNECTION  
wlan0          wifi       connected               <wifi-ssid>
lo             loopback   connected (externally)  lo          
wg0            wireguard  connected (externally)  wg0         
p2p-dev-wlan0  wifi-p2p   disconnected            --          
eth0           ethernet   unavailable             --  
```

`NetworkManager` was managing `wlan0`. Renewing the connection could briefly interrupt the network, but SSH was going over WireGuard and the LAN IP was reserved.

I reactivated the connection:

```shell
# On bwn-pi — renew/apply the connection
$ sudo nmcli con up id "<wifi-ssid>"
Connection successfully activated (D-Bus active path: /org/freedesktop/NetworkManager/ActiveConnection/4)
```

The session survived.

## Step 9: Verify the Result

After reconnecting, `bwn-pi` picked up the new DNS settings:

```shell
# On bwn-pi — confirm resolver and lookup result
$ grep -v '^#' /etc/resolv.conf
nameserver 192.168.0.108
nameserver 1.1.1.1
$ nslookup home.palashkantikundu.in
Server:		192.168.0.108
Address:	192.168.0.108#53

Name:	home.palashkantikundu.in
Address: 192.168.0.108
Name:	home.palashkantikundu.in
Address: 2405:201:d020:1032:8aa2:9eff:febe:6a3b
```

This was the result I wanted:

- the Burdwan DNS server was `bwn-pi` (`192.168.0.108`)
- `home.palashkantikundu.in` resolved locally to `192.168.0.108` (A record)
- the AAAA record was still present

Finally, a quick end-to-end check from `bwn-pi`:

```shell
# On bwn-pi — resolve and fetch via the local name
$ curl -sS http://home.palashkantikundu.in
<h1>BWN Pi</h1>
```

The domain resolved locally and hit the Burdwan Pi's NGINX page.

Keeping AAAA was intentional. The local IPv4 override makes the Burdwan LAN take the local path, while IPv6 remains available as part of the broader dual-stack setup.

## Step 10: Add HTTPS on `bwn-pi`

The page worked over HTTP, but BLR Pi and GCP were already serving `home.palashkantikundu.in` over HTTPS. To keep `bwn-pi` consistent, I copied the same certificate from `blr-pi`.

First I created the certificate directory on `bwn-pi`:

```shell
# On bwn-pi — create the certificate directory
$ sudo mkdir -p /etc/letsencrypt/live/home.palashkantikundu.in
$ sudo ls -la /etc/letsencrypt/live/home.palashkantikundu.in
```

Then I copied `fullchain.pem` and `privkey.pem` directly from `blr-pi` to `bwn-pi` over SSH (without pasting the key anywhere), and set permissions:

```shell
# On bwn-pi — after copying certs from blr-pi
$ sudo ls -l /etc/letsencrypt/live/home.palashkantikundu.in/
total 12
-rw-r--r-- 1 root root 4821 Dec 16 00:24 fullchain.pem
-rw------- 1 root root  241 Dec 16 00:26 privkey.pem
```

> Note: like GCP in the [previous post](https://palashkantikundu.in/content/routing-traffic-via-gcp), this certificate is copied manually. `bwn-pi` will not renew it automatically — only the `blr-pi` copy renews.

Next I added an NGINX site config for `home.palashkantikundu.in`:

```shell
# On bwn-pi — create the site config
$ sudo tee /etc/nginx/sites-available/home >/dev/null <<'EOF'
server {
    listen 80;
    listen 443 ssl;
    server_name home.palashkantikundu.in;

    ssl_certificate     /etc/letsencrypt/live/home.palashkantikundu.in/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/home.palashkantikundu.in/privkey.pem;

    root /var/www/html;
    index index.html;
}
EOF

$ sudo ln -sfn /etc/nginx/sites-available/home /etc/nginx/sites-enabled/home
```

Then validated, reloaded, and verified:

```shell
# On bwn-pi — validate config
$ sudo nginx -t
nginx: the configuration file /etc/nginx/nginx.conf syntax is ok
nginx: configuration file /etc/nginx/nginx.conf test is successful

# On bwn-pi — reload and confirm ports
$ sudo systemctl reload nginx
$ sudo ss -lntp | grep nginx
LISTEN 0      511          0.0.0.0:443       0.0.0.0:*    users:(("nginx",pid=31769,fd=17),("nginx",pid=31768,fd=17),("nginx",pid=31767,fd=17),("nginx",pid=31766,fd=17),("nginx",pid=31585,fd=17))
LISTEN 0      511          0.0.0.0:80        0.0.0.0:*    users:(("nginx",pid=31769,fd=5),("nginx",pid=31768,fd=5),("nginx",pid=31767,fd=5),("nginx",pid=31766,fd=5),("nginx",pid=31590,fd=5),("nginx",pid=31589,fd=5),("nginx",pid=31588,fd=5),("nginx",pid=31587,fd=5),("nginx",pid=31585,fd=5))
LISTEN 0      511             [::]:80           [::]:*    users:(("nginx",pid=31769,fd=6),("nginx",pid=31768,fd=6),("nginx",pid=31767,fd=6),("nginx",pid=31766,fd=6),("nginx",pid=31590,fd=6),("nginx",pid=31589,fd=6),("nginx",pid=31588,fd=6),("nginx",pid=31587,fd=6),("nginx",pid=31585,fd=6))
```

Finally, end-to-end checks with the real hostname:

```shell
# On bwn-pi — HTTPS and HTTP both resolve locally
$ curl -sS https://home.palashkantikundu.in
<h1>BWN Pi</h1>
$ curl -sS http://home.palashkantikundu.in
<h1>BWN Pi</h1>
```

At this point, all three endpoints (`blr-pi`, GCP, and `bwn-pi`) could serve the same domain name with the same certificate.

From an external client, the public IPv4 path still reached GCP:

```shell
# On the laptop — IPv4 goes to GCP
$ curl -4 https://home.palashkantikundu.in
<h1>GCP</h1>
```

## Step 11: Add a Small Environment Badge

Because the same domain can be served by different endpoints, I wanted a small visual marker so I can tell which endpoint responded. NGINX can inject this with `sub_filter` without changing the backend app.

I updated the test HTML to be a full document:

```html
<html>
<body>
<h1>BWN Pi</h1>
</body>
</html>
```

Then added a simple badge injection in `/etc/nginx/sites-available/home`:

```nginx
server {
    listen 80;
    listen 443 ssl;
    server_name home.palashkantikundu.in;

    ssl_certificate     /etc/letsencrypt/live/home.palashkantikundu.in/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/home.palashkantikundu.in/privkey.pem;

    root /var/www/html;
    index index.html;
    
    sub_filter_once on;
    sub_filter '</body>' '<div style="position:fixed;bottom:0;left:0;right:0;padding:6px 10px;font:12px/1.4 sans-serif;text-align:center;z-index:99999;background:#f59e0b;color:#111;">BWN PI</div></body>';
}
```

After reload, the badge appeared in the HTML response for that site:

```shell
# On bwn-pi — verify the injected badge
$ curl -sS -H 'Host: home.palashkantikundu.in' http://127.0.0.1/
<html>
<body>
<h1>BWN Pi</h1>
<div style="position:fixed;bottom:0;left:0;right:0;padding:6px 10px;font:12px/1.4 sans-serif;text-align:center;z-index:99999;background:#f59e0b;color:#111;">BWN PI</div></body>
</html>
```

The same pattern can be used on `blr-pi` and GCP with different labels/colors. When NGINX sits in front of Nextcloud or another web app later, the same `sub_filter` idea can mark which endpoint served the response (for proxied apps, `proxy_set_header Accept-Encoding "";` may also be needed so NGINX can modify the HTML).

And following is the finl result with two browsers connecting from two networks (using SOCKS proxy):

![Split Horizon Test](https://palash90.github.io/site-assets/blogs/building-cloud/split_horizon.png "Split Horizon Test")

## Notes

- This setup makes the Burdwan LAN depend on `bwn-pi` for DNS. If `bwn-pi` is down, DNS for that LAN will degrade.
- A public secondary DNS (`1.1.1.1`) can bypass split-horizon for this hostname on some lookups. If strict local resolution matters more, the secondary should also be `192.168.0.108`.
- I did not expose DNS publicly for this. The `dnsmasq` service is only meant for local/network use.
- The certificate on `bwn-pi` is a manual copy (same as GCP). When `blr-pi` renews the cert, `bwn-pi` and GCP will need fresh copies.
- The same pattern can be repeated on the Bangalore network later, with that network's own Pi and local IP mapping, so Bangalore LAN can resolve to `blr-pi` the same way Burdwan LAN now resolves to `bwn-pi`.
- With local split-horizon in place on both home networks, the same domain can take a local path in Burdwan/Bangalore and the public path (GCP/IPv6) from everywhere else.
