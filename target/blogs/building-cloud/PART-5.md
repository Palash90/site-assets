# Handling Traffic using GCP

_In this post I host a second test page on GCP, give it HTTPS, and open the firewall so IPv4 reaches GCP while IPv6 reaches the BLR Pi._

In the earlier posts, I hosted a simple page on the BLR Pi and secured it. In this post, I host another simple page on GCP and enable HTTPS on it, completing the dual-stack split.

## Hosting a Simple HTML Page using NGINX

On the GCP Server, I had to install NGINX to handle the services:

```shell
# On GCP — install NGINX
$ sudo apt install nginx -y
Installing:                     
  nginx

Summary:
  Upgrading: 0, Installing: 1, Removing: 0, Not Upgrading: 6
  Download size: 614 kB
  Space needed: 1593 kB / 5118 MB available
```

This installed NGINX.

On the next step, I wrote the simple HTML page to host:

```shell
# On GCP — write the page
$ echo '<h1>GCP</h1>' | sudo tee /var/www/html/index.html
<h1>GCP</h1>
```

Then, I added the following block to enable port 80:

```shell
# On GCP — create the HTTP vhost
$ sudo tee /etc/nginx/sites-enabled/home <<'EOF'
server {
    listen 80;
    server_name home.palashkantikundu.in;
    root /var/www/html;
    index index.html;
}
EOF
server {
    listen 80;
    server_name home.palashkantikundu.in;
    root /var/www/html;
    index index.html;
}
```

`tee` prints the block back to the terminal, which is why it appears twice — the file contains it once.

And enabled NGINX:

```shell
# On GCP — enable and start NGINX
$ sudo systemctl enable --now nginx
Synchronizing state of nginx.service with SysV service script with /usr/lib/systemd/systemd-sysv-install.
Executing: /usr/lib/systemd/systemd-sysv-install enable nginx

# On GCP — validate and reload
$ sudo nginx -t && sudo systemctl reload nginx
nginx: the configuration file /etc/nginx/nginx.conf syntax is ok
nginx: configuration file /etc/nginx/nginx.conf test is successful
```

Then verified NGINX is actually listening:

```shell
# On GCP — confirm nginx is listening (expect :80)
$ sudo ss -lntp | grep nginx
LISTEN 0      511          0.0.0.0:80         0.0.0.0:*    users:(("nginx",pid=407954,fd=5),("nginx",pid=407953,fd=5),("nginx",pid=407779,fd=5))
```

And verified the NGINX setup is working:

```shell
# On GCP — test locally with the domain's Host header
$ curl -sS -H 'Host: home.palashkantikundu.in' http://127.0.0.1/
<h1>GCP</h1>
```

I ran the following command from Blr Pi to ensure it's available out of the machine too:

```shell
# On blr-pi — test the GCP page over WireGuard
$ curl 10.66.66.1
<h1>GCP</h1>
```

This completed the NGINX setup.

## Enabling the Front Door Access to GCP

As I mentioned in my last post that I enabled front door access to my BLR Pi with IPv6. The same needs to be done for GCP too. To do this, first I copied the certificate from Blr Pi (there is another way too, which I will explore later).

> CAUTION: This section explores certificates. Take extra care with this section if you are following the commands.
>
> Never paste a private key into a chat, gist, or issue. Paste it only into a terminal session on the destination machine.

First make a directory in GCP to store the certificate:

```shell
# On GCP — create the certificate directory
$ sudo mkdir -p /etc/letsencrypt/live/home.palashkantikundu.in

# On GCP — empty for now
$ ls /etc/letsencrypt/live/home.palashkantikundu.in

```

Then read the certificate chain from Blr Pi:

```shell
# On blr-pi — read the public certificate chain
$ sudo cat /etc/letsencrypt/live/home.palashkantikundu.in/fullchain.pem
-----BEGIN CERTIFICATE-----
...
```

And wrote a new file with the whole content of the `.pem` from earlier step in GCP:

```shell
# On GCP — paste the chain into the new file
$ sudo nano /etc/letsencrypt/live/home.palashkantikundu.in/fullchain.pem


```

Similarly copied the private key as well from Blr Pi to GCP:

```shell
# On blr-pi — read the private key (never share it)
$ sudo cat /etc/letsencrypt/live/home.palashkantikundu.in/privkey.pem
```

```shell
# On GCP — paste the key into the new file
sudo nano /etc/letsencrypt/live/home.palashkantikundu.in/privkey.pem
```

Then set permissions on both:

```shell
# On GCP — restrict permissions and list the files
sudo chmod 644 /etc/letsencrypt/live/home.palashkantikundu.in/fullchain.pem && sudo chmod 600 /etc/letsencrypt/live/home.palashkantikundu.in/privkey.pem && sudo ls -l /etc/letsencrypt/live/home.palashkantikundu.in/
total 12
-rw-r--r-- 1 root root 4821 Dec  1 16:40 fullchain.pem
-rw------- 1 root root  241 Dec  1 16:43 privkey.pem  
```

> Note: this certificate was copied manually, so GCP will not renew it automatically — only the blr-pi copy renews.

Now I had to point nginx to the certificate for ssl entry. To do this, I replaced the content of the existing file with the following:

```shell
# On GCP — open the existing vhost
$ sudo nano /etc/nginx/sites-enabled/home # This opens the existing file which was created in last section
```

Then replaced the whole content with the following:

```nginx
# On GCP — nginx site config
server {
    listen 80;
    listen 443 ssl;
    server_name home.palashkantikundu.in;

    # Certificate used to prove the domain's identity
    ssl_certificate     /etc/letsencrypt/live/home.palashkantikundu.in/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/home.palashkantikundu.in/privkey.pem;

    # Same static page as before
    root /var/www/html;
    index index.html;
}
```

Once done, I validated and reloaded NGINX:

```shell
# On GCP — validate and reload with TLS
$ sudo nginx -t && sudo systemctl reload nginx
nginx: the configuration file /etc/nginx/nginx.conf syntax is ok
nginx: configuration file /etc/nginx/nginx.conf test is successful
```

Then same confirmation drill:

```shell
# On GCP — confirm 80 and 443 are listening
$ sudo ss -lntp | grep nginx
LISTEN 0      511          0.0.0.0:443        0.0.0.0:*    users:(("nginx",pid=408712,fd=8),("nginx",pid=408711,fd=8),("nginx",pid=407779,fd=8))
LISTEN 0      511          0.0.0.0:80         0.0.0.0:*    users:(("nginx",pid=408712,fd=5),("nginx",pid=408711,fd=5),("nginx",pid=407779,fd=5))
```

Then from another machine on WireGuard Hub, I confirmed the 443 connection:

```shell
# On the laptop — test HTTPS over WireGuard with the real hostname
$ curl --resolve home.palashkantikundu.in:443:10.66.66.1 https://home.palashkantikundu.in/
<h1>GCP</h1>
```

The last part was to enable the same publicly over internet. To do that, I tweaked the GCP Firewall to allow 443:

- **Name:** `allow-https-gcp`
- **Direction / Action:** Ingress / Allow
- **Source:** `0.0.0.0/0`
- **Protocols and ports:** `tcp:443`
- **Targets:** All instances in the network
- **Priority:** `1000`

That's it to get the split working. Now final test:

```shell
# On the laptop — IPv6 goes to BLR Pi
$ curl https://home.palashkantikundu.in
<h1>BLR Pi</h1>

# On the laptop — IPv4 goes to GCP
$ curl -4 https://home.palashkantikundu.in
<h1>GCP</h1>
```

Continuing the PART-4 analogy: the gate was already in place. This step added a public gatehouse on the IPv4 road (GCP), while IPv6 kept the direct road to `blr-pi`. Same house name, different roads depending on where the visitor came from.
