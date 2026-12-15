# PART-5 Planning Summary — 3-Zone Split-Horizon DNS

*Planning-only discussion. No code, no deployment. Just architecture notes.*

## Topology (as described)

Three client network zones with different routing:

| Zone | Client location | Target server | Transport |
|------|----------------|---------------|-----------|
| **Zone A** | BLR Home Network | BLR Pi (**blr-pi**) | Direct over IPv4 |
| **Zone B** | "bnw" network | "bnw" Pi | Direct over IPv4 |
| **Zone C** | Any other network (Internet) | GCP VM | Tunnel through WireGuard → available servers |

## Split-Horizon DNS Design for 3 Zones

The core idea: **same AAAA/A records, different answers based on query source IP.**

### DNS server logic (planning)

| Query source IP | A record (IPv4) | AAAA record (IPv6) |
|---|---|---|
| **BLR Home subnet** | `blr-pi` LAN IPv4 | `blr-pi` global IPv6 |
| **"bnw" subnet** | `bnw-pi` LAN IPv4 | `bnw-pi` global IPv6 |
| **Everything else (Internet)** | GCP VM public IP | GCP VM public IP |
| **Other domains** | Forward to upstream resolvers (1.1.1.1, 8.8.8.8) — only for known homeserver IPs (no open resolver) | — |

### Required changes to existing setup

1. **DNS server state** must track:
   - `blr-pi` latest WAN IPv4 + IPv6 (from heartbeats)
   - `bnw-pi` latest WAN IPv4 + IPv6 (from heartbeats)
   - GCP VM's own public IP (static or auto-detected)

2. **Heartbeat payload** must include which Pi sent it (identifier + addresses):
   ```json
   {
     "pi_id": "blr-pi",     // or "bnw-pi"
     "ipv6": "2405:201:...",
     "public_ipv4": "49.37...",
     "wifi_ipv4": "192.168.29.x"
   }
   ```

3. **GCP firewall** — must open UDP/TCP port 53 (currently only `tcp:443` is allowed). This is the main attack-surface question.

4. **DDNS** — GoDaddy AAAA record currently points to one IP. For 3 zones, you might want:
   - Keep single AAAA for the homeserver's global IPv6 (always reachable directly)
   - Or use GoDaddy's weighted/latency-based routing (if supported) — but that's a future step.

### Port 53: Attack surface?

**Yes, opening port 53 is a legitimate concern.** Here's the trade-off:

| Exposure | Risk | Mitigation |
|----------|------|------------|
| **UDP/TCP 53 open to 0.0.0.0/0** (all Internet) | - Potential for DNS amplification attacks<br>- Could be used as open resolver for cache poisoning<br>- Traffic from anywhere can query your internal Pi IPs | - Limit to specific source subnets if possible<br>- Use EDNS Client Subnet (ECS) only for known client ranges<br>- Rate-limit queries in the DNS software<br>- The `HomeResolver` already has a **no-open-resolver** guard: queries from IPs not in the homeserver's recent WAN list or the local LAN are refused (see `gcp_heartbeat_server.py` line 223: `if not (is_local_client or client == WG_PEER_IP): reply.header.rcode = RCODE.REFUSED`) |
| **UDP/TCP 53 open only to GCP network** | - Much smaller attack surface<br>- Only clients reaching GCP can resolve the domain | - Add GCP network CIDR to firewall source if you control it<br>- Still requires the DNS server to run on GCP |
| **Keep port 53 closed; use Split-Horizon via GCP nginx** | - No new surface<br>- All clients go through nginx/WireGuard → same routing | - Loses the "direct LAN" benefit for same-network clients<br>- Increases latency for local clients |

**The existing code's safety net:** The `HomeResolver._is_local_client()` method (line 175-191) explicitly refuses queries from IPs that aren't either:
- The direct UDP source (someone using this DNS server as their resolver), OR
- An EDNS Client Subnet covering one of the homeserver's recent WAN IPs

This means even if port 53 is open to the Internet, the server will **refuse** queries that don't have a legitimate reason to ask — i.e., it won't become a general-purpose open resolver.

### Planning checklist (no code)

- [ ] Confirm the "bnw" Pi exists and its network topology (is it another WireGuard endpoint? Different ISP?)
- [ ] Decide: Will the DNS server run on GCP, or on the homeserver itself? (Affects where port 53 opens)
- [ ] Decide: Will GoDaddy AAAA record point to the homeserver's global IPv6 (always direct), or to GCP?
- [ ] Decide heartbeat payload format (add `pi_id` field)
- [ ] If opening port 53 on GCP: review the existing `HomeResolver` no-open-resolver guard and decide if it's sufficient
- [ ] Sketch the 3-zone IP assignment (what subnets each Pi sits on, what the GCP public IP is)
- [ ] Note: This is **planning only** — no `apt install`, no `systemd` changes, no firewall rule additions, no code written yet.

### Next steps (your call)

- If you want to **flesh out the DNS logic** further (record types, TTLs, fallback behavior), I can sketch more.
- If you want to **discuss the firewall trade-offs** for port 53 in more detail, I can summarize the options.
- If you're ready to **move to a follow-up doc** that captures the decided plan, I can create one.

Let me know which direction you'd like to take this planning discussion.