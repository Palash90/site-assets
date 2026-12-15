# PART-7 Planning Summary — Heartbeat and Dynamic Routing

*Planning-only notes. No code, no deployment.*

## Goal

Use GCP as the public front door for `home.palashkantikundu.in` and route requests to an available home server:

- prefer `blr-pi`
- fall back to `bwn-pi` when `blr-pi` is unavailable
- if neither is available, serve a local fallback/error page from GCP

**Scope for PART-7:** prove the routing/failover with the existing simple marker pages (`GCP` / `BLR PI` / `BWN PI`). Stateful services (Nextcloud/Immich) need replicated data (files + DB) before real failover makes sense; keep that out of PART-7.

## What is already done (from PART-6)

- Burdwan (`bwn`) local split-horizon is set up: `bwn-pi` runs `dnsmasq`, router DHCP points Burdwan LAN clients to it, and `home.palashkantikundu.in` resolves locally to `bwn-pi`.
- `bwn-pi`, `blr-pi`, and GCP can all serve the same domain with the same certificate.
- Public DNS/traffic path remains as designed (A/AAAA/public routing handled outside this local split-horizon).

## Routing shape (candidate)

- GCP NGINX proxies normal traffic (`/`) to a backend upstream.
- `/servers/` stays on GCP (dashboard, read-only first).
- Heartbeat/API endpoints are served on a separate listener bound to `10.66.66.1` (WireGuard interface), so they are unreachable from the public interface.
- Heartbeats flow from Pis to GCP over WireGuard.

Basic NGINX failover is possible with `upstream` + `backup` + passive health checks. Active heartbeat-driven routing needs a small service that rewrites an upstream include and runs `nginx -s reload` when the healthy set changes (reloads are graceful at this scale). Open-source NGINX does not provide active health checks by itself.

## Heartbeat (to design)

Each Pi sends a small heartbeat to GCP over WireGuard. Since GCP is no longer handling DNS, the heartbeat does not need to advertise public IPv4/IPv6. Candidate payload:

```json
{
  "pi_id": "blr-pi",
  "status": "up",
  "services": ["nginx", "nextcloud", "authentik"],
  "disk": { "used_pct": 42 },
  "cpu": { "used_pct": 18 },
  "gpu": { "used_pct": 0 },
  "ts": "..."
}
```

Notes:
- Drop `wg_ip` from payload: GCP already sees the source address on `wg0`.
- Keep `gpu` in the payload (PC will not be directly connected to the internet; it will route through the Pi).
- `services` is for dashboard/future routing decisions (e.g. `nextcloud`, `authentik`, other apps). Routing in PART-7 only needs `status` + staleness.
- Staleness uses GCP's receive time, not the client's `ts` (avoids Pi clock drift). At a 5s interval, mark a Pi stale after 3 missed beats (~15s).
- Planned cadence: every 5 seconds from 2 servers (24 requests/min total) — trivial for a GCP VM and WireGuard path; no special GCP rate limit should apply. Real limits to watch are VM egress/bandwidth by machine type and any app-level limits we add ourselves.

GCP stores the latest state and exposes it to the dashboard/API. The exact fields can be trimmed to what routing/monitoring actually needs.

## Open decisions

- [ ] Heartbeat endpoint shape and auth (WG-only baseline + per-Pi token, so a compromised spoke like the phone can't spoof `blr-pi`).
- [ ] Heartbeat interval and stale threshold (planned: every 5s; stale after 3 missed beats, ~15s, based on GCP receive time).
- [ ] Backend selection logic (static primary/backup vs heartbeat-aware).
- [ ] Whether failover is passive NGINX only or active config/state driven (small service rewrites upstream include + `nginx -s reload`).
- [ ] Dashboard/API scope: status only first; service start/stop later (fixed commands only, logged, explicit confirmation).
- [ ] Fallback page/behavior on GCP when no backend is healthy.
- [ ] Stateful failover for Nextcloud/Immich: requires replicated data (files + DB), or fallback serves stale/empty instance. Keep PART-7 scoped to marker pages.
- [ ] Data sync (big change): design a 3-way file sync between `blr-pi` HDD, `bwn-pi` HDD, and PC SSD (sync tool, conflict handling, source of truth, what data/DBs are included).
- [ ] Egress cost: proxying all IPv4 traffic through GCP reintroduces the cost PART-6 avoided; Immich uploads/downloads can make it large. Measure before putting real services behind it.
- [ ] Bangalore-side local split-horizon (optional; AAAA already reaches `blr-pi` for IPv6 clients).

## Suggested order (for the post/implementation)

1. Static primary/backup upstream with passive checks, proven with `X-Served-By`.
2. Heartbeat sender (systemd unit on each Pi) and receiver on GCP `wg0`.
3. Dashboard at `/servers/` (read-only).
4. No-backend-healthy fallback page on GCP.

## After PART-7 (future)

As noted in PART-4, the door is only the first layer. All the GCP, `bwn-pi`, and `blr-pi` setup so far was about reaching the doors. The next layer is the lock and key: who can enter, and where they are allowed to go once inside.

- **AuthN/AuthZ:** the lock and key — who can access, and what they can access.
- **Rate limiting / abuse protection:** consider when exposing auth/public service endpoints (not needed for WG-only heartbeat in PART-7).
- **Actual services:** Nextcloud / Immich behind the routed entry point (after data-replication/failover semantics are solved).

## Notes

- Keep management/heartbeat surfaces off the public internet. Prefer a separate listener bound to `10.66.66.1` over `allow/deny` on the public 443 server block.
- Add a simple per-Pi token on top of WG-only for heartbeat/API auth.
- Do not expose arbitrary command execution; if service control is added, restrict to an allowlisted set of actions.
