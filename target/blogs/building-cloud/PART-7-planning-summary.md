# PART-7 Planning Summary — Heartbeat and Dynamic Routing

*Planning-only notes. No code, no deployment.*

## Goal

Use GCP as the public front door for `home.palashkantikundu.in` and route requests to an available home server:

- prefer `blr-pi`
- fall back to `bwn-pi` when `blr-pi` is unavailable
- if neither is available, serve a local fallback/error page from GCP

## What is already done (from PART-6)

- Burdwan (`bwn`) local split-horizon is set up: `bwn-pi` runs `dnsmasq`, router DHCP points Burdwan LAN clients to it, and `home.palashkantikundu.in` resolves locally to `bwn-pi`.
- `bwn-pi`, `blr-pi`, and GCP can all serve the same domain with the same certificate.
- Public DNS/traffic path remains as designed (A/AAAA/public routing handled outside this local split-horizon).

## Routing shape (candidate)

- GCP NGINX proxies normal traffic (`/`) to a backend upstream.
- `/servers/` stays on GCP (dashboard).
- `/servers/api/...` (or `/api`) stays on GCP and is WireGuard-only.
- Heartbeats flow from Pis to GCP over WireGuard.

Basic NGINX failover is possible with `upstream` + `backup` + passive health checks. Active heartbeat-driven routing would need a small control plane (or config generation) later.

## Heartbeat (to design)

Each Pi sends a small heartbeat to GCP over WireGuard. Since GCP is no longer handling DNS, the heartbeat does not need to advertise public IPv4/IPv6. Candidate payload:

```json
{
  "pi_id": "blr-pi",
  "wg_ip": "10.66.66.x",
  "status": "up",
  "services": ["nginx", "nextcloud", "custom-app"],
  "disk": { "used_pct": 42 },
  "cpu": { "used_pct": 18 },
  "gpu": { "used_pct": 0 },
  "ts": "..."
}
```

Planned cadence: every 5 seconds from 2 servers (24 requests/min total) — trivial for a GCP VM and WireGuard path; no special GCP rate limit should apply. Real limits to watch are VM egress/bandwidth by machine type and any app-level limits we add ourselves.

GCP stores the latest state and exposes it to the dashboard/API. The exact fields can be trimmed to what routing/monitoring actually needs.

## Open decisions

- [ ] Heartbeat endpoint shape and auth (WG-only is baseline).
- [ ] Heartbeat interval and stale threshold (planned: every 5s; stale after N missed beats).
- [ ] Backend selection logic (static primary/backup vs heartbeat-aware).
- [ ] Whether failover is passive NGINX only or active config/state driven.
- [ ] Dashboard/API scope: status only first; service start/stop later (fixed commands only, logged, explicit confirmation).
- [ ] Fallback page/behavior on GCP when no backend is healthy.
- [ ] Use the existing simple PART-6 HTML marker pages for initial routing/failover tests before putting Nextcloud/custom app behind it.
- [ ] Bangalore-side local split-horizon (optional; AAAA already reaches `blr-pi` for IPv6 clients).

## After PART-7 (future)

As noted in PART-4, the door is only the first layer. All the GCP, `bwn-pi`, and `blr-pi` setup so far was about reaching the doors. The next layer is the lock and key: who can enter, and where they are allowed to go once inside.

- **AuthN/AuthZ:** the lock and key — who can access, and what they can access.
- **Actual services:** Nextcloud / Immich behind the routed entry point.

## Notes

- Keep management/heartbeat surfaces off the public internet (WireGuard-only where possible).
- Do not expose arbitrary command execution; if service control is added, restrict to an allowlisted set of actions.
