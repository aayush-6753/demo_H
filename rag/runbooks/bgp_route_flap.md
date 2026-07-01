# Runbook: BGP Route Flap

## Symptoms
- BGP flap count increasing
- Routing table instability
- Intermittent reachability
- Latency and packet loss fluctuation
- OSPF or neighbor changes may also appear

## Likely Cause
Unstable BGP peer, route advertisement issue, interface instability, or routing policy problem.

## Immediate NOC Action
1. Check BGP neighbor state.
2. Verify route advertisements.
3. Inspect recent routing changes.
4. Apply route dampening if needed.
5. Escalate to routing team if instability continues.

## Risk
Can cause intermittent outage, route blackholing, and unstable traffic paths.
