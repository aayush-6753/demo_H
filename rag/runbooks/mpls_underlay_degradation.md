# Runbook: MPLS Underlay Degradation

## Symptoms
- Latency sharply increasing
- Packet loss above normal range
- Jitter unstable
- Tunnel rekeys increasing
- Multiple branches may show degraded performance

## Likely Cause
MPLS provider edge issue, underlay transport instability, or WAN circuit degradation.

## Immediate NOC Action
1. Move critical traffic to secondary tunnel.
2. Check provider edge reachability.
3. Verify packet loss using continuous ping or telemetry.
4. Check tunnel stability and rekey frequency.
5. Escalate to MPLS provider or WAN team.

## Risk
Can lead to branch isolation, application outage, and tunnel failover.
