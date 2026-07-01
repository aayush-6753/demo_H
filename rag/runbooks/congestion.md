# Runbook: Congestion

## Symptoms
- Link utilization above 85%
- Latency gradually increasing
- Jitter unstable
- Packet loss rising during peak load

## Likely Cause
Traffic saturation on MPLS or SD-WAN path.

## Immediate NOC Action
1. Shift critical traffic to backup tunnel.
2. Check QoS policy for priority applications.
3. Identify top talkers or high bandwidth flows.
4. Verify whether congestion is temporary or persistent.
5. Escalate to capacity planning if repeated.

## Risk
Can cause application timeout, voice/video degradation, and branch connectivity issues.
