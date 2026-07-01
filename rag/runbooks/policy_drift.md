# Runbook: SD-WAN Policy Drift

## Symptoms
- Frequent SD-WAN policy changes
- Unexpected path selection
- Latency or packet loss after policy update
- Traffic no longer follows approved baseline

## Likely Cause
Policy mismatch, unauthorized configuration change, controller sync issue, or incorrect application steering rule.

## Immediate NOC Action
1. Compare active policy with approved baseline.
2. Check recent policy changes.
3. Roll back unstable policy.
4. Validate application-aware routing rules.
5. Confirm policy sync across branches.

## Risk
Can cause traffic misrouting, performance degradation, and compliance violation.
