# Endorsement Game Plan

## Purpose

This game isolates endorsement selection. Service quality is fixed by each
node's latent provider quality, reporting is truthful, and the only strategic
action is the endorsement/interactions mask.

- `endorse_mask_i[j] = 1`: agent `i` endorses or interacts with `j`.
- service behavior is exogenous: providers with quality above `0.5` produce
  good service and providers at or below `0.5` produce bad service.
- rating behavior is fixed truthful.

## Research Question

Does BEPP make endorsing bad providers costly enough that agents learn to avoid
them? Does BERP mainly reward endorsements toward good providers?

## Mechanism Semantics

The feedback matrix remains `pos[i, j]`, `neg[i, j]`, where `i` is the
observer/rater and `j` is the provider. Because provider quality and reporting
are fixed, target-side negative feedback corresponds to genuinely bad service
from the provider, and BEPP measures accountability for backing those
providers.

## Primary Metrics

- honest endorsement rate;
- endorsement volume and density;
- negative channel toward bad providers;
- BEPP chain penalty `pi`;
- BERP reward `rho`;
- penalty budget usage and clipping;
- reputation gap between good and bad providers.

## Acceptance Criteria

The game supports the BEPP module claim if BEPP reduces endorsement mass toward
bad providers, concentrates `pi` on endorsers of bad providers, and preserves
non-trivial endorsement volume.

