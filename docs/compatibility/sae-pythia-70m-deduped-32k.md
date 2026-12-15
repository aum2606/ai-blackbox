# Compatibility report: sae-pythia-70m-deduped-32k

**Result:** passed · generated 2026-12-15 by `scripts/compat_sae.py`

- SAE: `EleutherAI/sae-pythia-70m-deduped-32k` at commit `7a64bade597212176dfe0782f9d839b94f0addaf`, layer 3, TopK k=16
- Software: torch 2.15.0+cpu, Python 3.12.13 on Windows-11-10.0.26200-SP0
- Data: 60 fixture prompts, corpus `ea19271c3b84`, 2081 token positions (position 0 excluded)
- Position 0 (attention-sink) reported separately: relative error 0.0033 against b_dec
- SAE load: 0.0 s
- Peak RSS: 973 MB

| Check | Result | Detail |
|---|---|---|
| pinned config and shapes | pass | k=16, latents=32768, d_in=512 |
| layer 3 FVU below 0.3 | pass | FVU 0.0221 |
| negative control: layer 2 input is clearly worse | pass | FVU 0.0713 (3.23x, needs >= 1.5x) |
| negative control: layer 4 input is clearly worse | pass | FVU 0.3736 (16.92x, needs >= 1.5x) |
| 10 repeated encodings bit-identical (CPU) | pass | values and feature IDs |

Passing means the SAE rebuilds these activations reasonably well on this corpus. It does
not mean its features are interpretable or that their labels are correct.
