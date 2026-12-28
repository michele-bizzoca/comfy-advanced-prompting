# Advanced Prompting for ComfyUI

Control **how** a concept is weighted directly in your prompt, independently of whether its weight is increased or decreased. A single CLIP patch node combines native ComfyUI weighting with two differential scopes.

## Installation

Extract the extension folder into `ComfyUI/custom_nodes/` and restart ComfyUI. The node has its own identifier; it does not replace nodes from the original Advanced CLIP extension. Remove any older experimental version of this modified extension before installing.

Insert **Advanced Prompting** into the CLIP connection near your checkpoint loader. Keep your normal CLIP Text Encode nodes and write prompts there. No weighting-mode selector is needed: the separator chooses the method per concept. Replace the old conditioning-producing node if upgrading from an earlier version.

```text
Checkpoint Loader (CLIP) → Advanced Prompting → CLIP Text Encode → CONDITIONING
```

## Three levels of weighting

The separator selects the method for each weighted group. All three methods accept weights below or above one and can be mixed in the same prompt.

| Syntax | Method | Scope |
| --- | --- | --- |
| `(gold earring:1.5)` | Native ComfyUI | Conventional prompt weighting |
| `(gold earring::1.5)` | Local differential | Only the token positions of the weighted group |
| `(gold earring:::1.5)` | Contextual differential | The complete contextual embedding |

The same distinction applies to attenuation, for example:

```text
1girl, portrait, (gold earring:1.4), (blue eyes::0.6), (sunlight:::0.5)
```

Prompts that use only ordinary ComfyUI weighting follow the native encoding path; no additional masked encodings are needed. Weight 1 leaves the corresponding group unchanged.

## Mathematical definition

Let B be the encoding of the prompt with conventional weights preserved and all differential groups set to weight 1. For a differential group G, let B_G be its masked counterpart, with the group's tokens replaced by the masking token while the other conventional weights remain in place.

The modified conditioning is:

```text
B' = B + sum_G (w_G - 1) P_G(B - B_G)
```

- **Local differential:** P_G projects onto the token positions belonging to G.
- **Contextual differential:** P_G is the identity operator.

The same expression applies to attenuation and amplification. For a single contextual group, weight zero gives the corresponding masked encoding, weight one gives the baseline, and weights above one extrapolate along the difference direction.

With several differential groups, the corrections are additive and measured from the same baseline. This is a finite-difference approximation, not an orthogonal decomposition of concepts. The image model remains nonlinear, so the separator count does not guarantee a strict ordering of visual intensity.

For SDXL, CLIP-L and CLIP-G are treated independently according to their respective token layouts. The pooled output is preserved from the baseline encoding.

## Compatibility and limitations

Advanced Prompting uses ComfyUI's ModelPatcher to wrap the root text encoder and a per-CLIP tokenizer facade. Standard prompts are delegated unchanged to the original tokenizer and encoding method. Standard CLIP cloning preserves the tokenizer facade and the registered patch, including through normal LoRA loading. For SDXL, NegPiP patches the child encoders; Advanced Prompting resolves those child methods at encoding time and accounts for interleaved key/value token rows. The two patch orders are designed to work, but both must be tested in a live ComfyUI workflow.

Only the native one-colon weighting is delegated to NegPiP's negative attention-sign convention. Differential weights, including negative values, are signed finite-difference extrapolations. Local edits affect both key and value rows when NegPiP is active. The pooled result remains the baseline pooled result.

Custom differential syntax targets SDXL and single CLIP-L/G encoders. Other encoders and third-party nodes that reconstruct token tuples or override the same root encoder method are not guaranteed compatible. A model using a nonstandard token layout will fail explicitly on differential prompts.

Synthetic development checks passed for native prompt parity, local/contextual deltas, both NegPiP patch orders, key/value projection, clone persistence and idempotence. Visual behavior and live compatibility with LoRAs and NegPiP have not yet been verified.

## Attribution and license

This extension is a modified version of [ComfyUI_ADV_CLIP_emb](https://github.com/BlenderNeko/ComfyUI_ADV_CLIP_emb), originally developed by BlenderNeko. The differential weighting implementation was added on 2026-12-28.

Distributed under the **GNU General Public License, version 3 (GPL-3.0)**. See [LICENSE](LICENSE). Original licensing and attribution are retained.
