# Advanced Prompting for ComfyUI

Control **how** a concept is weighted directly in your prompt, independently of whether its weight is increased or decreased. A single CLIP encoding node combines native ComfyUI weighting with two differential scopes.

## Installation

Extract the extension folder into `ComfyUI/custom_nodes/` and restart ComfyUI. The node has its own identifier; it does not replace nodes from the original Advanced CLIP extension. Remove any older experimental version of this modified extension before installing.

Add **Advanced Prompting**, connect the CLIP model, and write your prompt. No weighting-mode selector is needed: the separator chooses the method per concept. Start with **Token Normalization = none**.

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

With normalization set to `none`, prompts that use only ordinary ComfyUI weighting follow the native encoding path; no additional masked encodings are needed. Weight 1 leaves the corresponding group unchanged.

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

## Token normalization

These settings are applied before weight interpretation.

- **none:** retain the specified weights.
- **length:** for a word represented by n tokens, scale its deviation from 1 by 1/sqrt(n).
- **mean:** shift the meaningful token weights so their average is 1.
- **length+mean:** combine both operations.

Groups with different effective weights after normalization are processed separately. Use `none` for direct comparison with native ComfyUI weighting.

## Testing and limitations

Eight development tests covered native-weight parity, mixed scopes, multi-word groups, nesting and symmetric weighting. Native node routing and a synthetic single-CLIP encoding also passed. Visual behavior on a real model should be evaluated with fixed-seed comparisons. Negative differential weights are extrapolations; they do not implement NegPip's attention-sign inversion. Compatibility with other CLIP or attention patches requires separate testing.

## Attribution and license

This extension is a modified version of [ComfyUI_ADV_CLIP_emb](https://github.com/BlenderNeko/ComfyUI_ADV_CLIP_emb), originally developed by BlenderNeko. The differential weighting implementation was added on 2026-12-28.

Distributed under the **GNU General Public License, version 3 (GPL-3.0)**. See [LICENSE](LICENSE). Original licensing and attribution are retained.
