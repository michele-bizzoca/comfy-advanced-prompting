"""Experimental, symmetric differential weighting for ADV CLIP."""
import math
import re
from collections import defaultdict
from functools import partial

_WEIGHT = re.compile(r"(?<!\\)(:::|::|:)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$")


def scope_prompts(text):
    """Make a native-weight prompt and a parallel prompt with unique group markers.

    The native tokenizer remains responsible for the actual token IDs, textual
    inversions, weights and word IDs. Explicit inner groups override outer ones
    as in ComfyUI; implicit groups inherit the enclosing scope.
    """
    pairs, stack = {}, []
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text) and text[i + 1] in "()":
            i += 2
            continue
        if text[i] == "(":
            stack.append(i)
        elif text[i] == ")" and stack:
            pairs[stack.pop()] = i
        i += 1
    markers = {}

    def walk(start, stop, inherited):
        canonical, shadow = [], []
        i = start
        while i < stop:
            end = pairs.get(i)
            if end is None or end >= stop:
                canonical.append(text[i])
                shadow.append(text[i])
                i += 1
                continue
            inner = text[i+1:end]
            suffix = _WEIGHT.search(inner)
            scope = {":": "comfy", "::": "local", ":::": "contextual"}[suffix.group(1)] if suffix else inherited
            if suffix and not math.isfinite(float(suffix.group(2))):
                raise ValueError("Differential weights must be finite.")
            marker = len(markers) + 2
            markers[marker] = scope
            body_end = i + 1 + suffix.start() if suffix else end
            body, tagged = walk(i + 1, body_end, scope)
            canonical.append("(" + body + (":" + suffix.group(2) if suffix else "") + ")")
            shadow.append("(" + tagged + ":" + str(marker) + ")")
            i = end + 1
        return "".join(canonical), "".join(shadow)

    canonical, shadow = walk(0, len(text), "comfy")
    return canonical, shadow, markers


class ScopedPair(tuple):
    """Native token tuple with differential metadata, preserved by list operations."""

    def __new__(cls, values, group, scope):
        obj = super().__new__(cls, values)
        obj.group = group
        obj.scope = scope
        return obj

    def __getnewargs__(self):
        return tuple(self), self.group, self.scope


class PromptTokenizer:
    """A per-CLIP tokenizer facade; CLIP.clone carries the tokenizer forward."""

    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return getattr(self.base, name)

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        if "::" not in text:
            return self.base.tokenize_with_weights(text, return_word_ids, **kwargs)
        canonical, shadow, markers = scope_prompts(text)
        if not any(scope != "comfy" for scope in markers.values()):
            return self.base.tokenize_with_weights(text, return_word_ids, **kwargs)

        tokens = self.base.tokenize_with_weights(canonical, True, **kwargs)
        marked = self.base.tokenize_with_weights(shadow, True, **kwargs)
        if set(tokens) != set(marked):
            raise ValueError("Differential tokenizer produced different encoder keys.")
        result = {}
        for key, batches in tokens.items():
            alternate = marked[key]
            if len(batches) != len(alternate):
                raise ValueError("Differential tokenizer produced different chunk counts.")
            result[key] = []
            for batch, other in zip(batches, alternate):
                if len(batch) != len(other):
                    raise ValueError("Differential tokenizer produced different token counts.")
                row = []
                for (token, weight, wid), (token2, marker, wid2) in zip(batch, other):
                    if wid != wid2 or (isinstance(token, int) and isinstance(token2, int) and token != token2):
                        raise ValueError("Differential tokenizer token alignment failed.")
                    pair = (token, weight, wid) if return_word_ids else (token, weight)
                    scope = markers.get(marker, "comfy")
                    if wid and scope in ("local", "contextual"):
                        pair = ScopedPair(pair, int(marker), scope)
                    elif wid and marker not in markers and marker != 1:
                        raise ValueError("Unrecognized differential scope marker.")
                    row.append(pair)
                result[key].append(row)
        return result


def has_differential(batches):
    return any(isinstance(pair, ScopedPair) for batch in batches for pair in batch)


def differential_encode(batches, encode_func, mask_token=266):
    """Apply group deltas to an already active native or NegPiP encoder."""
    if not has_differential(batches):
        return encode_func(batches)

    groups = defaultdict(list)
    offset = 0
    base_tokens = []
    for batch in batches:
        row = []
        for j, pair in enumerate(batch):
            token, weight = pair[:2]
            weight = float(weight)
            if not math.isfinite(weight):
                raise ValueError("Differential weights must be finite.")
            custom = isinstance(pair, ScopedPair)
            row.append((token, 1.0 if custom else weight))
            if custom and weight != 1.0:
                groups[(pair.group, pair.scope, weight)].append(offset + j)
        base_tokens.append(row)
        offset += len(batch)

    base = encode_func(base_tokens)
    if not groups:
        return base

    base_emb = base[0]
    # NegPiP interleaves a key and a value row for each token. Determine
    # the layout from the active encoder, not from node order or weight sign.
    if not offset or base_emb.shape[1] not in (offset, 2 * offset):
        raise ValueError("Unsupported text encoder token layout for differential weighting.")
    stride = base_emb.shape[1] // offset
    final = base_emb.clone()
    for (_, scope, weight), positions in groups.items():
        selected = set(positions)
        idx = 0
        masked = []
        for batch in base_tokens:
            masked.append([(mask_token, 1.0) if idx + j in selected else pair
                           for j, pair in enumerate(batch)])
            idx += len(batch)
        masked_emb = encode_func(masked)[0]
        if masked_emb.shape != base_emb.shape:
            raise ValueError("Differential masked encoding changed the tensor shape.")
        delta = (weight - 1.0) * (base_emb - masked_emb)
        if scope == "contextual":
            final += delta
        else:
            rows = [stride * pos + k for pos in positions for k in range(stride)]
            final[:, rows, :] += delta[:, rows, :]
    return (final, *base[1:])


def encode_patched(model, original, tokens):
    """Run inside ComfyUI's native model loading, hooks and scheduling."""
    if not any(has_differential(batches) for batches in tokens.values()):
        return original(tokens)

    keys = set(tokens)
    if keys == {"l", "g"} and hasattr(model, "clip_l") and hasattr(model, "clip_g"):
        import torch
        # Resolve the current child methods at inference time: NegPiP installs
        # its own object patches here, and LoRAs use the active model weights.
        l = differential_encode(tokens["l"], model.clip_l.encode_token_weights)
        g = differential_encode(tokens["g"], model.clip_g.encode_token_weights)
        cut_to = min(l[0].shape[1], g[0].shape[1])
        return torch.cat([l[0][:, :cut_to], g[0][:, :cut_to]], dim=-1), g[1]
    if len(keys) == 1 and keys <= {"l", "g"}:
        key = next(iter(keys))
        return differential_encode(tokens[key], lambda pairs: original({key: pairs}))
    raise ValueError("Differential groups are supported for SDXL and single CLIP-L/G encoders.")


PATCH_KEY = "advanced_prompting"


def patch_clip(clip):
    patched = clip.clone()
    if patched.patcher.model_options.get(PATCH_KEY):
        return patched
    # CLIP.clone preserves the tokenizer reference; replace only this clone's
    # reference, not the shared tokenizer or any method on a global class.
    patched.tokenizer = PromptTokenizer(patched.tokenizer)
    # ModelPatcher.clone copies object patches (including through LoRA and
    # NegPiP nodes). NegPiP patches child encoders, not this root method.
    original = patched.patcher.get_model_object("encode_token_weights")
    patched.patcher.add_object_patch(
        "encode_token_weights",
        partial(encode_patched, patched.patcher.model, original),
    )
    patched.patcher.model_options[PATCH_KEY] = True
    return patched
