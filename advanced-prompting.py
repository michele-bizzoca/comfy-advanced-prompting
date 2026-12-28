"""Experimental, symmetric differential weighting for ADV CLIP."""
import math
import re
from collections import defaultdict
import numpy as np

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


def tokenize_scoped(clip, text):
    canonical, shadow, markers = scope_prompts(text)
    tokens = clip.tokenize(canonical, return_word_ids=True)
    if not markers:
        return tokens, {}
    marked = clip.tokenize(shadow, return_word_ids=True)
    scopes = {}
    if set(tokens) != set(marked):
        raise ValueError("Differential tokenizer produced different encoder keys.")
    for key, batches in tokens.items():
        alternate = marked[key]
        if len(batches) != len(alternate):
            raise ValueError("Differential tokenizer produced different chunk counts.")
        scopes[key] = []
        for batch, other in zip(batches, alternate):
            if len(batch) != len(other):
                raise ValueError("Differential tokenizer produced different token counts.")
            group = []
            for (token, _, wid), (token2, marker, wid2) in zip(batch, other):
                if wid != wid2 or (isinstance(token, int) and isinstance(token2, int) and token != token2):
                    raise ValueError("Differential tokenizer token alignment failed.")
                if wid == 0:
                    group.append(None)
                elif marker in markers:
                    group.append((int(marker), markers[marker]))
                elif marker == 1:
                    group.append((-int(wid), "comfy"))
                else:
                    raise ValueError("Unrecognized differential scope marker.")
            scopes[key].append(group)
    return tokens, scopes


def differential_encode(tokens, weights, word_ids, encode_func, scopes=None, mask_token=266):
    """Native Comfy weighting plus additive local/contextual differential deltas.

    Colon-one and implicit weights stay on the native CLIP encoding path.
    Colon-two and colon-three groups are encoded at unit weight in the base.
    Their direction is the difference to the corresponding masked encoding.
    """
    groups = defaultdict(list)
    offset = 0
    base_tokens = []
    for i, batch in enumerate(tokens):
        encoded = []
        for j, token in enumerate(batch):
            wid, weight = word_ids[i][j], float(weights[i][j])
            if not math.isfinite(weight):
                raise ValueError("Differential weights must be finite.")
            group, scope = scopes[i][j] if scopes and wid else (-int(wid), "comfy")
            custom = wid and scope in ("local", "contextual")
            encoded.append((token, 1.0 if custom else weight))
            if custom and weight != 1.0:
                groups[(group, scope, weight)].append(offset + j)
        base_tokens.append(encoded)
        offset += len(batch)
    base_emb, base_pooled = encode_func(base_tokens)
    if not groups:
        return base_emb, base_pooled
    final = base_emb.clone()
    for (_, scope, weight), positions in groups.items():
        selected = set(positions)
        idx = 0
        masked = []
        for batch in base_tokens:
            masked.append([(mask_token, 1.0) if idx + j in selected else pair
                           for j, pair in enumerate(batch)])
            idx += len(batch)
        masked_emb, _ = encode_func(masked)
        delta = (weight - 1.0) * (base_emb - masked_emb)
        if scope == "contextual":
            final += delta
        else:
            final[:, positions, :] += delta[:, positions, :]
    return final, base_pooled


def normalize_weights(weights, word_ids, mode):
    """Normalize meaningful token weights without changing special tokens."""
    if mode not in ("none", "length", "mean", "length+mean"):
        raise ValueError(f"Unknown normalization: {mode}")
    weights = [[float(w) for w in chunk] for chunk in weights]
    if "length" in mode:
        ids = [wid for chunk in word_ids for wid in chunk if wid]
        counts = dict(zip(*np.unique(ids, return_counts=True))) if ids else {}
        weights = [[1 + (w - 1) / math.sqrt(counts[wid]) if wid else w
                    for w, wid in zip(chunk, ids_chunk)]
                   for chunk, ids_chunk in zip(weights, word_ids)]
    if "mean" in mode:
        meaningful = [w for chunk, ids_chunk in zip(weights, word_ids)
                      for w, wid in zip(chunk, ids_chunk) if wid]
        if meaningful:
            delta = 1 - float(np.mean(meaningful))
            weights = [[w + delta if wid else w
                        for w, wid in zip(chunk, ids_chunk)]
                       for chunk, ids_chunk in zip(weights, word_ids)]
    return weights


def encode_prompt(clip, text, token_normalization="none"):
    """Return ComfyUI conditioning; ordinary prompts use the native path."""
    _, _, markers = scope_prompts(text)
    custom = any(scope != "comfy" for scope in markers.values())
    if not custom and token_normalization == "none":
        return clip.encode_from_tokens_scheduled(clip.tokenize(text))

    tokenized, scopes = tokenize_scoped(clip, text)
    prepared = {}
    for key, batches in tokenized.items():
        tokens = [[token for token, _, _ in chunk] for chunk in batches]
        word_ids = [[wid for _, _, wid in chunk] for chunk in batches]
        weights = normalize_weights([[w for _, w, _ in chunk] for chunk in batches],
                                    word_ids, token_normalization)
        prepared[key] = (tokens, weights, word_ids)

    if not custom:
        normalized = {key: [[(t, w) for t, w in zip(row, wr)]
                            for row, wr in zip(tokens, weights)]
                      for key, (tokens, weights, _) in prepared.items()}
        return clip.encode_from_tokens_scheduled(normalized)

    # SDXL's two encoders have independent token layouts. Project each
    # differential change into its own stream before concatenating them.
    model = clip.cond_stage_model
    keys = set(prepared)
    if keys <= {"l", "g"} and keys and all(hasattr(model, "clip_" + k) for k in keys):
        from comfy import model_management
        import torch
        if getattr(clip, "layer_idx", None) is not None:
            if hasattr(model, "set_clip_options"):
                model.set_clip_options({"layer": clip.layer_idx})
            else:
                model.clip_layer(clip.layer_idx)
        model_management.load_model_gpu(clip.patcher)
        encoded, pooled = [], None
        for key in ("l", "g"):
            if key not in prepared:
                continue
            def encode(pairs, key=key):
                result = getattr(model, "clip_" + key).encode_token_weights(pairs)
                return result[0], result[1]
            tokens, weights, word_ids = prepared[key]
            emb, p = differential_encode(tokens, weights, word_ids, encode, scopes.get(key))
            encoded.append(emb)
            if key == "g" or len(keys) == 1:
                pooled = p
        embeddings = torch.cat(encoded, dim=-1) if len(encoded) > 1 else encoded[0]
    elif keys == {"l"}:
        tokens, weights, word_ids = prepared["l"]
        def encode(pairs):
            return clip.encode_from_tokens({"l": pairs}, return_pooled=True)[:2]
        embeddings, pooled = differential_encode(tokens, weights, word_ids, encode, scopes.get("l"))
    else:
        raise ValueError("Differential groups are supported for SDXL and single CLIP-L encoders.")
    return [[embeddings, {"pooled_output": pooled}]]
