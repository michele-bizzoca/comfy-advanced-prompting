from importlib import import_module

encode_prompt = import_module(".advanced-prompting", __package__).encode_prompt


class AdvancedPrompting:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "text": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "token_normalization": (["none", "length", "mean", "length+mean"],),
        }}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "conditioning/advanced"

    def encode(self, clip, text, token_normalization):
        return (encode_prompt(clip, text, token_normalization),)


NODE_CLASS_MAPPINGS = {"AdvancedPrompting": AdvancedPrompting}
NODE_DISPLAY_NAME_MAPPINGS = {"AdvancedPrompting": "Advanced Prompting"}
