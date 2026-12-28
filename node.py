from importlib import import_module

patch_clip = import_module(".advanced-prompting", __package__).patch_clip


class AdvancedPrompting:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("CLIP",)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "patch"
    CATEGORY = "conditioning/advanced"

    def patch(self, clip):
        return (patch_clip(clip),)


NODE_CLASS_MAPPINGS = {"AdvancedPrompting": AdvancedPrompting}
NODE_DISPLAY_NAME_MAPPINGS = {"AdvancedPrompting": "Advanced Prompting"}
