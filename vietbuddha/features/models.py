"""Checkpoint identifiers and fixed input resolutions used for extraction."""

BASELINE_MODELS = {
    "openai_clip_vit_b32": {
        "checkpoint": "openai/clip-vit-base-patch32",
        "kind": "clip",
    },
    "siglip_base_patch16_224": {
        "checkpoint": "google/siglip-base-patch16-224",
        "kind": "siglip",
    },
    "dinov2_base": {
        "checkpoint": "facebook/dinov2-base",
        "kind": "dinov2",
    },
    "resnet50_imagenet1k_v2": {
        "checkpoint": "torchvision/resnet50/IMAGENET1K_V2",
        "kind": "resnet50",
    },
}

DETAIL_MODELS = {
    # Same checkpoints as the first benchmark, but with corrected/detail-aware input.
    "clip_vit_b32_detail224": {
        "checkpoint": "openai/clip-vit-base-patch32",
        "kind": "clip",
        "input_size": 224,
    },
    "siglip_base_p16_detail224": {
        "checkpoint": "google/siglip-base-patch16-224",
        "kind": "siglip",
        "input_size": 224,
    },
    "dinov2_base_detail518": {
        "checkpoint": "facebook/dinov2-base",
        "kind": "dinov2",
        "input_size": 518,
    },
    "resnet50_v2_detail224": {
        "checkpoint": "torchvision/resnet50/IMAGENET1K_V2",
        "kind": "resnet50",
        "input_size": 224,
    },
    # Recommended higher-detail checkpoints/variants.
    "clip_vit_b16_detail224": {
        "checkpoint": "openai/clip-vit-base-patch16",
        "kind": "clip",
        "input_size": 224,
    },
    "siglip_base_p16_detail384": {
        "checkpoint": "google/siglip-base-patch16-384",
        "kind": "siglip",
        "input_size": 384,
    },
    "dinov2_registers_base_detail518": {
        "checkpoint": "facebook/dinov2-with-registers-base",
        "kind": "dinov2",
        "input_size": 518,
    },
    "resnet50_v2_detail384": {
        "checkpoint": "torchvision/resnet50/IMAGENET1K_V2",
        "kind": "resnet50",
        "input_size": 384,
    },
}
