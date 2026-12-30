"""Converts the photo diffusion model to Core ML (run by the build).

Realistic Vision 5.1 (a photographic Stable Diffusion 1.5) + the ControlNet "tile" model, which keeps
the redrawn picture tied to the original. The conversion is Apple's ml-stable-diffusion, with weights
stored in 6 bits so the model fits in the phone's memory and runs on the Neural Engine.
Usage: convert_diffusion.py <output folder> <ml-stable-diffusion checkout>
"""
import os
import shutil
import sys
import types

folder, apple = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, apple)

# Apple's script imports this for Stable Diffusion 3 only.
stub = types.ModuleType("diffusionkit.tests.torch2coreml")
stub.convert_mmdit_to_mlpackage = stub.convert_vae_to_mlpackage = None
for name in ("diffusionkit", "diffusionkit.tests"):
    sys.modules[name] = types.ModuleType(name)
sys.modules[stub.__name__] = stub

import numpy as np
import torch
from diffusers import AutoencoderKL, StableDiffusionPipeline
from python_coreml_stable_diffusion import torch2coreml as apple_convert

BASE = "SG161222/Realistic_Vision_V5.1_noVAE"
VAE = "stabilityai/sd-vae-ft-mse"
CONTROL = "lllyasviel/control_v11f1e_sd15_tile"

PROMPT = ("sharp detailed photograph, natural texture, fine detail, realistic skin, crisp focus, "
          "high resolution, natural light")
NEGATIVE = ("blurry, out of focus, jpeg artifacts, compression, noise, low resolution, painting, cartoon, "
            "3d render, plastic skin, oversharpened, deformed, extra limbs, text, watermark")


def load_pipeline(_args):
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float16)
    return StableDiffusionPipeline.from_pretrained(
        BASE, vae=vae, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)


def save_prompts(pipe):
    """The prompt never changes, so its embedding is stored and the text model is left out of the app."""
    encoder = pipe.text_encoder.float()
    ids = pipe.tokenizer([NEGATIVE, PROMPT], padding="max_length", truncation=True,
                         max_length=pipe.tokenizer.model_max_length, return_tensors="pt").input_ids
    with torch.no_grad():
        states = encoder(ids)[0]
    values = states.permute(0, 2, 1).contiguous().numpy().astype("<f4")  # 2 x 768 x 77
    if values.shape != (2, 768, 77) or not np.isfinite(values).all():
        sys.exit(f"Unexpected prompt embedding {values.shape}")
    values.tofile(os.path.join(folder, "PromptEmbeddings.bin"))


def main():
    os.makedirs(folder, exist_ok=True)
    work = os.path.abspath("diffusion-work")

    def pipeline(args):
        pipe = load_pipeline(args)
        save_prompts(pipe)
        return pipe

    apple_convert.get_pipeline = pipeline
    # The tile model lists plain SD 1.5 as its base. It also works with photographic versions of it.
    apple_convert._get_controlnet_base_model = lambda _version: None
    apple_convert.main(apple_convert.parser_spec().parse_args([
        "--model-version", BASE,
        "--convert-vae-encoder", "--convert-vae-decoder",
        "--convert-controlnet", CONTROL,
        "--convert-unet", "--unet-support-controlnet",
        "--latent-h", "64", "--latent-w", "64",
        "--attention-implementation", "SPLIT_EINSUM_V2",
        "--compute-unit", "CPU_ONLY",
        "--min-deployment-target", "iOS17",
        "--quantize-nbits", "6",
        "-o", work,
    ]))

    base = "Stable_Diffusion_version_" + BASE.replace("/", "_")
    for source, target in [
        (f"{base}_vae_encoder", "DiffusionEncoder"),
        (f"{base}_vae_decoder", "DiffusionDecoder"),
        (f"{base}_control-unet", "DiffusionUnet"),
        ("ControlNet_" + CONTROL.replace("/", "_"), "DiffusionControl"),
    ]:
        destination = os.path.join(folder, target + ".mlpackage")
        shutil.rmtree(destination, ignore_errors=True)
        shutil.move(os.path.join(work, source + ".mlpackage"), destination)
        print("Saved", target, flush=True)


if __name__ == "__main__":
    main()
