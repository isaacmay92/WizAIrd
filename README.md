# WizAIrd

Upscales and restores photos and videos with Stable Diffusion, entirely on an iPhone. Built for an iPhone 13 Pro Max on iOS 26 or later.

## Photos
- **Diffusion** enlarges with Real-ESRGAN, then redraws detail with Realistic Vision 5.1 (Stable Diffusion 1.5) guided by the ControlNet tile model.
  - The slider sets how much it may invent. Faces and small text can change.
  - It aims to finish within 30 minutes. It picks a size (up to about 12 megapixels) and number of passes to fit, times itself, and drops passes if the phone slows down.
- **Faithful** uses Real-HAT-GAN, which sharpens without inventing much.

## Videos
MP4 and MOV. **Fast** and **Best** use Real-ESRGAN. **Diffusion** is experimental: minutes per frame, and texture can flicker. HDR video is saved as standard range.

## Install from Windows
1. Download `WizAIrd.ipa` from **Releases**.
2. Install Sideloadly (or AltStore) and iTunes from Apple's website, plug in the iPhone and tap **Trust**.
3. Drag the IPA into Sideloadly, enter your Apple ID and press **Start**.
4. On the iPhone: Settings > General > VPN & Device Management, trust your Apple ID. Turn on Developer Mode if asked.

With a free Apple ID the app has to be refreshed every 7 days. The first diffusion run takes a few extra minutes while iOS prepares the models.

## Credits and licences
- [Realistic Vision 5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) and [ControlNet tile](https://huggingface.co/lllyasviel/control_v11f1e_sd15_tile): CreativeML Open RAIL-M, including its use restrictions
- [sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) by Stability AI
- Conversion: Apple's [ml-stable-diffusion](https://github.com/apple/ml-stable-diffusion)
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), Copyright (c) 2021 Xintao Wang, BSD 3-Clause
- [HAT](https://github.com/XPixelGroup/HAT) by Xiangyu Chen et al., Apache 2.0
