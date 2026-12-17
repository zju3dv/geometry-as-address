<div align="center">

<img src="assets/gear_icon.gif" alt="Geometry as Address" width="690">

<h2>Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation</h2>

<a href="https://iclr.cc/Conferences/2027"><img src="https://img.shields.io/badge/ICLR-2027-f97316?style=for-the-badge&labelColor=555555" alt="ICLR 2027"></a>

<a href="https://yzszy.github.io/">Zesong Yang</a><sup>1</sup>,
<a href="https://chenweikai.github.io/">Weikai Chen</a><sup>2‡</sup>,
<a href="https://scholar.google.com/citations?user=WhwTrhcAAAAJ&hl=zh-CN">Liyuan Cui</a><sup>1</sup>,
<a href="https://lutao2021.github.io/">Lutao Jiang</a><sup>3</sup>,
Runze Zhang<sup>2</sup>,
Yingda Yin<sup>2</sup>,
Xiaoyang Huang<sup>2</sup>,
Kai Yan<sup>2</sup>,
Keyang Luo<sup>2</sup>,
Wangguandong Zheng,
Xin Wang<sup>2</sup>,
<a href="http://www.cad.zju.edu.cn/home/bao">Hujun Bao</a><sup>1</sup>,
<a href="https://zhpcui.github.io/">Zhaopeng Cui</a><sup>1†</sup>

<sup>1</sup>State Key Laboratory of CAD&amp;CG, Zhejiang University &nbsp;&nbsp;
<sup>2</sup>LIGHTSPEED &nbsp;&nbsp;
<sup>3</sup>HKUST(GZ)

<sup>‡</sup>Project Lead &nbsp;&nbsp; <sup>†</sup>Corresponding Author

[![Project Page](https://img.shields.io/badge/Project_Page-GEAR-2563eb?style=flat-square)](https://zju3dv.github.io/geometry-as-address/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.34722-b31b1b?style=flat-square)](https://arxiv.org/abs/2609.34722)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-Model-ffc107?style=flat-square)](https://huggingface.co/YZsZY/geometry-as-address)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green?style=flat-square)](LICENSE)

</div>

![teaser](assets/teaser.png)

## 📰 News

- **[2026-12-17]** GEAR is accepted to ICLR 2027! 🎉
- **[2026-12-17]** Release inference code and [model weights](https://huggingface.co/YZsZY/geometry-as-address). 🔥
- **[2026-09-28]** Release project page and arxiv paper. 🌏

## ✨ Overview

We provide the inference pipeline for GEAR, including:

- `lora.safetensors`: a LoRA checkpoint for the frame-level DiT.
- **Geometric Correspondence Attention (GCA) modules.** We additionally train a separate single-image-conditioned GCA module for the first chunk:
  - `warp_latent_adapter.safetensors`: a newly trained I2V module with better quality, used for the first chunk.
  - `warp_latent_adapter_history.safetensors`: supports both I2V and History2V and is now used only for History2V (subsequent chunks).
- `camera_adapter.safetensors`: an optional camera adapter following [CameraCtrl](https://github.com/hehao13/CameraCtrl). We find it improves the contrast and brightness of generated frames without affecting camera control or memory ability. See [this comparison](assets/camera_condition.mp4) for reference.

## 🔬 Method overview

![pipeline](assets/pipeline.png)

**System overview.** For each target chunk, GEAR constructs patch correspondences to retrieved history using per-frame geometry and filters occluded matches with the Invisible Octree. GCA then injects matched historical features into noisy target tokens during denoising, after which generated observations are appended to the history bank for continued rollout.

## 🛠️ Environment Setup

```bash
git clone https://github.com/zju3dv/geometry-as-address.git
cd geometry-as-address
conda create -n gear python=3.11 -y
conda activate gear
# install the modules and download the used model weights
bash run_init_env.sh
```

GEAR relies on several pre-trained weights. `run_init_env.sh` downloads them automatically into `./models_weight`:

```
models_weight
├── depth-anything-3
├── geometry-as-address
│   ├── camera_adapter.safetensors              # optional
│   ├── lora.safetensors
│   ├── warp_latent_adapter_history.safetensors
│   └── warp_latent_adapter.safetensors         # optional
├── moge-2-vitl-normal                          # used to extract sky masks
└── Wan2.1-I2V-14B-480P                         # base video diffusion model
```

## 🚀 Quick Start

**Option 1:** We provide test scenes in `data/demo`. To run one of them:

```bash
bash run_demo.sh \
    --data_dir data/demo \
    --scene_dir polish-mountain-wooden-houses \
    --max_chunk -1 \
    --checkpoint_dir models_weight \
    --output_dir outputs/demo/ \
    --gpu_ids 0 1 2 3 4 5 6 7 \
    --guidance_scale 5.0 \
    --shift 5.0 \
    --num_inference_steps 50 \
    --use_invisible_octree
```

- `--data_dir`, `--scene_dir`: the input scene is `{data_dir}/{scene_dir}`; pass `--scene_dir "*"` (quoted) to run every scene under `data_dir`.
- `--max_chunk`: maximum number of chunks to generate per scene; `-1` generates all chunks.
- `--checkpoint_dir`: folder that holds all model weights (see the layout above).
- `--output_dir`: results of each scene are saved to `{output_dir}/{scene_dir}/`. Rerunning the same command resumes from the last finished chunk; add `--overwrite` to regenerate.
- `--gpu_ids`: GPUs used for sequence-parallel inference; the number of GPUs must divide 40 (e.g. 1, 2, 4, 8).
- `--num_inference_steps`: number of denoising steps.
- `--use_invisible_octree`: use the Invisible Octree to improve visibility checks during 3D warping. You can omit this flag for scenes with small camera movements and no occlusions.

We have verified inference on a single NVIDIA 96GB GPU with CUDA 12.4. Generating a 32-frame 832x480 video requires about 60GB of VRAM. **We provide reference inference results in `reference_results`.**

<table>
  <tr>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/087190df-f801-4832-b78f-d891125616ed" width="100%" controls autoplay loop muted></video>
      <br>
    </td>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/15f4d909-f1f4-457a-9be8-b2467bd6629b" width="100%" controls autoplay loop muted></video>
      <br>
    </td>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/831a7e6f-6f74-44ef-9199-0fae145aa6c8" width="100%" controls autoplay loop muted></video>
      <br>
    </td>
  </tr>
</table>

Please refer to [`reference_results`](reference_results) for more results.

**Option 2: Run on your own data.** Organize each scene following `data/demo`:

```
your_scene
├── image.png        # 832x480 RGB image of the first frame
├── intrinsics.npy   # [N_frames, 4] camera intrinsics of each target frame, (fx, fy, cx, cy)
├── poses.npy        # [N_frames, 4, 4] OpenCV camera-to-world poses
└── prompts.txt      # per chunk, a frame-count line followed by a text-prompt line
```

`prompts.txt` alternates between a frame-count line and a prompt line for each chunk. We use 32 frames for the first chunk and 23 frames for each subsequent chunk:

```
32
<prompt of chunk 1>
23
<prompt of chunk 2>
...
```

**Note that** the scale of camera trajectory in `poses.npy` should be aligned with the [MoGe](https://github.com/microsoft/MoGe) depth predicted from `image.png`.

## 🙏 Acknowledgement

Some codes are modified from [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun), thanks to the authors for their valuable works.

## 📄 License

Original code is licensed under [Apache 2.0](LICENSE).
Third-party components retain their respective licenses.

## 📝 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@article{yang2026geometry,
    title={Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation},
    author={Yang, Zesong and Chen, Weikai and Cui, Liyuan and Jiang, Lutao and Zhang, Runze and Yin, Yingda and Huang, Xiaoyang and Yan, Kai and Luo, Keyang and Zheng, Wangguandong and Wang, Xin and Bao, Hujun and Cui, Zhaopeng},
    journal={arXiv preprint arXiv:2609.34722},
    year={2026}
}
```
