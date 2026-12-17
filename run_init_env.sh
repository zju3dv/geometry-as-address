# ! Install Python Env.
pip install torch==2.5.0+cu124 \
            torchvision==0.20.0+cu124 \
            torchaudio==2.5.0+cu124 \
            --extra-index-url https://download.pytorch.org/whl/cu124

pip install flash_attn --no-build-isolation 

pip install -r requirements.txt

python -m pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation
pip install git+https://github.com/microsoft/MoGe.git --no-build-isolation --no-deps
pip install git+https://github.com/EasternJournalist/utils3d-moge.git --no-build-isolation

pip install xformers==0.0.28.post2 --no-build-isolation
pip install xfuser==0.4.2 yunchang==0.6.0

[ -d extra_modules ] || mkdir extra_modules
cd extra_modules
[ -d Depth-Anything-3 ] || git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3 && pip install -e .
cd ../..

# ! Download Checkpoint.
[ -d models_weight ] || mkdir models_weight
cd models_weight
hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1 --local-dir ./depth-anything-3
hf download Ruicheng/moge-2-vitl-normal --local-dir ./moge-2-vitl-normal
hf download Wan-AI/Wan2.1-I2V-14B-480P --local-dir ./Wan2.1-I2V-14B-480P
hf download YZsZY/geometry-as-address --local-dir ./geometry-as-address
