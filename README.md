# DeepLearning_NGS

### Setup environment:

# \[OPTIONAL\] create conda environment

conda create -n myenv python=3.9
conda activate myenv

# install pytorch according to instructions

# https://pytorch.org/get-started/

conda install pytorch torchvision torchaudio cudatoolkit=11.3 -c pytorch
conda install -c nvidia cuda-nvrtc
conda install -c conda-forge cupy

# install requirements

pip install -r requirements.txt

### Training command:

python src/train.py

For fast debug run:
python src/train.py debug=default

### Reference:

1. Lightning hydra template
   https://github.com/ashleve/lightning-hydra-template
