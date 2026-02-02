# Adaptive Self-Weighted Neuron Modulation (WAVE)
code for "Self-Weighted Adaptive Modulation with Semantic Allocation for Continual Reinforcement Learning"
# Key Dependencies
conda create -name dev_co python==3.10.14
conda activate dev_co
Here are some key dependencies:
jax==0.4.32
jax-cuda12-pjrt==0.4.32
jax-cuda12-plugin==0.4.32
jaxlib==0.4.32
jaxopt==0.8.3
flax==0.9.0
numpy==1.26.4
You can simply run the code here:
pip install -r requirements.txt

Our main results are based on Metaworld v1, the same version used in Continual World

To set up the environment, follow these instructions, (make sure you are in the same conda environment):
git clone https://github.com/Farama-Foundation/Metaworld
cd Metaworld
git checkout 0875192
pip install -e .

# Quick Start
You can simply run the bash script here:
./run.sh

# Acknowledgement

We appreciate the valuable work of the following repositories, which greatly contributed to our implementation:

continual_world – Provided an important benchmark for continual learning.
Metaworld – Used as the core environment for our experiments.
CoTASP – the base code of this implementation.
Special thanks to the open-source community for their continuous contributions!
