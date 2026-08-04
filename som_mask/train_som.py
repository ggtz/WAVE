import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  
import numpy as np
from som_mask import som_network

from sentence_transformers import SentenceTransformer
from continual_world import TASK_SEQS
import time


def train_all_layer_soms(
    layer_embeddings: dict,
    input_dim: int = 384,
    som_size: tuple = (8, 8),
    num_iterations: int = 100,
    output_dir: str = "trained_soms"
):

    os.makedirs(output_dir, exist_ok=True)
    for layer_id , embeds in layer_embeddings.items():
        som = som_network.SOMNetwork(input_dim=input_dim , som_size=som_size , random_seed = layer_id )

        som.train(embeds, num_iterations=num_iterations)

        weight_path = os.path.join(output_dir, f"som_layer_{layer_id}.npy")
        som.save_weights(weight_path)
        layer_id += 1




if __name__ == "__main__":
    num_layers = 4
    num_tasks = 10
    input_dim = 384

    train_embed = {}
    task_name = 'mw40'
    seq_tasks = TASK_SEQS[task_name]
    task_encoder = SentenceTransformer('all-MiniLM-L12-v2')
    for number in range(4):
        task_embeddings = []
        for task_idx, dict_task in enumerate(seq_tasks):
            task_e = task_encoder.encode(dict_task["hint"])[np.newaxis, :]
            task_embeddings.append(task_e[0])  
        train_embed[number] = np.array(task_embeddings) 

   
    

    start_time = time.time() 
    train_all_layer_soms(
        layer_embeddings=train_embed,
        input_dim=input_dim,
        som_size=(8, 8),
        num_iterations=100,
        output_dir="trained_soms"
    )
    end_time = time.time()
    elapsed_time = end_time - start_time




