import numpy as np
import jax.numpy as jnp
from minisom import MiniSom
from typing import Tuple

class SOMNetwork:
    def __init__(
        self,
        input_dim: int,
        som_size: Tuple[int, int] = (32, 32),
        sigma: float = 1.0,
        learning_rate: float = 0.5,
        random_seed: int = 42
    ):
        self.som_x, self.som_y = som_size
        self.input_dim = input_dim
        self.som = MiniSom(
            x=self.som_x,
            y=self.som_y,
            input_len=input_dim,
            sigma=sigma,
            learning_rate=learning_rate,
            random_seed=random_seed
        )
        self._is_trained = False
    

    def train(self, data: np.ndarray, num_iterations: int = 100):
        self.som.random_weights_init(data)
        self.som.train_random(data, num_iterations)
        self._is_trained = True
        

    def get_bmu(self, e_k: np.ndarray) -> Tuple[int, int]:
        if not self._is_trained:
            raise ValueError("SOM must be trained before calling get_bmu.")
        return self.som.winner(e_k)
    
    
    def get_mask(self,e_k: np.ndarray,k:int,mask_dim:int):
        distances = self.som.activate(e_k)

        sortDistance = distances.argsort(axis=None) 
        top_k_index = sortDistance[:k]
        mask = np.zeros_like(sortDistance,dtype='float')
        for index in top_k_index:
            mask[index] = 1
        rep = 0
        old_mask_dim = mask.shape[0]
        while old_mask_dim * rep != mask_dim:
            rep += 1
        mask = np.tile(mask, rep)
        return mask

        

    def reinforce(self, e_k: np.ndarray, eta: float = 0.1):
        num_iterations = 100
        if not self._is_trained:
            raise ValueError("SOM must be trained before reinforcement.")
        self.som.update(e_k, self.som.winner(e_k), eta, num_iterations)

    def save_weights(self, path: str):
        np.save(path, self.som.get_weights())

    def load_weights(self, path: str):
        weights = np.load(path)
        self.som._weights = weights
        self._is_trained = True
 
