from typing import List
import random
import gym
import metaworld
import numpy as np
from gym.wrappers import TimeLimit

from jaxrl import wrappers

from jaxrl.wrappers.normalization import RescaleReward

def get_mt50() -> metaworld.MT50:
    saved_random_state = np.random.get_state()
    np.random.seed(999)
    random.seed(999)
    MT50 = metaworld.MT50()
    np.random.set_state(saved_random_state)
    return MT50

TASK_SEQS = {
    "cw10": [
        {'task': "hammer-v1", 'hint': 'Hammer a screw on the wall.'},
        {'task': "push-wall-v1", 'hint': 'Bypass a wall and push a puck to a goal.'},
        {'task': "faucet-close-v1", 'hint': 'Rotate the faucet clockwise.'},
        {'task': "push-back-v1", 'hint': 'Pull a puck to a goal.'},
        {'task': "stick-pull-v1", 'hint': 'Grasp a stick and pull a box with the stick.'},
        {'task': "handle-press-side-v1", 'hint': 'Press a handle down sideways.'},
        {'task': "push-v1", 'hint': 'Push the puck to a goal.'},
        {'task': "shelf-place-v1", 'hint': 'Pick and place a puck onto a shelf.'},
        {'task': "window-close-v1", 'hint': 'Push and close a window.'},
        {'task': "peg-unplug-side-v1", 'hint': 'Unplug a peg sideways.'},
    ],
    "mw40": [
        {'task': "faucet-open-v1", 'hint': 'Rotate the faucet counter-clockwise.'},
        {'task': "sweep-v1", 'hint': 'Sweep a puck off the table.'},
        {'task': "assembly-v1", 'hint': 'Pick up a nut and place it onto a peg.'},
        {'task': "lever-pull-v1", 'hint': 'Pull a lever down 90 degrees.'},
        {'task': "dial-turn-v1", 'hint': 'Rotate a dial 180 degrees.'},
        {'task': "stick-push-v1", 'hint': 'Grasp a stick and push a box using the stick.'},
        {'task': "coffee-button-v1", 'hint': 'Push a button on the coffee machine.'},
        {'task': "handle-pull-side-v1", 'hint': 'Pull a handle up sideways.'},
        {'task': "basketball-v1", 'hint': 'Dunk the basketball into the basket.'},
        {'task': "sweep-into-v1", 'hint': 'Sweep a puck into a hole.'},

        {'task': "disassemble-v1", 'hint': 'Pick a nut out of a peg.'},
        {'task': "coffee-push-v1", 'hint': 'Push a mug under a coffee machine.'},
        {'task': "plate-slide-v1", 'hint': 'Slide a plate into a cabinet.'},
        {'task': "plate-slide-side-v1", 'hint': 'Slide a plate into a cabinet sideways.'},
        {'task': "button-press-wall-v1", 'hint': 'Bypass a wall and press a button.'},
        {'task': "handle-press-v1", 'hint': 'Press a handle down.'},
        {'task': "handle-pull-v1", 'hint': 'Pull a handle up.'},
        {'task': "soccer-v1", 'hint': 'Kick a soccer into the goal.'},
        {'task': "plate-slide-back-side-v1", 'hint': 'Get a plate from the cabinet sideways.'},
        {'task': "plate-slide-back-v1", 'hint': 'Get a plate from the cabinet.'},

        {'task': "drawer-close-v1", 'hint': 'Push and close a drawer.'},
        {'task': "button-press-topdown-v1", 'hint': 'Press a button from the top.'},
        {'task': "reach-v1", 'hint': 'Reach a goal position.'},
        {'task': "button-press-topdown-wall-v1", 'hint': 'Bypass a wall and press a button from the top.'},
        {'task': "reach-wall-v1", 'hint': 'Bypass a wall and reach a goal.'},
        {'task': "peg-insert-side-v1", 'hint': 'Insert a peg sideways.'},
        {'task': "pick-out-of-hole-v1", 'hint': 'Pick up a puck from a hole.'},
        {'task': "pick-place-wall-v1", 'hint': 'Pick a puck, bypass a wall and place the puck.'},
        {'task': "button-press-v1", 'hint': 'Press a button.'},
        {'task': "pick-place-v1", 'hint': 'Pick and place a puck to a goal.'},

        {'task': "coffee-pull-v1", 'hint': 'Pull a mug from a coffee machine.'},
        {'task': "window-open-v1", 'hint': 'Push and open a window.'},
        {'task': "door-open-v1", 'hint': 'Open a door with a revolving joint.'},
        {'task': "door-close-v1", 'hint': 'Close a door with a revolving joint.'},
        {'task': "drawer-open-v1", 'hint': 'Open a drawer.'},
        {'task': "hand-insert-v1", 'hint': 'Insert the gripper into a hole.'},
        {'task': "box-close-v1", 'hint': 'Grasp the cover and close the box with it.'},
        {'task': "door-lock-v1", 'hint': 'Lock the door by rotating the lock clockwise.'},
        {'task': "door-unlock-v1", 'hint': 'Unlock the door by rotating the lock counter-clockwise.'},
        {'task': "bin-picking-v1", 'hint': 'Grasp the puck from one bin and place it into another bin.'},
    ],
    "cw1-stick-pull": [
        {'task': "stick-pull-v1", 'hint': 'Grasp a stick and pull a box with the stick.'},
    ],
    "cw1-hammer": [
        {'task': "hammer-v1", 'hint': 'Hammer a screw on the wall.'},
    ],
    "cw1-push-back": [
        "push-back-v1"
    ],
    "cw1-push": [
        "push-v1"
    ],
    "cw2-test": [
        {'task': "stick-pull-v1", 'hint': 'Grasp a stick and pull a box with the stick.'},
        {'task': "hammer-v1", 'hint': 'Hammer a screw on the wall.'},
    ],
    "cw2-ab-coffee-button": [
        {'task': "hammer-v1", 'hint': 'Hammer a screw on the wall.'},
        {'task': "coffee-button-v1", 'hint': 'Push a button on the coffee machine.'}
    ],
    "cw2-ab-handle-press": [
        {'task': "hammer-v1", 'hint': 'Hammer a screw on the wall.'},
        {'task': "handle-press-v1", 'hint': 'Press a handle down.'}
    ],
    "cw2-ab-window-open": [
        {'task': "hammer-v1", 'hint': 'Hammer a screw on the wall.'},
        {'task': "window-open-v1", 'hint': 'Push and open a window.'}
    ],
    "cw2-ab-reach": [
        {'task': "hammer-v1", 'hint': 'Hammer a screw on the wall.'},
        {'task': "reach-v1", 'hint': 'Reach a goal position.'}
    ],
    "cw2-ab-button-press": [
        {'task': "hammer-v1", 'hint': 'Hammer a screw on the wall.'},
        {'task': "button-press-v1", 'hint': 'Press a button.'}
    ],
    "cw3-test": [
        {'task': "faucet-close-v1", 'hint': 'Rotate the faucet clockwise.'},
        {'task': "stick-pull-v1", 'hint': 'Grasp a stick and pull a box with the stick.'},
        {'task': "shelf-place-v1", 'hint': 'Pick and place a puck onto a shelf.'}
    ],
    "cw5-hard": [
        {'task': "faucet-close-v1", 'hint': 'Rotate the faucet clockwise.'},
        {'task': "stick-pull-v1", 'hint': 'Grasp a stick and pull a box with the stick.'},
        {'task': "push-v1", 'hint': 'Push the puck to a goal.'},
        {'task': "shelf-place-v1", 'hint': 'Pick and place a puck onto a shelf.'},
        {'task': "window-close-v1", 'hint': 'Push and close a window.'},
    ]
}

TASK_SEQS["cw20"] = TASK_SEQS["cw10"] + TASK_SEQS["cw10"]
META_WORLD_TIME_HORIZON = 200
MT50 = get_mt50()

class RandomizationWrapper(gym.Wrapper):
    """Manages randomization settings in MetaWorld environments."""

    ALLOWED_KINDS = [
        "deterministic",
        "random_init_all",
        "random_init_fixed20",
        "random_init_small_box",
    ]

    def __init__(self, env: gym.Env, subtasks: List[metaworld.Task], kind: str) -> None:
        assert kind in RandomizationWrapper.ALLOWED_KINDS
        super().__init__(env)
        self.subtasks = subtasks
        self.kind = kind

        env.set_task(subtasks[0])
        if kind == "random_init_all":
            env._freeze_rand_vec = False
            env.seeded_rand_vec = True

        if kind == "random_init_fixed20":
            assert len(subtasks) >= 20

        if kind == "random_init_small_box":
            diff = env._random_reset_space.high - env._random_reset_space.low
            self.reset_space_low = env._random_reset_space.low + 0.45 * diff
            self.reset_space_high = env._random_reset_space.low + 0.55 * diff

    def reset(self, **kwargs) -> np.ndarray:
        if self.kind == "random_init_fixed20":
            self.env.set_task(self.subtasks[random.randint(0, 19)])
        elif self.kind == "random_init_small_box":
            rand_vec = np.random.uniform(
                self.reset_space_low, self.reset_space_high, size=self.reset_space_low.size
            )
            self.env._last_rand_vec = rand_vec

        return self.env.reset(**kwargs)


def get_subtasks(name: str) -> List[metaworld.Task]:
    return [s for s in MT50.train_tasks if s.env_name == name]


def get_single_env(
    name, seed, 
    randomization="random_init_all",
    add_episode_monitor=True,
    normalize_reward=False
    ):
    if name == "HalfCheetah-v3" or name == "Ant-v3":
        env = gym.make(name)
        env.seed(seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    else:
        env = MT50.train_classes[name]()
        env.seed(seed)
        env = RandomizationWrapper(env, get_subtasks(name), randomization)
        env.name = name
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        env = TimeLimit(env, META_WORLD_TIME_HORIZON)
    env = gym.wrappers.ClipAction(env)
    if normalize_reward:
        env = RescaleReward(env, reward_scale=1.0 / META_WORLD_TIME_HORIZON)
    if add_episode_monitor:
        env = wrappers.EpisodeMonitor(env)
    return env
    

if __name__ == "__main__":
    import time

    # def print_reward(env: gym.Env):
    #     obs, done = env.reset(), False
    #     i = 0
    #     while not done:
    #         i += 1
    #         next_obs, rew, done, _ = env.step(env.action_space.sample())
    #         print(i, rew)

    # tasks_list = TASK_SEQS["cw1-push"]
    # env = get_single_env(tasks_list[0], 1, "deterministic", normalize_reward=False)
    # env_normalized = get_single_env(tasks_list[0], 1, "deterministic", normalize_reward=True)

    # print_reward(env)
    # print_reward(env_normalized)

    tasks_list = TASK_SEQS["cw1-push"]
    s = time.time()
    env = get_single_env(tasks_list[0], 1, "random_init_all")
    print(time.time() - s)
    s = time.time()
    env = get_single_env(tasks_list[0], 1, "random_init_all")
    print(time.time() - s)

    o = env.reset()
    _, _, _, _ = env.step(np.array([np.nan, 1.0, -1.0, 0.0]))
    o_new = env.reset()
    print(o)
    print(o_new)
