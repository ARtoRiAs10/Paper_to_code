import gym
from gym import wrappers
import cv2
import numpy as np

def make_atari(env_id):
    env = gym.make(env_id)
    env = wrappers.AtariPreprocessing(env, noop_max=30, 
        frame_skip=4, screen_size=84, terminal_on_life_loss=False, 
        grayscale_obs=True)
    return env

def wrap_deepmind(env, frame_stack=True):
    env = wrappers.FrameStack(env, 4)
    return env