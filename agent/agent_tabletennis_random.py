import os
import sys
import time
import numpy as np
import pickle 
from src.controller import controller
import torch
import grpc
import evaluation_pb2
import evaluation_pb2_grpc

from utils import RemoteConnection 

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

src_path = os.path.join(ROOT, "src")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.isdir(src_path) and src_path not in sys.path:
    sys.path.insert(0, src_path)
    
from sb3_contrib import RecurrentPPO
 
custom_obs_keys = [
    'pelvis_pos',
    'body_qpos',
    'body_qvel',
    'ball_pos',
    'ball_vel',
    'paddle_pos',
    'paddle_vel',
    'paddle_ori',
    'reach_err',
    'touching_info',
    'act',
]

def get_custom_observation(rc, obs_keys):
    obs_dict = rc.get_obsdict()
    return rc.obsdict2obsvec(obs_dict, obs_keys).astype(np.float32) 

time.sleep(10)

LOCAL_EVALUATION = os.environ.get("LOCAL_EVALUATION")

rc = RemoteConnection("environment:8085" if LOCAL_EVALUATION else "localhost:8085")

_ = get_custom_observation(rc, custom_obs_keys)  
rc.set_output_keys(custom_obs_keys)

model_path = os.path.join(os.path.dirname(__file__), "Agent", "rl_model_859600000_steps.zip")
env_norm_path = os.path.join(os.path.dirname(__file__), "Agent", "rl_model_vecnormalize_859600000_steps.pkl")
 
device = 'cuda' if torch.cuda.is_available() else 'cpu'
policy = controller(model_path, env_norm_path,  
                    device=device)

flat_completed = None
trial = 0
while not flat_completed:
    flag_trial = None
    ret = 0

    print(f"PINGPONG: Start Resetting the environment and get 1st obs of iter {trial}")

    _ = rc.reset()
    policy.reset()
    print(f"Trial: {trial}, flat_completed: {flat_completed}")
    counter = 0

    while not flag_trial:
        obs_vec = get_custom_observation(rc, custom_obs_keys)
        action = policy.predict(obs_vec, deterministic=True)

        base = rc.act_on_environment(action)
 
        obs = base["feedback"][0]
        flag_trial = base["feedback"][2]
        flat_completed = base["eval_completed"]
        ret += base["feedback"][1]

        if flag_trial:
            print(f"Return was {ret}")
            print("*" * 100)
            break
        counter += 1
    trial += 1
