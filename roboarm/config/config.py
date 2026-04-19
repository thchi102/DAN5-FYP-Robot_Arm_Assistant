import os
# fallback to cpu if mps is not available for specific operations
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = "1"
import torch

# data directory
DATA_DIR = '/home/ethenj/Real2Sim_System/policy_test/ACT/act_data'
DATA_DIR_FYP = '/home/sqmluser/Desktop/fyp/roboarm/data'

# checkpoint directory
CHECKPOINT_DIR = '/home/ethenj/Real2Sim_System/policy_test/ACT'

# device
device = 'cpu'
if torch.cuda.is_available(): device = 'cuda'
#if torch.backends.mps.is_available(): device = 'mps'
os.environ['DEVICE'] = device

# robot port names
ROBOT_PORTS = {
    'leader': '/dev/tty.usbmodem57380045221',
    'follower': '/dev/tty.usbmodem57380046991'
}


# task config (you can add new tasks)
TASK_CONFIG = {
    'dataset_dir': DATA_DIR,
    'episode_len': 900,
    'state_dim': 7,
    'action_dim': 7,
    'cam_width': 640,
    'cam_height': 480,
    'camera_names': ['front'],
    'camera_port': 0
}

TASK_CONFIG_FYP = {
    'dataset_dir': DATA_DIR_FYP,
    'episode_len': 900,
    'state_dim': 7,
    'action_dim': 7,
    'cam_width': 640,
    'cam_height': 480,
    'camera_names': ['camera_high', 'camera_wrist_right'],
    'camera_port': 0
}

# policy config
POLICY_CONFIG = {
    'lr': 1e-5,
    'device': device,
    'num_queries': 100,
    'kl_weight': 10,
    'hidden_dim': 512,
    'dim_feedforward': 3200,
    'lr_backbone': 1e-5,
    'backbone': 'resnet18',
    'enc_layers': 4,
    'dec_layers': 7,
    'nheads': 8,
    'camera_names': ['front'],
    'policy_class': 'ACT',
    # 'temporal_agg': True
    'temporal_agg': True
}

# training config
TRAIN_CONFIG = {
    'seed': 42,
    'num_epochs': 20000,
    'batch_size_val': 64,
    'batch_size_train': 64,
    'eval_ckpt_name': 'policy_last.ckpt',
    'checkpoint_dir': CHECKPOINT_DIR,
    'resume_ckpt_name': 'policy_last.ckpt',
}