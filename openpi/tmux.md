Install (if needed): sudo apt install tmux
Start: tmux new -s train
Detach: press Ctrl+b then d
Reattach: tmux attach -t train
List sessions: tmux ls

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 NVIDIA_VISIBLE_DEVICES=0 uv run scripts/train.py pi0_piper_finetune --exp-name=merge_ds_test3_lora_2 --overwrite --fsdp-devices 1


XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 NVIDIA_VISIBLE_DEVICES=0 uv run scripts/train.py pi0_piper_finetune --exp-name=merge_ds_test2_lora_vlm --fsdp-devices 1