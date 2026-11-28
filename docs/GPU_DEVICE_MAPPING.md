# GPU Device Mapping Reference

## Physical Hardware (nvidia-smi order)
| nvidia-smi Index | GPU Model | VRAM | UUID |
|-----------------|-----------|------|------|
| 0 | NVIDIA GeForce RTX 3060 | 12 GB | `GPU-90e13f28-c001-c740-e848-110c3f713f16` |
| 1 | NVIDIA GeForce RTX 5060 Ti | 16 GB | `GPU-d7034f73-6baf-8727-cacd-975f53de70ac` |

## PyTorch/ComfyUI Order (via CUDA_VISIBLE_DEVICES)
The systemd service (`deploy/comfyui.service`, installed at
`/etc/systemd/system/comfyui.service`) pins devices **by UUID**, not by index:
```
CUDA_VISIBLE_DEVICES=GPU-d7034f73-...,GPU-90e13f28-...
```
Index- and `CUDA_DEVICE_ORDER`-based pins flipped between boots on this host
(observed 2026-10-22); UUID pins are stable.

This maps devices so PyTorch sees:
| cuda:X | GPU Model | VRAM | Role |
|--------|-----------|------|------|
| cuda:0 | RTX 5060 Ti | 16 GB | **Primary Compute + comfy default device** |
| cuda:1 | RTX 3060 | 12 GB | Donor/Secondary |

NOTE: do NOT add `--default-device` to the service — `main.py` rewrites
`CUDA_VISIBLE_DEVICES` from raw indices when it is set, wiping the UUID pin.

## Workflow Settings

### For DisTorch2 MultiGPU nodes (Flux 2):
```json
{
  "compute_device": "cuda:0",
  "donor_device": "cuda:1",
  "expert_mode_allocations": "cuda:0,8gb;cuda:1,4gb;cpu,*"
}
```

### Allocation Strategy (large GGUF models):
- **cuda:0 (5060 Ti)**: 8GB of weights + activations (~75% of the 16GB card)
- **cuda:1 (3060)**: Up to 4-8GB of weights
- **CPU**: Remainder (DisTorch2 streams layers on demand)

### Plain workflows (krea2, sdxl, qwen, hand-written MCP/agent graphs)
No device pinning needed — ComfyUI's default device is cuda:0 (5060 Ti).
Krea 2 Turbo INT8 runs fully resident there: ~12.4s/image at 1024×1024
(measured 2026-10-22; the same graph took 183–232s when the model was split
across the 12GB 3060 + RAM).

## Verification Commands

Check PyTorch device order:
```bash
python3 -c "import torch; [print(f'cuda:{i} = {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"
```

Check nvidia-smi order:
```bash
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv
```

## Troubleshooting

If device order is wrong:
1. Check `CUDA_VISIBLE_DEVICES` UUID order in `deploy/comfyui.service` + `/etc/systemd/system/comfyui.service`
2. Reload: `sudo systemctl daemon-reload && sudo systemctl restart comfyui`
3. Verify with the PyTorch command above (cuda:0 must be the 5060 Ti)

## Last Updated
2026-10-22 - UUID-based pinning added; cuda:0 = 5060 Ti = comfy default device
