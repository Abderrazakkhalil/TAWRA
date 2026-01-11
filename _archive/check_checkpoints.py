import torch
from pathlib import Path

checkpoints = [
    "_archive/cleanup_20251223_192040/outputs/n2_dense_test/n2_best.pt",
    "_archive/cleanup_20251223_192040/outputs/n2_final/n2_best.pt",
    "_archive/cleanup_20251223_192040/outputs/n2_final_v2/n2_best.pt",
    "_archive/cleanup_20251223_192040/outputs/n2_integrated/n2_best.pt",
    "_archive/cleanup_20251223_192040/outputs/n2_optimized_test/n2_best.pt",
    "_archive/cleanup_20251223_192040/outputs/n2_optimized_v2/n2_best.pt",
    "_archive/cleanup_20251223_192040/outputs/n2_simple/n2_best.pt",
]

for cp in checkpoints:
    try:
        ck = torch.load(cp, map_location='cpu', weights_only=False)
        iou = ck.get('best_iou', 'N/A')
        steps = ck.get('total_steps', 'N/A')
        # Check architecture
        if 'policy_state_dict' in ck:
            keys = list(ck['policy_state_dict'].keys())
            has_voxel_conv1 = any('voxel_conv1' in k for k in keys)
            has_obb = any('obb_encoder' in k for k in keys)
            arch = f"voxel_conv1={has_voxel_conv1}, obb={has_obb}"
        else:
            arch = "unknown"
        print(f"{Path(cp).parent.name}: IoU={iou}, steps={steps}, {arch}")
    except Exception as e:
        print(f"{cp}: ERROR - {e}")
