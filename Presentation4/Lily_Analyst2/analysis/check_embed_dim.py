import torch
for run in ["run512", "run128"]:
    for fold in "ABCDE":
        sd = torch.load(f"{run}/nested_cv_runs/outer_{fold}/refit.pth", map_location="cpu")
        if isinstance(sd, dict):
            sd = sd.get("model_state_dict", sd)
        print(f"{run} fold {fold}: patch_projector weight {tuple(sd['patch_projector.0.weight'].shape)}")
