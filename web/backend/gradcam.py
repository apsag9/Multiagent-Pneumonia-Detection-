import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from backend.utils import tensor_to_rgb

def get_target_layer(mdl):
    """Return last conv layer of DenseNet121 denseblock4."""
    return mdl.features.denseblock4.denselayer16.conv2

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017).
    Registers forward/backward hooks on the specified conv layer.
    The spatial heatmap highlights regions most responsible for the prediction.
    """
    def __init__(self, mdl, target_layer):
        self.mdl          = mdl
        self.activations  = None
        self.gradients    = None
        self._hooks       = []
        self._hooks.append(
            target_layer.register_forward_hook(
                lambda m, i, o: setattr(self, 'activations', o.detach())))
        self._hooks.append(
            target_layer.register_full_backward_hook(
                lambda m, gi, go: setattr(self, 'gradients', go[0].detach())))

    def remove(self):
        for h in self._hooks:
            h.remove()

    def generate(self, inp, class_idx=None):
        """
        Args:
            inp       : (1, C, H, W) tensor on DEVICE
            class_idx : int or None (uses argmax if None)
        Returns:
            cam        : (H, W) float32 ndarray in [0, 1]
            class_idx  : int
            prob       : float  softmax probability for class_idx
        """
        self.mdl.eval()
        inp = inp.clone().requires_grad_(True)
        logits = self.mdl(inp)
        probs  = F.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.mdl.zero_grad()
        logits[0, class_idx].backward()

        # Global-average-pool gradients over spatial dims
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1,C,1,1)
        cam = (weights * self.activations).sum(1, keepdim=False)  # (1,H,W)
        cam = F.relu(cam).squeeze().cpu().numpy()                  # (H,W)

        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo + 1e-8)
        return cam, class_idx, probs[0, class_idx].item()

class GradCAMPP:
    """
    Grad-CAM++ (Chattopadhay et al., 2018).
    Uses second-order gradient weights for sharper, more accurate localisation.
    Particularly effective when multiple lesion patches are present.
    """
    def __init__(self, mdl, target_layer):
        self.mdl         = mdl
        self.activations = None
        self.gradients   = None
        self._hooks      = []
        self._hooks.append(
            target_layer.register_forward_hook(
                lambda m, i, o: setattr(self, 'activations', o.detach())))
        self._hooks.append(
            target_layer.register_full_backward_hook(
                lambda m, gi, go: setattr(self, 'gradients', go[0].detach())))

    def remove(self):
        for h in self._hooks:
            h.remove()

    def generate(self, inp, class_idx=None):
        self.mdl.eval()
        inp = inp.clone().requires_grad_(True)
        logits = self.mdl(inp)
        probs  = F.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.mdl.zero_grad()
        logits[0, class_idx].backward()

        grads = self.gradients       # (1,C,H,W)
        acts  = self.activations     # (1,C,H,W)

        # Second-order alpha weights (Grad-CAM++ paper, eq. 19)
        g2    = grads ** 2
        g3    = grads ** 3
        denom = 2.0 * g2 + acts.sum(dim=[2, 3], keepdim=True) * g3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha  = g2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=[2, 3], keepdim=True)

        cam = (weights * acts).sum(1, keepdim=False)
        cam = F.relu(cam).squeeze().cpu().numpy()

        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo + 1e-8)
        return cam, class_idx, probs[0, class_idx].item()

def overlay_heatmap(cam, img_rgb, alpha=0.45):
    """Resize cam to img_rgb, apply JET colormap, blend."""
    h, w = img_rgb.shape[:2]
    cam8 = (cv2.resize(cam, (w, h)) * 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(cam8, cv2.COLORMAP_JET),
                        cv2.COLOR_BGR2RGB)
    over = cv2.addWeighted(img_rgb, 1 - alpha, heat, alpha, 0)
    return heat, over

def activation_intensity_score(cam, top_k_pct=0.10):
    """
    Scalar activation score = mean of top-10% pixel values.
    Range [0, 1]. Higher = larger / more intense activation region.
    """
    flat = cam.flatten()
    k    = max(1, int(len(flat) * top_k_pct))
    return float(np.partition(flat, -k)[-k:].mean())

def generate_explainability_maps(model, inp_tensor, output_dir, file_id):
    """
    Orchestrates Agent 3 (Grad-CAM and Grad-CAM++).
    Saves overlays and original images, returning paths.
    """
    target_layer = get_target_layer(model)
    gc = GradCAM(model, target_layer)
    gcpp = GradCAMPP(model, target_layer)
    
    try:
        # Run Grad-CAM and Grad-CAM++ on Pneumonia class (index 1)
        cam_gc, _, _ = gc.generate(inp_tensor, class_idx=1)
        cam_gcpp, _, _ = gcpp.generate(inp_tensor, class_idx=1)
        
        activation_score = activation_intensity_score(cam_gc)
        
        img_rgb = tensor_to_rgb(inp_tensor.squeeze(0))
        heat_gc, over_gc = overlay_heatmap(cam_gc, img_rgb)
        _, over_gcpp = overlay_heatmap(cam_gcpp, img_rgb)
    finally:
        gc.remove()
        gcpp.remove()
        
    # Ensure directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    p_orig = os.path.join(output_dir, f"{file_id}_original.jpg")
    p_heat = os.path.join(output_dir, f"{file_id}_heatmap.jpg")
    p_over = os.path.join(output_dir, f"{file_id}_overlay.jpg")
    p_gcpp = os.path.join(output_dir, f"{file_id}_overlay_pp.jpg")
    
    # Save BGR format for cv2
    cv2.imwrite(p_orig, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(p_heat, cv2.cvtColor(heat_gc, cv2.COLOR_RGB2BGR))
    cv2.imwrite(p_over, cv2.cvtColor(over_gc, cv2.COLOR_RGB2BGR))
    cv2.imwrite(p_gcpp, cv2.cvtColor(over_gcpp, cv2.COLOR_RGB2BGR))
    
    return activation_score, p_orig, p_heat, p_over, p_gcpp
