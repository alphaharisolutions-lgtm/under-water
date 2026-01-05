import argparse
import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def evaluate(args):
    # We assume 'results' folder contains 'final_X.png' and 'data/UIEB/test/reference' contains 'X.png'
    # This is a general evaluation template
    
    restored = cv2.imread(args.restored)
    reference = cv2.imread(args.reference)
    
    if restored is None or reference is None:
        print("Error reading images.")
        return

    # Resize reference to match restored if different (due to model fixed size)
    if restored.shape != reference.shape:
        reference = cv2.resize(reference, (restored.shape[1], restored.shape[0]))
    
    # PSNR
    p_val = psnr(reference, restored)
    
    # SSIM
    # skimage ssim requires at least 7x7 window, images must be large enough
    # and we need to specify channel_axis (multichannel) or convert to gray
    s_val = ssim(reference, restored, channel_axis=2)
    
    print(f"File: {os.path.basename(args.restored)}")
    print(f"PSNR: {p_val:.4f} dB")
    print(f"SSIM: {s_val:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restored', type=str, required=True, help='Path to restored image')
    parser.add_argument('--reference', type=str, required=True, help='Path to ground truth image')
    
    args = parser.parse_args()
    evaluate(args)
