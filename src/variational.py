import cv2
import numpy as np

class VariationalEnhancer:
    """
    Implements a physics-based variational model for underwater image restoration.
    Based on the underwater image formation model: I(x) = J(x)t(x) + B(1-t(x)).
    Uses Dark Channel Prior (DCP) heuristic for estimation.
    """
    def __init__(self, omega=0.95, win_size=15):
        """
        Args:
            omega (float): Residual parameter for transmission estimation (0.95 is standard).
            win_size (int): Window size for minimum filtering.
        """
        self.omega = omega
        self.win_size = win_size

    def get_dark_channel(self, image):
        """Calculates the dark channel of the image."""
        min_channel = np.min(image, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.win_size, self.win_size))
        dark_channel = cv2.erode(min_channel, kernel)
        return dark_channel

    def estimate_backlight(self, image, dark_channel):
        """
        Estimates the background light (B) using the brightest pixels in the dark channel.
        Approximation: Top 0.1% brightest pixels in dark channel.
        """
        h, w = dark_channel.shape
        num_pixels = h * w
        top_k = int(max(num_pixels * 0.001, 1))

        flat_img = image.reshape(num_pixels, 3)
        flat_dark = dark_channel.ravel()
        
        # Indices of top_k brightest pixels in dark channel
        indices = np.argpartition(flat_dark, -top_k)[-top_k:]
        
        # Mean of these pixels in original image is the background light
        backlight = np.mean(flat_img[indices], axis=0)
        return backlight

    def estimate_transmission(self, image, backlight):
        """
        Estimates the transmission map t(x).
        t(x) = 1 - omega * min_c(min_y(I^c(y) / A^c))
        """
        # Normalized image by background light
        norm_img = image / np.maximum(backlight, 0.001)
        
        # Dark channel of normalized image
        dark_channel = self.get_dark_channel(norm_img)
        
        transmission = 1 - self.omega * dark_channel
        return transmission

    def guided_filter(self, I, p, r, eps):
        """
        Guided Filter to refine the transmission map.
        I: Guidance image (gray)
        p: Input transmission map
        r: Radius
        eps: Regularization
        """
        mean_I = cv2.boxFilter(I, cv2.CV_64F, (r, r))
        mean_p = cv2.boxFilter(p, cv2.CV_64F, (r, r))
        mean_Ip = cv2.boxFilter(I * p, cv2.CV_64F, (r, r))
        cov_Ip = mean_Ip - mean_I * mean_p

        mean_II = cv2.boxFilter(I * I, cv2.CV_64F, (r, r))
        var_I = mean_II - mean_I * mean_I

        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I

        mean_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))
        mean_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))

        q = mean_a * I + mean_b
        return q

    def process(self, image_path=None, image_numpy=None):
        """
        Main processing method.
        Input: image (0-255, BGR if read by cv2).
        Output: Restored image (float 0-1, RGB).
        """
        if image_path:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not read image: {image_path}")
        else:
            img = image_numpy

        # Convert to float 0-1
        img_float = img.astype(np.float32) / 255.0

        # 1. Dark Channel
        dc = self.get_dark_channel(img_float)

        # 2. Backlight Estimation
        backlight = self.estimate_backlight(img_float, dc)
        
        # 3. Transmission Estimation
        raw_transmission = self.estimate_transmission(img_float, backlight)
        
        # 4. Refine Transmission with Guided Filter
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        refined_transmission = self.guided_filter(gray, raw_transmission, r=40, eps=1e-3)
        
        # Cliff transmission to avoid division by zero
        refined_transmission = np.maximum(refined_transmission, 0.1)

        # 5. Scene Radiance Recovery (J = (I - B)/t + B)
        # We process each channel
        output = np.empty_like(img_float)
        for i in range(3):
            output[:, :, i] = (img_float[:, :, i] - backlight[i]) / refined_transmission + backlight[i]

        # Clip values
        output = np.clip(output, 0, 1)
        
        return output, refined_transmission
