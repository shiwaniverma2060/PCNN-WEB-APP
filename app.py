from flask import Flask, render_template, request, send_file
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy.signal import convolve2d
import io

app = Flask(__name__)

# Preset parameter sgets for PCNN
PCNN_PRESETS = {
    "satellite": {
        "iterations": 30,
        "alphaF": 0.05,
        "alphaL": 0.05,
        "beta": 0.3,
        "Vtheta": 15
    },
    "medical": {
        "iterations": 15,
        "alphaF": 0.1,
        "alphaL": 0.1,
        "beta": 0.2,
        "Vtheta": 20
    }
}

def pcnn_enhance(
    image_array: np.ndarray,
    iterations: int = 20,
    alphaF: float = 0.1,
    alphaL: float = 0.1,
    beta: float = 0.2,
    Vtheta: float = 20
) -> np.ndarray:
    """
    Single-channel PCNN enhancement.
    Input:  2D uint8 array (one channel)
    Output: 2D uint8 array (enhanced channel)
    """
    A = image_array.astype(np.float32)
    M, N = A.shape

    Y     = np.zeros((M, N), dtype=np.float32)
    Theta = np.ones((M, N), dtype=np.float32) * Vtheta
    F     = A.copy()
    L     = A.copy()

    # 3×3 linking weight kernel
    W = np.array([
        [0.5, 1.0, 0.5],
        [1.0,   0, 1.0],
        [0.5, 1.0, 0.5]
    ], dtype=np.float32)

    for _ in range(iterations):
        F = np.exp(-alphaF) * F + convolve2d(Y, W, mode='same', boundary='symm')
        L = np.exp(-alphaL) * L + convolve2d(Y, W, mode='same', boundary='symm')
        U = F * (1 + beta * L)
        Y = (U > Theta).astype(np.float32)
        Theta = Theta + Vtheta * Y - alphaL * (1 - Y)

    # Normalize the final membrane potential U to 0–255
    U = U - U.min()
    if U.max() > 0:
        U = U / U.max()
    return (U * 255).astype(np.uint8)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # 1) Read preset choice
        preset = request.form.get("preset", "satellite").lower()
        params = PCNN_PRESETS.get(preset, PCNN_PRESETS["satellite"])

        # 2) Read uploaded image
        file = request.files.get("image")
        if not file:
            return "No file uploaded", 400

        img = Image.open(file)
        arr = np.array(img)  # H×W×C (C=1 or 3)

        # 3) Process each channel
        if arr.ndim == 2:
            channels = [arr]
        else:
            channels = [arr[:, :, c] for c in range(arr.shape[2])]

        enhanced_channels = [
            pcnn_enhance(
                channel,
                iterations=params["iterations"],
                alphaF=params["alphaF"],
                alphaL=params["alphaL"],
                beta=params["beta"],
                Vtheta=params["Vtheta"]
            )
            for channel in channels
        ]

        # 4) Recombine into an image
        if len(enhanced_channels) == 1:
            out_arr = enhanced_channels[0]
            mode = "L"
        else:
            out_arr = np.stack(enhanced_channels, axis=2)
            mode = "RGB"

        enhanced_img = Image.fromarray(out_arr.astype(np.uint8), mode=mode)

        # ─── Post-Processing to counteract blur ───

        # a) Histogram equalization
        equalized = ImageOps.equalize(enhanced_img)

        # b) Unsharp‐mask sharpening
        sharpened = equalized.filter(ImageFilter.UnsharpMask(
            radius=2,      # try 1–3
            percent=150,   # try 100–200
            threshold=3    # try 1–5
        ))

        # c) Contrast boost
        enh_con = ImageEnhance.Contrast(sharpened)
        contrast_boosted = enh_con.enhance(1.3)

        # d) Brightness boost
        enh_bri = ImageEnhance.Brightness(contrast_boosted)
        final_img = enh_bri.enhance(1.1)

        # ─────────────────────────────────────────────

        # 5) Return as PNG
        buf = io.BytesIO()
        final_img.save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")

    # GET: render upload form with preset dropdown
    return render_template("index.html", presets=PCNN_PRESETS.keys())

if __name__ == "__main__":
    app.run(debug=True)
