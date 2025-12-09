import os
import numpy as np
from PIL import Image
from scipy import ndimage

def otsu_threshold(img):
    hist, _ = np.histogram(img.flatten(), bins=256, range=(0, 256))
    total = img.size
    sum_total = np.dot(np.arange(256), hist)

    sumB = 0
    wB = 0
    max_var = 0
    threshold = 0

    for t in range(256):
        wB += hist[t]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break

        sumB += t * hist[t]
        mB = sumB / wB
        mF = (sum_total - sumB) / wF

        between = wB * wF * (mB - mF) ** 2

        if between > max_var:
            max_var = between
            threshold = t

    return threshold

def roberts(image):
    kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
    ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)

    gx = ndimage.convolve(image, kx, mode='reflect')
    gy = ndimage.convolve(image, ky, mode='reflect')

    return np.hypot(gx, gy)


def prewitt(image):
    kx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=np.float32)

    ky = np.array([[1, 1, 1],
                   [0, 0, 0],
                   [-1, -1, -1]], dtype=np.float32)

    gx = ndimage.convolve(image, kx, mode='reflect')
    gy = ndimage.convolve(image, ky, mode='reflect')

    return np.hypot(gx, gy)


def sobel(image):
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)

    ky = np.array([[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]], dtype=np.float32)

    gx = ndimage.convolve(image, kx, mode='reflect')
    gy = ndimage.convolve(image, ky, mode='reflect')

    return np.hypot(gx, gy)


def freichen(image):
    s2 = np.sqrt(2)

    kx = np.array([[-1, 0, 1],
                   [-s2, 0, s2],
                   [-1, 0, 1]], dtype=np.float32)

    ky = np.array([[-1, -s2, -1],
                   [0, 0, 0],
                   [1, s2, 1]], dtype=np.float32)

    gx = ndimage.convolve(image, kx, mode='reflect')
    gy = ndimage.convolve(image, ky, mode='reflect')

    return np.hypot(gx, gy)

def to_binary(gradient):
    grad_norm = (gradient - gradient.min()) / (gradient.ptp() + 1e-8) * 255
    grad_uint8 = grad_norm.astype(np.uint8)

    th = otsu_threshold(grad_uint8)
    binary = (grad_uint8 >= th).astype(np.uint8) * 255

    return binary

def segment(image_path):
    img = Image.open(image_path).convert("L")
    arr = np.asarray(img, dtype=np.float32)

    if not os.path.exists("results"):
        os.makedirs("results")

    print("== Processing:", image_path)

    methods = {
        "roberts": roberts,
        "prewitt": prewitt,
        "sobel": sobel,
        "freichen": freichen
    }

    for name, func in methods.items():
        print(f"- Running {name}...")
        grad = func(arr)
        binary = to_binary(grad)
        Image.fromarray(binary).save(f"results/{name}_binary.png")
        print(f"  Saved: results/{name}_binary.png")

    print("== DONE ==")


path = "grayscale.png"    
segment(path)
