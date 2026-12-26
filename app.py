"""Local ResNet-18 bench for synthetic CAPTCHA-Scope samples."""
import base64
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from flask import Flask, request, send_file
from PIL import Image
from torch import nn
from torchvision.models import resnet18

from data_pipeline import (
    H, W, BLANK, CHAR2IDX, IDX2CHAR, NUM_CLASSES, SUPPORTED_METHODS,
    apply_preprocessing, normalize_image, resize_and_pad,
)

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "modelling" / "best.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


class CRNN(nn.Module):
    """Inference architecture from CRNN_Modeling.ipynb, with 64 CTC steps."""

    def __init__(self, hidden_size, layers):
        super().__init__()
        net = resnet18(weights=None)
        net.conv1.stride = (1, 1)
        for stage in (net.layer3, net.layer4):
            stage[0].conv1.stride = (2, 1)
            stage[0].downsample[0].stride = (2, 1)
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.recurrent = nn.LSTM(512, hidden_size, layers, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden_size * 2, NUM_CLASSES)

    def forward(self, images):
        rgb = ((images + 1) / 2).repeat(1, 3, 1, 1)
        features = self.backbone((rgb - self.mean) / self.std)
        sequence = features.mean(dim=2).transpose(1, 2).contiguous()
        sequence, _ = self.recurrent(sequence)
        return self.head(sequence).log_softmax(-1).transpose(0, 1).contiguous()


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(f"Place the ResNet-18 checkpoint at {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint.get("config", {})
    if cfg.get("backbone", "resnet18") != "resnet18":
        raise ValueError("The bench requires a ResNet-18 checkpoint.")
    if checkpoint.get("character_map", CHAR2IDX) != CHAR2IDX:
        raise ValueError("Checkpoint character map differs from data_pipeline.py.")
    method = cfg.get("preprocessing", "raw")
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported preprocessing method: {method}")
    weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if "recurrent.weight_hh_l0" not in weights:
        raise ValueError("Expected the CRNN_Modeling notebook checkpoint or its state_dict.")
    hidden = weights["recurrent.weight_hh_l0"].shape[1]
    layers = sum(key.startswith("recurrent.weight_hh_l") and not key.endswith("_reverse")
                 for key in weights)
    model = CRNN(hidden, layers)
    model.load_state_dict(weights, strict=True)
    return model.to(DEVICE).eval(), method


def greedy_decode(path):
    return "".join(IDX2CHAR[c] for i, c in enumerate(path)
                   if c != BLANK and (i == 0 or c != path[i - 1]))


def prefix_beam_search(sample: np.ndarray, width: int = 5) -> str:
    beams = {(): (0.0, -np.inf)}
    for timestep in sample:
        candidates = {}
        for prefix, (blank, nonblank) in beams.items():
            total = np.logaddexp(blank, nonblank)
            old_b, old_nb = candidates.get(prefix, (-np.inf, -np.inf))
            candidates[prefix] = (np.logaddexp(old_b, total + timestep[BLANK]), old_nb)
            for char in range(1, NUM_CLASSES):
                score = timestep[char]
                if prefix and prefix[-1] == char:
                    b, nb = candidates.get(prefix, (-np.inf, -np.inf))
                    candidates[prefix] = (b, np.logaddexp(nb, nonblank + score))
                    source = blank
                else:
                    source = total
                extended = prefix + (char,)
                b, nb = candidates.get(extended, (-np.inf, -np.inf))
                candidates[extended] = (b, np.logaddexp(nb, source + score))
        ranked = sorted(candidates.items(), key=lambda item: np.logaddexp(*item[1]), reverse=True)
        beams = dict(ranked[:width])
    best = max(beams, key=lambda p: np.logaddexp(*beams[p]))
    return ''.join(IDX2CHAR[c] for c in best)


def character_scores(logp, text):
    """Peak frame probability per character on the best CTC alignment."""
    if not text:
        return []
    states = [BLANK]
    for char in text:
        states.extend([CHAR2IDX[char], BLANK])
    prev = np.full(len(states), -np.inf)
    prev[0] = 0
    parents = []
    for frame in logp:
        scores = np.full_like(prev, -np.inf)
        parent = []
        for i, token in enumerate(states):
            skip = i >= 2 and token != BLANK and token != states[i - 2]
            start = max(0, i - (2 if skip else 1))
            j = max(range(start, i + 1), key=prev.__getitem__)
            scores[i] = prev[j] + frame[token]
            parent.append(j)
        parents.append(parent)
        prev = scores
    i = len(states) - 2 + int(prev[-1] > prev[-2])
    peaks = [0.0] * len(text)
    for t in reversed(range(len(logp))):
        if i % 2:
            peaks[i // 2] = max(peaks[i // 2], float(np.exp(logp[t, states[i]])))
        i = parents[t][i]
    return peaks


def read_image(data):
    with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as source:
        if source.width * source.height > 4_000_000 or getattr(source, "is_animated", False):
            raise ValueError
        source.verify()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError
    return image


@app.get("/")
@app.get("/index.html")
def home():
    return send_file(ROOT / "index.html")


@app.errorhandler(413)
def too_large(_):
    return {"error": "Choose an image up to 5 MB."}, 413


@app.post("/predict")
@torch.inference_mode()
def predict():
    data = request.get_data()
    try:
        image = read_image(data)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError, cv2.error):
        return {"error": "Use a valid still PNG, JPEG or WebP up to 4 megapixels."}, 400
    selected = request.args.get("prep", "checkpoint")
    if selected == "checkpoint":
        selected = method
    decoder = request.args.get("decoder", "beam")
    if selected not in SUPPORTED_METHODS or decoder not in ("greedy", "beam"):
        return {"error": "Invalid preprocessing or decoder."}, 400

    start = perf_counter()
    image = resize_and_pad(apply_preprocessing(image, method=selected), H, W)
    tensor = torch.from_numpy(normalize_image(image, (-1., 1.)))[None, None]
    logp = model(tensor.to(DEVICE))[:, 0].cpu().numpy()
    if decoder == "beam":
        text = prefix_beam_search(logp, width=5)
    else:
        text = greedy_decode(logp.argmax(axis=1).tolist())
    ms = round((perf_counter() - start) * 1000, 1)
    preview = cv2.imencode(".png", image)[1]
    return {"text": text, "method": selected, "device": DEVICE.type.upper(),
            "ms": ms, "scores": character_scores(logp, text),
            "preview": base64.b64encode(preview).decode("ascii")}


if __name__ == "__main__":
    model, method = load_model(CHECKPOINT)
    print(f"ResNet-18 ready ({DEVICE}, {method}) — http://127.0.0.1:5000/#bench")
    app.run(host="127.0.0.1", port=5000, threaded=False)
