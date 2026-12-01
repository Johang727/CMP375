import torch
import clip
from PIL import Image
import sys, os

if len(sys.argv) == 1:
    filename:str = "../tennis_racket_1.jpg"
else:
    filename:str = sys.argv[1]
    if not os.path.isfile(filename):
        print("Invalid File")
        exit(1)

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

image = preprocess(Image.open(filename)).unsqueeze(0).to(device)
labels = [
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a car",
    "a photo of food",
    "a photo of a person",
    "a photo of a tennis player"
]
text = clip.tokenize(labels).to(device)

with torch.no_grad():
    logits_per_image, _ = model(image, text)
    probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]

for label, prob in sorted(zip(labels, probs), key=lambda x: -x[1]):
    print(f"{label:22s}: {prob * 100:.2f}%")
