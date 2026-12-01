import torch
from huggingface_hub import hf_hub_download
from open_flamingo import create_model_and_transforms
from PIL import Image
from transformers import AutoModelForCausalLM
from types import SimpleNamespace


device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

_orig_from_pretrained = AutoModelForCausalLM.from_pretrained


def _patched_from_pretrained(*args, **kwargs):
  model = _orig_from_pretrained(*args, **kwargs)
  if hasattr(model, "config") and not hasattr(model.config, "hidden_size"):
    if hasattr(model.config, "d_model"):
      model.config.hidden_size = model.config.d_model
  if hasattr(model, "transformer") and hasattr(model.transformer, "wte"):

    def _get_input_embeddings():
      return model.transformer.wte

    def _set_input_embeddings(new_embeddings):
      model.transformer.wte = new_embeddings

    model.get_input_embeddings = _get_input_embeddings
    model.set_input_embeddings = _set_input_embeddings
  if hasattr(model, "transformer") and hasattr(model.transformer, "blocks"):

    def _get_decoder():
      return SimpleNamespace(layers=model.transformer.blocks)

    model.get_decoder = _get_decoder
  return model


AutoModelForCausalLM.from_pretrained = _patched_from_pretrained

model, image_processor, tokenizer = create_model_and_transforms(
    clip_vision_encoder_path="ViT-L-14",
    clip_vision_encoder_pretrained="openai",
    lang_encoder_path="anas-awadalla/mpt-1b-redpajama-200b",
    tokenizer_path="anas-awadalla/mpt-1b-redpajama-200b",
    cross_attn_every_n_layers=1,
    decoder_layers_attr_name="transformer.blocks",
)

checkpoint_path = hf_hub_download(
    "openflamingo/OpenFlamingo-3B-vitl-mpt1b",
    "checkpoint.pt",
)
model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=False)
model = model.to(device=device, dtype=dtype)
model.eval()

tokenizer.padding_side = "left"

# Interleaved few-shot prompt: two example images + target image
prompt = (
    "<image>This is a tennis player hitting a ball with a racket.<|endofchunk|>"
    "<image>This is a guy pointing<|endofchunk|>"
    "<image>This is"
)

images = [
    Image.open("../tennis_racket_1.jpg").convert("RGB"),
    Image.open("../point.png").convert("RGB"),
    Image.open("../tennis_racket_2.jpg").convert("RGB"),
]

# Shape expected by OpenFlamingo: (batch_size, num_media, num_frames, channels, height, width)
vision_x = torch.stack([image_processor(img) for img in images], dim=0)
vision_x = vision_x.unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype)

lang_x = tokenizer([prompt], return_tensors="pt").to(device)

with torch.no_grad():
    generated_ids = model.generate(
        vision_x=vision_x,
        lang_x=lang_x["input_ids"],
        attention_mask=lang_x["attention_mask"],
        max_new_tokens=15,
        num_beams=1,
        do_sample=False,
    )

# Decode only newly generated tokens
input_len = lang_x["input_ids"].shape[1]
completion = tokenizer.decode(generated_ids[0][input_len:], skip_special_tokens=True)
print("Prompt:", prompt)
print("Completion:", completion.strip())
