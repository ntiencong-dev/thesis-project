from pytorch_nndct.apis import Inspector
import torch
import open_clip

MODEL_NAME  = "RN50"
PRETRAINED  = "openai"

# 1. Load the model
model, _, _ = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, cache_dir="./model_cache"
    )

# 2. Isolate visual backbone and define inputs
vision_model = model.visual
INPUT_SHAPE = (1, 3, 224, 224)
dummy_input = torch.randn(*INPUT_SHAPE)

# 3. Explicitly define the CPU device
device = torch.device("cpu")

# 4. Initialize Inspector
inspector = Inspector("DPUCZDX8G_ISA1_B4096") 

# 5. Pass the device argument during inspection
inspector.inspect(vision_model, (dummy_input,), device=device, output_dir="inspect_result")