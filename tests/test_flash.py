import torch
from flash_pytorch import FLASH


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# flash = FLASH(
#     dim=99,
#     group_size=4096,  # group size
#     causal=False,  # autoregressive or not
#     query_key_dim=256,  # query / key dimension
#     expansion_factor=5.0,  # hidden dimension = dim * expansion_factor
#     laplace_attn_fn=True,  # new Mega paper claims this is more stable than relu squared as attention function
# )

# x = torch.randn(8, 4096, 99)  # sequence will be auto-padded to nearest group size
# out = flash(x)  # (1, 1111, 512)
# print(out.shape)
# print(count_parameters(flash))
import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)


import torch
from src.models.components.flash import FLASHTransformer

model = FLASHTransformer(
    dim=99,  # model dimension
    depth=10,  # depth
    causal=False,  # autoregressive or not
    group_size=4096,  # size of the groups
    query_key_dim=128,  # dimension of queries / keys
    expansion_factor=2.0,  # hidden dimension = dim * expansion_factor
    norm_type="scalenorm",  # in the paper, they claimed scalenorm led to faster training at no performance hit. the other option is 'layernorm' (also default)
    shift_tokens=True,  # discovered by an independent researcher in Shenzhen @BlinkDL, this simply shifts half of the feature space forward one step along the sequence dimension - greatly improved convergence even more in my local experiments
)
print(count_parameters(model))
model = model.to("cuda")
x = torch.randn(8, 4096, 99).to(
    "cuda"
)  # sequence will be auto-padded to nearest group size

logits = model(x)  # (1, 1024, 20000)
print(logits.shape)
