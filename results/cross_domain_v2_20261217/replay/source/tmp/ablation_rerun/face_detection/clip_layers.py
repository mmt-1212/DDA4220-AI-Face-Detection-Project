"""Read ViT-L/14 CLS features at the sites used by the RINE authors."""
import torch
from torch.nn import functional as F

BLOCK_COUNT = 24
WIDTH = 1024
FEATURE_SHAPE = (BLOCK_COUNT, WIDTH)


class IntermediateCLIP:
    def __init__(self, model):
        self.model = model
        self.weights = model.visual.state_dict()

    def norm(self, x, name):
        return F.layer_norm(x, (WIDTH,), self.weights[name + ".weight"],
                            self.weights[name + ".bias"])

    def linear(self, x, name):
        return F.linear(x, self.weights[name + ".weight"], self.weights[name + ".bias"])

    def __call__(self, images):
        w = self.weights
        x = F.conv2d(images, w["conv1.weight"], stride=14).flatten(2).transpose(1, 2)
        cls = w["class_embedding"].expand(len(images), 1, WIDTH)
        x = self.norm(torch.cat((cls, x), dim=1) + w["positional_embedding"], "ln_pre")
        states = []
        for index in range(BLOCK_COUNT):
            block = f"transformer.resblocks.{index}."
            attention = block + "attn."
            qkv = F.linear(self.norm(x, block + "ln_1"), w[attention + "in_proj_weight"],
                           w[attention + "in_proj_bias"])
            # OpenAI CLIP uses one attention head per 64 channels.
            q, k, v = qkv.reshape(len(images), -1, 3, WIDTH // 64, 64).permute(2, 0, 3, 1, 4)
            attended = F.scaled_dot_product_attention(q, k, v)
            x = x + self.linear(attended.transpose(1, 2).reshape_as(x), attention + "out_proj")
            normalized = self.norm(x, block + "ln_2")
            states.append(normalized[:, 0])
            hidden = self.linear(normalized, block + "mlp.c_fc")
            hidden = hidden * torch.sigmoid(1.702 * hidden)
            x = x + self.linear(hidden, block + "mlp.c_proj")
        embedding = self.norm(x[:, 0], "ln_post") @ w["proj"]
        return torch.stack(states, dim=1), embedding
