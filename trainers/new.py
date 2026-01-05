import os.path as osp
import pdb
import numpy as np
import os
import sys
import matplotlib
import matplotlib.pyplot as plt
plt.rcParams['text.usetex'] = False
import scienceplots
import time
import datetime
from transformers import AutoTokenizer, CLIPModel
import pandas as pd
import tqdm
import math
from functools import partial
from torch.utils.data import Dataset, DataLoader, random_split, Subset
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
from kan.KANLayer import *
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
from lifelines.statistics import logrank_test
from sksurv.metrics import concordance_index_censored
# from lifelines.utils import concordance_index as ci
from weightfunc import getvector
from plip.plip import PLIP
# sys.path.append('/home/wangdanqiong/CoOp-main/LLaVa_Med_main')
# from llavamed.llava.model.builder import load_pretrained_model
# Load model directly
# from transformers import AutoModelForCausalLM
from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.data import DataManager
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.utils import (
    MetricMeter, AverageMeter, tolist_if_not, count_num_param, load_checkpoint,
    save_checkpoint, mkdir_if_missing, resume_from_checkpoint,
    load_pretrained_weights
)
from lifelines import KaplanMeierFitter
from dassl.optim.lr_scheduler import *
# from . import model_coattn
# from . import patchlabel
from clip import clip
# from clip.llava.model.builder import load_pretrained_model
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
# from dataset.mydataset import *
from dassl.data.datasets import DATASET_REGISTRY, Datum, DatasetBase

_tokenizer = _Tokenizer()
device = torch.device('cuda:2')
# os.environ["CUDA_VISIBLE_DEVICES"] = "3"
agg = 'learnableprompt'
lam = 0.3
temperature = 0.5
criterion = torch.nn.CrossEntropyLoss(reduction='none')
neg_criterion = torch.nn.NLLLoss(reduction='none')
# mapping_pl =
# classnames_pl = ['Benign breast tissue sample, viewed at 20x magnification, showing no signs of metastasis.',
#                  'Malignant breast tissue,  viewed at 20x magnification, showing metastatic cancer cells.']
classnames_pl = [
    "A histological patch (20x magnification) of normal tissue",
    "A histological patch (20x magnification) with tumor cells"
]
# classnames_pl = [
#     "no metastatic lesions, organized glands, uniform cells, regular nuclei, light staining.",
#     "disrupted architecture, irregular nuclei with hyperchromasia, heterogeneous cells. Mitotic figures and invasive cells spreading through vessels or lymphatics are present."
# ]
# classnames_sl = [ 'highly aggressive breast cancer, displaying extensive necrosis, severe nuclear atypia, high mitotic activity, and widespread metastatic lesions, associated with very short-term survival.',
#         'high-grade breast cancer with severely disrupted tissue architecture, prominent nuclear atypia, frequent mitotic figures, and moderate inflammation, associated with short-term survival.',
#         'moderately differentiated breast cancer, showing mild nuclear atypia, limited inflammation, and partial architectural disruption, associated with medium-to-long-term survival.',
#         'low-grade breast cancer with well-organized glandular structures, minimal nuclear atypia, and no signs of metastasis, associated with long-term survival.'
# ]

container = set()
# container.add((0, 'A whole-slide image (20x magnification) of highly aggressive breast cancer, displaying extensive necrosis, severe nuclear atypia, high mitotic activity, and widespread metastatic lesions, associated with very short-term survival.'))
# container.add((1, 'A whole-slide image (20x magnification) of high-grade breast cancer with severely disrupted tissue architecture, prominent nuclear atypia, frequent mitotic figures, and moderate inflammation, associated with short-term survival.'))
# container.add((2, 'A whole-slide image (20x magnification) of moderately differentiated breast cancer, showing mild nuclear atypia, limited inflammation, and partial architectural disruption, associated with medium-to-long-term survival.'))
# container.add((3, 'A whole-slide image (20x magnification) of low-grade breast cancer with well-organized glandular structures, minimal nuclear atypia, and no signs of metastasis, associated with long-term survival.'))
# container.add((0, 'wsi of highly aggressive breast cancer, displaying extensive necrosis, severe nuclear atypia, and widespread metastatic lesions.'))
# container.add((1, 'wsi of high-grade breast cancer with severely disrupted tissue architecture, prominent nuclear atypia, frequent mitotic figures, and moderate inflammation.'))
# container.add((2, 'wsi of moderately differentiated breast cancer, showing mild nuclear atypia, limited inflammation, and partial architectural disruption.'))
# container.add((3, 'wsi of low-grade breast cancer with well-organized glandular structures, minimal nuclear atypia, and no signs of metastasis.'))
container.add((0, 'A whole-slide image (20x magnification) of aggressive breast cancer'))
container.add((1, 'A whole-slide image (20x magnification) of infiltrative breast cancer'))
container.add((2, 'A whole-slide image (20x magnification) of moderate breast cancer'))
container.add((3, 'A whole-slide image (20x magnification) of low-grade breast cancer'))

mapping = {label: classname for label, classname in container}
labels = list(mapping.keys())
labels.sort()
classnames_sl = [mapping[label] for label in labels]


def hyperbolic_projection(x):
    """
    将一个向量投影到超双曲空间
    使用 Poincaré 投影公式
    """
    norm = torch.norm(x, dim=-1, keepdim=True)
    return x / torch.sqrt(1 + norm ** 2)


# 余弦相似度损失函数
def hyperbolic_alignment_loss(x, y):
    """
    计算超双曲空间中两组特征的相似度并计算损失
    """
    x_proj = hyperbolic_projection(x)
    y_proj = hyperbolic_projection(y)

    # 使用余弦相似度计算对齐损失
    pdb.set_trace()
    cos_sim = F.cosine_similarity(x_proj, y_proj, dim=-1)
    return cos_sim

def binloss(sim, patch_label):
    # patch_label = F.one_hot(patch_label, num_classes=2)
    binloss = F.cross_entropy(sim.float(), patch_label.float())
    binloss /= sim.size(0)
    return binloss

class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)

class GCELoss(nn.Module):
    def __init__(self, q=0.7):
        super(GCELoss, self).__init__()
        self.q = q
        assert 0 <= self.q <= 1, "q must be in the range [0, 1]"

    def forward(self, preds, targets):
        """
        targets: 类别索引，形状为 (batch_size,)
        preds: softmax 输出的概率分布，形状为 (batch_size, num_classes)
        """
        # 确保 preds 是 (batch_size, num_classes)
        assert preds.dim() == 2, "preds must have shape (batch_size, num_classes)"
        batch_size, num_classes = preds.size()

        # 将 targets 转换为 one-hot 形式
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).float()

        # 计算每个样本的预测概率（针对真实标签的概率）
        pred_probs = torch.sum(preds * targets_one_hot, dim=1)  # shape: (batch_size,)

        # 避免 log(0) 和数值不稳定问题
        pred_probs = torch.clamp(pred_probs, min=1e-8, max=1.0)

        # 根据 q 值计算广义交叉熵损失
        if self.q == 0:
            loss = -torch.log(pred_probs)  # 标准交叉熵
        else:
            loss = (1 - pred_probs ** self.q) / self.q

        return loss.mean()

gce_loss = GCELoss(q=0.3)

def  load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)


    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())


    return model


class TextEncoderpl(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward_one_prompt(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        tokenized_prompts = tokenized_prompts.to(device)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x

    def forward(self, prompts, tokenized_prompts):
        pos_txt_features = self.forward_one_prompt(prompts[0], tokenized_prompts[0])
        neg_txt_features = self.forward_one_prompt(prompts[1], tokenized_prompts[1])

        return pos_txt_features, neg_txt_features


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class PromptLearner(nn.Module):
    def __init__(self, cfg, init, N_CTX, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = N_CTX
        ctx_init = init
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:
            # random initialization
            if cfg.TRAINER.COOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.COOP.CLASS_TOKEN_POSITION

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts


class PromptLearnerpl(nn.Module):
    def __init__(self, cfg, N_CTX, classnames, clip_model):
        super().__init__()
        classnames = classnames
        n_cls = len(classnames)
        n_ctx = N_CTX
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        # random initialization
        # print("Initializing a generic context for POS/NEG prompt")
        pos_ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
        neg_ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(pos_ctx_vectors, std=0.02)
        nn.init.normal_(neg_ctx_vectors, std=0.02)
        pos_prompt_prefix = " ".join(["P"] * n_ctx)
        neg_prompt_prefix = " ".join(["N"] * n_ctx)

        # print(f'Initial positive context: "{pos_prompt_prefix}"')
        # print(f'Initial negative context: "{neg_prompt_prefix}"')
        # print(f"Number of context words (tokens): {n_ctx}")

        self.pos_ctx = nn.Parameter(pos_ctx_vectors)  # to be optimized
        self.neg_ctx = nn.Parameter(neg_ctx_vectors)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]

        pos_prompts = [pos_prompt_prefix + " " + name + "." for name in classnames]
        neg_prompts = [neg_prompt_prefix + " " + name + "." for name in classnames]

        pos_tokenized_prompts = torch.cat([clip.tokenize(p) for p in pos_prompts]).cuda()
        neg_tokenized_prompts = torch.cat([clip.tokenize(p) for p in neg_prompts]).cuda()
        with torch.no_grad():
            pos_tokenized_prompts = pos_tokenized_prompts.cpu()
            embedding = clip_model.token_embedding(pos_tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = [pos_tokenized_prompts, neg_tokenized_prompts]  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.COOP.CLASS_TOKEN_POSITION

    def forward_one_prompt(self, ctx):
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,  # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i: i + 1, :, :]
                class_i = suffix[i: i + 1, :name_len, :]
                suffix_i = suffix[i: i + 1, name_len:, :]
                ctx_i_half1 = ctx[i: i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i: i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,  # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i: i + 1, :, :]
                class_i = suffix[i: i + 1, :name_len, :]
                suffix_i = suffix[i: i + 1, name_len:, :]
                ctx_i = ctx[i: i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,  # (1, name_len, dim)
                        ctx_i,  # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts

    def forward(self):
        pos_prompts = self.forward_one_prompt(self.pos_ctx)
        neg_prompts = self.forward_one_prompt(self.neg_ctx)

        return [pos_prompts, neg_prompts]


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = PromptLearner(cfg, None, 16, classnames, clip_model)
        self.prompt_learner_pl = PromptLearner(cfg,None,16 , classnames_pl, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.tokenized_prompts_pl = self.prompt_learner_pl.tokenized_prompts
        self.text_encoder = TextEncoder(clip_model)
        self.proto = nn.Parameter(torch.randn(16, 512))
        self.proto_t = nn.Parameter(torch.randn(16, 512))
        self.crossattention1 = MultiHeadAttention(512, 1)
        self.crossattention2 = MultiHeadAttention(512, 1)
        # tokenizer, model, image_processor, context_len = load_pretrained_model(
        #     model_path="facebook/opt-350m",
        #     model_base=None,
        #     model_name='llava-med-v1.5-mistral-7b',load_8bit=False, load_4bit=False, device="cuda"
        # )
        # model = LlavaMistralForCausalLM.from pretrained(model_path, low_cpu_mem_usage = True, ** kwargs)
        # self.text_encoderpl = TextEncoderpl(clip_model)
        # self.text_encoder_pl = TextEncoder(clip_model_pl)
        self.dtype = clip_model.dtype
        # self.upgrading = nn.Sequential(nn.Linear(2,4), nn.Tanh())
        #################################################################
        ######################    self.alpha   ##########################
        #################################################################
        # self.alpha = nn.Parameter(torch.tensor(0.66667))
        # self.beta = nn.Parameter(torch.tensor(1.0))
        # self.fc = nn.Linear(512, 1)
        # self.q = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 128), nn.Tanh())
        # self.v = nn.Identity()
        # self.fcc = nn.Conv1d(1, 1, kernel_size=512)
        self.k_sample = 8
        # self.plipmodel = clip_model
        # self.tokenizer = AutoTokenizer.from_pretrained("vinid/plip")
        # self.inputs = self.tokenizer(['A whole-slide image (20x magnification) of aggressive breast cancer',
        #                               'A whole-slide image (20x magnification) of infiltrative breast cancer',
        #                               'A whole-slide image (20x magnification) of moderate breast cancer',
        #                               'A whole-slide image (20x magnification) of low-grade breast cancer'],
        #                              padding=True,
        #                              return_tensors="pt")
        # self.inputspl = self.tokenizer([
        #                                 "A histological patch (20x magnification) of normal tissue",
        #                                 "A histological patch (20x magnification) with tumor cells"],
        #                              padding=True,
        #                              return_tensors="pt")
        # self.inputs = self.inputs.to(device)
        # self.inputspl = self.inputspl.to(device)
        # self.kanlayer1 = KANLayer(in_dim=512, out_dim=512//4)
        # self.kanlayer2 = KANLayer(in_dim=512//4, out_dim=1)
        # self.lkrelu = nn.LeakyReLU(1e-2)
        # self.kanlayer3 = KANLayer(in_dim=512, out_dim=512//4)
        # self.kanlayer4 = KANLayer(in_dim=512, out_dim=512//4)
        # self.kanlayer5 = KANLayer(in_dim=512//4, out_dim=512)
        # self.kanlayer6 = KANLayer(in_dim=512//4, out_dim=512)
        # self.kanlayer7 = KANLayer(in_dim=512//4, out_dim=512)
        # self.kanlayer8 = KANLayer(in_dim=512//4, out_dim=512)
        self.visualadapter = nn.Sequential(
            nn.Linear(512, 512 // 4, bias=False),
            # QuickGELU(),
            nn.ReLU(),
            nn.Linear(512//4, 512, bias=False),
        )
        for layer in self.visualadapter:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std = 0.02)
        self.visualadapter_pl = nn.Sequential(
            nn.Linear(512, 512 // 4, bias=False),
            # QuickGELU(),
            nn.ReLU(),
            nn.Linear(512 // 4, 512, bias=False),
        )
        for layer in self.visualadapter_pl:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std = 0.02)
        self.txtadapter = nn.Sequential(
            nn.Linear(512, 512 // 4, bias=False),
            # QuickGELU(),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(512 // 4, 512, bias=False),
        )
        for layer in self.txtadapter:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std = 0.02)
        self.txtadapter_pl = nn.Sequential(
            nn.Linear(512, 512 // 4, bias=False),
            # QuickGELU(),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(512 // 4, 512, bias=False),
        )
        for layer in self.txtadapter_pl:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std = 0.02)

        self.attention1 = nn.Sequential(
            nn.Linear(512, 128),  # matrix V
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)  # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
        )
        for layer in self.attention1:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std = 0.02)
                nn.init.zeros_(layer.bias)

        self.attention2 = nn.Sequential(
            nn.Linear(512, 128),  # matrix V
            nn.ReLU(inplace=True),
            nn.Linear(128, 8)  # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
        )
        for layer in self.attention2:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)


        # if agg =='learnableprompt':
        #     self.attention2 = nn.Sequential(
        #         # self.kanlayer1,
        #         nn.Linear(512, 128),  # matrix V
        #         nn.LeakyReLU(negative_slope=0.01),
        #         # self.kanlayer2
        #         nn.Linear(128, 1)  # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
        #     )
        #     self.attention2k = nn.Sequential(
        #         nn.Linear(512, 128),  # matrix V
        #         nn.LeakyReLU(negative_slope=0.01),
        #         nn.Linear(128, 1)  # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
        #     )
        #     self.attention2v = nn.Sequential(
        #         nn.Linear(512, 128),  # matrix V
        #         nn.LeakyReLU(negative_slope=0.01),
        #         nn.Linear(128, 1)  # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
        #     )
        #     for layer in self.attention2:
        #         if isinstance(layer, nn.Linear):
        #             nn.init.trunc_normal_(layer.weight, std = 0.02)
        #             nn.init.zeros_(layer.bias)

    def forward(self, clipfeat, uncertainty):
        clipfeat_res_pl = self.visualadapter_pl(clipfeat)
        clipfeat_pl = 0.2*clipfeat_res_pl + 0.8*clipfeat#p,2

        # A = self.attention1(clipfeat_pl)  # p,1
        # A = torch.transpose(A, 1, 0)  # 1,p
        # A = F.softmax(A, dim=1)  # 1,p
        # patchfeat = torch.mm(A, clipfeat_pl).squeeze()  # 512
        # patchfeat = patchfeat / (patchfeat.norm(dim=-1, keepdim=True)+ 1e-6)  # 512

        prompts_pl = self.prompt_learner_pl()#2,77,512
        tokenized_prompts_pl = self.tokenized_prompts_pl#2,77
        # text_features_pl, neg_text_features_pl = self.text_encoder(prompts_pl, tokenized_prompts_pl)#2,512
        text_features_pl = self.text_encoder(prompts_pl, tokenized_prompts_pl)#4,512
        # text_features_pl = self.plipmodel.model.get_text_features(**self.inputspl)
        text_features_pl_res = self.txtadapter_pl(text_features_pl)
        text_features_pl = 0.2 * text_features_pl_res + 0.8*text_features_pl
        text_features_pl = text_features_pl / (text_features_pl.norm(dim=-1, keepdim=True)+ 1e-6)
        # neg_text_features_pl = neg_text_features_pl / (neg_text_features_pl.norm(dim=-1, keepdim=True)+ 1e-6)

        num = max(clipfeat.size(0)//5, 1)
        clipfeat_pl = clipfeat_pl / (clipfeat_pl.norm(dim=-1, keepdim=True)+ 1e-6)  # 1024
        # sim1 = hyperbolic_alignment_loss(clipfeat_pl, text_features_pl).unsqueeze(0)#4
        sim1 = clipfeat_pl@text_features_pl.t()
        # V = self.v(clipfeat_pl)  # N x V, unsorted
        # Q = self.q(clipfeat_pl).view(clipfeat_pl.shape[0], -1)  # N x wQ, unsorted
        # c = self.fc(clipfeat_pl.view(clipfeat_pl.shape[0], -1))
        # handle multiple classes without for loop
        # _, m_indices = torch.sort(c, 0, descending=True)  # sort class scores along the instance dimension, m_indices in shape N x C
        # m_feats = torch.index_select(clipfeat_pl, dim=0, index=m_indices[0, :])  # select critical instances, m_feats in shape C x K
        # q_max = self.q(m_feats)  # compute queries of critical instances, q_max in shape C x Q
        # A = torch.mm(Q, q_max.transpose(0, 1))  # compute inner product of Q to each entry of q_max, A in shape N x C, each column contains unnormalized attention scores
        # A = F.softmax(A / torch.sqrt(torch.tensor(Q.shape[1], dtype=torch.float32, device=device)),0)  # normalize attention scores, A in shape N x C,
        # B = torch.mm(A.transpose(0, 1), V)  # compute bag representation, B in shape C x V
        # B = B.view(1, B.shape[0], B.shape[1])  # 1 x 1 x 512
        # C = self.fcc(B)  # 1 x C x 1
        # C = C.view(1, -1)
        # neg_sim1 = clipfeat_pl@neg_text_features_pl.t()
        # logits_per_image = torch.cat([sim1.detach().unsqueeze(-1), neg_sim1.unsqueeze(-1)], dim=-1)
        # logits_per_image = F.softmax(logits_per_image, dim=-1)
        # p_yes, p_no = logits_per_image[:, :, 0].squeeze(-1), logits_per_image[:, :, 1].squeeze(-1)
        # idx_select = (p_clean > 0.5).cpu()
        # A = self.attention1(clipfeat_pl)
        # A = torch.transpose(A, 1, 0)
        # A = F.softmax(A, dim=-1)
        # top_p_ids = torch.topk(A, self.k_sample)[1][-1]
        # top_p = torch.index_select(clipfeat_pl, dim=0, index=top_p_ids)
        # top_n_ids = torch.topk(-A, self.k_sample, dim=1)[1][-1]
        # top_n = torch.index_select(clipfeat_pl, dim=0, index=top_n_ids)
        # all_instances = torch.cat([top_p, top_n], dim=0)#16,512
        # all_instances = all_instances.mean(dim=0)
        # plagg = torch.mm(A, clipfeat_pl)
        # sev = (all_instances.unsqueeze(0) @ text_features_pl.t()).unsqueeze(0)#1,2
        # selected_samples = sim1[sim1[:, 0] < sim1[:, 1]]
        # if selected_samples.size(0) == 0:
        #     max_idx = torch.argmax(sim1[:, 1])
        #     selected_samples = sim1[max_idx]
        #     patchsim = selected_samples.unsqueeze(0).unsqueeze(0)
        # elif selected_samples.size(0) == 1:#1,2
        #     patchsim = selected_samples.unsqueeze(0)
        # else:
        #     patchsim = selected_samples#2346,2
        #     A = self.attention1(patchsim)
        #     A = torch.transpose(A, 1, 0)  # 1,4
        #     A = F.softmax(A, dim=-1)
        #     patchsim = torch.mm(A, patchsim).unsqueeze(0)  # 1,1,2

        top_values, _ = torch.topk(sim1, k=num, dim=0, largest=True, sorted=False)
        top_values = F.softmax(top_values, dim = -1)
        patchsim = top_values.mean(dim=0).unsqueeze(0).unsqueeze(0)
        # sev = F.interpolate(patchsim, size=4, mode='nearest').squeeze(0).squeeze(0)
        sev = F.interpolate(patchsim, size=4, mode='linear', align_corners=True).squeeze(0)

        sev = sev.flip(0)
        # sev = F.softmax(sev, dim = -1)
        sev = F.softmax(sev/uncertainty, dim = -1)
        # sev = patchsim[1]
        # self.inc = torch.tensor([1.0, 1 + uncertainty, 1 + 2 * uncertainty, 1 + 3 * uncertainty], device=device)
        # self.dec = torch.tensor([1 + 3 * uncertainty, 1 + 2 * uncertainty, 1 + uncertainty, 1.0], device=device)
        # sev = (1 - sev) * self.inc * self.alpha + sev * self.dec * self.beta

        clipfeat_res = self.visualadapter(clipfeat)
        clipfeat = 0.2 * clipfeat_res + 0.8 * clipfeat#p,2

        prompts = self.prompt_learner()#4,77,512
        tokenized_prompts = self.tokenized_prompts#4,77
        text_features = self.text_encoder(prompts, tokenized_prompts)#4,512
        # text_features = self.plipmodel.model.get_text_features(**self.inputs)
        text_features_res = self.txtadapter(text_features)
        text_features = 0.2* text_features_res+0.8*text_features
        text_features = text_features/(text_features.norm(dim = -1, keepdim = True)+ 1e-6)

        # B = self.attention2(clipfeat)
        # B = self.kanlayer1(clipfeat)[0]
        # B = self.lkrelu(B)#p,512
        # B = self.kanlayer2(B)[0]
        # B = torch.transpose(B, 1, 0)
        # B = F.softmax(B, dim=-1)
        # clipfeat = torch.mm(B, clipfeat).squeeze()
        # k = self.attention2k(text_features_pl)#4，1
        # v = self.attention2v(text_features_pl)#4，1
        # k = torch.transpose(k, 1, 0)#1，4
        # v = torch.transpose(v, 1, 0)#1，4
        # k = F.softmax(k, dim=-1)#1，4
        # v = F.softmax(v, dim=-1)#1，4
        # pdb.set_trace()
        # clipfeat, as1 = self.crossattention2(clipfeat.unsqueeze(0), k, v)
        # clipfeat = clipfeat.squeeze()
        proto = torch.cat([self.proto, text_features], 0)
        # pdb.set_trace()
        # self.proto = nn.Parameter(torch.cat([self.proto, text_features_pl], 0))
        clipfeat_new, attnsc = self.crossattention1(clipfeat, proto, proto)
        clipfeat_new = clipfeat_new.squeeze()
        A = self.attention1(clipfeat_new)
        A = torch.transpose(A, 1, 0)  # 1,4
        A = F.softmax(A, dim=-1)
        clipfeat_new = torch.mm(A, clipfeat_new)
        # clipfeat = clipfeat.mean(dim=0)
        clipfeat_new = clipfeat_new / (clipfeat_new.norm(dim = -1, keepdim = True)+ 1e-6)


        proto_t = torch.cat([self.proto_t, text_features_pl], 0)#4458*512
        # B = self.attention2(proto_t)
        # B = torch.transpose(B, 1, 0)
        # B = F.softmax(B, dim = -1)
        # proto_t = torch.mm(B, proto_t)
        # pdb.set_trace()
        text_features_new, attnsc = self.crossattention2(text_features, proto_t, proto_t)
        text_features_new = text_features_new.squeeze()
        # clipfeat = clipfeat.mean(dim=0)
        text_features_new = text_features_new / (text_features_new.norm(dim = -1, keepdim = True)+ 1e-6)





        # logits = hyperbolic_alignment_loss(clipfeat, text_features).unsqueeze(0)#4



        logits = clipfeat_new @ text_features_new.t()
        logits = logits * sev
        Y_hat = torch.topk(logits, 1, dim=1)[1].to(torch.int64)
        # hazards=torch.sigmoid(logits)
        # hazards = F.softmax(logits, dim = -1)
        # print(logits)
        S = torch.cumprod(1 - logits, dim=-1)
        # pdb.set_trace()

        return sim1, logits, S, Y_hat
        # return sim1, logits, p_yes, p_no

class BaseCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = PromptLearner(cfg, None, 8, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.text_encoder = TextEncoder(clip_model)
        self.dtype = clip_model.dtype
        self.attention2 = nn.Sequential(
            nn.Linear(512, 128),  # matrix V
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(128, 1)  # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
        )
        for layer in self.attention2:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, clipfeat, uncertainty):
        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)#4,512
        text_features = text_features/(text_features.norm(dim = -1, keepdim = True)+ 1e-6)

        # B = self.attention2(clipfeat)  # 4,1
        # B = torch.trranspose(B, 1, 0)  # 1,4
        # B = F.softmax(B, dim=-1)
        # clipfeat = torch.mm(B, clipfeat).squeeze()  # 1*4,4*384->384
        clipfeat = torch.mean(clipfeat, dim = 0)
        # clipfeat = torch.max(clipfeat, dim=0)[0]
        clipfeat = clipfeat / (clipfeat.norm(dim = -1, keepdim = True)+ 1e-6)

        logits = clipfeat @ text_features.t().unsqueeze(0)
        Y_hat = torch.topk(logits, 1, dim=1)[1].to(torch.int64)
        # hazards = F.softmax(logits, dim = -1)
        # print(hazards)
        # pdb.set_trace()
        S = torch.cumprod(1 - logits, dim=-1)
        # pdb.set_trace()
        return logits, S, Y_hat

@TRAINER_REGISTRY.register()
class CoOp5f(TrainerX):
    """Context Optimization (CoOp).

    Learning to Prompt for Vision-Language Models
    https://arxiv.org/abs/2109.01134
    """
    def __init__(self,datasets, i,args, cfg):
        self.args = args
        trainset, valset = datasets
        self.trainloader = DataLoader(trainset, batch_size=1, shuffle=True,num_workers=0, pin_memory=False)
        self.valloader = DataLoader(valset, batch_size=1, shuffle=True,num_workers=0, pin_memory=False)
        self.cur = i
        super().__init__(cfg=cfg)

    def build_data_loader(self):
        """Create essential data-related attributes.

        A re-implementation of this method must create the
        same attributes (self.dm is optional).
        """
        # dm = DataManager(self.cfg)

        self.train_loader_x = self.trainloader
        self.train_loader_u = None  # optional, can be None
        self.val_loader = None  # optional, can be None
        self.test_loader = self.valloader

        self.num_classes = 4
        self.num_source_domains = 1
        self.lab2cname = mapping  # dict {label: classname}

        # self.dm = dm

    def run_epoch(self):
        self.set_model_mode("train")
        self.model.train()
        losses = MetricMeter()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        self.num_batches = len(self.train_loader_x)
        end = time.time()
        # for self.batch_idx, batch in enumerate(self.train_loader_x):
        for self.batch_idx, (clipfeat, patchlabel, bag_label, c, event_time, uncertainty) in enumerate(self.train_loader_x):
            data_time.update(time.time() - end)
            clipfeat = torch.squeeze(clipfeat)#p,512
            clipfeat = clipfeat.to(device)
            # plipfeat = torch.squeeze(plipfeat)  # p,512
            # plipfeat = plipfeat.to(device)
            patchlabel = torch.squeeze(patchlabel)
            patchlabel = patchlabel.to(device)#p
            bag_label = bag_label.to(device)
            patchlabel = patchlabel.to(torch.int64)
            c = c.to(device)
            uncertainty = 500*uncertainty.to(device)
            event_time = -event_time if c == 0 else event_time
            event_time = event_time.to(device)
            # self.optim.zero_grad()
            with torch.amp.autocast('cuda'):
                sim1, output, S, Y_hat = self.model(clipfeat, uncertainty)
                # sim1, output, p_yes, p_no = self.model(clipfeat, uncertainty)
                # _, predicted = sim1.max(1)
                # p_clean = p_yes[range(clipfeat.shape[0]), patchlabel]
                # idx_select = (p_clean > 0.5).cpu()
                # selected = sim1[idx_select]
                # selected = selected.mean(dim = 0).unsqueeze(0).unsqueeze(0)
                # selected = F.interpolate(selected, size=4, mode='nearest').squeeze(0).squeeze(0)
                # selected = selected.flip(0)
                # selected = F.softmax(selected/uncertainty, dim = -1)
                # output = selected*output
                # p_no_logits = torch.log(torch.clamp(p_no, min=1e-5, max=1.))
                # p_yes_logits = torch.log(torch.clamp(p_yes, min=1e-5, max=1.))
                # loss_per_sample = criterion(sim1, patchlabel)
                # if self.epoch <= 5:
                #     loss_cls = loss_per_sample.mean()
                #     loss_neg = neg_criterion(p_no_logits, 1-patchlabel).mean() + neg_criterion(p_yes_logits,
                #                                                                                 patchlabel).mean()
                # else:
                #     loss_cls = loss_per_sample[idx_select].mean()
                #     pseudos = patchlabel.clone()
                #     pseudos[~idx_select] = predicted[~idx_select]
                #     loss_neg = neg_criterion(p_no_logits, 1-patchlabel).mean() + neg_criterion(p_yes_logits,
                #                                                                                 pseudos).mean()
                # loss = loss_neg + loss_cls
                # sim1 = F.softmax(sim1, dim = 1)
                # sim1 = torch.argmax(sim1, dim = 1)
                # print(output, bag_label)
                loss = F.cross_entropy(output, bag_label)
                loss += gce_loss(sim1, patchlabel)

            # self.scaler.scale(loss).backward()
            loss.backward()
            loss_summary = {
                "loss": loss.item(),
                # "acc": compute_accuracy(output, bag_label)[0].item(),
            }
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                # loss_summary = self.forward_backward(samples, label, c)
            # if (self.batch_idx+1)%4 ==0:

            # self.scaler.step(self.optim)
            self.optim.step()
            # if self.epoch == 2:
            # for name, param in self.model.named_parameters():
            #     if param.grad is not None:
            #         print(f"{name} grad: {param.grad}")
            # pdb.set_trace()
            # self.scaler.update()
            self.optim.zero_grad()
            self.sched.step()

            batch_time.update(time.time() - end)
            losses.update(loss_summary)

            meet_freq = (self.batch_idx + 1) % self.cfg.TRAIN.PRINT_FREQ == 0
            only_few_batches = self.num_batches < self.cfg.TRAIN.PRINT_FREQ
            if meet_freq or only_few_batches:
                nb_remain = 0
                nb_remain += self.num_batches - self.batch_idx - 1
                nb_remain += (
                    self.max_epoch - self.epoch - 1
                ) * self.num_batches
                eta_seconds = batch_time.avg * nb_remain
                eta = str(datetime.timedelta(seconds=int(eta_seconds)))

                info = []
                info += [f"epoch [{self.epoch + 1}/{self.max_epoch}]"]
                info += [f"batch [{self.batch_idx + 1}/{self.num_batches}]"]
                info += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                info += [f"data {data_time.val:.3f} ({data_time.avg:.3f})"]
                info += [f"{losses}"]
                info += [f"lr {self.get_current_lr():.4e}"]
                info += [f"eta {eta}"]
                print(" ".join(info))

            n_iter = self.epoch * self.num_batches + self.batch_idx
            for name, meter in losses.meters.items():
                self.write_scalar("train/" + name, meter.avg, n_iter)
            self.write_scalar("train/lr", self.get_current_lr(), n_iter)

            end = time.time()

    def after_epoch(self):
        last_epoch = (self.epoch + 1) == self.max_epoch
        # do_test = not self.cfg.TEST.NO_TEST
        meet_checkpoint_freq = (
            (self.epoch + 1) % self.cfg.TRAIN.CHECKPOINT_FREQ == 0
            if self.cfg.TRAIN.CHECKPOINT_FREQ > 0 else False
        )

        # 每20个epoch进行一次测试
        test_every_20_epochs = (self.epoch + 1) % 1 == 0

        if test_every_20_epochs:
            print('start testing')
            curr_result, predictions, all_risk_scores, all_event_times, all_censorships = self.test()
            is_best = curr_result > self.best_result
            if is_best:
                # km(all_risk_scores, all_event_times, all_censorships)
                self.best_result = curr_result
                self.save_model(
                    self.epoch,
                    os.path.join(self.output_dir, str(self.cur)),
                    val_result=curr_result,
                    model_name="model-best.pth.tar"
                )
                self.best_epoch = self.epoch


        if meet_checkpoint_freq or last_epoch:
            self.save_model(self.epoch, os.path.join(self.output_dir, str(self.cur)))

    def aggregate_loss_summaries(self, loss_summaries):
        total_loss = sum(ls['loss'] for ls in loss_summaries)
        total_acc = sum(ls['acc'] for ls in loss_summaries)
        avg_loss = total_loss / len(loss_summaries)
        avg_acc = total_acc / len(loss_summaries)

        return {
            "loss": avg_loss,
            "acc": avg_acc
        }

    def check_cfg(self, cfg):
        assert cfg.TRAINER.COOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        # classnames = []
        classnames = classnames_sl

        # print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        # clip_model_pl = load_clip_to_cpu(cfg)
        # plipmodel = PLIP('vinid/plip')

        # if cfg.TRAINER.COOP.PREC == "fp32" or cfg.TRAINER.COOP.PREC == "amp":
            # CLIP's default precision is fp16
            # clip_model.float()
            # clip_model_pl.float()

        print("Building custom CLIP")
        # tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name)
        # self.lmmodel = AutoModelForCausalLM.from_pretrained("/home/xuecheng/LLaVA-Med/llava-med-v1.5-mistral-7b")
        # pdb.set_trace()
        # self.model = BaseCLIP(cfg, classnames, clip_model)
        self.model = CustomCLIP(cfg, classnames, clip_model)

        # hipt = torch.load('/home/wangdanqiong/CoOp-main/vit256_small_dino.pth', map_location='cpu')
        # img_encoder = hipt['student']
        # img_encoder = {k.replace('module.backbone.', ""): v for k, v in img_encoder.items()}
        # img_encoder = {k.replace('module.', ""): v for k, v in img_encoder.items()}
        # self.model.image_encoder.load_state_dict(img_encoder,strict=False)
        # self.model.image_encoder.load_state_dict({k: v for k, v in img_encoder.items() if k in self.model.state_dict()})
        # for key in self.model.state_dict().keys():
        #     print(key)


        print("Turning off gradients in both the image and the text encoder")
        for name, param in self.model.named_parameters():
            if 'text_encoder' in name:
                param.requires_grad_(False)
            # print (f"Parameter: {name}, requires_grad: {param.requires_grad}")
        # pdb.set_trace()
        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.prompt_learner, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(device)
        # NOTE: only give prompt_learner to the optimizer

        self.optim = build_optimizer(self.model, cfg.OPTIM)

        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("model", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.COOP.PREC == "amp" else None

        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()

        # if device_count > 1:
            # print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            # self.model = nn.DataParallel(self.model, device_ids=[3])


    def forward_backward(self, samples, label, c):
        image, label = samples, label

        prec = self.cfg.TRAINER.COOP.PREC
        if prec == "amp":
            with autocast():
                output,S,Y_hat = self.model(image)
                output = output.to(torch.float16)
                label = label.to(torch.int64)
                # loss = F.cross_entropy(output, label)
                loss = ce_loss(hazards=output, S=S, Y=label, c=c, alpha=0.9)
            # self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            output,S,Y_hat = self.model(image)
            output = output.to(torch.float16)
            label = label.to(torch.int64)
            # loss = F.cross_entropy(output, label)
            loss = ce_loss(hazards=output, S=S, Y=label,c=c, alpha=0.9)
            self.model_backward_and_update(loss,)

        loss_summary = {
            "loss": loss.item(),
            "acc": compute_accuracy(output, label)[0].item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def model_backward_and_update(self, loss, names=None):
        self.model_zero_grad(names)
        self.model_backward(loss)
        self.model_update(names)

    def model_backward(self, loss):
        self.detect_anomaly(loss)
        loss.backward()

    def parse_batch_train(self, batch):
        input = torch.squeeze(batch[0])
        label = batch[4]
        input = input.to(device)
        label = label.to(device)
        return input, label

    def load_model(self, directory, epoch=None):
        return 0
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                # raise FileNotFoundError('Model not found at "{}"'.format(model_path))
                return 0
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]

            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)

    def test(self, split='test'):
        """A generic testing pipeline."""
        self.set_model_mode("eval")
        # self.evaluator.reset()

        print(f"Evaluate on the *{split}* set")
        correct = 0
        total = 0
        all_risk_scores = np.zeros((len(self.test_loader)))
        all_censorships = np.zeros((len(self.test_loader)))
        all_event_times = np.zeros((len(self.test_loader)))

        for batch_idx, (clipfeat, patchlabel, bag_label, c, event_time, uncertainty) in enumerate(self.test_loader):
            clipfeat = torch.squeeze(clipfeat)
            clipfeat = clipfeat.to(device)
            # plipfeat = torch.squeeze(plipfeat)
            # plipfeat = plipfeat.to(device)
            label = bag_label
            label = label.to(device)
            uncertainty = 500*uncertainty.to(device)
            with autocast():
                sim1, output, S, Y_hat = self.model(clipfeat, uncertainty)
                # sim1, output, p_yes, p_no = self.model(clipfeat, uncertainty)
                # patchlabel = patchlabel.to(device)
                # patchlabel = torch.squeeze(patchlabel)
                # patchlabel = patchlabel.to(torch.int64)
                # p_clean = p_yes[range(clipfeat.shape[0]), patchlabel]
                # idx_select = (p_clean > 0.5).cpu()
                # selected = sim1[idx_select]
                # selected = selected.mean(dim=0).unsqueeze(0).unsqueeze(0)
                # selected = F.interpolate(selected, size=4, mode='nearest').squeeze(0).squeeze(0)
                # selected = selected.flip(0)
                # selected = F.softmax(selected/uncertainty, dim = -1)
                # output = selected * output
                # Y_hat = torch.topk(output, 1, dim=1)[1].to(torch.int64)
                # S = torch.cumprod(1 - output, dim=-1)


            label_int = int(label.item())
            y_hat_int = int(Y_hat.item())
            if label_int == y_hat_int:
                correct += 1
            total += 1
            # hazards = torch.sigmoid(output)
            # S = torch.cumprod(1-hazards, dim = -1)
            risk = -torch.sum(S, dim=-1).detach().cpu().numpy()
            all_risk_scores[batch_idx] = risk
            all_censorships[batch_idx] = c.item()
            all_event_times[batch_idx] = event_time

            # self.evaluator.process(Y_hat, label)
        accuracy = correct / total if total > 0 else 0
        print(f'Accuracy on the *{split}* set: {accuracy * 100:.2f}%')
        c_index = concordance_index_censored(all_censorships.astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
        print('c-index:{:.4f}'.format(c_index))

        # results = self.evaluator.evaluate()

        # for k, v in results.items():
        #     tag = f"{split}/{k}"
        #     self.write_scalar(tag, v, self.epoch)
        self.write_scalar(split,accuracy, c_index )

        predictions = pd.DataFrame(
            {'risk': all_risk_scores, 'time': all_event_times, 'event': list(1 - np.array(all_censorships))})
        return c_index, predictions, all_risk_scores, all_event_times, all_censorships

    def train(self):
        print('\nTraining Fold {}!'.format(self.cur))
        writer_dir = os.path.join(self.args.output_dir, str(self.cur))
        if not os.path.isdir(writer_dir):
            os.mkdir(writer_dir)
        print('\nInit train/val/test splits...', end=' ')
        super().train()
        return self.best_result, self.best_epoch



def build_lr_scheduler(optimizer, optim_cfg,min = 1e-5):
    """A function wrapper for building a learning rate scheduler.

    Args:
        optimizer (Optimizer): an Optimizer.
        optim_cfg (CfgNode): optimization config.
    """
    lr_scheduler = optim_cfg.LR_SCHEDULER
    stepsize = optim_cfg.STEPSIZE
    gamma = optim_cfg.GAMMA
    max_epoch = optim_cfg.MAX_EPOCH

    if lr_scheduler not in AVAI_SCHEDS:
        raise ValueError(
            f"scheduler must be one of {AVAI_SCHEDS}, but got {lr_scheduler}"
        )

    if lr_scheduler == "single_step":
        if isinstance(stepsize, (list, tuple)):
            stepsize = stepsize[-1]

        if not isinstance(stepsize, int):
            raise TypeError(
                "For single_step lr_scheduler, stepsize must "
                f"be an integer, but got {type(stepsize)}"
            )

        if stepsize <= 0:
            stepsize = max_epoch

        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=stepsize, gamma=gamma
        )

    elif lr_scheduler == "multi_step":
        if not isinstance(stepsize, (list, tuple)):
            raise TypeError(
                "For multi_step lr_scheduler, stepsize must "
                f"be a list, but got {type(stepsize)}"
            )

        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=stepsize, gamma=gamma
        )

    elif lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, float(max_epoch), eta_min=min
        )

    if optim_cfg.WARMUP_EPOCH > 0:
        if not optim_cfg.WARMUP_RECOUNT:
            scheduler.last_epoch = optim_cfg.WARMUP_EPOCH

        if optim_cfg.WARMUP_TYPE == "constant":
            scheduler = ConstantWarmupScheduler(
                optimizer, scheduler, optim_cfg.WARMUP_EPOCH,
                optim_cfg.WARMUP_CONS_LR
            )

        elif optim_cfg.WARMUP_TYPE == "linear":
            scheduler = LinearWarmupScheduler(
                optimizer, scheduler, optim_cfg.WARMUP_EPOCH,
                optim_cfg.WARMUP_MIN_LR
            )

        else:
            raise ValueError

    return scheduler


def ce_loss(hazards, S, Y, c, alpha=0.8, eps=1e-7):
    batch_size = 1
    Y = Y.view(batch_size, 1) # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float() #censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1) # surival is cumulative product of 1 - hazards
    S_padded = torch.cat([torch.ones_like(c), S], 1)
    #c = 0, alpha
    reg = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y)+eps) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    #c = 1, 1 - alpha
    ce_l = - c * torch.log(torch.gather(S, 1, Y).clamp(min=eps)) - (1 - c) * torch.log(1 - torch.gather(S, 1, Y).clamp(min=eps))
    loss = (1-alpha) * ce_l + alpha * reg
    # uncensored_loss = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    # censored_loss = - c * torch.log(torch.gather(S_padded, 1, Y + 1).clamp(min=eps))
    # neg_l = censored_loss + uncensored_loss
    # loss = (1 - alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss



def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor






def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output



def nll_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1) # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float() #censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1) # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    S_padded = torch.cat([torch.ones_like(c), S], 1) #S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    #h[y] = h(1)
    #S[1] = S(1)
    uncensored_loss = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    censored_loss = - c * torch.log(torch.gather(S_padded, 1, Y+1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1-alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss


def nlog_partial_likelihood(y_hat,y):
    r"""Simplified version of negative log of Breslow partial likelihood estimation.
    This is a pytorch implementation by Huang. See more in https://github.com/huangzhii/SALMON.

    **Note** that it only suppurts survival data with no ties (i.e., event occurrence at same time).

    Args:
        y_hat (Tensor): Predictions given by survival prediction model.
        y (Tensor): The absolute value of y indicates the last observed time. The sign of y
        represents the censor status. Negative value indicates a censored example.
    """
    device = y_hat.device

    T = torch.abs(y)
    E = (y > 0).int()

    n_batch = 1
    R_matrix_train = torch.zeros([n_batch, n_batch], dtype=torch.int8)
    for i in range(n_batch):
        for j in range(n_batch):
            R_matrix_train[i, j] = T[j] >= T[i]

    train_R = R_matrix_train.float().to(device)
    train_ystatus = E.float().to(device)

    theta = y_hat.reshape(-1)
    exp_theta = torch.exp(theta)

    loss_nn = - torch.mean((theta - torch.log(torch.sum(exp_theta * train_R, dim=1))) * train_ystatus)

    return loss_nn

def km(all_risk_scores, all_event_times, all_censorships):
    kmf = KaplanMeierFitter()

    # 生成KM曲线
    plt.figure(figsize=(8, 6))

    # 假设你根据risk值将数据分成高风险和低风险两组
    # 可以选择一个阈值，比如median（中位数）来分组
    risk_threshold = np.median(all_risk_scores)  # 使用风险值的中位数作为阈值

    # 高风险组和低风险组
    high_risk = all_risk_scores < risk_threshold
    low_risk = all_risk_scores >= risk_threshold

    # 适配KaplanMeierFitter
    kmf.fit(all_event_times[high_risk], event_observed=(all_censorships[high_risk] == 0))  # 0表示事件发生，1表示截尾
    kmf.plot_survival_function(label="High Risk", ci_show=True)

    kmf.fit(all_event_times[low_risk], event_observed=(all_censorships[low_risk] == 0))  # 0表示事件发生，1表示截尾
    kmf.plot_survival_function(label="Low Risk", ci_show=True)
    # results = logrank_test(all_event_times[high_risk], all_event_times[low_risk],
    #                        event_observed_A=(all_censorships[high_risk] == 1),
    #                        event_observed_B=(all_censorships[low_risk] == 1))

    # 获取p-value
    # p_value = results.p_value
    # plt.text(2000, 0.5, f'Log-rank p-value = {p_value:.3e}', fontsize=12, color='black')

    plt.xlim(0, 4000)
    plt.title('4 shots')
    plt.xlabel('Days')
    plt.ylabel('Survival Probability')

    plt.legend()
    plt.grid()
    plt.show()


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert input_dim % num_heads == 0, "input_dim must be divisible by num_heads"

        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads

        # 线性变换矩阵，用于q,k,v和输出
        self.W_q = nn.Linear(input_dim, input_dim)
        self.W_k = nn.Linear(input_dim, input_dim)
        self.W_v = nn.Linear(input_dim, input_dim)
        self.W_o = nn.Linear(input_dim, input_dim)

    def split_heads(self, x):
        """将输入张量分割成多个头"""
        seq_len, _ = x.size()
        batch_size = 1
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, q, k, v, mask=None):
        # 线性变换
        q = self.W_q(q)  # [batch_size, seq_len, input_dim]
        k = self.W_k(k)
        v = self.W_v(v)

        # 分割成多个头
        q = self.split_heads(q)  # [batch_size, num_heads, seq_len, head_dim]
        k = self.split_heads(k)
        v = self.split_heads(v)

        # 计算缩放点积注意力
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(
            torch.tensor(self.head_dim, dtype=torch.float32))

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_weights, v)  # [batch_size, num_heads, seq_len, head_dim]

        # 合并多头
        output = output.transpose(1, 2).contiguous()  # [batch_size, seq_len, num_heads, head_dim]
        output = output.view(output.size(0), output.size(1), -1)  # [batch_size, seq_len, input_dim]

        # 最终线性变换
        output = self.W_o(output)

        return output, attn_weights