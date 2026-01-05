import os.path as osp
import pdb
import numpy as np
import os
import time
import random
from collections import defaultdict
import datetime

import pandas as pd
import tqdm
import math
from functools import partial
from torch.utils.data import Dataset, DataLoader, random_split, Subset
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
from sksurv.metrics import concordance_index_censored
from lifelines.utils import concordance_index as ci
from weightfunc import getvector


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
from dassl.optim.lr_scheduler import *
from . import model_coattn
from . import patchlabel
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
# from dataset.mydataset import *
from dassl.data.datasets import DATASET_REGISTRY, Datum, DatasetBase


_tokenizer = _Tokenizer()
device = torch.device('cuda:2')
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
agg = 'learnableprompt'
lam = 0.3
temperature = 0.5
# mapping_pl =
# classnames_pl = ['Benign breast tissue sample, viewed at 20x magnification, showing no signs of metastasis.',
#                  'Malignant breast tissue,  viewed at 20x magnification, showing metastatic cancer cells.']
classnames_pl = [
    "normal breast tissue without metastatic lesions, showing organized glands, uniform cells, regular nuclei, and light staining. No signs of necrosis, inflammation, or abnormal proliferation.",
    "invasive breast cancer with metastatic features, showing disrupted architecture, irregular nuclei with hyperchromasia, heterogeneous cells, and areas of necrosis and inflammation. Mitotic figures and invasive cells spreading through vessels or lymphatics are present."
]



class Clipfeatureset(Dataset):
    def __init__(self, folder_path = '/mnt/sdb/wangdanqiong/brca-5fold', max_samples=None):
        self.folder_path = folder_path
        self.file_names = [f for f in os.listdir(folder_path) if f.endswith('.pt')]
        if max_samples:
            self.file_names = self.file_names[:max_samples]

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        file_path = os.path.join(self.folder_path, self.file_names[idx])
        data = torch.load(file_path)  # Assuming the .pt file contains a tuple or a list
        return data['features1'], data['features2'], data['bag_label'], data['censorship'], data['event_time'], data['uncertainty']

clipfeatset = Clipfeatureset(folder_path = '/mnt/sdb/wangdanqiong/brca-5fold')
# train_size = int(0.8 * len(clipfeatset))
# val_size = len(clipfeatset) - train_size
# train_dataset, val_dataset = random_split(clipfeatset, [train_size, val_size])
category_dict = defaultdict(list)

for idx, (clipfeat, patchlabel, bag_label, c, event_time, uncertainty) in enumerate(clipfeatset):
    label = bag_label
    if c == 1:
        category_dict[label].append(idx)

few_shot_indices = []
##################################################################
########################  set num_shots  #########################
##################################################################
num_shots = 6
for label, indices in category_dict.items():
    selected_indices = random.sample(indices, num_shots)
    few_shot_indices.extend(selected_indices)
all_indices = set(range(len(clipfeatset)))  # 原始数据集的所有索引
complement_indices = list(all_indices - set(few_shot_indices))  # 计算补集的索引

# 创建一个新的训练集，只包含少量样本
few_shot_train_dataset = Subset(clipfeatset, few_shot_indices)
few_shot_val_dataset = Subset(clipfeatset, complement_indices)
train_loader = DataLoader(few_shot_train_dataset, batch_size=1, shuffle=True,num_workers=0, pin_memory=False)
val_loader = DataLoader(few_shot_val_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False)

@DATASET_REGISTRY.register()
class clipfeat(DatasetBase):
    def __init__(self, cfg, num_classes = 4, num_shots = 1):
        self._num_classes = num_classes if num_classes is not None else 0
        self.num_shots = num_shots
        super().__init__(train_x=few_shot_train_dataset, test=few_shot_val_dataset)

    def __len__(self):
        return self._num_classes * self.num_shots
        # return len(self.train_x)

    def __getitem__(self, index):
        # 返回指定索引的数据
        return self.train_x[index]

    @staticmethod
    def get_num_classes(data_source):
        return 4

    @staticmethod
    def get_lab2cname(data_source):
        container = set()
        container.add((0, 'highly aggressive breast cancer, displaying extensive necrosis, severe nuclear atypia, high mitotic activity, and widespread metastatic lesions, associated with very short-term survival.'))
        container.add((1, 'high-grade breast cancer with severely disrupted tissue architecture, prominent nuclear atypia, frequent mitotic figures, and moderate inflammation, associated with short-term survival.'))
        container.add((2, 'moderately differentiated breast cancer, showing mild nuclear atypia, limited inflammation, and partial architectural disruption, associated with medium-to-long-term survival.'))
        container.add((3, 'low-grade breast cancer with well-organized glandular structures, minimal nuclear atypia, and no signs of metastasis, associated with long-term survival.'))
        mapping = {label: classname for label, classname in container}
        labels = list(mapping.keys())
        labels.sort()
        classnames = [mapping[label] for label in labels]
        return mapping, classnames

    def generate_fewshot_dataset(
        self, *data_sources, num_shots=-1, repeat=False
    ):
        """Generate a few-shot dataset (typically for the training set).

        This function is useful when one wants to evaluate a model
        in a few-shot learning setting where each class only contains
        a small number of images.

        Args:
            data_sources: each individual is a list containing Datum objects.
            num_shots (int): number of instances per class to sample.
            repeat (bool): repeat images if needed (default: False).
        """
        if num_shots < 1:
            if len(data_sources) == 1:
                return data_sources[0]
            return data_sources

        print(f"Creating a {num_shots}-shot dataset")

        output = []

        for data_source in data_sources:
            tracker = self.split_dataset_by_label(data_source)
            dataset = []

            for label, items in tracker.items():
                if len(items) >= num_shots:
                    sampled_items = random.sample(items, num_shots)
                else:
                    if repeat:
                        sampled_items = random.choices(items, k=num_shots)
                    else:
                        sampled_items = items
                dataset.extend(sampled_items)

            output.append(dataset)

        if len(output) == 1:
            return output[0]

        return output

    def split_dataset_by_label(self, data_source):
        """Split a dataset, i.e. a list of Datum objects,
        into class-specific groups stored in a dictionary.

        Args:
            data_source (list): a list of Datum objects.
        """
        output = defaultdict(list)

        for item in data_source:
            output[item.label].append(item)

        return output

def binloss(sim, patch_label):
    # patch_label = F.one_hot(patch_label, num_classes=2)
    binloss = F.cross_entropy(sim.float(), patch_label.float())
    binloss /= sim.size(0)
    return binloss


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

gce_loss = GCELoss(q=0.7)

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
    # model.image_encoder.load_state_dict({k: v for k, v in state_dict_2.items() if k in custom_model.features2.state_dict()})
    # print("Model state dict keys:")
    # for key in img_encoder.keys():


    return model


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
        # print(self.positional_embedding.shape)#77*512
        # print(x.shape)#4*77*512
        # print(prompts.shape)#同上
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


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model, clip_model_pl):
        super().__init__()
        self.prompt_learner = PromptLearner(cfg, 'A whole-slide image (20x magnification) of', 16, classnames, clip_model)
        self.prompt_learner_pl = PromptLearner(cfg,'A histological patch (20x magnification) of ', 8, classnames_pl, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.tokenized_prompts_pl = self.prompt_learner_pl.tokenized_prompts
        self.text_encoder = TextEncoder(clip_model)
        self.text_encoder_pl = TextEncoder(clip_model_pl)
        self.dtype = clip_model.dtype
        self.upgrading = nn.Sequential(nn.Linear(2,4), nn.Tanh())
        #################################################################
        ######################    self.alpha   ##########################
        #################################################################
        self.alpha = nn.Parameter(torch.tensor(0.66667))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.visualadapter = nn.Sequential(
            nn.Linear(512, 512//4, bias=False),
            nn.ReLU(),
            nn.Linear(512//4, 512, bias=False),
        )
        for layer in self.visualadapter:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std = 0.02)
        self.visualadapter_pl = nn.Sequential(
            nn.Linear(512, 512 // 4, bias=False),
            nn.ReLU(),
            nn.Linear(512 // 4, 512, bias=False),
        )
        for layer in self.visualadapter_pl:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std = 0.02)
        self.txtadapter = nn.Sequential(
            nn.Linear(512, 512//4, bias=False),
            nn.ReLU(),
            nn.Linear(512//4, 512, bias=False),
        )
        for layer in self.txtadapter:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std = 0.02)
        self.txtadapter_pl = nn.Sequential(
            nn.Linear(512, 512 // 4, bias=False),
            nn.ReLU(),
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


        if agg =='learnableprompt':
            self.attention2 = nn.Sequential(
                nn.Linear(512, 128),  # matrix V
                nn.LeakyReLU(negative_slope=0.01),
                nn.Linear(128, 1)  # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
            )
            for layer in self.attention2:
                if isinstance(layer, nn.Linear):
                    nn.init.trunc_normal_(layer.weight, std = 0.02)
                    nn.init.zeros_(layer.bias)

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
        text_features_pl = self.text_encoder(prompts_pl, tokenized_prompts_pl)#2,512
        text_features_pl_res = self.txtadapter_pl(text_features_pl)
        text_features_pl = 0.2 * text_features_pl_res + 0.8*text_features_pl
        text_features_pl = text_features_pl / (text_features_pl.norm(dim=-1, keepdim=True)+ 1e-6)

        num = max(clipfeat.size(0)//4, 1)
        clipfeat_pl = clipfeat_pl / (clipfeat_pl.norm(dim=-1, keepdim=True)+ 1e-6)  # 384
        sim1 = clipfeat_pl@text_features_pl.t()#
        top_values, _ = torch.topk(sim1, k=num, dim=0, largest=True, sorted=False)
        top_values = F.softmax(top_values, dim = -1)
        patchsim = top_values.mean(dim=0)
        sev = patchsim[1]
        self.inc = torch.tensor([1.0, 1 + uncertainty, 1 + 2 * uncertainty, 1 + 3 * uncertainty], device=device)
        self.dec = torch.tensor([1 + 3 * uncertainty, 1 + 2 * uncertainty, 1 + uncertainty, 1.0], device=device)
        # print(sev)
        sev = (1 - sev) * self.inc * self.alpha + sev * self.dec * self.beta
        # print(sev)

        clipfeat_res = self.visualadapter(clipfeat)
        clipfeat = 0.2*clipfeat_res + 0.8 * clipfeat#p,2

        prompts = self.prompt_learner()#4,77,512
        tokenized_prompts = self.tokenized_prompts#4,77
        text_features = self.text_encoder(prompts, tokenized_prompts)#4,512
        text_features_res = self.txtadapter(text_features)
        text_features = 0.2* text_features_res+0.8*text_features
        text_features = text_features/(text_features.norm(dim = -1, keepdim = True)+ 1e-6)

        B = self.attention2(clipfeat)  # 4,1
        B = torch.transpose(B, 1, 0)  # 1,4
        B = F.softmax(B, dim=-1)
        clipfeat = torch.mm(B, clipfeat).squeeze()  # 1*4,4*384->384

        clipfeat = clipfeat / (clipfeat.norm(dim = -1, keepdim = True)+ 1e-6)
        logits = clipfeat @ text_features.t().unsqueeze(0)
        logits = logits * sev
        Y_hat = torch.topk(logits, 1, dim=1)[1].to(torch.int64)
        hazards = F.softmax(logits, dim = -1)
        # print(hazards)
        # pdb.set_trace()
        S = torch.cumprod(1 - hazards, dim=-1)
        return sim1, hazards, S, Y_hat

@TRAINER_REGISTRY.register()
class CoOp(TrainerX):
    """Context Optimization (CoOp).

    Learning to Prompt for Vision-Language Models
    https://arxiv.org/abs/2109.01134
    """
    def build_data_loader(self):
        """Create essential data-related attributes.

        A re-implementation of this method must create the
        same attributes (self.dm is optional).
        """
        dm = DataManager(self.cfg)

        self.train_loader_x = train_loader
        self.train_loader_u = None  # optional, can be None
        self.val_loader = None  # optional, can be None
        self.test_loader = val_loader

        self.num_classes = 4
        self.num_source_domains = dm.num_source_domains
        self.lab2cname = dm.lab2cname  # dict {label: classname}

        self.dm = dm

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
            patchlabel = torch.squeeze(patchlabel)
            patchlabel = patchlabel.to(device)#p
            bag_label = bag_label.to(device)
            patchlabel = patchlabel.to(torch.int64)
            c = c.to(device)
            uncertainty = 800*uncertainty.to(device)
            event_time = -event_time if c == 0 else event_time
            event_time = event_time.to(device)
            # self.optim.zero_grad()
            with autocast():
                sim1, output, S, Y_hat = self.model(clipfeat, uncertainty)
                # sim1 = F.softmax(sim1, dim = 1)
                # sim1 = torch.argmax(sim1, dim = 1)
                # print(output, bag_label)
                # loss = F.cross_entropy(output, bag_label)
                # pdb.set_trace()
                loss = ce_loss(hazards=output, S=S, Y=bag_label, c=c, alpha=0.2)
                loss += gce_loss(sim1, patchlabel)
                # loss += F.cross_entropy(sim1, patchlabel)
                # loss += nlog_partial_likelihood(output, event_time)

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
        test_every_20_epochs = (self.epoch + 1) % 5 == 0

        if test_every_20_epochs:
            print('start testing')
            curr_result = self.test()
            is_best = curr_result > self.best_result
            if is_best:
                self.best_result = curr_result
                self.save_model(
                    self.epoch,
                    self.output_dir,
                    val_result=curr_result,
                    model_name="model-best.pth.tar"
                )

        if meet_checkpoint_freq or last_epoch:
            self.save_model(self.epoch, self.output_dir)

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
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        clip_model_pl = load_clip_to_cpu(cfg)

        if cfg.TRAINER.COOP.PREC == "fp32" or cfg.TRAINER.COOP.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()
            clip_model_pl.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model, clip_model_pl)

        # hipt = torch.load('/home/wangdanqiong/CoOp-main/vit256_small_dino.pth', map_location='cpu')
        # img_encoder = hipt['student']
        # img_encoder = {k.replace('module.backbone.', ""): v for k, v in img_encoder.items()}
        # img_encoder = {k.replace('module.', ""): v for k, v in img_encoder.items()}
        # self.model.image_encoder.load_state_dict(img_encoder,strict=False)
        # self.model.image_encoder.load_state_dict({k: v for k, v in img_encoder.items() if k in self.model.state_dict()})
        # for key in self.model.state_dict().keys():
        #     print(key)


        print("Turning off gradients in both the image and the text encoder")
        # for name, param in self.model.named_parameters():
        #     if 'text_encoder' in name:
        #         param.requires_grad_(False)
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
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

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
            label = bag_label
            label = label.to(device)
            uncertainty = 800*uncertainty.to(device)
            with autocast():
                sim1, output, S, Y_hat = self.model(clipfeat, uncertainty)

            label_int = int(label.item())
            y_hat_int = int(Y_hat.item())
            if label_int == y_hat_int:
                correct += 1
            total += 1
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

        return c_index



def build_lr_scheduler(optimizer, optim_cfg,min = 1e-6):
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
    # reg = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y)+eps) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    #c = 1, 1 - alpha
    # ce_l = - c * torch.log(torch.gather(S, 1, Y).clamp(min=eps)) - (1 - c) * torch.log(1 - torch.gather(S, 1, Y).clamp(min=eps))
    # loss = (1-alpha) * ce_l + alpha * reg
    pdb.set_trace()
    uncensored_loss = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    censored_loss = - c * torch.log(torch.gather(S_padded, 1, Y + 1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1 - alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss


class VisionTransformer(nn.Module):
    """ Vision Transformer """
    def __init__(self, img_size=[224], patch_size=16, in_chans=3, num_classes=0, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim

        self.patch_embed = PatchEmbed(
            img_size=img_size[0], patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # Classifier head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def interpolate_pos_encoding(self, x, w, h):
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        class_pos_embed = self.pos_embed[:, 0]
        patch_pos_embed = self.pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_embed.patch_size
        h0 = h // self.patch_embed.patch_size
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode='bicubic',
        )
        assert int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    def prepare_tokens(self, x):
        B, nc, w, h = x.shape
        x = self.patch_embed(x)  # patch linear embedding

        # add the [CLS] token to the embed patch tokens
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # add positional encoding to each token
        x = x + self.interpolate_pos_encoding(x, w, h)

        return self.pos_drop(x)

    def forward(self, x):
        x = self.prepare_tokens(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 0]

    def get_last_selfattention(self, x):
        x = self.prepare_tokens(x)
        for i, blk in enumerate(self.blocks):
            if i < len(self.blocks) - 1:
                x = blk(x)
            else:
                # return attention of the last block
                return blk(x, return_attention=True)

    def get_intermediate_layers(self, x, n=1):
        x = self.prepare_tokens(x)
        # we return the output tokens from the `n` last blocks
        output = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if len(self.blocks) - i <= n:
                output.append(self.norm(x))
        return output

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


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, return_attention=False):
        y, attn = self.attn(self.norm1(x))
        if return_attention:
            return attn
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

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

