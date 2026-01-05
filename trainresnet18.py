
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import pdb

import pandas as pd
import torch
import torch.nn as nn
import torchvision

from torchvision import models, transforms
from PIL import Image
import numpy as np
import clip
from torch.cuda.amp import GradScaler, autocast
import torch.nn.functional as F
from urllib.request import urlopen
from open_clip import create_model_from_pretrained, get_tokenizer

##############################################################################
from plip.plip import PLIP
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
out_folder = '/mnt/sdc/wangdanqiong/gbmlgg_clipfeat_ooo'
# model, preprocess = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
# tokenizer = get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
# model1, _ = clip.load("ViT-B/16", device, jit=False)
# model1.eval()

# plip = PLIP('vinid/plip')
import open_clip
model_quilt, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('hf-hub:wisdomik/QuiltNet-B-32')
tokenizer = open_clip.get_tokenizer('hf-hub:wisdomik/QuiltNet-B-32')
model_quilt.eval()
text = tokenizer(["normal tissue",
                  "tumor cells"])
# pdb.set_trace()
# model2 = models.resnet18()
# num_ftrs = model2.fc.in_features
# model2.fc = nn.Linear(num_ftrs, 2)
# model2.load_state_dict(torch.load('resnet18_model_96pix.pth'))
# model2.eval()
# model2.to(device)

# 定义图像预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
])
slidedir = '/mnt/sdc/wangdanqiong/clinicalgbmlgg.csv'
df = pd.read_csv(slidedir, index_col='slide_id')
# df.set_index(df.columns[1], inplace=True)

def f1(subfolder_path):
    # 自定义函数，返回bag级别标签
    # 这里假设你有某种方式来获取标签
    # for slide_id, row in df.iterrows():
    #     slide_id_prefix = str(slide_id)[:36]
        # if slide_id_prefix == file_prefix:
    bag_label = df.loc[str(subfolder_path), 'label'].astype(int)
            # continue
    c = df.loc[subfolder_path, 'censorship'].astype(int)
    event_time = df.loc[subfolder_path, 'survival_months'].astype(float)
    return bag_label, c, event_time


# 遍历主文件夹
# main_folder = '/mnt/sdb/wangdanqiong/brca-5fold'  # 替换为你的主文件夹路径
main_folder = '/mnt/sdc/wangdanqiong/gbmlggpatch/patches'
for subfolder in os.listdir(main_folder):
    subfolder_path = os.path.join(main_folder, subfolder)
    # if os.path.exists(os.path.join(out_folder, f"{subfolder}_features.pt")):
    #     continue
    if str(subfolder) in ['TCGA-FG-5964-01A-01-BS1.08b3ffb6-38e5-4765-9c92-10a00243fd7a',
                          'TCGA-HT-A61B-01Z-00-DX1.4D520756-D42C-480F-B13A-E2D6B4421668',
                          'TCGA-HT-7681-01A-01-TS1.6779ab47-704a-4eae-b4d0-9c251b096a57',
                          'TCGA-FG-5965-01B-01-TS1.b0c729a5-e4fe-4602-8f13-59fcf0d3f646',
                          'TCGA-HT-A61B-01A-01-TSA.1C988789-7077-4B3B-B8D6-A33B055093DB',
                          'TCGA-FG-8186-01A-01-TS1.585159f5-b0ea-425d-bcb2-00c7c21d6158',
                          'TCGA-FG-6688-01A-01-TS1.f757ea4a-f40c-4512-b04f-98713c87e63d',
                          'TCGA-FG-5964-01A-01-TS1.81f4088a-463f-4859-88b3-ce86b92f97f3',
                          'TCGA-FG-5963-01A-01-BS1.e2d0149d-dbd4-48c5-a66b-c102f920d86b',
                          'TCGA-FG-7643-01Z-00-DX1.2F1D1287-FC69-4A7A-B401-9F48C0A2A7B9',
                          'TCGA-FG-6689-01A-01-BS1.ad2a204f-4edb-4c56-85f4-7a2a1b2b11df',
                          'TCGA-FG-5965-01B-01-BS1.7e843bf4-8f99-4052-8197-52b4dec04c4e',
                          'TCGA-FG-6689-01Z-00-DX1.378dc7f0-a35e-4157-bcb3-1bb8bf87fee8',
                          'TCGA-FG-A4MT-02A-01-TS1.20871686-4B1A-43C3-9DC0-3643DDFF83AA',
                          'TCGA-FG-A60K-01Z-00-DX2.43CB9666-FF7D-4000-8EF4-C56F1619E56E',
                          'TCGA-HT-7681-01A-01-BS1.6bc76dba-7e66-476a-80c1-2bfb6503bc6e',
                          'TCGA-FG-A60K-01A-01-TS1.9AC5D27E-3CC1-4B91-8C94-AE207BAC2F59',
                          'TCGA-FG-5964-01Z-00-DX1.971827c7-4e41-4b8c-af02-01b340cf4cbd',
                          'TCGA-DU-6395-01A-01-TS1.a0ae13d6-9400-45a0-86d6-4087824a3868',
                          'TCGA-DU-6395-01A-01-BS1.cf97afc8-aaa9-400e-bd05-60af3f80ecf2',
                          'TCGA-FG-5963-02A-01-TS1.821BB828-D37B-4AC2-8353-5CEBAFC21B1C',
                          'TCGA-FG-8186-01Z-00-DX1.61031186-ca17-4c25-b7e8-b9a3f99a8242',
                          'TCGA-HT-7469-01Z-00-DX1.53A588BD-3B74-4DB6-BE8D-A6E80119E3EB',
                          'TCGA-HT-7469-01A-01-TS1.5eb94ed8-ed82-4c76-8091-7c20b00563c6',
                          'TCGA-FG-7641-01B-01-TS1.ee24055f-4e18-49dd-b2cc-26e892077029',
                          'TCGA-FG-5963-01Z-00-DX1.7bcacb10-cec1-4397-9c3a-bf08cab7d63d',
                          'TCGA-FG-5963-01A-01-TS1.3adfc3dc-37b5-4182-be97-e51b1341e08a',
                          'TCGA-HT-7681-01Z-00-DX1.DF3E914B-2F70-4225-BAF6-79F611E1E505',
                          'TCGA-FG-6692-01Z-00-DX1.719e6a21-c620-46a4-a47e-fb0fccc34cec',
                          'TCGA-FG-6690-01A-01-BS1.90c68205-5bfe-4822-a5de-a93e89a195c8',
                          'TCGA-FG-7641-01B-01-BS1.860e7260-bb58-4dc1-8d7b-6a6fe4bd5455',
                          'TCGA-FG-6689-01A-01-TS1.9c1821f4-dd3c-4565-9e30-8e00a186d5fc',
                          'TCGA-FG-7643-01A-01-TS1.852539fd-eb21-41b0-aeba-6f87ea3435eb',
                          'TCGA-FG-A87N-01Z-00-DX1.59E663F0-3B40-4845-A73C-A9E5C0B3955B',
                          'TCGA-FG-A4MT-01A-01-TS1.7B652176-1CD6-44B3-9E69-372B37A6CAE1',
                          'TCGA-FG-A4MT-02Z-00-DX5.BC137126-2035-4629-BCCF-EDDD39CC7178',
                          'TCGA-FG-A6IZ-01A-01-TS1.0609DB24-3F98-4B1F-B675-DC0B94C08BCF',
                          'TCGA-FG-6691-01A-01-TS1.85d2911b-b9fd-4dda-aa04-1966a18c9cb3',
                          'TCGA-HT-7681-01Z-00-DX2.81861B5B-D288-47BD-8036-522E4A3EDAE9',
                          'TCGA-FG-A6IZ-01Z-00-DX1.4E27D4BA-5E6C-4E51-97F4-5EE6148A4F29',
                          'TCGA-HT-7681-01Z-00-DX4.E3A1EB6E-5F17-4D87-B4A6-4E5C4F049BD7',
                          'TCGA-FG-5965-02A-01-TS1.BF4ACD8C-575B-404F-9E63-9EA7181FD807',
                          'TCGA-DU-6395-01Z-00-DX1.c2fa922a-48b9-46fe-87d3-ea18e925dd98',
                          'TCGA-FG-8189-01B-01-TSA.A8411A41-58C4-429F-BCC9-576CE5DA667F',
                          'TCGA-FG-6690-01A-01-TS1.5860d06d-7e89-446c-bb32-4ffb6c1b058e',
                          'TCGA-FG-7643-01A-01-BS1.9d947a49-5a46-4b01-9e71-1400bd51c2db',
                          'TCGA-FG-6691-01Z-00-DX1.d5e614cf-985b-4ca1-9ded-4ff57e938df1',
                          'TCGA-FG-A4MT-02Z-00-DX1.F0250524-BEDE-4C23-A3E9-F1D927F5E561',
                          'TCGA-FG-6692-01A-01-TS1.6d72bb95-7d79-4afc-ac04-afaf6933f74c',
                          'TCGA-FG-5965-01Z-00-DX1.f317c968-bc3d-47dc-b608-41cb98b6608e',
                          'TCGA-FG-7641-01Z-00-DX1.7672d4c9-2bd2-4faf-a183-f69b7e1aefea',
                          'TCGA-FG-5965-02B-01-TS1.1C087E11-5130-4095-979F-3D949C41EF15',
                          'TCGA-FG-6691-01A-01-BS1.6e20a0fb-5d5d-4b91-9e4c-a29dfd4e4d61',
                          'TCGA-HT-7469-01A-01-BS1.b792888a-361b-4a81-a7ba-f57f29f7b504',
                          'TCGA-FG-A4MT-02Z-00-DX3.1EB377EB-35FD-420F-9CD9-4A9E4B75EB53',
                          'TCGA-FG-8189-01Z-00-DX1.3B81D484-0399-44AE-8D64-8498D2691139',
                          'TCGA-FG-6688-01A-01-BS1.ff2eb34c-431a-4d0d-b7de-b09c280de461',
                          'TCGA-HT-7681-01Z-00-DX3.A0D6EA07-784E-40B6-B4D9-1A1C5AF07EDE',
                          'TCGA-FG-A4MT-02Z-00-DX2.9CCA63C2-537E-4830-B6C3-ADF6F614AFF3',
                          'TCGA-FG-A4MT-02Z-00-DX6.0CD6853F-A85E-4AD5-86BD-0925F6542453',
                          'TCGA-FG-6688-01Z-00-DX1.8f282d89-9838-4295-8c58-9ee29d915b07',
                          'TCGA-FG-6690-01Z-00-DX1.69e8e3dd-91a5-442c-b0c9-8da45828b2c5',
                          'TCGA-FG-A87N-01A-01-TS1.1D403766-391D-4555-952A-A5493E154105',
                          'TCGA-FG-A4MT-02Z-00-DX4.5CC76ADE-AFCE-4BDC-AC27-4CD962926AD6',
                          'TCGA-FG-A60K-01Z-00-DX1.A5997F67-B39A-477A-BE71-BF72FD9596F8',
                          'TCGA-FG-8186-01A-01-BS1.2f5dcc53-eba5-4e91-aad8-786803cdb5e5']:
        continue
    if os.path.isdir(subfolder_path):
        # bag_label, c, event_time = f1(subfolder)
    #
        # feature1_list = []
        # feature2_list = []
    #
    #     # 遍历子文件夹里的每一张图片
    #     for image_file in os.listdir(subfolder_path):
    #         image_path = os.path.join(subfolder_path, image_file)
    # # #
    #         if image_path.endswith(('.png', '.jpg', '.jpeg')):  # 只处理图片文件
    # # #             # 读取和预处理图像
    #             image = Image.open(image_path).convert('RGB')
    #             image = transform(image).unsqueeze(0).to(device)  # 添加批次维度
    # # #
    #             with torch.no_grad():
    #                 with autocast():
    #                     feature1 = model1.visual(image)#a dog -> [72, 98] -> 1024 [0.5, 0.3, 0.07, ……, 0.9]
    #                     image = F.interpolate(image, size = (96, 96), mode = 'bilinear', align_corners=False)
    #                     feature2 = model2(image)
    #                     feature2 = F.softmax(feature2, dim = 1)
    #                     feature2 = torch.argmax(feature2, dim = 1)
    # # #
    #             feature1_list.append(feature1)
    #             feature2_list.append(feature2)
    # #
    # #     # 堆叠特征
    #     features1 = torch.cat(feature1_list, dim=0)
    #     features2 = torch.cat(feature2_list, dim=0)

            # 保存特征和标签
        # prefix = str(subfolder)[:36]
        # save_path = os.path.join(out_folder, subfolder)
        # bag_label = f1(str(subfolder).replace('_features.pt', ''), prefix)
        save_path = os.path.join(out_folder, f"{subfolder}_features.pt")
        if not os.path.exists(save_path):
            print('buzailimian')
            continue
        # torch.save({
        #     'features1': features1,
        #     'features2': features2,
        #     'bag_label': bag_label,
        #     'censorship': c,
        #     'event_time': event_time
        # }, save_path)
        ptfile = torch.load(save_path)
            # ptfile['bag_label'] = bag_label
            # ptfile['censorship'] = c
            # ptfile['event_time'] = event_time
            # torch.save(ptfile, save_path)
        # if 'plipfeature' in ptfile:
        #     print('done',str(subfolder))
        #     continue
        feature1_list = []
        il = []
        for image_file in os.listdir(os.path.join(main_folder,str(subfolder))):
            image_path = os.path.join(main_folder,str(subfolder), image_file)

            if image_path.endswith(('.png', '.jpg', '.jpeg')):  # 只处理图片文件
                # 读取和预处理图像
                image = Image.open(image_path).convert('RGB')
                image = preprocess_val(image).unsqueeze(0)
                with torch.no_grad(), torch.autocast('cuda'):
                    feature1 = model_quilt.encode_image(image.to(device))
                feature1_list.append(feature1)
                # image = transform(image).unsqueeze(0).to(device)  # 添加批次维度
        feature1 = torch.stack(feature1_list).squeeze()

        with torch.no_grad():
            with autocast():
                        # feature1 = model.get_image_features(image)
                        # images = torch.stack([preprocess(Image.open(urlopen(dataset_url + img))) for img in test_imgs]).to(device)
                        # image = F.interpolate(image, size = (96, 96), mode = 'bilinear', align_corners=False)
                        # feature2 = model2(image)
                        # feature2 = F.softmax(feature2, dim = 1)
                        # feature2 = torch.argmax(feature2, dim = 1)
                # feature1 = model_quilt.encode_image(il, batch_size=128)
                text_features = model_quilt.encode_text(text)
                pdb.set_trace()
                feature1 /= feature1.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                text_probs = (100.0 * feature1 @ text_features.T).softmax(dim=-1)
                pdb.set_trace()
                # feature1 = plip.encode_images(il, batch_size=128)
                f1 = torch.from_numpy(feature1)


                ptfile['plipfeature'] = f1
                torch.save(ptfile, save_path)
        # torch.save({
        #     'features1': features1,
        #     'features2': features2,
        #     'bag_label': bag_label,
        #     'censorship': c,
        #     'event_time': event_time
        # }, save_path)
        print(f"Saved features for {subfolder} to {save_path}")

        # pdb.set_trace()

