import os
import pdb

import torch
import random
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from dassl.data.datasets import DATASET_REGISTRY, Datum, DatasetBase
from collections import defaultdict

class Clipfeature(Dataset):
    def __init__(self, slide_data, folder_path = '/mnt/sdb/wangdanqiong/brca-clipfeature'):
        self.folder_path = folder_path
        self.file_names = [f for f in os.listdir(folder_path) if f.endswith('.pt')]
        self.train_ids, self.val_ids, self.test_ids = (None, None, None)
        self.slidedata = slide_data

    def __len__(self):
        return len(self.slidedata)

    def __getitem__(self, idx):
        slide_id = self.slidedata['slide_id'][idx]
        file_path = os.path.join(self.folder_path, str(slide_id).replace('.svs','')+'.pt')
        data = torch.load(file_path, map_location=torch.device('cuda:3'))  # Assuming the .pt file contains a tuple or a list
        return data['features1'], data['features2'], data['bag_label'], data['censorship'], data['event_time'], data['uncertainty']

class Clipfeatureset(Clipfeature):
    def __init__(self, csv_path = '/mnt/sdb/wangdanqiong/slidedata-5fold.csv', filter_dict = {},ignore=[],
                 multi_site = False, shuffle = False, seed = 7):
        super(Clipfeature, self).__init__()
        slide_data = pd.read_csv(csv_path)
        slide_data = self.filter_df(slide_data, filter_dict)
        # if "IDC" in slide_data['oncotree_code']:  # must be BRCA (and if so, use only IDCs)
        # slide_data = slide_data[slide_data['oncotree_code'] == 'IDC']
        if shuffle:
            np.random.seed(seed)
            np.random.shuffle(slide_data)
        self.slide_data = slide_data

        # for i in range(4):
        #     self.slide_cls_ids[i] = np.where(self.slide_data['label'] == i)[0]
    @staticmethod
    def filter_df(df, filter_dict={}):
        if len(filter_dict) > 0:
            filter_mask = np.full(len(df), True, bool)
            # assert 'label' not in filter_dict.keys()
            for key, val in filter_dict.items():
                mask = df[key].isin(val)
                filter_mask = np.logical_and(filter_mask, mask)
            df = df[filter_mask]
        return df


    def return_splits(self, from_id=True, csv_path=None, num_shots = None):
        assert csv_path
        all_splits = pd.read_csv(csv_path)
        train_split = self.get_split_from_df(all_splits, 'train', num_shots = num_shots)
        val_split = self.get_split_from_df(all_splits, 'val')

        return train_split, val_split

    def get_split_from_df(self, all_splits, split_key='train',num_shots=None):
        split = all_splits[split_key]
        split = split.dropna().reset_index(drop=True)

        mask = self.slide_data['patient_id'].isin(split.tolist())
        df_slice = self.slide_data[mask].reset_index(drop=True)
        split = Clipfeature(df_slice, folder_path = '/mnt/sdb/wangdanqiong/brca-5fold')
        if split_key == 'train':
            category_dict = defaultdict(list)
            for i in range(len(split)):
                clipfeat, patchlabel, bag_label, c, event_time, uncertainty = split[i]
                label = bag_label
                # if c == 1:
                category_dict[label].append(i)
            # for idx, (clipfeat, patchlabel, bag_label, c, event_time, uncertainty) in enumerate(split):
            #     label = bag_label
            #     if c == 1:
            #         category_dict[label].append(idx)
            few_shot_indices = []
            for label, indices in category_dict.items():
                selected_indices = random.sample(indices, num_shots)
                few_shot_indices.extend(selected_indices)
            split = Subset(split, few_shot_indices)

        return split

@DATASET_REGISTRY.register()
class clipfeat5f(DatasetBase):
    def __init__(self, cfg, num_classes = 4, num_shots = 1, train = None, test = None):
        self._num_classes = num_classes if num_classes is not None else 0
        self.num_shots = num_shots
        super().__init__(train_x = train, test = test)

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
