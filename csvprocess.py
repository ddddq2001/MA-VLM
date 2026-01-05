import pdb

import pandas as pd
import os

csv_path = '/mnt/sdc/wangdanqiong/clinicalgbmlgg.csv'
# datadir = '/mnt/sdb/yanyiqun/TCGA_ROOT_DIR/tcga_brca/extracted_mag20x_patch256/patches'
slide_data = pd.read_csv(csv_path)
df_cleaned = slide_data.drop_duplicates(subset=['slide_id'], keep='first')
print(slide_data)
# uncensored_df = slide_data[slide_data['censorship'].astype(int) < 1]
# disc_labels, q_bins = pd.qcut(uncensored_df['survival_months'], q=4, retbins=True, labels=False)#nbins=4
# q_bins[-1] = slide_data['survival_months'].max() + 1e-6
# q_bins[0] = slide_data['survival_months'].min() - 1e-6
# disc_labels, q_bins = pd.cut(slide_data['survival_months'], bins=q_bins, retbins=True, labels=False, right=False,
#                              include_lowest=True)
# slide_data.insert(len(slide_data.columns), 'label', disc_labels.values.astype(int))#在第二列插入一个叫label的列

# patient_dict = {}
output_path = '/mnt/sdc/wangdanqiong/clinicalgbmlgg.csv'
df_cleaned.to_csv(output_path, index=False, encoding='utf-8')
# subfolders = [name for name in os.listdir(datadir) if os.path.isdir(os.path.join(datadir, name))]
# df = pd.DataFrame(index=subfolders)
# slide_data['censorship'] = df.index.to_series().apply(lambda x: slide_data.at[x[:12], 'censorship'] if x[:12] in slide_data.index else None)
# slide_data['days_to_last_follow_up'] = df.index.to_series().apply(lambda x: slide_data.at[x[:12], 'days_to_last_follow_up'] if x[:12] in slide_data.index else None)
# slide_data['label'] = slide_data.index.to_series().apply(lambda x: slide_data.at[x[:12], 'label'] if x[:12] in slide_data.index else None)
# df['label'] = df.index.str[:12].apply(lambda x: slide_data.loc[x, 'label'] if x in slide_data.index else None)

# slide_data.to_csv(output_path)