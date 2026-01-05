import pdb
import torch
import torch.nn.functional as F

model = torch.load('/mnt/sdc/wangdanqiong/gbmlgg_clipfeat/TCGA-CS-6670-01A-01-TS1.71b7b79a-6ac8-47a8-97e1-51ff09ac343d_features.pt')
pdb.set_trace()
a = model['features1']#patch,512
b = model['features2']#patch
# b = F.softmax(b)
# b = torch.argmax(b, dim = 1)
c = 0
for i in range(b.size(0)):
    if b[i] == 1:
        c +=1
print(c)
print(b.size())
c = model['bag_label']
d = model['censorship']
e = model['event_time']
print(e)
# pdb.set_trace()