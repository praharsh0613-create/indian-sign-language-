import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

class SequenceClassifier(nn.Module):
    def __init__(self, arch, input_dim=258, num_classes=50, hidden=128, dropout=.35):
        super().__init__(); self.arch=arch; self.input=nn.Linear(input_dim,hidden)
        if arch in ("bilstm","bigru"):
            cell=nn.LSTM if arch=="bilstm" else nn.GRU
            self.temporal=cell(hidden,hidden//2,num_layers=2,batch_first=True,bidirectional=True,dropout=dropout)
        elif arch=="tcn":
            blocks=[]
            for dilation in (1,2,4,8):
                blocks.append(nn.Sequential(nn.Conv1d(hidden,hidden,3,padding=dilation,dilation=dilation),nn.GELU(),nn.Dropout(dropout),nn.Conv1d(hidden,hidden,1),nn.GELU()))
            self.temporal=nn.ModuleList(blocks)
        elif arch=="transformer":
            layer=nn.TransformerEncoderLayer(hidden,8,hidden*4,dropout,batch_first=True,norm_first=True,activation="gelu")
            self.temporal=nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
            self.pos=nn.Parameter(torch.zeros(1,512,hidden)); nn.init.normal_(self.pos,std=.02)
        self.norm=nn.LayerNorm(hidden); self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(hidden,num_classes))
    def forward(self,x,lengths):
        b,t,_=x.shape; mask=torch.arange(t,device=x.device)[None,:]<lengths[:,None]
        x=self.input(x)
        if self.arch in ("bilstm","bigru"):
            packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
            packed,_=self.temporal(packed); x,_=pad_packed_sequence(packed,batch_first=True,total_length=t)
        elif self.arch=="tcn":
            z=(x*mask.unsqueeze(-1)).transpose(1,2); mask1=mask.unsqueeze(1)
            for block in self.temporal: z=(z+block(z))*mask1
            x=z.transpose(1,2)
        else:
            x=self.temporal(x+self.pos[:,:t],src_key_padding_mask=~mask)
        x=self.norm(x); pooled=(x*mask.unsqueeze(-1)).sum(1)/lengths.clamp(min=1).unsqueeze(-1)
        return self.head(pooled)

def build_model(name, **kwargs):
    return SequenceClassifier(name,**kwargs)
