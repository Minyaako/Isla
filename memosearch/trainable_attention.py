"""Supervised hierarchical evidence attention on frozen contextual embeddings."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class ResidualAttention(nn.Module):
    def __init__(self,dim=1024,rank=64,temperature=.12):
        super().__init__();self.query=nn.Linear(dim,rank,bias=False);self.key=nn.Linear(dim,rank,bias=False)
        nn.init.xavier_uniform_(self.query.weight);nn.init.zeros_(self.key.weight)
        self.rank=rank;self.temperature=temperature
    def forward(self,q,keys):
        return keys@q/self.temperature+20*(self.key(keys)*self.query(q)).sum(-1)/math.sqrt(self.rank)

class MemoryAttention(nn.Module):
    def __init__(self,dim=1024,rank=64):
        super().__init__();self.blocks=ResidualAttention(dim,rank);self.sentences=ResidualAttention(dim,rank)
    def forward(self,q,blocks,sentences,owners):
        block_logits=self.blocks(q,blocks);sentence_logits=self.sentences(q,sentences)
        conditional=torch.empty_like(sentence_logits)
        for owner in range(len(blocks)):
            mask=owners==owner
            conditional[mask]=F.log_softmax(sentence_logits[mask],dim=0)
        joint=F.log_softmax(block_logits,dim=0)[owners]+conditional
        return block_logits,joint,conditional
    def loss(self,q,blocks,sentences,owners,block_labels,sentence_labels):
        logits,joint,conditional=self(q,blocks,sentences,owners)
        b=block_labels.float();s=sentence_labels.float()
        block_loss=-(F.log_softmax(logits,dim=0)*b/b.sum()).sum()
        # Balanced supervision across positive blocks, including multi-hop supports.
        per_block=[]
        for owner in torch.nonzero(b,as_tuple=False).flatten():
            mask=(owners==owner)&(s>0)
            per_block.append(-conditional[mask].mean())
        sentence_loss=torch.stack(per_block).mean()
        return block_loss+sentence_loss
