"""Clasificador supervisado PC12. El extractor y la cabeza se cargan localmente."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageOps
from torchvision.models import resnet18


def make_backbone(weights):
    net=resnet18(weights=None)
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    net.fc=torch.nn.Identity()
    return net.eval()


@torch.inference_mode()
def input_views(image):
    image=ImageOps.exif_transpose(image).convert('RGB')
    # Dos vistas de la misma imagen: escena completa y centro, sin distorsionar.
    views=[ImageOps.pad(image,(224,224),Image.Resampling.BILINEAR,color=(115,115,115)),
           ImageOps.fit(image,(224,224),Image.Resampling.BILINEAR)]
    a=np.stack([np.asarray(v,dtype=np.float32)/255 for v in views])
    x=torch.from_numpy(a).permute(0,3,1,2)
    x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    return x


@torch.inference_mode()
def describe(net, image):
    return net(input_views(image)).numpy().reshape(-1)


class Inspector:
    def __init__(self,root):
        self.config=json.loads((root/'model.json').read_text())
        self.net=make_backbone(root/'extractor.pt')
        weights=np.load(root/'classifier.npz',allow_pickle=False)
        self.mean,self.scale,self.W,self.b=[weights[k] for k in ['mean','scale','coef','intercept']]

    @classmethod
    def load(cls,root):
        return cls(Path(root))

    def predict(self,image):
        features=(describe(self.net,image)-self.mean)/self.scale
        logits=self.W@features+self.b
        probabilities=np.exp(logits-logits.max())
        probabilities/=probabilities.sum()
        i=int(probabilities.argmax())
        category=self.config['classes'][i]
        return dict(verdict='OK' if category=='Buenos' else 'DEFECTO',category=category,
                    confidence=float(probabilities[i]),mode='a',image_size=list(image.size))
