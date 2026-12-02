"""CPU regressions for Qwen3.5 ReTurn, run in the qwen35 environment."""
import inspect
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn
from dflash import DFlashDraftModel
from transformers import BatchFeature, Qwen3Config, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from scripts.method.qwen35_baselines import EagleChain, Layer, RMSNorm
from scripts.method.qwen35_return import LastQueryMass, ReTurn, keep_rows
from scripts.method.qwen35_return_fit import predictions
from sdbench.backends.gemma_return import build_rectifier


class Tiny(ReTurn):
    def __init__(self):
        h = 32
        c = dict(hidden_size=h,rms_norm_eps=1e-6,num_attention_heads=4,num_key_value_heads=2,
                 head_dim=8,intermediate_size=48)
        cfg = Qwen3_5TextConfig(**c,vocab_size=64,num_hidden_layers=4,layer_types=['linear_attention']*3+['full_attention'],
                linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=8,linear_value_head_dim=8,
                rope_parameters=dict(rope_type='default',rope_theta=10000.,partial_rotary_factor=0.5,mrope_section=[1,1,0]))
        cfg._attn_implementation='sdpa'
        cfg.image_token_id=44
        for name in ('torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule','causal_conv1d_fn','causal_conv1d_update'):
            setattr(modeling,name,inspect.unwrap(getattr(modeling,name)))
        self.lm=Qwen3_5TextModel(cfg).eval()
        self.target=nn.Module()
        self.target.config=cfg
        self.target.add_module("model",self.lm)
        self.embed=self.lm.embed_tokens
        self.head=nn.Linear(h,64,bias=False)
        self.target.add_module("lm_head",self.head)
        self.full_layers=[3]
        self.linear=[0,1,2]
        self.turn_start=3
        self.roles={4:'user',5:'assistant',6:'system'}
        self.mass=LastQueryMass()
        self.stop=set()
        self.matrix=dict(eagle3_draft_tokens=7,max_context_tokens=4000,target="tiny")
        self.drafts={}
        e=EagleChain.__new__(EagleChain)
        nn.Module.__init__(e)
        e.midlayer=Layer(c)
        e.norm=RMSNorm(h,1e-6)
        e.lm_head=nn.Linear(h,64,bias=False)
        e.fc=nn.Linear(3*h,h,bias=False)
        e.rot_dim=4
        e.freq=torch.tensor([1.,.5])
        e.d2t=torch.zeros(64,dtype=torch.long)
        e.t2d=torch.ones(64,dtype=torch.bool)
        e.target_layer_ids=[0,1,2]
        self.drafts['eagle3']=e
        self.reduced=torch.arange(64)
        for m,types in [('dflash',['sliding_attention','full_attention']),('mmflash',['full_attention']*2)]:
            conf=Qwen3Config(**c,vocab_size=64,num_hidden_layers=2,layer_types=types,sliding_window=9,use_sliding_window=True)
            conf.num_target_layers=4
            conf.dflash_config={'target_layer_ids':[0,2],'block_size':6,'mask_token_id':63}
            conf._attn_implementation='sdpa'
            self.drafts[m]=DFlashDraftModel(conf).eval()
        self.correctors={}
        for m in self.drafts:
            net=build_rectifier(torch,h,2,4)
            net.c.data.normal_()
            self.correctors[m]=net
        self.active=()
        for i in (0,1,2):
            self.lm.layers[i].register_forward_hook(self.hook(i))

    def encode(self,req,bench,history=None):
        return BatchFeature(dict(input_ids=torch.tensor([req['ids']])))


class TestReturn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(11)
        torch.set_num_threads(1)
        cls.backend=Tiny()

    def test_roles_and_second_chunk_gate(self):
        b=self.backend
        ids=([3,6,20]+[3,4,44,22,3,5,19]*4+[3,4,44]+[19]*505+[3,5])
        kept=keep_rows(torch.tensor(ids),b.turn_start,b.roles)
        self.assertEqual(kept[:3].tolist(),[True]*3)
        self.assertFalse(bool(kept[3:17].any()))
        self.assertTrue(bool(kept[17:].all()))
        req=dict(ids=ids,generation={'max_new_tokens':12})
        with patch('scripts.method.qwen35_baselines.sync'),patch('scripts.method.qwen35_return.sync'):
            reference=b.generate('ar',req,'tiny')
            for m in b.drafts:
                got=b.run_variant(m,req,'tiny')
                self.assertEqual((got['tokens'],got['stop_reason']),(reference['tokens'],reference['stop_reason']))
                self.assertEqual(got['dropped_prompt_rows'],14)
                self.assertGreater(got['corrected_generated_rows'],0)
                self.assertGreater(got['rejected_cycles'],0)
                self.assertGreater(b.mass.mass['hidden_image'][3],0)

    def test_feature_extraction_and_fitting(self):
        from scripts.method.qwen35_return_fit import extract, train
        from sdbench.backends.gemma_return import load_rectifier
        b=self.backend
        request=dict(ids=[3,6,20]+[3,4,44,22,3,5,19]*4+[3,4,44,3,5],generation={'max_new_tokens':12})
        with TemporaryDirectory() as directory, patch('scripts.method.qwen35_return_fit.request_at',return_value=request), \
                patch('scripts.method.qwen35_baselines.sync'):
            path = Path(directory)/'features.pt'
            meta=dict(benchmark='tiny',task_id='dev',turn=3,features=str(path))
            extract(b,meta,12,path)
            features=torch.load(path)
            self.assertEqual(len(features['h']),3)
            self.assertEqual(len(features['tokens']),12)
            rows=[dict(meta,split='train'),dict(meta,split='val')]
            for method in b.drafts:
                checkpoint=Path(directory)/(method+'.pt')
                train(b,method,rows,dict(seed=1,lr=.001,epochs=1,anchors=2,rank=4),checkpoint)
                net,info=load_rectifier(torch,checkpoint,'cpu')
                self.assertEqual((info['method'],info['epoch'],info['signal_layers']),(method,1,[3]))
                self.assertGreater(float(net.c.detach().abs().max()),0)

    def test_projected_training_matches_native_logits(self):
        b=self.backend
        n,anchor=6,3
        raw=torch.randn(14,96)
        shifted=torch.randint(64,(14,))
        tokens=torch.randint(64,(9,))
        shifted[n-1:]=tokens
        for method,d in b.drafts.items():
            net=b.correctors[method]
            signal=torch.tensor([.1,.6])
            x=raw if method=='eagle3' else raw[:,:64]
            h=d.fc(x)
            if method!='eagle3':
                h=d.hidden_norm(h)
            item=dict(n_prompt=n,h={method:h.detach()},tokens=tokens,signal=signal,shifted=shifted)
            rows=predictions(b,method,item,anchor,net)
            start=n+anchor
            if method=='eagle3':
                a=d.midlayer.self_attn
                cache=h.new_zeros(2,1,a.kv_heads,32,a.head_dim)
                d.step(b.embed(shifted[:n][None]),h[:n][None],cache,0)
                hidden=d.step(b.embed(shifted[n:start][None]),(h[n:start]-net(h[n:start],signal))[None],cache,n)[:,-1:]
                for k,(logits,truth,_) in enumerate(rows):
                    torch.testing.assert_close(logits,d.lm_head(d.norm(hidden))[0,0])
                    hidden=d.step(b.embed(truth.view(1,1)),hidden,cache,start+k)
            else:
                from scripts.method.qwen35_feasibility import DynamicCacheFor, Runner
                cache=DynamicCacheFor(d.config)
                block=torch.full((1,d.block_size),d.mask_token_id,dtype=torch.long)
                block[0,0]=tokens[0]
                d(noise_embedding=b.embed(block),target_hidden=x[:n][None],position_ids=torch.arange(n+d.block_size)[None],
                  past_key_values=cache,use_cache=True)
                Runner.crop_to(cache,n)
                block[0,0]=tokens[anchor]
                hook=d.hidden_norm.register_forward_hook(lambda mod,args,v:v-net(v,signal))
                try:
                    h2=d(noise_embedding=b.embed(block),target_hidden=x[n:start][None],
                         position_ids=torch.arange(n,start+d.block_size)[None],past_key_values=cache,use_cache=True)
                finally:
                    hook.remove()
                truth=d.compute_logits(h2[:,1:1+len(rows)],b.head)[0]
                torch.testing.assert_close(torch.stack([row[0] for row in rows]),truth,atol=2e-5,rtol=2e-5)
            net.zero_grad()
            nn.functional.cross_entropy(torch.stack([r[0] for r in rows]),torch.stack([r[1] for r in rows])).backward()
            self.assertGreater(float(net.c.grad.abs().sum()),0)


if __name__=='__main__':
    unittest.main()
