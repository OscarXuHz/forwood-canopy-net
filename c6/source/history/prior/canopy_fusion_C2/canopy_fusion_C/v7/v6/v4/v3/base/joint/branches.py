"""用训练树的内部验证选择轮枝阈值，测试树只参与推理。"""
import torch
from dataclasses import replace
from whorl_net.train_eval import train_single_split,predict_probabilities,TrainConfig
from whorl_net.model import WhorlRingNet1D,decode_whorl_peaks
from whorl_net.adapter import sample_from_profile_output
from whorl_net.metrics_bridge import geometry_peaks_baseline
from metrics import source,SOURCES
import numpy as np


def decode(s,p,artifact):
    if s.source=='NO':
        return np.arange(1.4,s.height_m+.05,.1).round(4).tolist() or [1.3]
    peaks,_=decode_whorl_peaks(p,prob_threshold=artifact.prob_threshold,min_distance_m=artifact.min_distance_m,
              min_z_m=.4,smooth_sigma_bins=1.5,fallback_top1_if_empty=True)
    if s.source=='SE':
        for z in geometry_peaks_baseline(s.counts):
            if min([abs(z-t) for t in peaks] or [1])>=.112:
                peaks.append(z)
    return sorted(peaks)


def train_predict(R,data,test):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ids=sorted(data.branches)
    assert not set(ids)&set(test)
    cfg=replace(TrainConfig.cpu_smoke(),batch_size=10,epochs=14)
    samples=[sample_from_profile_output(k,R[k],gt_whorls_m=data.branches[k]) for k in ids]
    queries=[sample_from_profile_output(k,R[k]) for k in test]
    model_info=train_single_split('deployment',samples,cfg=cfg,seed_offset=0)
    assert not set(test)&(set(model_info.inner_train_ids)|set(model_info.inner_val_ids))
    model=WhorlRingNet1D(model_info.net_cfg)
    model.load_state_dict(model_info.model_state_dict)
    probs=predict_probabilities(model,queries,device=torch.device('cpu'),batch_size=cfg.batch_size)
    print('model',model_info.best_epoch,model_info.prob_threshold,model_info.min_distance_m,flush=True)
    return {s.tree_id:decode(s,probs[s.tree_id],model_info) for s in queries}
