# python source_run_BFTT3D_mn40.py --pth pointnet


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import models as models
import numpy as np
from datasets.data_mn40 import ModelNet40,ModelNet40C
from utils.TCA import TCA
from utils.JDA import JDA
from utils.setup import *
from utils_nn import * 
from models import Point_NN, PointNet, DGCNN, CurveNet, build

import cv2
import torch.jit
from copy import deepcopy
import pc_utils as pc_utl

from models.Hengshuang.model import  PointTransformerCls
from models.GDANet_cls import GDANET
from models.pointmlp import pointMLP
# import models.PointCNN as PointCNN

from models.models.Point_MAE import Point_MAE

def model_builder(config):
    model = build.build_model_from_cfg(config)
    return model
    
def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--load_bz', type=int, default=24)
    parser.add_argument('--points', type=int, default=1024)
    parser.add_argument('--stages', type=int, default=3)
    parser.add_argument('--dim', type=int, default=72)
    parser.add_argument('--k', type=int, default=120)
    parser.add_argument('--alpha', type=int, default=1000)
    parser.add_argument('--beta', type=int, default=100)
    parser.add_argument('--gamma', type=int, default=205)
    parser.add_argument('--pth', type=str, default="pointnet")
    args = parser.parse_args()
    return args
        
@torch.no_grad()
def main():

    print('==> Loading args..')
    args = get_arguments()
    print(args)
    torch.manual_seed(666)

    print('==> Preparing model..')
    point_nn = Point_NN(input_points=args.points, num_stages=args.stages,
                        embed_dim=args.dim, k_neighbors=args.k,
                        alpha=args.alpha, beta=args.beta).cuda()
    point_nn.eval()
    print('==> Preparing data..')
    train_loader = DataLoader(ModelNet40(partition='train', num_points=args.points), num_workers=8, batch_size=args.load_bz, shuffle=False, drop_last=False)
                                             
    print('==> Constructing Memory Bank..')
    feature_memory, label_memory = [], []
    
    
    from utils.config import cfg_from_yaml_file

    config = cfg_from_yaml_file(
        "/home/adityak/kunal/BBDA/BFTT3D/config/tta_purge/tta_purge_modelnet.yaml"
    )

    if True:
        device = 'cuda'
        if True:    
            # load pointnet, curvnet, dgcnn, pct model        
            print('==> Loading pretrained adaptation model')
            if args.pth == "pointnet":
                source_model_path = f"checkpoint/{args.pth}.pth"
                source_model = PointNet("mn40")
            elif args.pth == "pointnet_trained":
                source_model_path = f"checkpoint/{args.pth}_trained.pth"
                source_model = PointNet("mn40")
            elif args.pth == "dgcnn":
                source_model_path = f"checkpoint/{args.pth}.t7"
                source_model = DGCNN("mn40")
            elif args.pth == "curvenet":
                source_model_path = f"checkpoint/{args.pth}.t7"
                source_model = CurveNet("mn40")
            elif args.pth == "GDANet":
                source_model_path = f"checkpoint/{args.pth}.t7"
                source_model = GDANET()
            elif args.pth == "pointMLP":
                source_model_path = f"checkpoint/{args.pth}.pth"
                source_model = pointMLP()
                
            elif args.pth == "PointMAE":
                source_model_path = f"checkpoint_PointMAE/modelnet_src_only.pth"
                source_model = Point_MAE(config)
                

            elif args.pth == "PointTransformers":
                source_model_path = f"checkpoint/{args.pth}.pth"
                num_point, nblocks, nneighbor = args.points, 4, 16
                num_class, input_dim = 40, 6
                source_model = PointTransformerCls(num_point, nblocks, nneighbor, num_class, input_dim)
            checkpoint = torch.load(source_model_path)
            
            
            if args.pth == "PointTransformers":
                source_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                # checkpoint key edit
                if args.pth == "pointnet":
                    # checkpoint key edit
                    for key in list(checkpoint.keys()):
                            checkpoint[key.replace('module.', 'module.model.')] = checkpoint.pop(key)
                    try:
                        try:
                            source_model.load_state_dict(checkpoint)
                        except:
                            source_model.load_state_dict(checkpoint['model_state'])
                    except:
                        print("WARNING: using dataparallel to load data")
                        source_model = nn.DataParallel(source_model)
                        try:
                            source_model.load_state_dict(checkpoint)
                        except:
                            source_model.load_state_dict(checkpoint['model_state'])
                            
                elif args.pth == "curvenet" or args.pth == "dgcnn" or args.pth == "GDANet":
                    try:
                        try:
                            source_model.load_state_dict(torch.load(checkpoint))
                        except:
                            source_model.load_state_dict(torch.load(checkpoint['model_state']))
                    except:
                        print("WARNING: using dataparallel to load data")
                        source_model = nn.DataParallel(source_model)
                        try:
                            source_model.load_state_dict(checkpoint)
                        except:
                            source_model.load_state_dict(checkpoint['model_state'])
            source_model.to(device)

    # other project
    # coral_project, tca_project, gfk_project, jda_project= CORAL(), TCA(), GFK(), JDA()
    for points, labels in tqdm(train_loader):
        points = points.cuda().permute(0, 2, 1)
        # Pass through the Non-Parametric Encoder
        point_features = point_nn(points)
        feature_memory.append(point_features)
        labels = labels.cuda()
        label_memory.append(labels)

    # Label Memory
    label_memory_ys = torch.cat(label_memory, dim=0)
    label_memory = F.one_hot(label_memory_ys).squeeze().float()

    # Feature Memory
    feature_memory = torch.cat(feature_memory, dim=0)
    feature_memory /= feature_memory.norm(dim=-1, keepdim=True)


    # Prototype
    feature_memory, label_memory = protoype_cal(feature_memory, label_memory_ys, label_memory.shape[1], herding = True)
    feature_memory.to(device)
    label_memory = label_memory.cuda()

        
    # feature_memory /= feature_memory.norm(dim=-1, keepdim=True)
    print('==> Saving Test Point Cloud Features..')

    # corrupted modelnet40c and iterate through all corrutptions
    error_list, error_list_source, error_list_mixed, error_list_LAME = [], [], [], []
    
    test_c = ["lidar"]
    test_corruptions = ['uniform','gaussian','background','impulse', 'upsampling', 'distortion_rbf',
                        'distortion_rbf_inv', 'density', 'density_inc', 'shear', 'rotation', 'cutout', 'distortion', 'occlusion', 'lidar']
  

    for i in test_corruptions:
        test_loader = DataLoader(ModelNet40C(split='test', corruption=i), num_workers=8, batch_size=args.load_bz, shuffle=False, drop_last=True)

        tta_model = setup_BFTT3D(source_model)
        tta_model.eval()

        label_domain_list, test_features = [], []
        logits_domain_list, logits_source_list, = [], []

        for points_cpu, labels in tqdm(test_loader):
            points = points_cpu.cuda()
            points = points.permute(0, 2, 1)

            logits_source = source_model(points).detach()
            logits_source_list.append(logits_source)

            # Pass through the Non-Parametric Encoder
            test_features.append(point_nn(points))
            labels = labels.cuda()
            label_domain_list.append(labels)

        # Feature
        test_features = torch.cat(test_features, dim=0)
        test_features /= test_features.norm(dim=-1, keepdim=True)

        logits_source_list = torch.cat(logits_source_list)
        label_domain_list = torch.cat(label_domain_list)
        
        #  sperate batch test
        bz = 128
        n_batches = math.ceil(test_features.shape[0] / bz)

        for counter in range(n_batches):
            test_feature_curr = test_features[counter*bz : (counter+1)*bz]
            logits_source_curr = logits_source_list[counter*bz : (counter+1)*bz]
            # Subspace learning
            if True:
                feature_memory_aligned, test_features_aligned = feature_shift(feature_memory,test_feature_curr)
                feature_memory_aligned = feature_memory_aligned.permute(1, 0)
            else:
                feature_memory_aligned = feature_memory.permute(1, 0)
                test_features_aligned = test_feature_curr
                feature_memory_aligned = feature_memory_aligned.permute(1, 0)

            Sim = test_features_aligned @ feature_memory_aligned

            logits = (-args.gamma * (1 - Sim)).exp() @ label_memory
            s_entropy = softmax_entropy(logits_source_curr).mean(0)
            nn_entropy = softmax_entropy(logits).mean(0)

            # Label Integrate
            p = 1 - (s_entropy / (s_entropy + nn_entropy))
            
            f_logits = (1 - p) * logits + p * logits_source_curr
            logits_domain_list.append(f_logits)   
        logits_domain_list = torch.cat(logits_domain_list)
        domain_acc = cls_acc(logits_domain_list, label_domain_list)
        source_acc = cls_acc(logits_source_list, label_domain_list)
        error_list_mixed.append(100 - domain_acc)
        error_list_source.append(100 - source_acc)
        print(f"Source's {i} classification error: {100 - source_acc:.2f}.")
        print(f"BFTT3D's {i} classification error: {100 - domain_acc:.2f}.")
        print("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        
    # print("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    print(f"Mean classification error source: {sum(error_list_source) / len(error_list_source):.2f}.")
    print(f"Mean classification error mixed: {sum(error_list_mixed) / len(error_list_mixed):.2f}.")


def load_model_state(model, model_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)

def feature_shift(feature_memory, test_features):
    tca_project = TCA()
    feature_memory_shift, test_features_shift = tca_project.fit(feature_memory.cpu().numpy(), test_features.cpu().numpy())
    
    feature_memory_shift = torch.tensor(feature_memory_shift, dtype=torch.float).cuda()
    test_features_shift = torch.tensor(test_features_shift, dtype=torch.float).cuda()
    
    feature_memory_shift /= feature_memory_shift.norm(dim=-1, keepdim=True)
    test_features_shift /= test_features_shift.norm(dim=-1, keepdim=True)
    return feature_memory_shift, test_features_shift 

def copy_model_and_optimizer(model):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    return model_state
    
@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def mean_square_distance_batch(batch_vector1, vector2):
    

    squared_differences = (batch_vector1 - vector2)**2
    msd = torch.mean(squared_differences, dim=1)
    return msd
    
def protoype_cal(features, label, class_num, herding = True):
    prototye_list, label_memory_list = [], []
    for i in range(class_num):
        idx = torch.squeeze((label==i))
        
        mean_emb = features[idx].mean(0).unsqueeze(0)
        if herding:
            class_emb = features[idx]
            k = int(class_emb.shape[0]/4)
            _, closese_emb_index = torch.topk(mean_square_distance_batch(class_emb, torch.squeeze(mean_emb)), k, largest=False)
            prototye_list.append(class_emb[closese_emb_index])
            label_memory_list.append(torch.ones(k)*i)
        else:
            mean_emb = features[idx]
            prototye_list.append(mean_emb)
            label_memory_list.append((torch.tensor(i)).unsqueeze(0))
    prototye_list = torch.cat(prototye_list, dim=0)
    # Label Memory
    label_memory_list = torch.cat(label_memory_list, dim=0).type(torch.LongTensor)
    label_memory_list = F.one_hot(label_memory_list).squeeze().float()
    return prototye_list, label_memory_list

if __name__ == '__main__':
    main()
