# python 3D_BBDA_shapenet.py --pth pointnet

# python 3D_BBDA_shapenet.py --pth GDANet


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import models as models
import numpy as np
from datasets.data_shapenetv2 import ShapeNet, ShapeNetC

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
from models.GDANet_cls_shapenet import GDANET
from models.pointmlp import pointMLP



torch.set_num_threads(1)
torch.set_num_interop_threads(1)

    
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

def conv_p(logits,num_class,lambda_calib):
    alpha_t = torch.exp(logits)+lambda_calib/num_class
    total_alpha_t = torch.sum(alpha_t, dim=1, keepdim=True)
    expected_p = alpha_t / total_alpha_t
    return expected_p

def conv_p_temp(logits,t):
    alpha_t = torch.exp(logits/t) 
    total_alpha_t = torch.sum(alpha_t, dim=1, keepdim=True)
    expected_p = alpha_t / total_alpha_t
    return expected_p



def align_to_classes(prototypes, labels_onehot, num_classes=55):
    """
    prototypes: (K, D) for K present classes
    labels_onehot: (K, C) one-hot (C==num_classes)
    Returns:
      prototypes_full: (C, D) aligned so row c == class c
      labels_full: (C, C) identity one-hot
    """
    device = prototypes.device
    K, D = prototypes.shape

    # class id for each prototype row (because labels are one-hot)
    present_class_ids = labels_onehot.argmax(dim=1)  # (K,)

    prototypes_full = torch.zeros((num_classes, D), device=device, dtype=prototypes.dtype)
    labels_full = torch.eye(num_classes, device=device, dtype=labels_onehot.dtype)

    # fill present classes
    prototypes_full[present_class_ids] = prototypes

    # fallback for missing classes (global mean of present gaussian prototypes)
    fallback = prototypes.mean(dim=0, keepdim=False)
    missing_mask = torch.ones(num_classes, device=device, dtype=torch.bool)
    missing_mask[present_class_ids] = False
    prototypes_full[missing_mask] = fallback

    return prototypes_full, labels_full

       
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
                                
    print('==> Constructing Memory Bank..')
    feature_memory, label_memory = [], []

    if True:
        device = 'cuda'
        if True:    
            # load pointnet, curvnet, dgcnn, pct model        
            print('==> Loading pretrained adaptation model')
            
            if args.pth == "pointnet":
                source_model_path = f"checkpoint_shapenet/{args.pth}_trained.pth"
                source_model = PointNet("shapenet")
            elif args.pth == "dgcnn":
                source_model_path = f"checkpoint_shapenet/{args.pth}.t7"
                source_model = DGCNN("shapenet")
            elif args.pth == "curvenet":
                source_model_path = "checkpoint_shapenet/curvenet.t7"
                source_model = CurveNet("shapenet")
            elif args.pth == "GDANet":
                source_model_path = f"checkpoint_shapenet/{args.pth}.t7"
                source_model = GDANET()
            elif args.pth == "pointMLP":
                source_model_path = f"checkpoint_shapenet/{args.pth}.pth"
                source_model = pointMLP()
               
            elif args.pth == "PointTransformers":
                source_model_path = f"checkpoint_shapenet/{args.pth}.pth"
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

   
    print('==> Saving Test Point Cloud Features..')

    # corrupted modelnet40c and iterate through all corrutptions
    error_list, error_list_source, error_list_mixed, error_list_LAME = [], [], [], []
    

    test_corruptions = ['gaussian','uniform','background','impulse', 'upsampling', 'distortion_rbf',
                        'distortion_rbf_inv', 'density', 'density_inc', 'shear', 'rotation', 'cutout', 'distortion'
                        
                        ]
    

    for i in test_corruptions:
        test_loader = DataLoader(ShapeNetC(split='test', corruption=i), num_workers=8, batch_size=args.load_bz, shuffle=False, drop_last=True)
        

        source_model.eval()


        label_memory= []
        feature_memory = []
        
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
            
            
            feature_memory.append(point_nn(points))
            pseudo_labels = nn.Softmax(dim=1)(logits_source).argmax(dim=1) 
            label_memory.append(pseudo_labels)
            
            
        # Label Memory
        label_memory_ys = torch.cat(label_memory, dim=0)
        label_memory_ys = label_memory_ys.to(torch.int64)
        
        NUM_CLASSES = 55
        label_memory = F.one_hot(label_memory_ys, num_classes=NUM_CLASSES).float()

        # Feature Memory
        feature_memory = torch.cat(feature_memory, dim=0)
        feature_memory /= feature_memory.norm(dim=-1, keepdim=True)

     
        # Prototype
        feature_memory_prototypes, label_memory = protoype_cal(feature_memory, label_memory_ys, label_memory.shape[1], herding = False) #True)

        feature_memory = feature_memory_prototypes
        
        feature_memory.to(device)
        label_memory = label_memory.cuda()
        
            
        if i == 'gaussian':
            print("Saving Gaussian prototypes.")
            gaussian_prototypes = feature_memory.clone()
            gaussian_labels = label_memory.clone()
            
            gaussian_prototypes, gaussian_labels = align_to_classes(
                gaussian_prototypes, gaussian_labels, num_classes=55
            )
                
        else:
            for class_id in range(55):
                if not (label_memory_ys == class_id).any():

                    feature_memory = torch.cat((feature_memory, gaussian_prototypes[class_id].unsqueeze(0)), dim=0)
                    label_memory = torch.cat((label_memory, gaussian_labels[class_id].unsqueeze(0)), dim=0)
            


        if gaussian_prototypes is not None:
            
            num_classes = 55
            if label_memory.shape[1] <= num_classes:
                # Expand label_memory to match num_classes
                padding = torch.zeros((label_memory.shape[0], num_classes - label_memory.shape[1])).cuda()
                label_memory = torch.cat((label_memory, padding), dim=1)
                
            for class_id in range(55):
                if not (label_memory_ys == class_id).any():
                    feature_memory = torch.cat((feature_memory, gaussian_prototypes[class_id].unsqueeze(0)), dim=0)
                    label_memory = torch.cat((label_memory, gaussian_labels[class_id].unsqueeze(0)), dim=0)
        
        
        
        

        # Feature
        test_features = torch.cat(test_features, dim=0)
        test_features /= test_features.norm(dim=-1, keepdim=True)

        logits_source_list = torch.cat(logits_source_list)
        label_domain_list = torch.cat(label_domain_list)
        
        #  sperate batch test
        bz =  128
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
            # print('==> Starting Predicition..')
            logits = (-args.gamma * (1 - Sim)).exp() @ label_memory

            # Label Integrate            
            if args.pth=="pointnet":
                p=0.05
            elif args.pth == "GDANet":
                p=0.3
            f_logits = (1 - p) * logits + p * logits_source_curr    # pointnn and pointnet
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
    
    label = label.to(torch.int64)

    prototye_list, label_memory_list = [], []
    for i in range(class_num):
        idx = torch.squeeze((label==i))
        
        if idx.sum().item()== 0: 
            print(f"Warning: No samples found for class {i}. Skipping.")
            continue

        
        mean_emb = features[idx].mean(0).unsqueeze(0)
        if herding:
            class_emb = features[idx]
            k = max(1, min(int(class_emb.shape[0] / 4), class_emb.shape[0]))
            _, closese_emb_index = torch.topk(mean_square_distance_batch(class_emb, torch.squeeze(mean_emb)), k, largest=False)
            prototye_list.append(class_emb[closese_emb_index])
            label_memory_list.append(torch.ones(k)*i)
        else:
            prototye_list.append(mean_emb)
            label_memory_list.append((torch.tensor(i).unsqueeze(0)))
    prototye_list = torch.cat(prototye_list, dim=0)
    # Label Memory
    label_memory_list = torch.cat(label_memory_list, dim=0).type(torch.LongTensor)
    label_memory_list = F.one_hot(label_memory_list).squeeze().float()
    return prototye_list, label_memory_list

if __name__ == '__main__':
    main()
