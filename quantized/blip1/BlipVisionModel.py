# GENETARED BY NNDCT, DO NOT EDIT!

import torch
from torch import tensor
import pytorch_nndct as py_nndct

class BlipVisionModel(py_nndct.nn.NndctQuantModel):
    def __init__(self):
        super(BlipVisionModel, self).__init__()
        self.module_0 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5423
        self.module_1 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5425
        self.module_2 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5427
        self.module_3 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5429
        self.module_4 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5431
        self.module_5 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5433
        self.module_6 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5435
        self.module_7 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5437
        self.module_8 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5439
        self.module_9 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5441
        self.module_10 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5443
        self.module_11 = py_nndct.nn.Module('nndct_const') #BlipVisionModel::5445
        self.module_12 = py_nndct.nn.Input() #BlipVisionModel::input_0
        self.module_13 = py_nndct.nn.Conv2d(in_channels=3, out_channels=768, kernel_size=[16, 16], stride=[16, 16], padding=[0, 0], dilation=[1, 1], groups=1, bias=True) #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/Conv2d[patch_embedding]/4409
        self.module_14 = py_nndct.nn.Module('nndct_flatten') #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/4412
        self.module_15 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/4415
        self.module_16 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/4417
        self.module_17 = py_nndct.nn.Module('nndct_cast') #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/4427
        self.module_18 = py_nndct.nn.Cat() #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/4430
        self.module_19 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/4432
        self.module_20 = py_nndct.nn.strided_slice() #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/4439
        self.module_21 = py_nndct.nn.Module('nndct_cast') #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/4453
        self.module_22 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipVisionEmbeddings[embeddings]/input.3
        self.module_23 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/LayerNorm[layer_norm1]/4460
        self.module_24 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4462
        self.module_25 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/Linear[qkv]/4466
        self.module_26 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4472
        self.module_27 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4479
        self.module_28 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4481
        self.module_29 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4484
        self.module_30 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4487
        self.module_31 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4490
        self.module_32 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4493
        self.module_33 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4494
        self.module_34 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/attention_scores.1
        self.module_35 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/input.5
        self.module_36 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4503
        self.module_37 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4509
        self.module_38 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4511
        self.module_39 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/4515
        self.module_40 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipAttention[self_attn]/Linear[projection]/4516
        self.module_41 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/input.7
        self.module_42 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/LayerNorm[layer_norm2]/4523
        self.module_43 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipMLP[mlp]/Linear[fc1]/4524
        self.module_44 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipMLP[mlp]/GELUActivation[activation_fn]/4526
        self.module_45 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/BlipMLP[mlp]/Linear[fc2]/4527
        self.module_46 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[0]/input.9
        self.module_47 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/LayerNorm[layer_norm1]/4534
        self.module_48 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4536
        self.module_49 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/Linear[qkv]/4540
        self.module_50 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4546
        self.module_51 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4553
        self.module_52 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4555
        self.module_53 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4558
        self.module_54 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4561
        self.module_55 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4564
        self.module_56 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4567
        self.module_57 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4568
        self.module_58 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/attention_scores.3
        self.module_59 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/input.11
        self.module_60 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4577
        self.module_61 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4583
        self.module_62 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4585
        self.module_63 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/4589
        self.module_64 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipAttention[self_attn]/Linear[projection]/4590
        self.module_65 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/input.13
        self.module_66 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/LayerNorm[layer_norm2]/4597
        self.module_67 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipMLP[mlp]/Linear[fc1]/4598
        self.module_68 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipMLP[mlp]/GELUActivation[activation_fn]/4600
        self.module_69 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/BlipMLP[mlp]/Linear[fc2]/4601
        self.module_70 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[1]/input.15
        self.module_71 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/LayerNorm[layer_norm1]/4608
        self.module_72 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4610
        self.module_73 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/Linear[qkv]/4614
        self.module_74 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4620
        self.module_75 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4627
        self.module_76 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4629
        self.module_77 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4632
        self.module_78 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4635
        self.module_79 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4638
        self.module_80 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4641
        self.module_81 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4642
        self.module_82 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/attention_scores.5
        self.module_83 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/input.17
        self.module_84 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4651
        self.module_85 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4657
        self.module_86 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4659
        self.module_87 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/4663
        self.module_88 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipAttention[self_attn]/Linear[projection]/4664
        self.module_89 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/input.19
        self.module_90 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/LayerNorm[layer_norm2]/4671
        self.module_91 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipMLP[mlp]/Linear[fc1]/4672
        self.module_92 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipMLP[mlp]/GELUActivation[activation_fn]/4674
        self.module_93 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/BlipMLP[mlp]/Linear[fc2]/4675
        self.module_94 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[2]/input.21
        self.module_95 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/LayerNorm[layer_norm1]/4682
        self.module_96 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4684
        self.module_97 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/Linear[qkv]/4688
        self.module_98 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4694
        self.module_99 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4701
        self.module_100 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4703
        self.module_101 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4706
        self.module_102 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4709
        self.module_103 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4712
        self.module_104 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4715
        self.module_105 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4716
        self.module_106 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/attention_scores.7
        self.module_107 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/input.23
        self.module_108 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4725
        self.module_109 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4731
        self.module_110 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4733
        self.module_111 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/4737
        self.module_112 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipAttention[self_attn]/Linear[projection]/4738
        self.module_113 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/input.25
        self.module_114 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/LayerNorm[layer_norm2]/4745
        self.module_115 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipMLP[mlp]/Linear[fc1]/4746
        self.module_116 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipMLP[mlp]/GELUActivation[activation_fn]/4748
        self.module_117 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/BlipMLP[mlp]/Linear[fc2]/4749
        self.module_118 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[3]/input.27
        self.module_119 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/LayerNorm[layer_norm1]/4756
        self.module_120 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4758
        self.module_121 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/Linear[qkv]/4762
        self.module_122 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4768
        self.module_123 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4775
        self.module_124 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4777
        self.module_125 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4780
        self.module_126 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4783
        self.module_127 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4786
        self.module_128 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4789
        self.module_129 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4790
        self.module_130 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/attention_scores.9
        self.module_131 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/input.29
        self.module_132 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4799
        self.module_133 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4805
        self.module_134 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4807
        self.module_135 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/4811
        self.module_136 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipAttention[self_attn]/Linear[projection]/4812
        self.module_137 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/input.31
        self.module_138 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/LayerNorm[layer_norm2]/4819
        self.module_139 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipMLP[mlp]/Linear[fc1]/4820
        self.module_140 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipMLP[mlp]/GELUActivation[activation_fn]/4822
        self.module_141 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/BlipMLP[mlp]/Linear[fc2]/4823
        self.module_142 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[4]/input.33
        self.module_143 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/LayerNorm[layer_norm1]/4830
        self.module_144 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4832
        self.module_145 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/Linear[qkv]/4836
        self.module_146 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4842
        self.module_147 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4849
        self.module_148 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4851
        self.module_149 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4854
        self.module_150 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4857
        self.module_151 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4860
        self.module_152 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4863
        self.module_153 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4864
        self.module_154 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/attention_scores.11
        self.module_155 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/input.35
        self.module_156 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4873
        self.module_157 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4879
        self.module_158 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4881
        self.module_159 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/4885
        self.module_160 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipAttention[self_attn]/Linear[projection]/4886
        self.module_161 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/input.37
        self.module_162 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/LayerNorm[layer_norm2]/4893
        self.module_163 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipMLP[mlp]/Linear[fc1]/4894
        self.module_164 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipMLP[mlp]/GELUActivation[activation_fn]/4896
        self.module_165 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/BlipMLP[mlp]/Linear[fc2]/4897
        self.module_166 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[5]/input.39
        self.module_167 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/LayerNorm[layer_norm1]/4904
        self.module_168 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4906
        self.module_169 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/Linear[qkv]/4910
        self.module_170 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4916
        self.module_171 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4923
        self.module_172 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4925
        self.module_173 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4928
        self.module_174 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4931
        self.module_175 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4934
        self.module_176 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4937
        self.module_177 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4938
        self.module_178 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/attention_scores.13
        self.module_179 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/input.41
        self.module_180 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4947
        self.module_181 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4953
        self.module_182 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4955
        self.module_183 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/4959
        self.module_184 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipAttention[self_attn]/Linear[projection]/4960
        self.module_185 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/input.43
        self.module_186 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/LayerNorm[layer_norm2]/4967
        self.module_187 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipMLP[mlp]/Linear[fc1]/4968
        self.module_188 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipMLP[mlp]/GELUActivation[activation_fn]/4970
        self.module_189 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/BlipMLP[mlp]/Linear[fc2]/4971
        self.module_190 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[6]/input.45
        self.module_191 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/LayerNorm[layer_norm1]/4978
        self.module_192 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/4980
        self.module_193 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/Linear[qkv]/4984
        self.module_194 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/4990
        self.module_195 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/4997
        self.module_196 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/4999
        self.module_197 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5002
        self.module_198 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5005
        self.module_199 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5008
        self.module_200 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5011
        self.module_201 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5012
        self.module_202 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/attention_scores.15
        self.module_203 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/input.47
        self.module_204 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5021
        self.module_205 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5027
        self.module_206 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5029
        self.module_207 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/5033
        self.module_208 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipAttention[self_attn]/Linear[projection]/5034
        self.module_209 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/input.49
        self.module_210 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/LayerNorm[layer_norm2]/5041
        self.module_211 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipMLP[mlp]/Linear[fc1]/5042
        self.module_212 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipMLP[mlp]/GELUActivation[activation_fn]/5044
        self.module_213 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/BlipMLP[mlp]/Linear[fc2]/5045
        self.module_214 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[7]/input.51
        self.module_215 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/LayerNorm[layer_norm1]/5052
        self.module_216 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5054
        self.module_217 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/Linear[qkv]/5058
        self.module_218 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5064
        self.module_219 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5071
        self.module_220 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5073
        self.module_221 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5076
        self.module_222 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5079
        self.module_223 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5082
        self.module_224 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5085
        self.module_225 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5086
        self.module_226 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/attention_scores.17
        self.module_227 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/input.53
        self.module_228 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5095
        self.module_229 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5101
        self.module_230 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5103
        self.module_231 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/5107
        self.module_232 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipAttention[self_attn]/Linear[projection]/5108
        self.module_233 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/input.55
        self.module_234 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/LayerNorm[layer_norm2]/5115
        self.module_235 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipMLP[mlp]/Linear[fc1]/5116
        self.module_236 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipMLP[mlp]/GELUActivation[activation_fn]/5118
        self.module_237 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/BlipMLP[mlp]/Linear[fc2]/5119
        self.module_238 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[8]/input.57
        self.module_239 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/LayerNorm[layer_norm1]/5126
        self.module_240 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5128
        self.module_241 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/Linear[qkv]/5132
        self.module_242 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5138
        self.module_243 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5145
        self.module_244 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5147
        self.module_245 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5150
        self.module_246 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5153
        self.module_247 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5156
        self.module_248 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5159
        self.module_249 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5160
        self.module_250 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/attention_scores.19
        self.module_251 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/input.59
        self.module_252 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5169
        self.module_253 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5175
        self.module_254 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5177
        self.module_255 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/5181
        self.module_256 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipAttention[self_attn]/Linear[projection]/5182
        self.module_257 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/input.61
        self.module_258 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/LayerNorm[layer_norm2]/5189
        self.module_259 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipMLP[mlp]/Linear[fc1]/5190
        self.module_260 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipMLP[mlp]/GELUActivation[activation_fn]/5192
        self.module_261 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/BlipMLP[mlp]/Linear[fc2]/5193
        self.module_262 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[9]/input.63
        self.module_263 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/LayerNorm[layer_norm1]/5200
        self.module_264 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5202
        self.module_265 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/Linear[qkv]/5206
        self.module_266 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5212
        self.module_267 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5219
        self.module_268 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5221
        self.module_269 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5224
        self.module_270 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5227
        self.module_271 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5230
        self.module_272 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5233
        self.module_273 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5234
        self.module_274 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/attention_scores.21
        self.module_275 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/input.65
        self.module_276 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5243
        self.module_277 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5249
        self.module_278 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5251
        self.module_279 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/5255
        self.module_280 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipAttention[self_attn]/Linear[projection]/5256
        self.module_281 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/input.67
        self.module_282 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/LayerNorm[layer_norm2]/5263
        self.module_283 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipMLP[mlp]/Linear[fc1]/5264
        self.module_284 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipMLP[mlp]/GELUActivation[activation_fn]/5266
        self.module_285 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/BlipMLP[mlp]/Linear[fc2]/5267
        self.module_286 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[10]/input.69
        self.module_287 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/LayerNorm[layer_norm1]/5274
        self.module_288 = py_nndct.nn.Module('nndct_shape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5276
        self.module_289 = py_nndct.nn.Linear(in_features=768, out_features=2304, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/Linear[qkv]/5280
        self.module_290 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5286
        self.module_291 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5293
        self.module_292 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5295
        self.module_293 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5298
        self.module_294 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5301
        self.module_295 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5304
        self.module_296 = py_nndct.nn.Module('nndct_transpose') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5307
        self.module_297 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5308
        self.module_298 = py_nndct.nn.Module('nndct_elemwise_mul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/attention_scores
        self.module_299 = py_nndct.nn.Softmax(dim=-1) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/input.71
        self.module_300 = py_nndct.nn.Module('nndct_matmul') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5317
        self.module_301 = py_nndct.nn.Module('nndct_permute') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5323
        self.module_302 = py_nndct.nn.Module('nndct_contiguous') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5325
        self.module_303 = py_nndct.nn.Module('nndct_reshape') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/5329
        self.module_304 = py_nndct.nn.Linear(in_features=768, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipAttention[self_attn]/Linear[projection]/5330
        self.module_305 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/input.73
        self.module_306 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/LayerNorm[layer_norm2]/5337
        self.module_307 = py_nndct.nn.Linear(in_features=768, out_features=3072, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipMLP[mlp]/Linear[fc1]/5338
        self.module_308 = py_nndct.nn.GELU(approximate='none') #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipMLP[mlp]/GELUActivation[activation_fn]/5340
        self.module_309 = py_nndct.nn.Linear(in_features=3072, out_features=768, bias=True) #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/BlipMLP[mlp]/Linear[fc2]/5341
        self.module_310 = py_nndct.nn.Add() #BlipVisionModel::BlipVisionModel/BlipEncoder[encoder]/BlipEncoderLayer[layers]/ModuleList[11]/input.75
        self.module_311 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/LayerNorm[post_layernorm]/5348
        self.module_312 = py_nndct.nn.strided_slice() #BlipVisionModel::BlipVisionModel/5353
        self.module_313 = py_nndct.nn.Module('nndct_select') #BlipVisionModel::BlipVisionModel/5356
        self.module_314 = py_nndct.nn.strided_slice() #BlipVisionModel::BlipVisionModel/input
        self.module_315 = py_nndct.nn.LayerNorm(normalized_shape=[768], eps=1e-05, elementwise_affine=True) #BlipVisionModel::BlipVisionModel/LayerNorm[post_layernorm]/5366
        self.embeddings_class_embedding = torch.nn.parameter.Parameter(torch.Tensor(1, 1, 768))
        self.embeddings_position_embedding = torch.nn.parameter.Parameter(torch.Tensor(1, 577, 768))

    @py_nndct.nn.forward_processor
    def forward(self, *args):
        output_module_0 = self.module_0(data=0.125, dtype=torch.float, device='cuda')
        output_module_1 = self.module_1(data=0.125, dtype=torch.float, device='cuda')
        output_module_2 = self.module_2(data=0.125, dtype=torch.float, device='cuda')
        output_module_3 = self.module_3(data=0.125, dtype=torch.float, device='cuda')
        output_module_4 = self.module_4(data=0.125, dtype=torch.float, device='cuda')
        output_module_5 = self.module_5(data=0.125, dtype=torch.float, device='cuda')
        output_module_6 = self.module_6(data=0.125, dtype=torch.float, device='cuda')
        output_module_7 = self.module_7(data=0.125, dtype=torch.float, device='cuda')
        output_module_8 = self.module_8(data=0.125, dtype=torch.float, device='cuda')
        output_module_9 = self.module_9(data=0.125, dtype=torch.float, device='cuda')
        output_module_10 = self.module_10(data=0.125, dtype=torch.float, device='cuda')
        output_module_11 = self.module_11(data=0.125, dtype=torch.float, device='cuda')
        output_module_12 = self.module_12(input=args[0])
        output_module_12 = self.module_13(output_module_12)
        output_module_12 = self.module_14(input=output_module_12, start_dim=2, end_dim=-1)
        output_module_12 = self.module_15(input=output_module_12, dim0=1, dim1=2)
        output_module_12 = self.module_16(output_module_12)
        output_module_17 = self.module_17(input=self.embeddings_class_embedding, dtype=torch.float, non_blocking=False, copy=False)
        output_module_17 = self.module_18(dim=1, tensors=[output_module_17,output_module_12])
        output_module_19 = self.module_19(input=output_module_17, dim=1)
        output_module_19 = self.module_20(input=self.embeddings_position_embedding, dim=[0,1,2], start=[0,0,0], end=[9223372036854775807,output_module_19,9223372036854775807], step=[1,1,1])
        output_module_19 = self.module_21(input=output_module_19, dtype=torch.float, non_blocking=False, copy=False)
        output_module_22 = self.module_22(input=output_module_17, other=output_module_19, alpha=1)
        output_module_23 = self.module_23(output_module_22)
        output_module_24 = self.module_24(input=output_module_23, dim=1)
        output_module_25 = self.module_25(output_module_23)
        output_module_25 = self.module_26(input=output_module_25, shape=[1,output_module_24,3,12,64])
        output_module_25 = self.module_27(dims=[2,0,3,1,4], input=output_module_25)
        output_module_25 = self.module_28(output_module_25)
        output_module_29 = self.module_29(input=output_module_25, dim=0, index=0)
        output_module_30 = self.module_30(input=output_module_25, dim=0, index=1)
        output_module_31 = self.module_31(input=output_module_25, dim=0, index=2)
        output_module_30 = self.module_32(input=output_module_30, dim0=2, dim1=3)
        output_module_29 = self.module_33(input=output_module_29, other=output_module_30)
        output_module_29 = self.module_34(input=output_module_29, other=output_module_0)
        output_module_29 = self.module_35(output_module_29)
        output_module_29 = self.module_36(input=output_module_29, other=output_module_31)
        output_module_29 = self.module_37(dims=[0,2,1,3], input=output_module_29)
        output_module_29 = self.module_38(output_module_29)
        output_module_29 = self.module_39(input=output_module_29, shape=[1,output_module_24,768])
        output_module_29 = self.module_40(output_module_29)
        output_module_29 = self.module_41(input=output_module_29, other=output_module_22, alpha=1)
        output_module_42 = self.module_42(output_module_29)
        output_module_42 = self.module_43(output_module_42)
        output_module_42 = self.module_44(output_module_42)
        output_module_42 = self.module_45(output_module_42)
        output_module_42 = self.module_46(input=output_module_42, other=output_module_29, alpha=1)
        output_module_47 = self.module_47(output_module_42)
        output_module_48 = self.module_48(input=output_module_47, dim=1)
        output_module_49 = self.module_49(output_module_47)
        output_module_49 = self.module_50(input=output_module_49, shape=[1,output_module_48,3,12,64])
        output_module_49 = self.module_51(dims=[2,0,3,1,4], input=output_module_49)
        output_module_49 = self.module_52(output_module_49)
        output_module_53 = self.module_53(input=output_module_49, dim=0, index=0)
        output_module_54 = self.module_54(input=output_module_49, dim=0, index=1)
        output_module_55 = self.module_55(input=output_module_49, dim=0, index=2)
        output_module_54 = self.module_56(input=output_module_54, dim0=2, dim1=3)
        output_module_53 = self.module_57(input=output_module_53, other=output_module_54)
        output_module_53 = self.module_58(input=output_module_53, other=output_module_1)
        output_module_53 = self.module_59(output_module_53)
        output_module_53 = self.module_60(input=output_module_53, other=output_module_55)
        output_module_53 = self.module_61(dims=[0,2,1,3], input=output_module_53)
        output_module_53 = self.module_62(output_module_53)
        output_module_53 = self.module_63(input=output_module_53, shape=[1,output_module_48,768])
        output_module_53 = self.module_64(output_module_53)
        output_module_53 = self.module_65(input=output_module_53, other=output_module_42, alpha=1)
        output_module_66 = self.module_66(output_module_53)
        output_module_66 = self.module_67(output_module_66)
        output_module_66 = self.module_68(output_module_66)
        output_module_66 = self.module_69(output_module_66)
        output_module_66 = self.module_70(input=output_module_66, other=output_module_53, alpha=1)
        output_module_71 = self.module_71(output_module_66)
        output_module_72 = self.module_72(input=output_module_71, dim=1)
        output_module_73 = self.module_73(output_module_71)
        output_module_73 = self.module_74(input=output_module_73, shape=[1,output_module_72,3,12,64])
        output_module_73 = self.module_75(dims=[2,0,3,1,4], input=output_module_73)
        output_module_73 = self.module_76(output_module_73)
        output_module_77 = self.module_77(input=output_module_73, dim=0, index=0)
        output_module_78 = self.module_78(input=output_module_73, dim=0, index=1)
        output_module_79 = self.module_79(input=output_module_73, dim=0, index=2)
        output_module_78 = self.module_80(input=output_module_78, dim0=2, dim1=3)
        output_module_77 = self.module_81(input=output_module_77, other=output_module_78)
        output_module_77 = self.module_82(input=output_module_77, other=output_module_2)
        output_module_77 = self.module_83(output_module_77)
        output_module_77 = self.module_84(input=output_module_77, other=output_module_79)
        output_module_77 = self.module_85(dims=[0,2,1,3], input=output_module_77)
        output_module_77 = self.module_86(output_module_77)
        output_module_77 = self.module_87(input=output_module_77, shape=[1,output_module_72,768])
        output_module_77 = self.module_88(output_module_77)
        output_module_77 = self.module_89(input=output_module_77, other=output_module_66, alpha=1)
        output_module_90 = self.module_90(output_module_77)
        output_module_90 = self.module_91(output_module_90)
        output_module_90 = self.module_92(output_module_90)
        output_module_90 = self.module_93(output_module_90)
        output_module_90 = self.module_94(input=output_module_90, other=output_module_77, alpha=1)
        output_module_95 = self.module_95(output_module_90)
        output_module_96 = self.module_96(input=output_module_95, dim=1)
        output_module_97 = self.module_97(output_module_95)
        output_module_97 = self.module_98(input=output_module_97, shape=[1,output_module_96,3,12,64])
        output_module_97 = self.module_99(dims=[2,0,3,1,4], input=output_module_97)
        output_module_97 = self.module_100(output_module_97)
        output_module_101 = self.module_101(input=output_module_97, dim=0, index=0)
        output_module_102 = self.module_102(input=output_module_97, dim=0, index=1)
        output_module_103 = self.module_103(input=output_module_97, dim=0, index=2)
        output_module_102 = self.module_104(input=output_module_102, dim0=2, dim1=3)
        output_module_101 = self.module_105(input=output_module_101, other=output_module_102)
        output_module_101 = self.module_106(input=output_module_101, other=output_module_3)
        output_module_101 = self.module_107(output_module_101)
        output_module_101 = self.module_108(input=output_module_101, other=output_module_103)
        output_module_101 = self.module_109(dims=[0,2,1,3], input=output_module_101)
        output_module_101 = self.module_110(output_module_101)
        output_module_101 = self.module_111(input=output_module_101, shape=[1,output_module_96,768])
        output_module_101 = self.module_112(output_module_101)
        output_module_101 = self.module_113(input=output_module_101, other=output_module_90, alpha=1)
        output_module_114 = self.module_114(output_module_101)
        output_module_114 = self.module_115(output_module_114)
        output_module_114 = self.module_116(output_module_114)
        output_module_114 = self.module_117(output_module_114)
        output_module_114 = self.module_118(input=output_module_114, other=output_module_101, alpha=1)
        output_module_119 = self.module_119(output_module_114)
        output_module_120 = self.module_120(input=output_module_119, dim=1)
        output_module_121 = self.module_121(output_module_119)
        output_module_121 = self.module_122(input=output_module_121, shape=[1,output_module_120,3,12,64])
        output_module_121 = self.module_123(dims=[2,0,3,1,4], input=output_module_121)
        output_module_121 = self.module_124(output_module_121)
        output_module_125 = self.module_125(input=output_module_121, dim=0, index=0)
        output_module_126 = self.module_126(input=output_module_121, dim=0, index=1)
        output_module_127 = self.module_127(input=output_module_121, dim=0, index=2)
        output_module_126 = self.module_128(input=output_module_126, dim0=2, dim1=3)
        output_module_125 = self.module_129(input=output_module_125, other=output_module_126)
        output_module_125 = self.module_130(input=output_module_125, other=output_module_4)
        output_module_125 = self.module_131(output_module_125)
        output_module_125 = self.module_132(input=output_module_125, other=output_module_127)
        output_module_125 = self.module_133(dims=[0,2,1,3], input=output_module_125)
        output_module_125 = self.module_134(output_module_125)
        output_module_125 = self.module_135(input=output_module_125, shape=[1,output_module_120,768])
        output_module_125 = self.module_136(output_module_125)
        output_module_125 = self.module_137(input=output_module_125, other=output_module_114, alpha=1)
        output_module_138 = self.module_138(output_module_125)
        output_module_138 = self.module_139(output_module_138)
        output_module_138 = self.module_140(output_module_138)
        output_module_138 = self.module_141(output_module_138)
        output_module_138 = self.module_142(input=output_module_138, other=output_module_125, alpha=1)
        output_module_143 = self.module_143(output_module_138)
        output_module_144 = self.module_144(input=output_module_143, dim=1)
        output_module_145 = self.module_145(output_module_143)
        output_module_145 = self.module_146(input=output_module_145, shape=[1,output_module_144,3,12,64])
        output_module_145 = self.module_147(dims=[2,0,3,1,4], input=output_module_145)
        output_module_145 = self.module_148(output_module_145)
        output_module_149 = self.module_149(input=output_module_145, dim=0, index=0)
        output_module_150 = self.module_150(input=output_module_145, dim=0, index=1)
        output_module_151 = self.module_151(input=output_module_145, dim=0, index=2)
        output_module_150 = self.module_152(input=output_module_150, dim0=2, dim1=3)
        output_module_149 = self.module_153(input=output_module_149, other=output_module_150)
        output_module_149 = self.module_154(input=output_module_149, other=output_module_5)
        output_module_149 = self.module_155(output_module_149)
        output_module_149 = self.module_156(input=output_module_149, other=output_module_151)
        output_module_149 = self.module_157(dims=[0,2,1,3], input=output_module_149)
        output_module_149 = self.module_158(output_module_149)
        output_module_149 = self.module_159(input=output_module_149, shape=[1,output_module_144,768])
        output_module_149 = self.module_160(output_module_149)
        output_module_149 = self.module_161(input=output_module_149, other=output_module_138, alpha=1)
        output_module_162 = self.module_162(output_module_149)
        output_module_162 = self.module_163(output_module_162)
        output_module_162 = self.module_164(output_module_162)
        output_module_162 = self.module_165(output_module_162)
        output_module_162 = self.module_166(input=output_module_162, other=output_module_149, alpha=1)
        output_module_167 = self.module_167(output_module_162)
        output_module_168 = self.module_168(input=output_module_167, dim=1)
        output_module_169 = self.module_169(output_module_167)
        output_module_169 = self.module_170(input=output_module_169, shape=[1,output_module_168,3,12,64])
        output_module_169 = self.module_171(dims=[2,0,3,1,4], input=output_module_169)
        output_module_169 = self.module_172(output_module_169)
        output_module_173 = self.module_173(input=output_module_169, dim=0, index=0)
        output_module_174 = self.module_174(input=output_module_169, dim=0, index=1)
        output_module_175 = self.module_175(input=output_module_169, dim=0, index=2)
        output_module_174 = self.module_176(input=output_module_174, dim0=2, dim1=3)
        output_module_173 = self.module_177(input=output_module_173, other=output_module_174)
        output_module_173 = self.module_178(input=output_module_173, other=output_module_6)
        output_module_173 = self.module_179(output_module_173)
        output_module_173 = self.module_180(input=output_module_173, other=output_module_175)
        output_module_173 = self.module_181(dims=[0,2,1,3], input=output_module_173)
        output_module_173 = self.module_182(output_module_173)
        output_module_173 = self.module_183(input=output_module_173, shape=[1,output_module_168,768])
        output_module_173 = self.module_184(output_module_173)
        output_module_173 = self.module_185(input=output_module_173, other=output_module_162, alpha=1)
        output_module_186 = self.module_186(output_module_173)
        output_module_186 = self.module_187(output_module_186)
        output_module_186 = self.module_188(output_module_186)
        output_module_186 = self.module_189(output_module_186)
        output_module_186 = self.module_190(input=output_module_186, other=output_module_173, alpha=1)
        output_module_191 = self.module_191(output_module_186)
        output_module_192 = self.module_192(input=output_module_191, dim=1)
        output_module_193 = self.module_193(output_module_191)
        output_module_193 = self.module_194(input=output_module_193, shape=[1,output_module_192,3,12,64])
        output_module_193 = self.module_195(dims=[2,0,3,1,4], input=output_module_193)
        output_module_193 = self.module_196(output_module_193)
        output_module_197 = self.module_197(input=output_module_193, dim=0, index=0)
        output_module_198 = self.module_198(input=output_module_193, dim=0, index=1)
        output_module_199 = self.module_199(input=output_module_193, dim=0, index=2)
        output_module_198 = self.module_200(input=output_module_198, dim0=2, dim1=3)
        output_module_197 = self.module_201(input=output_module_197, other=output_module_198)
        output_module_197 = self.module_202(input=output_module_197, other=output_module_7)
        output_module_197 = self.module_203(output_module_197)
        output_module_197 = self.module_204(input=output_module_197, other=output_module_199)
        output_module_197 = self.module_205(dims=[0,2,1,3], input=output_module_197)
        output_module_197 = self.module_206(output_module_197)
        output_module_197 = self.module_207(input=output_module_197, shape=[1,output_module_192,768])
        output_module_197 = self.module_208(output_module_197)
        output_module_197 = self.module_209(input=output_module_197, other=output_module_186, alpha=1)
        output_module_210 = self.module_210(output_module_197)
        output_module_210 = self.module_211(output_module_210)
        output_module_210 = self.module_212(output_module_210)
        output_module_210 = self.module_213(output_module_210)
        output_module_210 = self.module_214(input=output_module_210, other=output_module_197, alpha=1)
        output_module_215 = self.module_215(output_module_210)
        output_module_216 = self.module_216(input=output_module_215, dim=1)
        output_module_217 = self.module_217(output_module_215)
        output_module_217 = self.module_218(input=output_module_217, shape=[1,output_module_216,3,12,64])
        output_module_217 = self.module_219(dims=[2,0,3,1,4], input=output_module_217)
        output_module_217 = self.module_220(output_module_217)
        output_module_221 = self.module_221(input=output_module_217, dim=0, index=0)
        output_module_222 = self.module_222(input=output_module_217, dim=0, index=1)
        output_module_223 = self.module_223(input=output_module_217, dim=0, index=2)
        output_module_222 = self.module_224(input=output_module_222, dim0=2, dim1=3)
        output_module_221 = self.module_225(input=output_module_221, other=output_module_222)
        output_module_221 = self.module_226(input=output_module_221, other=output_module_8)
        output_module_221 = self.module_227(output_module_221)
        output_module_221 = self.module_228(input=output_module_221, other=output_module_223)
        output_module_221 = self.module_229(dims=[0,2,1,3], input=output_module_221)
        output_module_221 = self.module_230(output_module_221)
        output_module_221 = self.module_231(input=output_module_221, shape=[1,output_module_216,768])
        output_module_221 = self.module_232(output_module_221)
        output_module_221 = self.module_233(input=output_module_221, other=output_module_210, alpha=1)
        output_module_234 = self.module_234(output_module_221)
        output_module_234 = self.module_235(output_module_234)
        output_module_234 = self.module_236(output_module_234)
        output_module_234 = self.module_237(output_module_234)
        output_module_234 = self.module_238(input=output_module_234, other=output_module_221, alpha=1)
        output_module_239 = self.module_239(output_module_234)
        output_module_240 = self.module_240(input=output_module_239, dim=1)
        output_module_241 = self.module_241(output_module_239)
        output_module_241 = self.module_242(input=output_module_241, shape=[1,output_module_240,3,12,64])
        output_module_241 = self.module_243(dims=[2,0,3,1,4], input=output_module_241)
        output_module_241 = self.module_244(output_module_241)
        output_module_245 = self.module_245(input=output_module_241, dim=0, index=0)
        output_module_246 = self.module_246(input=output_module_241, dim=0, index=1)
        output_module_247 = self.module_247(input=output_module_241, dim=0, index=2)
        output_module_246 = self.module_248(input=output_module_246, dim0=2, dim1=3)
        output_module_245 = self.module_249(input=output_module_245, other=output_module_246)
        output_module_245 = self.module_250(input=output_module_245, other=output_module_9)
        output_module_245 = self.module_251(output_module_245)
        output_module_245 = self.module_252(input=output_module_245, other=output_module_247)
        output_module_245 = self.module_253(dims=[0,2,1,3], input=output_module_245)
        output_module_245 = self.module_254(output_module_245)
        output_module_245 = self.module_255(input=output_module_245, shape=[1,output_module_240,768])
        output_module_245 = self.module_256(output_module_245)
        output_module_245 = self.module_257(input=output_module_245, other=output_module_234, alpha=1)
        output_module_258 = self.module_258(output_module_245)
        output_module_258 = self.module_259(output_module_258)
        output_module_258 = self.module_260(output_module_258)
        output_module_258 = self.module_261(output_module_258)
        output_module_258 = self.module_262(input=output_module_258, other=output_module_245, alpha=1)
        output_module_263 = self.module_263(output_module_258)
        output_module_264 = self.module_264(input=output_module_263, dim=1)
        output_module_265 = self.module_265(output_module_263)
        output_module_265 = self.module_266(input=output_module_265, shape=[1,output_module_264,3,12,64])
        output_module_265 = self.module_267(dims=[2,0,3,1,4], input=output_module_265)
        output_module_265 = self.module_268(output_module_265)
        output_module_269 = self.module_269(input=output_module_265, dim=0, index=0)
        output_module_270 = self.module_270(input=output_module_265, dim=0, index=1)
        output_module_271 = self.module_271(input=output_module_265, dim=0, index=2)
        output_module_270 = self.module_272(input=output_module_270, dim0=2, dim1=3)
        output_module_269 = self.module_273(input=output_module_269, other=output_module_270)
        output_module_269 = self.module_274(input=output_module_269, other=output_module_10)
        output_module_269 = self.module_275(output_module_269)
        output_module_269 = self.module_276(input=output_module_269, other=output_module_271)
        output_module_269 = self.module_277(dims=[0,2,1,3], input=output_module_269)
        output_module_269 = self.module_278(output_module_269)
        output_module_269 = self.module_279(input=output_module_269, shape=[1,output_module_264,768])
        output_module_269 = self.module_280(output_module_269)
        output_module_269 = self.module_281(input=output_module_269, other=output_module_258, alpha=1)
        output_module_282 = self.module_282(output_module_269)
        output_module_282 = self.module_283(output_module_282)
        output_module_282 = self.module_284(output_module_282)
        output_module_282 = self.module_285(output_module_282)
        output_module_282 = self.module_286(input=output_module_282, other=output_module_269, alpha=1)
        output_module_287 = self.module_287(output_module_282)
        output_module_288 = self.module_288(input=output_module_287, dim=1)
        output_module_289 = self.module_289(output_module_287)
        output_module_289 = self.module_290(input=output_module_289, shape=[1,output_module_288,3,12,64])
        output_module_289 = self.module_291(dims=[2,0,3,1,4], input=output_module_289)
        output_module_289 = self.module_292(output_module_289)
        output_module_293 = self.module_293(input=output_module_289, dim=0, index=0)
        output_module_294 = self.module_294(input=output_module_289, dim=0, index=1)
        output_module_295 = self.module_295(input=output_module_289, dim=0, index=2)
        output_module_294 = self.module_296(input=output_module_294, dim0=2, dim1=3)
        output_module_293 = self.module_297(input=output_module_293, other=output_module_294)
        output_module_293 = self.module_298(input=output_module_293, other=output_module_11)
        output_module_293 = self.module_299(output_module_293)
        output_module_293 = self.module_300(input=output_module_293, other=output_module_295)
        output_module_293 = self.module_301(dims=[0,2,1,3], input=output_module_293)
        output_module_293 = self.module_302(output_module_293)
        output_module_293 = self.module_303(input=output_module_293, shape=[1,output_module_288,768])
        output_module_293 = self.module_304(output_module_293)
        output_module_293 = self.module_305(input=output_module_293, other=output_module_282, alpha=1)
        output_module_306 = self.module_306(output_module_293)
        output_module_306 = self.module_307(output_module_306)
        output_module_306 = self.module_308(output_module_306)
        output_module_306 = self.module_309(output_module_306)
        output_module_306 = self.module_310(input=output_module_306, other=output_module_293, alpha=1)
        output_module_306 = self.module_311(output_module_306)
        output_module_312 = self.module_312(input=output_module_306, dim=[0], start=[0], end=[9223372036854775807], step=[1])
        output_module_312 = self.module_313(input=output_module_312, dim=1, index=0)
        output_module_312 = self.module_314(input=output_module_312, dim=[1], start=[0], end=[9223372036854775807], step=[1])
        output_module_312 = self.module_315(output_module_312)
        return (output_module_306,output_module_312)
