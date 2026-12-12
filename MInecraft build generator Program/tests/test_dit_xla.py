import copy
import torch
from app.dit_xla import backward_xla_loss
from model import VoxelTransformer

def test_fixed_shape_xla_loss_matches_existing_loss_and_gradients():
    torch.manual_seed(8)
    model=VoxelTransformer(8,9,grid_size=(2,2,2),d_model=8,nhead=2,num_layers=2,dim_feedforward=16,dropout=0,window_size=2,tread_ratio=0,ssa_topk=2,voxel_mask_ratio=0,diffusion_steps=4,text_input_dim=6)
    reference=copy.deepcopy(model)
    target=torch.randint(0,9,(2,8)); weight=torch.rand(2,8)+.1; hidden=torch.randn(2,3,6); mask=torch.ones(2,3,dtype=torch.bool); corruption=torch.rand(2,8)<.5; time=torch.tensor([.5,.75])
    a=model.backward_weighted_loss(target,weight,chunk_voxels=3,grad_scale=.5,prompt_embeddings=hidden,prompt_attention_mask=mask,diffusion_mask=corruption,diffusion_time=time)
    b=backward_xla_loss(reference,target,weight,chunk_voxels=3,grad_scale=.5,prompt_embeddings=hidden,prompt_attention_mask=mask,diffusion_mask=corruption,diffusion_time=time)
    torch.testing.assert_close(torch.tensor(a),b,rtol=1e-5,atol=1e-6)
    for (name,x),(_,y) in zip(model.named_parameters(),reference.named_parameters()):
        assert (x.grad is None)==(y.grad is None),name
        if x.grad is not None:torch.testing.assert_close(x.grad,y.grad,rtol=1e-4,atol=1e-6,msg=name)


def test_xla_loss_matches_with_air_subsampling():
    torch.manual_seed(7)
    model=VoxelTransformer(8,9,grid_size=(2,2,2),d_model=8,nhead=2,num_layers=1,dim_feedforward=16,dropout=0,window_size=0,tread_ratio=0,ssa_topk=0,voxel_mask_ratio=.65,diffusion_steps=4,text_input_dim=6)
    reference=copy.deepcopy(model)
    target=torch.tensor([[0,1,0,2,0,3,0,4],[0,2,0,5,0,6,0,7]]); weight=torch.rand(2,8)+.1; hidden=torch.randn(2,3,6); mask=torch.ones(2,3,dtype=torch.bool); corruption=torch.ones(2,8,dtype=torch.bool); time=torch.tensor([1.,1.])
    torch.manual_seed(11)
    a=model.backward_weighted_loss(target,weight,chunk_voxels=3,prompt_embeddings=hidden,prompt_attention_mask=mask,diffusion_mask=corruption,diffusion_time=time)
    torch.manual_seed(11)
    b=backward_xla_loss(reference,target,weight,chunk_voxels=3,prompt_embeddings=hidden,prompt_attention_mask=mask,diffusion_mask=corruption,diffusion_time=time)
    torch.testing.assert_close(torch.tensor(a),b,rtol=1e-5,atol=1e-6)
    for (name,x),(_,y) in zip(model.named_parameters(),reference.named_parameters()):
        assert (x.grad is None)==(y.grad is None),name
        if x.grad is not None:torch.testing.assert_close(x.grad,y.grad,rtol=1e-4,atol=1e-6,msg=name)
