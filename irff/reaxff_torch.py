import itertools
import json as js
import numpy as np
from ase import Atoms
from ase.io import read,write
from ase.calculators.calculator import Calculator, all_changes
from .qeq import qeq
from .RadiusCutOff import setRcut
from .reaxfflib import read_ffield,write_lib
from .intCheck import Intelligent_Check
from .reax_force_data import reax_force_data,Dataset
from .neighbors import get_neighbors,get_pangle,get_ptorsion,get_phb
from .set_matrix_tensor import set_matrix
from .intCheck import check_tors as check_torsion
#from torch.autograd import Variable
import torch
from torch import nn

try:
   from .neighbor import get_neighbors,get_pangle,get_ptorsion,get_phb
except ImportError:
   from .neighbors import get_neighbors,get_pangle,get_ptorsion,get_phb

# Number of periodic cell shifts evaluated at once in get_vdw_energy.
# 27 reproduces the original all-at-once [27,batch,n,n,3] computation;
# smaller groups keep the same math but bound the peak GPU memory, since every
# intermediate would otherwise be retained by autograd for the force backward.
SHIFT_CHUNK = 9

# Sparse long-range prototype: evaluate VDW/Coulomb only on the (frame,i,j,
# shift) triplets that can be inside the cutoff, instead of all 27*n*n pairs.
# Set False to fall back to the dense chunked path (SHIFT_CHUNK above).
SPARSE_VDW = True
# Same idea for hydrogen bonds: rtaper(rik, hbshort, hblong) is exactly zero
# for rik > hblong, so only those triplets need to be evaluated.
SPARSE_HB = True
# Slack (Angstrom) added to vdwcut when building the triplet table. Only needs
# to cover float64 round-off between the numpy table build and the torch
# forward; the exact r<=vdwcut mask is still applied at runtime.
VDW_TABLE_MARGIN = 0.05

def rtaper(r,rmin=0.001,rmax=0.002):
    ''' taper function for bond-order '''
    # 0-dim scalars keep r's dtype/device without allocating full-size constant tensors
    one, zero = r.new_ones(()), r.new_zeros(())
    r3    = torch.where(r<rmin,one,zero) # r > rmax then 1 else 0

    ok    = torch.logical_and(r<=rmax,r>rmin)     # rmin < r < rmax  = r else 0
    r2    = torch.where(ok,r,zero)
    r20   = torch.where(ok,one,zero)

    rterm = 1.0/(rmax-rmin)**3.0
    rm    = rmax*r20
    rd    = rm - r2
    trm1  = rm + 2.0*r2 - 3.0*rmin*r20
    r22   = rterm*rd*rd*trm1
    return r22+r3

def taper(r,rmin=0.001,rmax=0.002):
    ''' taper function for bond-order '''
    one, zero = r.new_ones(()), r.new_zeros(())
    r3    = torch.where(r>rmax,one,zero) # r > rmax then 1 else 0

    ok    = torch.logical_and(r<=rmax,r>rmin)      # rmin < r < rmax  = r else 0
    r2    = torch.where(ok,r,zero)
    r20   = torch.where(ok,one,zero)

    rterm = 1.0/(rmin-rmax)**3.0
    rm    = rmin*r20
    rd    = rm - r2
    trm1  = rm + 2.0*r2 - 3.0*rmax*r20
    r22   = rterm*rd*rd*trm1
    return r22+r3
    
def fvr(x):
    xi  = x.unsqueeze(1)
    xj  = x.unsqueeze(2) 
    vr  = xj - xi
    # vr = torch.cdist(x, x, p=2)
    return vr

def fr(vr):
    R   = torch.sqrt(torch.sum(vr*vr,2))
    return R

def DIV(y,x):
    xok = (x!=0.0)
    safe_x = torch.where(xok,x,x.new_ones(()))
    return torch.where(xok, y/safe_x, x.new_zeros(()))

def DIV_IF(y,x):
    xok = (x!=0.0)
    # both branches of the original torch.where were identical: y/safe_x
    safe_x = torch.where(xok,x,x.new_full((),0.00000001))
    return y/safe_x

def relu(x):
    return torch.where(x>0.0,x,x.new_zeros(()))

def fmessage(pre,bd,x,m,layer=5):
    ''' Dimention: (nbatch,3) input = 3
                Wi:  (3,9) 
                Wh:  (9,9)
                Wo:  (9,3)  output = 3
    '''
    X   = torch.unsqueeze(torch.stack(x,dim=2),dim=2)
    # OPT: device check removed — caller ensures self.m on correct device
    a = torch.sigmoid(torch.matmul(X,m[pre+'wi_'+bd])+m[pre+'bi_'+bd])   # input layer
    for l in range(layer):                                                # hidden layer
        a = torch.sigmoid(torch.matmul(a,m[pre+'w_'+bd][l])+m[pre+'b_'+bd][l])
    out = torch.sigmoid(torch.matmul(a,m[pre+'wo_'+bd]) + m[pre+'bo_'+bd])  # output layer
    return  out.squeeze(dim=2)

def fnn(pre,bd,x,m,layer=5):
    ''' Dimention: (nbatch,3) input = 3
                Wi:  (3,8) 
                Wh:  (8,8)
                Wo:  (8,1)  output = 3
    '''
    X   = torch.unsqueeze(torch.stack(x,dim=2),dim=2)
    # OPT: device check removed — caller ensures self.m on correct device
    a = torch.sigmoid(torch.matmul(X,m[pre+'wi_'+bd])+m[pre+'bi_'+bd])   # input layer
    for l in range(layer):                                                # hidden layer
        a = torch.sigmoid(torch.matmul(a,m[pre+'w_'+bd][l])+m[pre+'b_'+bd][l])
    out = torch.sigmoid(torch.matmul(a,m[pre+'wo_'+bd]) + m[pre+'bo_'+bd])  # output layer
    return  out.squeeze(dim=[2,3])

class ReaxFF_nn(nn.Module):
  ''' Force Learning '''
  name = "ReaxFF_nn"
  implemented_properties = ["energy", "forces"]
  def __init__(self,dataset={},data={},
               # batch={'others':500},
               sample='uniform',
               libfile='ffield.json',
               vdwcut=10.0,
               messages=1,
               hbshort=6.75,hblong=7.5,
               EnergyFunction=1,MessageFunction=3,
               mf_layer=None,be_layer=None,
               be_universal=None,mf_universal=None,
               cons=['val','vale','valang','vale','valboc','lp3','gamma',
                     'cutoff','hbtol'],# 'acut''val',
               opt=None,
               opt_term={'etcon':0,'efcon':0,'etor':1,
                         'elone':0,'eover':0,'eunder':0,'epen':0},
               clip={},
               bdopt=None,mfopt=None,beopt=None,
               weight_force={'others':1.0},weight_energy={'others':1.0},
               bo_clip={},                 # e.g. bo_clip={'C-C':(1.3,8.5,8.5,0.0,0.0)}
               lambda_bd=1000.0,
               lambda_pi=0.0,
               lambda_reg=0.01,
               lambda_ang=0.0,
               fixrcbo=False,
               eaopt=[],
               nomb=False,              # this option is used when deal with metal system
               screen=False,
               tors=[],
               device={'all':'cpu'}):
      super(ReaxFF_nn, self).__init__()
      self.dataset      = dataset 
      self.data         = data
      # self.batch_size   = batch
      # if 'others' not in self.batch_size:
      #    self.batch_size['others'] = 200
      self.sample       = sample        # uniform or random
      self.opt          = opt
      self.opt_term     = opt_term
      self.bdopt        = bdopt
      self.mfopt        = mfopt
      self.beopt        = beopt
      self.eaopt        = eaopt
      self.cons         = ['val','vale','valang','vale','valboc','lp3','gamma',
                           'cutoff','hbtol']
      self.cons.extend(cons)
      self.clip         = clip
      self.fixrcbo      = fixrcbo
      self.weight_force = weight_force
      self.weight_energy= weight_energy
      self.mf_layer     = mf_layer
      self.be_layer     = be_layer
      self.mf_universal = mf_universal
      self.be_universal = be_universal
      self.lambda_bd    = lambda_bd
      self.lambda_reg   = lambda_reg
      self.lambda_pi    = lambda_pi
      self.lambda_ang   = lambda_ang
      self.hbshort      = hbshort
      self.hblong       = hblong
      self.vdwcut       = vdwcut
      self.screen       = screen
      self.EnergyFunction = EnergyFunction
      self.MessageFunction= MessageFunction
      self.bo_clip      = bo_clip
      self.m_,self.rcut,self.rcuta,self.re  = self.read_ffield(libfile)

      if self.m_ is not None:
         self.nn        = True          # whether use neural network
      
      self._device      = device
      if 'others' not in self._device:
         self._device['others'] = 'cpu'
      if 'diff' not in self._device:
         if 'others' in self._device:
            self._device['diff'] = self._device['others']
      
      self.devices = set()
      for dev in self._device:
          self.devices.add(torch.device(self._device[dev]))
      self.device       = {'others':torch.device(self._device['others']),
                           'diff':torch.device(self._device['diff'])}
      self.tors         = tors

      self.pp           = nn.ParameterDict()   # training parameter
      self.set_p() 
      self.stack_tensor()

      self.results        = {}
      self.nomb           = nomb # without angle, torsion and hbond manybody term
      self.messages       = messages 
      # self.safety_value   = torch.tensor(0.00000001,device=self.device['diff'])
      # for dev in self.devices:
      #     self.safety_value.to(dev)
      self.set_memory()
      # self.params = nn.Parameter(torch.rand(3, 3), requires_grad=True)
      # self.Qe= qeq(p=self.p,atoms=self.atoms)

  def get_total_energy(self,st):
      ''' compute the total energy of moecule '''
      if self.zpe[st].device != self.device[st]:
         self.zpe[st] = self.zpe[st].to(self.device[st])

      self.E[st] = (self.ebond[st] + 
                    self.eover[st] + self.eunder[st]+ self.elone[st] +
                    self.eang[st]  + self.epen[st]  + self.etcon[st] +
                    self.etor[st]  + self.efcon[st] +
                    self.ecoul[st] + self.evdw[st]  + 
                    self.ehb[st]   +
                    self.eself[st] + self.zpe[st]     )
      
  def _ensure_param_device(self, device):
      ''' Move the NN parameters to `device` when the target device changes.

      nn.Module.to() updates Parameters in place (so the optimizer keeps valid
      references) and also reaches the nn.ParameterList entries used for the
      hidden layers -- an isinstance(..., list) check misses those, because
      ParameterList is not a list subclass.
      '''
      if not hasattr(self,'m'):
         return
      if self._m_device != device:
         self.m.to(device)
         self._m_device = device

  def forward(self,st):
      # for st in self.strcs:
      self._ensure_param_device(self.device[st])
      self.get_bond_energy(st)      # get bond energy for every structure
      self.get_atomic_energy(st)
      self.get_threebody_energy(st)
      self.get_fourbody_energy(st)
      self.get_vdw_energy(st)
      self.get_hb_energy(st)
      self.get_total_energy(st)
      if self.weight_force[st]!=0:
         self.get_forces(st)
      return self.E,self.force

  def get_loss(self,st):
      ''' compute loss '''
      mse = nn.functional.mse_loss
      weight_e = self.weight_energy['others'] if st not in self.weight_energy else self.weight_energy[st]
      self.loss_e = mse(self.E[st], self.dft_energy[st], reduction='sum')*weight_e
      self.loss_f = torch.tensor(0.0,device=self.device['diff'])
      if self.dft_forces[st] is not None:
         weight_f = self.weight_force['others'] if st not in self.weight_force else self.weight_force[st]
         self.loss_f = mse(self.force[st], self.dft_forces[st], reduction='sum')*weight_f

      # get_penalty(st) holds the structure-dependent terms. The remaining
      # penalty (BO cutoff + NN weight L2) depends only on the parameters, so
      # it is evaluated once per epoch and added to the first batch only.
      # Previously it was recomputed for every structure, which made the
      # effective lambda_bd/lambda_reg strength grow linearly with the number
      # of batches; evaluating it once keeps the strength independent of the
      # dataset size. clamp() marks the epoch boundary; train.py iterates
      # self.strcs in order.
      data_pen = self.get_penalty(st)
      if st == self.strcs[0] or not self._param_penalty_applied:
         param = self.get_penalty_parameter()
         self._param_penalty_value = param.detach()   # no sync: train.py syncs on loss_penalty.item()
         self._param_penalty_applied = True
         self.loss_penalty = data_pen + param
         return self.loss_e + self.loss_f + data_pen + param
      self.loss_penalty = data_pen.detach() + self._param_penalty_value
      return self.loss_e + self.loss_f + data_pen

  def get_forces(self,st):
      ''' compute forces with autograd method '''
      # torch.autograd.set_detect_anomaly(True)
      # E = self.E[st]. # torch.sum(self.E[st])
      grad = torch.autograd.grad(outputs=self.E[st].sum(),
                                 inputs=self.x[st],
                                 create_graph=True,
                                 only_inputs=True)
      self.force[st] = -grad[0]
      # E.backward(retain_graph=True,create_graph=True)
      # self.force[st] = -self.x[st].grad
      # print(self.force[st])
      # print(self.force[st].shape)

  def get_bond_energy(self,st):
      # Convert to fractional coordinates first (a small [batch,natom,3]
      # matmul), then take pair differences. Equivalent to fvr(x)@rcell, but
      # avoids one full [batch,natom,natom,3] batched matmul and its temporary.
      xf          = torch.matmul(self.x[st],self.rcell[st][:,0])
      vrf         = fvr(xf)
      vrf         = torch.where(vrf-0.5>0,vrf-1.0,vrf)
      vrf         = torch.where(vrf+0.5<0,vrf+1.0,vrf)
      self.vr[st] = torch.matmul(vrf,self.cell[st])
      self.r[st]  = torch.sqrt(torch.sum(self.vr[st]*self.vr[st],dim=3) + 0.00000001)
      
      self.get_bondorder_uc(st)
      self.message_passing(st)
      self.get_final_state(st)
      
      self.ebd[st] = torch.zeros_like(self.bosi[st],device=self.device[st])
      self.esi[st] = {}
      bosi = self.bosi[st][:,self.bdid[st][:,0],self.bdid[st][:,1]]
      bopi = self.bopi[st][:,self.bdid[st][:,0],self.bdid[st][:,1]]
      bopp = self.bopp[st][:,self.bdid[st][:,0],self.bdid[st][:,1]]

      for bd in self.bonds:
          nbd_ = self.nbd[st][bd]
          if nbd_==0:
             continue
          b_  = self.b[st][bd]
          bi   = self.bdid[st][b_[0]:b_[1],0]
          bj   = self.bdid[st][b_[0]:b_[1],1]

          bosi_ = bosi[:,b_[0]:b_[1]]
          bopi_ = bopi[:,b_[0]:b_[1]]
          bopp_ = bopp[:,b_[0]:b_[1]]
          if self.EnergyFunction==0:
             FBO  = torch.where(torch.greater(bosi_,0.0),1.0,0.0)
             FBOR = 1.0 - FBO
             powb = torch.pow(bosi_+FBOR,self.p['be2_'+bd])
             expb = torch.exp(torch.mul(self.p['be1_'+bd],1.0-powb))

             sieng = self.p['Desi_'+bd]*bosi_*expb*FBO 
             pieng = torch.mul(self.p['Depi_'+bd],bopi_)
             ppeng = torch.mul(self.p['Depp_'+bd],bopp_) 
             self.esi[st][bd]  =  sieng + pieng + ppeng
             self.ebd[st][:,bi,bj] = -self.esi[st][bd]
          else:
            self.esi[st][bd] = fnn('fe',bd,[bosi_,bopi_,bopp_],self.m,layer=self.be_layer[1])
            self.ebd[st][:,bi,bj] = -self.p['Desi_'+bd]*self.esi[st][bd]
          # Ebd.append(self.ebd[mol][bd])
      # self.ebd[st][:,self.bdid[st][:,0],self.bdid[st][:,1]] = torch.cat(ebd,dim=1)
      self.ebond[st]= torch.sum(self.ebd[st],dim=[1,2],keepdim=False)
      # self.ebond[st]= torch.squeeze(self.ebond[st],2)
      # OPT: truncate message passing history + release initial bop tensors
      if len(self.H[st]) > 1:
          self.H[st]    = [self.H[st][-1]]
          self.Hsi[st]  = [self.Hsi[st][-1]]
          self.Hpi[st]  = [self.Hpi[st][-1]]
          self.Hpp[st]  = [self.Hpp[st][-1]]
          self.D[st]    = [self.D[st][-1]]
      # Release initial bop matrices (copied to Hsi[0] etc.; no longer needed)
      if self.bop_si[st] is not None:
          self.bop_si[st] = None
          self.bop_pi[st] = None
          self.bop_pp[st] = None
  
  def get_bondorder_uc(self,st):
      bop_si,bop_pi,bop_pp = [],[],[]
      # print(self.r[st])
      r = self.r[st][:,self.bdid[st][:,0],self.bdid[st][:,1]]
      self.bop_si[st] = torch.zeros_like(self.r[st],device=self.device[st])
      self.bop_pi[st] = torch.zeros_like(self.r[st],device=self.device[st])
      self.bop_pp[st] = torch.zeros_like(self.r[st],device=self.device[st])
      self.rbd[st]    = {}
      for bd in self.bonds:
          nbd_ = self.nbd[st][bd]
          b_   = self.b[st][bd]
          if nbd_==0:
             continue
              
          rr   = self.log_/self.p['bo1_'+bd] 
          self.rc_bo[bd]=self.p['rosi_'+bd]*torch.pow(rr,1.0/self.p['bo2_'+bd])
              
          self.rbd[st][bd] = r[:,b_[0]:b_[1]]
          self.frc[bd] = torch.where(torch.logical_or(torch.greater(self.rbd[st][bd],self.rc_bo[bd]),
                                                torch.less_equal(self.rbd[st][bd],0.001)), 0.0,1.0)

          bodiv1 = torch.div(self.rbd[st][bd],self.p['rosi_'+bd])
          bopow1 = torch.pow(bodiv1,self.p['bo2_'+bd])
          eterm1 = (1.0+self.botol)*torch.exp(torch.mul(self.p['bo1_'+bd],bopow1))*self.frc[bd] 

          bodiv2 = torch.div(self.rbd[st][bd],self.p['ropi_'+bd])
          bopow2 = torch.pow(bodiv2,self.p['bo4_'+bd])
          eterm2 = torch.exp(torch.mul(self.p['bo3_'+bd],bopow2))*self.frc[bd]

          bodiv3 = torch.div(self.rbd[st][bd],self.p['ropp_'+bd])
          bopow3 = torch.pow(bodiv3,self.p['bo6_'+bd])
          eterm3 = torch.exp(torch.mul(self.p['bo5_'+bd],bopow3))*self.frc[bd]

          bop_si.append(taper(eterm1,rmin=self.botol,rmax=2.0*self.botol)*(eterm1-self.botol)) # consist with GULP
          bop_pi.append(taper(eterm2,rmin=self.botol,rmax=2.0*self.botol)*eterm2)
          bop_pp.append(taper(eterm3,rmin=self.botol,rmax=2.0*self.botol)*eterm3)
      
      bosi_ = torch.cat(bop_si,dim=1)
      bopi_ = torch.cat(bop_pi,dim=1)
      bopp_ = torch.cat(bop_pp,dim=1)

      self.bop_si[st][:,self.bdid[st][:,0],self.bdid[st][:,1]] = self.bop_si[st][:,self.bdid[st][:,1],self.bdid[st][:,0]] = bosi_
      self.bop_pi[st][:,self.bdid[st][:,0],self.bdid[st][:,1]] = self.bop_pi[st][:,self.bdid[st][:,1],self.bdid[st][:,0]] = bopi_
      self.bop_pp[st][:,self.bdid[st][:,0],self.bdid[st][:,1]] = self.bop_pp[st][:,self.bdid[st][:,1],self.bdid[st][:,0]] = bopp_
      self.bop[st]    = self.bop_si[st] + self.bop_pi[st] + self.bop_pp[st]
      # print(self.bop[st].size)
      self.Deltap[st] = torch.sum(self.bop[st],2)
      # OPT: removed dead D_si/D_pi/D_pp (never read, saves 3x[batch,natom])

  def get_bondorder(self,st,Dbi,H,Dbj,Hsi,Hpi,Hpp):
      ''' compute bond-order according the message function'''
      flabel  = 'fm'
      bosi = torch.zeros_like(self.r[st],device=self.device[st])
      bopi = torch.zeros_like(self.r[st],device=self.device[st])
      bopp = torch.zeros_like(self.r[st],device=self.device[st])

      for bd in self.bonds:
          nbd_ = self.nbd[st][bd]
          if nbd_==0:
             continue
          b_   = self.b[st][bd]

          bi   = self.bdid[st][b_[0]:b_[1],0]
          bj   = self.bdid[st][b_[0]:b_[1],1]

          h    = H[:,b_[0]:b_[1]]
          hsi  = Hsi[:,b_[0]:b_[1]]
          hpi  = Hpi[:,b_[0]:b_[1]]
          hpp  = Hpp[:,b_[0]:b_[1]]
          b    = bd.split('-')

          self.Dbi[st][bd]  = Dbi[:,b_[0]:b_[1]] 
          self.Dbj[st][bd]  = Dbj[:,b_[0]:b_[1]]

          Fi   = fmessage(flabel,b[0],[self.Dbi[st][bd],h,self.Dbj[st][bd]],self.m,layer=self.mf_layer[1])
          Fj   = fmessage(flabel,b[1],[self.Dbj[st][bd],h,self.Dbi[st][bd]],self.m,layer=self.mf_layer[1])
          F    = Fi*Fj

          Fsi,Fpi,Fpp = torch.unbind(F,axis=2)


          bosi[:,bi,bj] = bosi[:,bj,bi] = hsi*Fsi
          bopi[:,bi,bj] = bopi[:,bj,bi] = hpi*Fpi
          bopp[:,bi,bj] = bopp[:,bj,bi] = hpp*Fpp

      bo   = bosi+bopi+bopp
      return bo,bosi,bopi,bopp
  
  def message_passing(self,st):
      self.H[st]    = [self.bop[st]]                     #
      self.Hsi[st]  = [self.bop_si[st]]                  #
      self.Hpi[st]  = [self.bop_pi[st]]                  #
      self.Hpp[st]  = [self.bop_pp[st]]                  #
      self.D[st]    = [self.Deltap[st]]    
      
      for t in range(1,self.messages+1):
          Di   = torch.unsqueeze(self.D[st][t-1],2)*self.eye[st]
          Dj   = torch.unsqueeze(self.D[st][t-1],1)*self.eye[st]

          Dbi  = Di  - self.H[st][t-1] 
          Dbj  = Dj  - self.H[st][t-1]

          Dbi_ = Dbi[:,self.bdid[st][:,0],self.bdid[st][:,1]]
          Dbj_ = Dbj[:,self.bdid[st][:,0],self.bdid[st][:,1]]
          H    = self.H[st][t-1][:,self.bdid[st][:,0],self.bdid[st][:,1]]
          Hsi  = self.Hsi[st][t-1][:,self.bdid[st][:,0],self.bdid[st][:,1]]
          Hpi  = self.Hpi[st][t-1][:,self.bdid[st][:,0],self.bdid[st][:,1]]
          Hpp  = self.Hpp[st][t-1][:,self.bdid[st][:,0],self.bdid[st][:,1]]

          bo,bosi,bopi,bopp = self.get_bondorder(st,Dbi_,H,Dbj_,Hsi,Hpi,Hpp)
          
          self.H[st].append(bo)                     # get the hidden state H[t]
          self.Hsi[st].append(bosi)
          self.Hpi[st].append(bopi)
          self.Hpp[st].append(bopp)

          Delta = torch.sum(bo,2)
          self.D[st].append(Delta)                  # degree matrix

  def get_final_state(self,st):     
      self.Delta[st]  = self.D[st][-1]
      self.bo0[st]    = self.H[st][-1]              # fetch the final state 
      self.bosi[st]   = self.Hsi[st][-1]
      self.bopi[st]   = self.Hpi[st][-1]
      self.bopp[st]   = self.Hpp[st][-1]

      self.bo[st]     = torch.relu(self.bo0[st] - self.p['acut'])

      bso             = []
      bo0             = self.bo0[st][:,self.bdid[st][:,0],self.bdid[st][:,1]]

      for bd in self.bonds:
          if self.nbd[st][bd]==0:
             continue
          b_   = self.b[st][bd]
          bo0_ = bo0[:,b_[0]:b_[1]]
          bso.append(self.p['ovun1_'+bd]*self.p['Desi_'+bd]*bo0_)
      
      bso_   = torch.zeros_like(self.bo0[st],device=self.device[st])
      bso_[:,self.bdid[st][:,0],self.bdid[st][:,1]]  = torch.cat(bso,1)
      bso_[:,self.bdid[st][:,1],self.bdid[st][:,0]]  = torch.cat(bso,1)

      self.SO[st]      = torch.sum(bso_,2)
      self.Delta_pi[st]= self.bopi[st]+self.bopp[st]
      self.delta_pi[st]= torch.sum(self.Delta_pi[st],2) 

      self.fbot[st]   = taper(self.bo0[st],rmin=self.p['acut'],rmax=2.0*self.p['acut']) 
      self.fhb[st]    = taper(self.bo0[st],rmin=self.hbtol,rmax=2.0*self.hbtol) 
  
  def get_atomic_energy(self,st):
      ''' compute atomic energy of structure (st): elone, eover,eunder'''
      # st_ = st.split('-')[0]
      self.Elone[st]     = torch.zeros_like(self.Delta[st],device=self.device[st])
      self.Eover[st]     = torch.zeros_like(self.Delta[st],device=self.device[st])
      self.Eunder[st]    = torch.zeros_like(self.Delta[st],device=self.device[st])
      self.Nlp[st]       = torch.zeros_like(self.Delta[st],device=self.device[st])
      self.Delta_ang[st] = torch.zeros_like(self.Delta[st],device=self.device[st])
      Dlp                = torch.zeros_like(self.Delta[st],device=self.device[st])

      delta       = {}
      delta_pi    = {}
      delta_lp    = {}
      so          = {}

      for sp in self.spec:
          delta[sp]    = self.Delta[st][:,self.s[st][sp]]
          delta_pi[sp] = self.Delta_pi[st][:,self.s[st][sp]]
          so[sp]       = self.SO[st][:,self.s[st][sp]]
          
          delta_lp[sp],nlp,dlp,Elone        = self.get_elone(sp,delta[sp]) 
          self.Nlp[st][:,self.s[st][sp]]    = nlp
          self.Elone[st][:,self.s[st][sp]]  = Elone
          Dlp[:,self.s[st][sp]]             = dlp

      for sp in self.spec:
          # print(delta_pi.shape,dlp.shape)
          dpi                 = torch.sum(delta_pi[sp]*torch.unsqueeze(Dlp,1), 2)
          # print(dpi)
          delta_lpcorr,Eover  = self.get_eover(sp,delta[sp],delta_lp[sp],dpi,so[sp]) 
          Eunder              = self.get_eunder(sp,delta_lpcorr,dpi) 
          delta_ang           = delta[sp] - self.p['valang_'+sp]
          
          self.Delta_ang[st][:,self.s[st][sp]]  = delta_ang
          self.Eover[st][:,self.s[st][sp]]      = Eover
          self.Eunder[st][:,self.s[st][sp]]     = Eunder

      self.elone[st]  = torch.sum(self.Elone[st],1)
      self.eover[st]  = torch.sum(self.Eover[st],1)
      self.eunder[st] = torch.sum(self.Eunder[st],1)

      self.eatomic[st] = torch.tensor(0.0,device=self.device[st])
      for sp in self.spec:
          if self.ns[st][sp]>0:
             self.eatomic[st] -= self.p['atomic_'+sp]*self.ns[st][sp]
      self.zpe[st]    = self.eatomic[st] + self.estruc[st]
  
  def get_eover(self,sp,delta,delta_lp,dpi,so):
      delta_val    = delta - self.p['val_'+sp]
      delta_lpcorr = delta_val - torch.divide(delta_lp,
                     1.0+self.p['ovun3']*torch.exp(self.p['ovun4']*dpi))
      otrm1              = DIV_IF(1.0,delta_lpcorr + self.p['val_'+sp])
      otrm2              = torch.sigmoid(-self.p['ovun2_'+sp]*delta_lpcorr)
      Eover              = so*otrm1*delta_lpcorr*otrm2
      return delta_lpcorr,Eover 
  
  def get_eunder(self,sp,delta_lpcorr,dpi):
      expeu1            = torch.exp(self.p['ovun6']*delta_lpcorr)
      eu1               = torch.sigmoid(self.p['ovun2_'+sp]*delta_lpcorr)
      expeu3            = torch.exp(self.p['ovun8']*dpi)
      eu2               = torch.divide(1.0,1.0+self.p['ovun7']*expeu3)
      Eunder            = -self.p['ovun5_'+sp]*(1.0-expeu1)*eu1*eu2                          # must positive
      return Eunder 
  
  def get_elone(self,sp,delta):
      Nlp            = 0.5*(self.p['vale_'+sp] - self.p['val_'+sp])
      delta_e        = 0.5*(delta - self.p['vale_'+sp])
      De             = -torch.relu(-torch.ceil(delta_e)) 
      nlp            = -De + torch.exp(-self.p['lp1']*4.0*torch.square(1.0+delta_e-De))

      delta_lp       = Nlp - nlp           
      # Delta_lp     = torch.relu(Delta_lp+1) -1
      dlp            = delta -self.p['val_'+sp] - delta_lp

      explp          = 1.0+torch.exp(-75.0*delta_lp) # -self.p['lp3']
      Elone          = self.p['lp2_'+sp]*delta_lp/explp
      return delta_lp,nlp,dlp,Elone
  
  def get_threebody_energy(self,st):
      ''' compute three-body term interaction '''
      PBOpow        = -torch.pow(self.bo[st]+0.00000001,8)        # original: self.BO0 
      PBOexp        =  torch.exp(PBOpow)
      self.Pbo[st]  =  torch.prod(PBOexp,2)     # BO Product

      if self.nang[st]==0:
         self.eang[st] = torch.zeros(self.batch[st],device=self.device[st]) 
         self.epen[st] = torch.zeros(self.batch[st],device=self.device[st]) 
         self.etcon[st]= torch.zeros(self.batch[st],device=self.device[st]) 
      else:
         Eang  = []
         Epen  = []
         Etcon = []
         for ang in self.angs:
             sp  = ang.split('-')[1]
             # print(ang,self.na[st].get(ang,0))
             if self.na[st].get(ang,0)>0:
                ai        = np.ravel(self.ang_i[st][self.a[st][ang][0]:self.a[st][ang][1]])
                aj        = np.ravel(self.ang_j[st][self.a[st][ang][0]:self.a[st][ang][1]])
                ak        = np.ravel(self.ang_k[st][self.a[st][ang][0]:self.a[st][ang][1]])
                # print('\n ai \n',ai)  
                boij      = self.bo[st][:,ai,aj]
                bojk      = self.bo[st][:,aj,ak]
                fij       = self.fbot[st][:,ai,aj]
                fjk       = self.fbot[st][:,aj,ak]
                delta     = self.Delta[st][:,aj] - self.p['val_'+sp]
                delta_ang = self.Delta_ang[st][:,aj]
                delta_i   = self.Delta[st][:,ai]
                delta_k   = self.Delta[st][:,ak]
                sbo       = self.delta_pi[st][:,aj]
                pbo       = self.Pbo[st][:,aj]
                nlp       = self.Nlp[st][:,aj]
                # theta   = self.theta[st][:,self.a[st][ang][0]:self.a[st][ang][1]]
                theta     = self.get_theta(st,ai,aj,ak)
                Ea,fijk   = self.get_eangle(sp,ang,boij,bojk,fij,fjk,theta,delta_ang,sbo,pbo,nlp)
                Ep        = self.get_epenalty(ang,delta,boij,bojk,fijk)
                Et        = self.get_three_conj(ang,delta_ang,delta_i,delta_k,boij,bojk,fijk) 
                Eang.append(Ea)
                Epen.append(Ep)
                Etcon.append(Et)

         self.Eang[st] = torch.cat(Eang,dim=1)
         self.Epen[st] = torch.cat(Epen,dim=1)
         self.Etcon[st]= torch.cat(Etcon,dim=1)
         self.eang[st] = torch.sum(self.Eang[st],1)
         self.epen[st] = torch.sum(self.Epen[st],1)
         self.etcon[st]= torch.sum(self.Etcon[st],1)

  def get_theta(self,st,ai,aj,ak):
      Rij = self.r[st][:,ai,aj]  
      Rjk = self.r[st][:,aj,ak]  
      # Rik = self.r[self.angi,self.angk]  
      vik = self.vr[st][:,ai,aj] + self.vr[st][:,aj,ak]
      # print(vik.shape)
      Rik = torch.sqrt(torch.sum(torch.square(vik),2))

      Rij2= Rij*Rij
      Rjk2= Rjk*Rjk
      Rik2= Rik*Rik

      cos_theta = (Rij2+Rjk2-Rik2)/(2.0*Rij*Rjk)
      cos_theta = torch.clamp(cos_theta, -0.9999999, 0.9999999)
      theta     = torch.acos(cos_theta)
      return theta

  def get_eangle(self,sp,ang,boij,bojk,fij,fjk,theta,delta_ang,sbo,pbo,nlp):
      fijk           = fij*fjk

      theta0         = self.get_theta0(ang,delta_ang,sbo,pbo,nlp)
      thet           = theta0 - theta
      thet2          = torch.square(thet)

      expang         = torch.exp(-self.p['val2_'+ang]*thet2)
      f_7            = self.f7(sp,ang,boij,bojk)
      f_8            = self.f8(sp,ang,delta_ang)
      Eang           = fijk*f_7*f_8*(self.p['val1_'+ang]-self.p['val1_'+ang]*expang) 
      return Eang,fijk

  def get_theta0(self,ang,delta_ang,sbo,pbo,nlp):
      Sbo   = sbo - (1.0-pbo)*(delta_ang+self.p['val8']*nlp)
      # OPT: clamp Sbo to [0,2] and fuse the three segments into one expression
      Sc    = torch.clamp(Sbo, 0.0, 2.0)
      Sbo3  = torch.where(Sc <= 1.0,
                         torch.pow(Sc + 0.00000001, self.p['val9']),
                         2.0 - torch.pow(2.0 - Sc + 0.00000001, self.p['val9']))
      theta0_ = 180.0 - self.p['theta0_'+ang]*(1.0-torch.exp(-self.p['val10']*(2.0-Sbo3)))
      theta0 = theta0_/57.29577951
      return theta0
  def f7(self,sp,ang,boij,bojk): 
      Fboi  = torch.where(torch.greater(boij,0.0),1.0,0.0)   
      Fbori = 1.0 - Fboi                                                                         # prevent NAN error
      expij = torch.exp(-self.p['val3_'+sp]*torch.pow(boij+Fbori,self.p['val4_'+ang])*Fboi)

      Fbok  = torch.where(torch.greater(bojk,0.0),1.0,0.0)   
      Fbork = 1.0 - Fbok 
      expjk = torch.exp(-self.p['val3_'+sp]*torch.pow(bojk+Fbork,self.p['val4_'+ang])*Fbok)
      fi = 1.0 - expij
      fk = 1.0 - expjk
      F  = fi*fk
      return F 

  def f8(self,sp,ang,delta_ang):
      exp6 = torch.exp( self.p['val6']*delta_ang)
      exp7 = torch.exp(-self.p['val7_'+ang]*delta_ang)
      F    = self.p['val5_'+sp] - (self.p['val5_'+sp]-1.0)*torch.divide(2.0+exp6,1.0+exp6+exp7)
      return F

  def get_epenalty(self,ang,delta,boij,bojk,fijk):
      f_9  = self.f9(delta)
      expi = torch.exp(-self.p['pen2']*torch.square(boij-2.0))
      expk = torch.exp(-self.p['pen2']*torch.square(bojk-2.0))
      Ep   = self.p['pen1_'+ang]*f_9*expi*expk*fijk
      return Ep

  def f9(self,Delta):
      exp3 = torch.exp(-self.p['pen3']*Delta)
      exp4 = torch.exp( self.p['pen4']*Delta)
      F = torch.divide(2.0+exp3,1.0+exp3+exp4)
      return F

  def get_three_conj(self,ang,delta_ang,delta_i,delta_k,boij,bojk,fijk):
      delta_coa  = delta_ang # self.D_ang[st] + valang - valboc
      expcoa1    = torch.exp(self.p['coa2']*delta_coa)

      texp0 = torch.divide(self.p['coa1_'+ang],1.0 + expcoa1)  
      texp1 = torch.exp(-self.p['coa3']*torch.square(delta_i-boij))
      texp2 = torch.exp(-self.p['coa3']*torch.square(delta_k-bojk))
      texp3 = torch.exp(-self.p['coa4']*torch.square(boij-1.5))
      texp4 = torch.exp(-self.p['coa4']*torch.square(bojk-1.5))
      Etc   = texp0*texp1*texp2*texp3*texp4*fijk 
      return Etc

  def get_fourbody_energy(self,st):
      if (not self.opt_term['etor'] and not self.opt_term['efcon']) or self.ntor[st]==0:
         self.etor[st] = torch.zeros([self.batch[st]],device=self.device[st])
         self.efcon[st]= torch.zeros([self.batch[st]],device=self.device[st])
      else:
         Etor   =    []
         Efcon  =    []
         for tor in self.tors:
             if self.nt[st][tor]>0:
                ti        = np.squeeze(self.tor_i[st][self.t[st][tor][0]:self.t[st][tor][1]],axis=1)
                tj        = np.squeeze(self.tor_j[st][self.t[st][tor][0]:self.t[st][tor][1]],axis=1)
                tk        = np.squeeze(self.tor_k[st][self.t[st][tor][0]:self.t[st][tor][1]],axis=1)
                tl        = np.squeeze(self.tor_l[st][self.t[st][tor][0]:self.t[st][tor][1]],axis=1)
                boij      = self.bo[st][:,ti,tj]
                bojk      = self.bo[st][:,tj,tk]
                bokl      = self.bo[st][:,tk,tl]
                bopjk     = self.bopi[st][:,tj,tk]
                fij       = self.fbot[st][:,ti,tj]
                fjk       = self.fbot[st][:,tj,tk]
                fkl       = self.fbot[st][:,tk,tl]
                
                delta_j   = self.Delta_ang[st][:,tj]
                delta_k   = self.Delta_ang[st][:,tk]

                w,cos_w,cos2w,s_ijk,s_jkl = self.get_torsion_angle(st,ti,tj,tk,tl)
                
                Et,fijkl  = self.get_etorsion(tor,boij,bojk,bokl,fij,fjk,fkl,
                                       bopjk,delta_j,delta_k,
                                       w,cos_w,cos2w,
                                       s_ijk,s_jkl)
                Ef        = self.get_four_conj(tor,boij,bojk,bokl,w,s_ijk,s_jkl,fijkl)
                
                Etor.append(Et)
                Efcon.append(Ef)
                # self.etor[st] = self.etor[st]  + torch.sum(Et,1)
                # self.efcon[st]= self.efcon[st] + torch.sum(Ef,1)
         self.Etor[st] = torch.cat(Etor,dim=1)
         self.Efcon[st] = torch.cat(Efcon,dim=1)
         self.etor[st] = torch.sum(self.Etor[st],1)
         self.efcon[st]= torch.sum(self.Efcon[st],1)

  def get_torsion_angle(self,st,ti,tj,tk,tl):
      ''' compute torsion angle '''
      rij = self.r[st][:,ti,tj]
      rjk = self.r[st][:,tj,tk]
      rkl = self.r[st][:,tk,tl]

      
      vrjk= self.vr[st][:,tj,tk]
      vrkl= self.vr[st][:,tk,tl]

      vrjl= vrjk + vrkl
      rjl = torch.sqrt(torch.sum(torch.square(vrjl),2))

      vrij= self.vr[st][:,ti,tj]
      vril= vrij + vrjl
      ril = torch.sqrt(torch.sum(torch.square(vril),2))

      vrik= vrij + vrjk
      rik = torch.sqrt(torch.sum(torch.square(vrik),2))
      rij2= torch.square(rij)
      rjk2= torch.square(rjk)
      rkl2= torch.square(rkl)
      rjl2= torch.square(rjl)
      ril2= torch.square(ril)
      rik2= torch.square(rik)
      
      c_ijk = (rij2+rjk2-rik2)/(2.0*rij*rjk)
      c2ijk = torch.square(c_ijk)
      # tijk  = tf.acos(c_ijk)
      cijk  =  1.00000001 - c2ijk
      s_ijk = torch.sqrt(cijk)

      c_jkl = (rjk2+rkl2-rjl2)/(2.0*rjk*rkl)
      c2jkl = torch.square(c_jkl)
      cjkl  = 1.00000001  - c2jkl 
      s_jkl = torch.sqrt(cjkl)

      # c_ijl = (rij2+rjl2-ril2)/(2.0*rij*rjl)
      c_kjl = (rjk2+rjl2-rkl2)/(2.0*rjk*rjl)

      c2kjl = torch.square(c_kjl)
      ckjl  = 1.00000001 - c2kjl 
      s_kjl = torch.sqrt(ckjl)

      fz    = rij2+rjl2-ril2-2.0*rij*rjl*c_ijk*c_kjl
      fm    = rij*rjl*s_ijk*s_kjl

      near  = torch.logical_and(fm<=0.000001,fm>=-0.000001)
      fm    = torch.where(near,fm.new_ones(()),fm)
      near2 = torch.logical_and(fm<=0.000001,fm>=-0.000001)  # note: uses the updated fm
      fac   = torch.where(near2,fm.new_zeros(()),fm.new_ones(()))
      cos_w = 0.5*fz*fac/fm
      #cos_w= cos_w*ccijk*ccjkl
      cos_w = torch.where(cos_w>0.9999999,cos_w.new_full((),0.999999),cos_w)
      cos_w = torch.where(cos_w<-0.9999999,cos_w.new_full((),-0.999999),cos_w)
      w= torch.acos(cos_w)
      cos2w = torch.cos(2.0*w)
      return w,cos_w,cos2w,s_ijk,s_jkl
  
  def get_etorsion(self,tor,boij,bojk,bokl,fij,fjk,fkl,bopjk,delta_j,delta_k,
                        w,cos_w,cos2w,s_ijk,s_jkl):
      fijkl   = fij*fjk*fkl

      f_10    = self.f10(boij,bojk,bokl)
      f_11    = self.f11(delta_j,delta_k)
      expv2   = torch.exp(self.p['tor1_'+tor]*torch.square(2.0-bopjk-f_11)) 

      cos3w   = torch.cos(3.0*w)
      v1      = 0.5*self.p['V1_'+tor]*(1.0+cos_w)
      v2      = 0.5*self.p['V2_'+tor]*expv2*(1.0-cos2w)
      v3      = 0.5*self.p['V3_'+tor]*(1.0+cos3w)
      
      Etor    = fijkl*f_10*s_ijk*s_jkl*(v1+v2+v3)
      return Etor,fijkl
  
  def f10(self,boij,bojk,bokl):
      exp1 = 1.0 - torch.exp(-self.p['tor2']*boij)
      exp2 = 1.0 - torch.exp(-self.p['tor2']*bojk)
      exp3 = 1.0 - torch.exp(-self.p['tor2']*bokl)
      return exp1*exp2*exp3

  def f11(self,delta_j,delta_k):
      delt = delta_j+delta_k
      f11exp3  = torch.exp(-self.p['tor3']*delt)
      f11exp4  = torch.exp( self.p['tor4']*delt)
      f_11 = torch.divide(2.0+f11exp3,1.0+f11exp3+f11exp4)
      return f_11

  def get_four_conj(self,tor,boij,bojk,bokl,w,s_ijk,s_jkl,fijkl):
      exptol= torch.exp(-self.p['cot2']*torch.square(self.p['acut'] - 1.5))
      expij = torch.exp(-self.p['cot2']*torch.square(boij-1.5))-exptol
      expjk = torch.exp(-self.p['cot2']*torch.square(bojk-1.5))-exptol 
      expkl = torch.exp(-self.p['cot2']*torch.square(bokl-1.5))-exptol

      f_12  = expij*expjk*expkl
      prod  = 1.0+(torch.square(torch.cos(w))-1.0)*s_ijk*s_jkl
      Efcon = fijkl*f_12*self.p['cot1_'+tor]*prod  
      return Efcon

  def f13(self,st,r):
      # print(self.p['vdw1'].device)
      gammaw = torch.sqrt(torch.unsqueeze(self.P[st]['gammaw'],1)*torch.unsqueeze(self.P[st]['gammaw'],2))
      rr = torch.pow(r,self.p['vdw1'])+torch.pow(torch.div(1.0,gammaw),self.p['vdw1'])
      f_13 = torch.pow(rr,torch.div(1.0,self.p['vdw1']))  
      return f_13

  def get_tap(self,r):
      tpc = 1.0+torch.div(-35.0,self.vdwcut**4.0)*torch.pow(r,4.0)+ \
            torch.div(84.0,self.vdwcut**5.0)*torch.pow(r,5.0)+ \
            torch.div(-70.0,self.vdwcut**6.0)*torch.pow(r,6.0)+ \
            torch.div(20.0,self.vdwcut**7.0)*torch.pow(r,7.0)
      return tpc

  def get_cell_shifts(self,st):
      ''' Build the 27 cell-shift vectors ONCE and cache them (static per structure).

      OPTIMIZATION 3 (safe caching): the cell vectors never change during a run,
      so computing them a single time instead of on every forward() call removes
      per-step cost. Returns a [27, batch, 1, 1, 3] tensor of shift vectors.
      '''
      if self.cell_shifts is None:
          self.cell_shifts = {}
      if self.cell_shifts.get(st) is None:
          cell0,cell1,cell2 = torch.unbind(self.cell[st],axis=2)
          cell0 = torch.unsqueeze(cell0,1)
          cell1 = torch.unsqueeze(cell1,1)
          cell2 = torch.unsqueeze(cell2,1)
          self.cell0[st] = cell0
          self.cell1[st] = cell1
          self.cell2[st] = cell2
          self.cell_shifts[st] = torch.stack(
              [cell0*i + cell1*j + cell2*k
               for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)], dim=0)  # [27,batch,1,1,3]
      return self.cell_shifts[st]

  def build_vdw_triplets(self):
      ''' Precompute the (frame,i,j,shift) triplets that can contribute to VDW.

      The training coordinates are fixed (self.x[st] is a plain tensor, not an
      nn.Parameter -- only the force field parameters are optimised), so this
      table is built once at init and stays valid for the whole run. A small
      margin above vdwcut guards against floating point differences between
      this numpy build and the torch forward dropping a pair; the exact
      r <= vdwcut mask is still applied at runtime.

      The shift order matches get_cell_shifts (itertools.product of -1,0,1),
      and the i<=j / i<j split reproduces triu(diagonal=0/1) in the dense path.
      '''
      margin = VDW_TABLE_MARGIN
      for st in self.strcs:
          # Reuse exactly the same expressions as get_bond_energy/fvr, so the
          # table's distances match the runtime self.vr[st] bit-for-bit.
          with torch.no_grad():
              xf  = torch.matmul(self.x[st], self.rcell[st][:,0])
              vrf = fvr(xf)
              vrf = torch.where(vrf-0.5>0, vrf-1.0, vrf)
              vrf = torch.where(vrf+0.5<0, vrf+1.0, vrf)
              vr  = torch.matmul(vrf, self.cell[st]).cpu().numpy()  # [batch,n,n,3]
          cell = self.cell[st].detach().cpu().numpy()[:,0]      # [batch,3,3]
          n    = vr.shape[1]
          bs, ii, jj, sv = [], [], [], []
          for t,(a,b_,c) in enumerate(itertools.product((-1,0,1),repeat=3)):
              shift = a*cell[:,0,:] + b_*cell[:,1,:] + c*cell[:,2,:]  # [batch,3]
              r = np.sqrt(np.sum((vr + shift[:,None,None,:])**2, axis=3) + 1e-8)
              tri = np.triu(np.ones((n,n), dtype=bool), 0 if t<13 else 1)
              ok = (r > 1e-7) & (r <= self.vdwcut + margin) & tri
              bb, i_, j_ = np.nonzero(ok)
              bs.append(bb.astype(np.int64))
              ii.append(i_.astype(np.int64))
              jj.append(j_.astype(np.int64))
              sv.append(shift[bb])
          dev = self.device[st]
          self.vdw_trip[st] = {
              'b': torch.tensor(np.concatenate(bs), dtype=torch.long, device=dev),
              'i': torch.tensor(np.concatenate(ii), dtype=torch.long, device=dev),
              'j': torch.tensor(np.concatenate(jj), dtype=torch.long, device=dev),
              's': torch.tensor(np.concatenate(sv), dtype=self.x[st].dtype, device=dev),
          }

  def build_hb_triplets(self):
      ''' Precompute (frame,hb,shift) triplets whose rik can be inside hblong.

      rtaper(rik, hbshort, hblong) is exactly 0 for rik > hblong, so those
      triples contribute nothing. Coordinates are fixed during training, so
      this table is built once. Table entries are keyed by hb type, matching
      the existing per-type loop in get_hb_energy.
      '''
      margin = VDW_TABLE_MARGIN
      for st in self.strcs:
          with torch.no_grad():
              xf  = torch.matmul(self.x[st], self.rcell[st][:,0])
              vrf = fvr(xf)
              vrf = torch.where(vrf-0.5>0, vrf-1.0, vrf)
              vrf = torch.where(vrf+0.5<0, vrf+1.0, vrf)
              vr  = torch.matmul(vrf, self.cell[st]).cpu().numpy()  # [batch,n,n,3]
          cell = self.cell[st].detach().cpu().numpy()[:,0]
          dev  = self.device[st]
          self.hb_trip[st] = {}
          for hb in self.hbs:
              if self.nhb[st][hb]==0:
                 continue
              hi = np.asarray(self.hb_i[st][hb], dtype=np.int64).reshape(-1)
              hj = np.asarray(self.hb_j[st][hb], dtype=np.int64).reshape(-1)
              hk = np.asarray(self.hb_k[st][hb], dtype=np.int64).reshape(-1)
              nh = len(hi)
              vik0 = vr[:,hi,hj,:] + vr[:,hj,hk,:]          # [batch,nh,3]
              bs, hs, bi, bj, bk, sv = [],[],[],[],[],[]
              for (a,b_,c) in itertools.product((-1,0,1),repeat=3):
                  shift = a*cell[:,0,:] + b_*cell[:,1,:] + c*cell[:,2,:]
                  rik = np.sqrt(np.sum((vik0 + shift[:,None,:])**2, axis=2) + 1e-8)
                  bb, hh = np.nonzero(rik <= self.hblong + margin)
                  bs.append(bb.astype(np.int64)); hs.append(hh.astype(np.int64))
                  bi.append(hi[hh]); bj.append(hj[hh]); bk.append(hk[hh])
                  sv.append(shift[bb])
              self.hb_trip[st][hb] = {
                  'b' : torch.tensor(np.concatenate(bs), dtype=torch.long, device=dev),
                  'h' : torch.tensor(np.concatenate(hs), dtype=torch.long, device=dev),
                  'bi': torch.tensor(np.concatenate(bi), dtype=torch.long, device=dev),
                  'bj': torch.tensor(np.concatenate(bj), dtype=torch.long, device=dev),
                  'bk': torch.tensor(np.concatenate(bk), dtype=torch.long, device=dev),
                  's' : torch.tensor(np.concatenate(sv), dtype=self.x[st].dtype, device=dev),
                  'nh': nh,
              }

  def get_vdw_energy(self,st):
      # Evdw/Ecoul overwritten below, no need to pre-allocate
      

      # (structure-dependent only) accumulate per-atom/per-pair parameter maps
      for key in ['gamma','gammaw']:
          self.P[st][key] = 0.0
          for sp in self.spec:
              self.P[st][key] = self.P[st][key] + self.p[key+'_'+sp]*self.pmask[st][sp]
      for key in ['Devdw','alfa','rvdw']:
          self.P[st][key] = 0.0
          for bd in self.bonds:
              if len(self.vb_i[st][bd])==0:
                 continue
              self.P[st][key] = self.P[st][key] + self.p[key+'_'+bd]*self.pmask[st][bd]

      gamma = torch.sqrt(torch.unsqueeze(self.P[st]['gamma'],1)*torch.unsqueeze(self.P[st]['gamma'],2))
      gm3   = torch.pow(torch.div(1.0,gamma),3.0)
      # OPT: hoist the gammaw shielding out of the shift loop (was recomputed 27x
      # inside f13). Replicating the exact f13 formula for bit-for-bit equivalence:
      #   gammaw = sqrt(P*gammaw x P*gammaw);  rr = r^vdw1 + (1/gammaw)^vdw1
      gammaw        = torch.sqrt(torch.unsqueeze(self.P[st]['gammaw'],1)*torch.unsqueeze(self.P[st]['gammaw'],2))
      inv_gammaw_vdw1= torch.pow(torch.div(1.0,gammaw), self.p['vdw1'])

      if SPARSE_VDW and st in self.vdw_trip:
          tr = self.vdw_trip[st]
          b, i, j, sh = tr['b'], tr['i'], tr['j'], tr['s']
          n = self.natom[st]
          vr_p = self.vr[st][b,i,j] + sh                  # [ntrip,3]
          r    = torch.sqrt(torch.sum(torch.square(vr_p),1) + 0.00000001)
          r3   = torch.pow(r+0.00000001,3.0)
          fv   = torch.where(torch.logical_and(r>0.0000001,r<=self.vdwcut),1.0,0.0)
          tp   = self.get_tap(r)

          rr   = torch.pow(r,self.p['vdw1']) + inv_gammaw_vdw1[0,i,j]
          f_13 = torch.pow(rr, torch.div(1.0,self.p['vdw1']))
          expvdw1 = torch.exp(0.5*self.P[st]['alfa'][0,i,j]*(1.0 - torch.div(f_13, 2.0*self.P[st]['rvdw'][0,i,j])))
          expvdw2 = torch.square(expvdw1)
          evdw_p  = fv*tp*self.P[st]['Devdw'][0,i,j]*(expvdw2-2.0*expvdw1)
          rth     = torch.pow(r3+gm3[0,i,j],1.0/3.0)
          ecoul_p = torch.div(fv*tp*self.q[st][b,i,j], rth)

          flat = (b*n + i)*n + j
          size = self.batch[st]*n*n
          zeros = torch.zeros(size, device=self.device[st], dtype=evdw_p.dtype)
          self.Evdw[st]  = zeros.index_add(0, flat, evdw_p).view(self.batch[st],n,n)
          self.Ecoul[st] = zeros.index_add(0, flat, ecoul_p).view(self.batch[st],n,n)
          self.evdw[st]  = torch.sum(self.Evdw[st],  dim=[1,2])
          self.ecoul[st] = torch.sum(self.Ecoul[st], dim=[1,2])
          return

      # OPTIMIZATION 1 vectorized all 27 cell shifts into one batched tensor,
      # but that materialises [27,batch,n,n,3] intermediates (~3 GiB for a
      # 228-atom cell) and autograd keeps them for the force backward. Process
      # the shifts in SHIFT_CHUNK-sized groups and accumulate instead: same
      # math, bounded peak memory.
      shifts = self.get_cell_shifts(st)                        # [27,batch,1,1,3]
      mask13 = torch.arange(27, device=self.device[st]).lt(13).view(27,1,1,1)
      Evdw, Ecoul = None, None
      for s0 in range(0,27,SHIFT_CHUNK):
          sh     = shifts[s0:s0+SHIFT_CHUNK]
          m13    = mask13[s0:s0+SHIFT_CHUNK]
          vr_all = self.vr[st].unsqueeze(0) + sh               # [chunk,batch,n,n,3]
          r      = torch.sqrt(torch.sum(torch.square(vr_all),4)+0.00000001)
          r3     = torch.pow(r+0.00000001,3.0)

          fv_    = torch.where(torch.logical_and(r>0.0000001,r<=self.vdwcut),1.0,0.0)
          triu0  = torch.triu(fv_,diagonal=0)
          triu1  = torch.triu(fv_,diagonal=1)
          fv     = torch.where(m13, triu0, triu1)

          rr   = torch.pow(r,self.p['vdw1']) + inv_gammaw_vdw1.unsqueeze(0)
          f_13 = torch.pow(rr, torch.div(1.0,self.p['vdw1']))
          tp   = self.get_tap(r)

          expvdw1 = torch.exp(0.5*self.P[st]['alfa'].unsqueeze(0)*(1.0 - torch.div(f_13, 2.0*self.P[st]['rvdw'].unsqueeze(0))))
          expvdw2 = torch.square(expvdw1)
          evdw  = fv*tp*self.P[st]['Devdw'].unsqueeze(0)*(expvdw2-2.0*expvdw1)
          rth   = torch.pow(r3+gm3.unsqueeze(0),1.0/3.0)
          ecoul = torch.div(fv*tp*self.q[st].unsqueeze(0), rth)

          e0, e1 = torch.sum(evdw,dim=0), torch.sum(ecoul,dim=0)
          Evdw  = e0 if Evdw  is None else Evdw  + e0
          Ecoul = e1 if Ecoul is None else Ecoul + e1

      self.Evdw[st]  = Evdw
      self.Ecoul[st] = Ecoul
      self.evdw[st]  = torch.sum(Evdw,  dim=[1,2])
      self.ecoul[st] = torch.sum(Ecoul, dim=[1,2])
  def get_hb_energy(self,st):
      ''' compute hydrogen-bond energy.

      OPTIMIZATION 2: the inner 27 cell-shift loop was vectorized into a single
      batched tensor computation, replacing 27 (or 27*n_hb) separate kernel
      launches -> roughly 27x faster with no change in the math.
      '''
      self.ehb[st]  = torch.tensor(0.0,device=self.device[st])
      self.Ehb[st]  = torch.tensor(0.0,device=self.device[st])
      Ehb           = []

      if SPARSE_HB and st in self.hb_trip:
          for hb in self.hbs:
              if self.nhb[st][hb]==0:
                 continue
              tr = self.hb_trip[st][hb]
              b, h, bi, bj, bk, sh = tr['b'],tr['h'],tr['bi'],tr['bj'],tr['bk'],tr['s']
              nh = tr['nh']
              bo   = self.bo0[st][b,bi,bj]
              fhb_ = self.fhb[st][b,bi,bj]
              rij  = self.r[st][b,bi,bj]
              vrij = self.vr[st][b,bi,bj]
              vrjk = self.vr[st][b,bj,bk] + sh
              rjk2 = torch.sum(torch.square(vrjk),1)
              rjk  = torch.sqrt(rjk2+0.00000001)
              vrik = vrij + vrjk
              rik2 = torch.sum(torch.square(vrik),1)
              rik  = torch.sqrt(rik2+0.00000001)
              cos_th = (torch.square(rij)+rjk2-rik2)/(2.0*rij*rjk)
              hbthe  = 0.5-0.5*cos_th
              frhb   = rtaper(rik,rmin=self.hbshort,rmax=self.hblong)
              exphb1 = 1.0-torch.exp(-self.p['hb1_'+hb]*bo)
              hbsum  = torch.div(self.p['rohb_'+hb],rjk)+torch.div(rjk,self.p['rohb_'+hb])-2.0
              exphb2 = torch.exp(-self.p['hb2_'+hb]*hbsum)
              sin4   = torch.square(hbthe)
              e      = fhb_*frhb*self.p['Dehb_'+hb]*exphb1*exphb2*sin4
              flat   = b*nh + h
              zeros  = torch.zeros(self.batch[st]*nh, device=self.device[st], dtype=e.dtype)
              Ehb.append(zeros.index_add(0, flat, e).view(self.batch[st],nh))
          if Ehb:
             self.Ehb[st] = torch.cat(Ehb,dim=1)
             self.ehb[st] = torch.sum(self.Ehb[st],1)
          return

      # 27 shift vectors as [27,batch,1,1,3]; hb coords [batch,n_hb,1,3]
      # so vrjk = vrjk0[1,batch,n_hb,1,3] + shifts[27,batch,1,1,3] -> [27,batch,n_hb,1,3]
      # NB: kept as one batch (unlike get_vdw_energy) -- these tensors are much
      # smaller and are built after the VDW temporaries have been released, so
      # chunking them does not lower the global peak and costs extra launches.
      shifts_all = self.get_cell_shifts(st)          # [27,batch,1,1,3]

      for hb in self.hbs:
          if self.nhb[st][hb]==0:
             continue
          bo      = self.bo0[st][:,self.hb_i[st][hb],self.hb_j[st][hb]]   # [batch,n_hb,1]
          fhb     = self.fhb[st][:,self.hb_i[st][hb],self.hb_j[st][hb]]   # [batch,n_hb,1]

          rij     = self.r[st][:,self.hb_i[st][hb],self.hb_j[st][hb]]     # [batch,n_hb,1]
          rij2    = torch.square(rij)
          vrij    = self.vr[st][:,self.hb_i[st][hb],self.hb_j[st][hb]]    # [batch,n_hb,1,3]
          vrjk0   = self.vr[st][:,self.hb_j[st][hb],self.hb_k[st][hb]]    # [batch,n_hb,1,3]

          # Vectorize the 27 cell shifts: vrjk [27,batch,n_hb,1,3], xyz on axis 4
          vrjk    = vrjk0.unsqueeze(0) + shifts_all
          rjk2    = torch.sum(torch.square(vrjk),axis=4)         # [27,batch,n_hb,1]
          rjk     = torch.sqrt(rjk2+0.00000001)

          vrik    = vrij.unsqueeze(0) + vrjk                      # [27,batch,n_hb,1,3]
          rik2    = torch.sum(torch.square(vrik),axis=4)          # [27,batch,n_hb,1]
          rik     = torch.sqrt(rik2+0.00000001)

          rij2b   = rij2.unsqueeze(0)                             # [1,batch,n_hb,1]
          rij_b   = rij.unsqueeze(0)
          cos_th  = (rij2b+rjk2-rik2)/(2.0*rij_b*rjk)
          hbthe   = 0.5-0.5*cos_th
          frhb    = rtaper(rik,rmin=self.hbshort,rmax=self.hblong)

          exphb1  = 1.0-torch.exp(-self.p['hb1_'+hb]*bo.unsqueeze(0))
          hbsum   = torch.div(self.p['rohb_'+hb],rjk)+torch.div(rjk,self.p['rohb_'+hb])-2.0
          exphb2  = torch.exp(-self.p['hb2_'+hb]*hbsum)

          sin4    = torch.square(hbthe)
          ehb     = torch.sum(fhb.unsqueeze(0)*frhb*self.p['Dehb_'+hb]*exphb1*exphb2*sin4, dim=0)  # [batch,n_hb,1]
          Ehb.append(ehb)

      if Ehb:
         self.Ehb[st] = torch.squeeze(torch.cat(Ehb,dim=1),2)   # [batch,total_nhb]
         self.ehb[st] = torch.sum(self.Ehb[st],1)               # [batch]
  def get_rcbo(self):
      self.rc_bo = {}
      for bd in self.bonds:
          b= bd.split('-')
          ofd=bd if b[0]!=b[1] else '{:s}-{:s}'.format(b[0],b[0])
          log_ = np.log((self.botol/(1.0 + self.botol)))
          rr = log_/self.p['bo1_'+bd] 
          self.rc_bo[bd]=self.p['rosi_'+ofd]*torch.pow(rr,1.0/self.p['bo2_'+bd])

  def get_eself(self):
      chi    = np.expand_dims(self.P['chi'],axis=0)
      mu     = np.expand_dims(self.P['mu'],axis=0)
      self.eself = self.q*(chi+self.q*mu)
      self.Eself = torch.from_numpy(np.sum(self.eself,axis=1))

  def check_hb(self):
      if 'H' in self.spec:
         for sp1 in self.spec:
             if sp1 != 'H':
                for sp2 in self.spec:
                    if sp2 != 'H':
                       hb = sp1+'-H-'+sp2
                       if hb not in self.hbs:
                          self.hbs.append(hb) # 'rohb','Dehb','hb1','hb2'
                          self.p_['rohb_'+hb] = 1.9
                          self.p_['Dehb_'+hb] = 0.0
                          self.p_['hb1_'+hb]  = 2.0
                          self.p_['hb2_'+hb]  = 19.0

  def check_offd(self):
      p_offd = ['Devdw','rvdw','alfa','rosi','ropi','ropp']
      for key in p_offd:
          for sp in self.spec:
              self.p_[key+'_'+sp+'-'+sp]  = self.p_[key+'_'+sp]  

      for bd in self.bonds:             # check offd parameters
          b= bd.split('-')
          for key in p_offd:        # set offd parameters according combine rules
              if key+'_'+bd not in self.p_:
                 if self.p_[key+'_'+b[0]]>0.0 and self.p_[key+'_'+b[1]]>0.0:
                    self.p_[key+'_'+bd] = np.sqrt(self.p_[key+'_'+b[0]]*self.p_[key+'_'+b[1]])
                 else:
                    self.p_[key+'_'+bd] = -1.0

      for bd in self.bonds:             # check minus ropi ropp parameters
          if self.p_['ropi_'+bd]<0.0:
             self.p_['ropi_'+bd] = 0.3*self.p_['rosi_'+bd]
             self.p_['bo3_'+bd]  = -50.0
             self.p_['bo4_'+bd]  = 0.0
          if self.p_['ropp_'+bd]<0.0:
             self.p_['ropp_'+bd] = 0.2*self.p_['rosi_'+bd]
             self.p_['bo5_'+bd]  = -50.0
             self.p_['bo6_'+bd]  = 0.0

  def set_p(self):
      ''' setting up parameters '''
      self.unit   = 4.3364432032e-2
      self.punit  = ['Desi','Depi','Depp','lp2','ovun5','val1',
                     'coa1','V1','V2','V3','cot1','pen1','Devdw','Dehb']
      ##  All Parameters
      self.p_bond = ['Desi','ovun1','Depi','Depp',
                     'bo3','bo4','bo1','bo2','bo5','bo6','be2','be1',
                     'Devdw','rvdw','alfa','rosi','ropi','ropp'] # 'corr13','ovcorr'
                     
      self.p_offd = ['Devdw','rvdw','alfa','rosi','ropi','ropp']
      self.p_g    = ['coa2','ovun6','lp1','lp3',                 # 'boc1','boc2',
                     'ovun7','ovun8','val6','tor2',
                     'val8','val9','val10',
                     'tor3','tor4','cot2','coa4','ovun4',
                     'ovun3','val8','coa3','pen2','pen3','pen4',
                     'acut',
                     'vdw1']
      self.p_spec = ['valang','valboc','val','vale',
                     'lp2','ovun5','val3','val5',        # ,'boc3','boc4','boc5'
                     'ovun2','atomic',
                     'mass','chi','mu','gamma','gammaw'] # 'Devdw','rvdw','alfa'
      self.p_ang  = ['theta0','val1','val2','coa1','val7','val4','pen1'] 
      self.p_hb   = ['rohb','Dehb','hb1','hb2']
      self.p_tor  = ['V1','V2','V3','tor1','cot1']

      self.ic = Intelligent_Check(re=self.re,clip=self.clip,spec=self.spec,bonds=self.bonds,
                                  offd=self.offd,angs=self.angs,tors=self.torp,ptor=self.p_tor)
      self.p_,self.m_,cons = self.ic.check(self.p_,self.m_)
      # self.cons.extend(cons)

      self.botol        = 0.01*self.p_['cutoff'] 
      self.log_         = torch.tensor(-9.21044036697651,device=self.device['others'])
      self.hbtol        = self.p_['hbtol'] # torch.tensor(self.p_['hbtol'],device=self.device['diff']) 
      self.check_offd()
      # self.check_hb()
      self.check_tors()
      self.get_data()

      sp_opt = set()
      bd_opt = set()
      ang_opt= set()
      tor_opt= set()
      hb_opt = set()
      for bd in self.spec:
          for st in self.strcs:
              if self.ns[st].get(bd,0)>0:        
                 sp_opt.add(bd)
                 break
      for bd in self.bonds:
          for st in self.strcs:
              if self.nbd[st].get(bd,0)>0:        
                 bd_opt.add(bd)
                 break
      for bd in self.angs:
          for st in self.strcs:
              if self.na[st].get(bd,0)>0:        
                 ang_opt.add(bd)
                 break
      for bd in self.tors:
          for st in self.strcs:
              if self.nt[st].get(bd,0)>0:        
                 tor_opt.add(bd)
                 break
      for bd in self.hbs:
          for st in self.strcs:
              if self.nhb[st].get(bd,0)>0:        
                 hb_opt.add(bd)
                 break

      if self.opt is None:
         self.opt = []
         for key in self.p_g:
             if key not in self.cons:
                self.opt.append(key)
         for key in self.p_spec:
             if key not in self.cons:
                self.opt.append(key)
         for key in self.p_bond:
             if key not in self.cons:
                self.opt.append(key)
         for key in self.p_ang:
             if key not in self.cons:
                self.opt.append(key)
         for key in self.p_tor:
             if key not in self.cons:
                self.opt.append(key)
         for key in self.p_hb:
             if key not in self.cons:
                self.opt.append(key)

      self.p            = {}
      for key in self.p_g:
          unit_ = self.unit if key in self.punit else 1.0
          if key in self.opt:
             self.pp[key]= nn.Parameter(torch.tensor(self.p_[key]*unit_),requires_grad=True)
             self.p[key] = self.pp[key]
          else:
             self.p[key] = torch.tensor(self.p_[key]*unit_)

      # self.atol         = torch.clamp(self.p['acut'],min=self.p_['acut']*0.96)        # atol
      self.p['acut'].data = torch.clamp(self.p['acut'].data,min=self.p_['acut']*0.95,max=self.p_['acut']*1.05)

      for key in self.p_spec:
          unit_ = self.unit if key in self.punit else 1.0
          for sp in self.spec:
              key_ = key+'_'+sp
              if (key in self.opt or key_ in self.opt) and sp in sp_opt:
                 self.pp[key_]= nn.Parameter(torch.tensor(self.p_[key_]*unit_),requires_grad=True)
                 self.p[key_]  = self.pp[key_]
              else:
                 self.p[key_] = torch.tensor(self.p_[key_]*unit_)
      
      for key in self.p_bond:
          unit_ = self.unit if key in self.punit else 1.0
          for bd in self.bonds:
              key_ = key+'_'+bd
              if (key in self.opt or key_ in self.opt) and bd in bd_opt:
                 self.pp[key_]= nn.Parameter(torch.tensor(self.p_[key+'_'+bd]*unit_), 
                                                requires_grad=True)
                 self.p[key_] = self.pp[key_]
              else:
                 self.p[key_] = torch.tensor(self.p_[key+'_'+bd]*unit_)

      for key in self.p_ang:
          unit_ = self.unit if key in self.punit else 1.0
          for a in self.angs:
              key_ = key + '_' + a
              if (key in self.opt or key_ in self.opt) and a in ang_opt:
                 self.pp[key_]= nn.Parameter(torch.tensor(self.p_[key_]*unit_),
                                          requires_grad=True)
                 self.p[key_] = self.pp[key_]
              else:
                 self.p[key_] = torch.tensor(self.p_[key_]*unit_)

      for key in self.p_tor:
          unit_ = self.unit if key in self.punit else 1.0
          for t in self.tors:
              key_ = key + '_' + t
              if (key in self.opt or key_ in self.opt) and t in tor_opt:
                 self.pp[key_] = nn.Parameter(torch.tensor(self.p_[key_]*unit_),
                                          requires_grad=True)
                 self.p[key_] = self.pp[key_]
              else:
                 self.p[key_] = torch.tensor(self.p_[key_]*unit_)  

      for key in self.p_hb:
          unit_ = self.unit if key in self.punit else 1.0
          for h in self.hbs:
              key_ = key + '_' + h
              if (key in self.opt or key_ in self.opt) and h in hb_opt:
                 self.pp[key_]= nn.Parameter(torch.tensor(self.p_[key_]*unit_),
                                          requires_grad=True)
                 self.p[key_]  = self.pp[key_]
              else:
                 self.p[key_] = torch.tensor(self.p_[key_]*unit_)
      # self.get_rcbo()
      if self.nn:
         self.set_m()

  def clamp(self):
      ''' clamp parameters (also marks the end of an epoch for get_loss) '''
      for k in self.pp:
          key = k.split('_')[0]
          unit_ = self.unit if key in self.punit else 1.0
          if k in self.ic.clip:
             self.pp[k].data = torch.clamp(self.pp[k].data,min=self.ic.clip[k][0]*unit_,max=self.ic.clip[k][1]*unit_)
          elif key in self.ic.clip:
             self.pp[k].data = torch.clamp(self.pp[k].data,min=self.ic.clip[key][0]*unit_,max=self.ic.clip[key][1]*unit_)
      self._param_penalty_applied = False

  def init_bonds(self):
      self.bonds,self.offd,self.angs,self.torp,self.hbs = [],[],[],[],[]
      self.spec = []
      for key in self.p_:
          k = key.split('_')
          if k[0]=='bo1':
             self.bonds.append(k[1])
          elif k[0]=='rosi':
             kk = k[1].split('-')
             if len(kk)==2:
                self.offd.append(k[1])
          elif k[0]=='theta0':
             self.angs.append(k[1])
          elif k[0]=='tor1':
             self.torp.append(k[1])
          elif k[0]=='rohb':
             self.hbs.append(k[1])
          elif k[0]=='val':
             self.spec.append(k[1])
      self.torp = self.checkTors(self.torp)  

  def checkTors(self,torp):
      tors_ = torp
      for tor in tors_:
          [t1,t2,t3,t4] = tor.split('-')
          tor1 = t1+'-'+t3+'-'+t2+'-'+t4
          tor2 = t4+'-'+t3+'-'+t2+'-'+t1
          tor3 = t4+'-'+t2+'-'+t3+'-'+t1

          if tor1 in torp and tor1!=tor:
             # print('-  dict %s is repeated, deleteting ...' %tor1)
             torp.remove(tor1)
          elif tor2 in self.torp and tor2!=tor:
             # print('-  dict %s is repeated, deleteting ...' %tor2)
             torp.remove(tor2)
          elif tor3 in self.torp and tor3!=tor:
             # print('-  dict %s is repeated, deleteting ...' %tor3)
             torp.remove(tor3)  
      return torp 

  def check_tors(self):
      '''  check torsion parameter  '''
      fm = open('manybody.log','w')
      print('  The following manybody interaction are not considered, because no parameter in the ffield: ',file=fm)
      print('---------------------------------------------------------------------------------------------',file=fm)
      if not self.tors:
         self.tors = check_torsion(self.spec,self.torp)
      
      for key in self.p_tor:
          for tor in self.tors:
              if tor not in self.torp:                 # totally have six variable name share the same value
                 [t1,t2,t3,t4] = tor.split('-')
                 tor1 = t1+'-'+t3+'-'+t2+'-'+t4
                 tor2 = t4+'-'+t3+'-'+t2+'-'+t1
                 tor3 = t4+'-'+t2+'-'+t3+'-'+t1 
                 tor4 = 'X'+'-'+t2+'-'+t3+'-'+'X'
                 tor5 = 'X'+'-'+t3+'-'+t2+'-'+'X'
                 if tor1 in self.torp:
                    self.p_[key+'_'+tor] = self.p_[key+'_'+tor1] # consistent with lammps
                 elif tor2 in self.torp:
                    self.p_[key+'_'+tor] = self.p_[key+'_'+tor2]
                 elif tor3 in self.torp:
                    self.p_[key+'_'+tor] = self.p_[key+'_'+tor3]    
                 elif tor4 in self.torp:
                    self.p_[key+'_'+tor] = self.p_[key+'_'+tor4]  
                 elif tor5 in self.torp:
                    self.p_[key+'_'+tor] = self.p_[key+'_'+tor5]     
                 else:
                    print('-  an error case for {:s},'.format(tor),self.spec,file=fm)
      fm.close()

  def stack_tensor(self):
      self.x     = {}
      self.rcell = {}
      self.cell  = {}
      self.cell0 = {}
      self.cell1 = {}
      self.cell2 = {}
      self.eye   = {}
      self.P     = {}
      self.pmask = {}
      self.vb_i  = {}
      self.vb_j  = {}
      for st in self.strcs:
          self.x[st]     = torch.tensor(self._data[st].x,requires_grad=True,
                                        device=self.device[st])
          self.cell[st]  = torch.tensor(np.expand_dims(self._data[st].cell,axis=1),
                                        device=self.device[st])
          self.rcell[st] = torch.tensor(np.expand_dims(self._data[st].rcell,axis=1),
                                        device=self.device[st])
          self.eye[st]   = torch.tensor(np.expand_dims(1.0 - np.eye(self.natom[st]),axis=0),
                                        device=self.device[st])
          self.P[st]     = {}
          self.vb_i[st]  = {bd:[] for bd in self.bonds}
          self.vb_j[st]  = {bd:[] for bd in self.bonds}
         
          for i in range(self.natom[st]):
              for j in range(self.natom[st]):
                  bd = self.atom_name[st][i]+'-'+self.atom_name[st][j]
                  if bd not in self.bonds:
                     bd = self.atom_name[st][j]+'-'+self.atom_name[st][i]
                  self.vb_i[st][bd].append(i)
                  self.vb_j[st][bd].append(j)
   
          self.pmask[st] = {}
          for sp in self.spec:
              pmask = np.zeros([1,self.natom[st]])
              pmask[:,self.s[st][sp]] = 1.0
              self.pmask[st][sp] = torch.tensor(pmask,device=self.device[st])

          for bd in self.bonds:
             if len(self.vb_i[st][bd])==0:
                continue
             pmask = np.zeros([1,self.natom[st],self.natom[st]])
             pmask[:,self.vb_i[st][bd],self.vb_j[st][bd]] = 1.0
             self.pmask[st][bd] = torch.tensor(pmask,device=self.device[st])

  def get_data(self): 
      self.nframe      = 0
      strucs           = {}
      self.max_e       = {}
      # self.cell        = {}
      self.strcs       = []
      self.batch       = {}
      self.eself,self.evdw_,self.ecoul_ = {},{},{}

      if self.dataset:
         dataset = self.dataset
      else:
         dataset = self.data

      for st in dataset: 
          if st not in self.data:
             # if st in self.batch_size:
             #    batch_ = self.batch_size[st]
             # else:
             #    batch_ = self.batch_size['others']
             data_ = reax_force_data(structure=st,
                                 traj=self.dataset[st],
                               vdwcut=self.vdwcut,
                                 rcut=self.rcut,
                                rcuta=self.rcuta,
                              hbshort=self.hbshort,
                               hblong=self.hblong,
                                # batch=batch_,
                       variable_batch=True,
                               sample=self.sample,
                                    m=self.m_,
                             mf_layer=self.mf_layer_,
                       p=self.p_,spec=self.spec,bonds=self.bonds,
                  angs=self.angs,tors=self.tors,
                                  hbs=self.hbs,
                               screen=self.screen)
             self.data[st] = data_
          else:
             data_ = self.data[st]

          if data_.status:
             self.strcs.append(st)
             strucs[st]        = data_
             self.batch[st]    = strucs[st].batch
             self.nframe      += self.batch[st]
             # print('-  max energy of %s: %f.' %(st,strucs[st].max_e))
             self.max_e[st]    = strucs[st].max_e
             # self.evdw_[st]  = strucs[st].evdw
             # self.ecoul_[st] = strucs[st].ecoul  
             # self.cell[st]   = strucs[st].cell
             st_ = st.split('-')[0]
             if 'all' in self._device:
                 self.device[st] = torch.device(self._device['all'])
             elif st in self._device:
                 self.device[st] = torch.device(self._device[st])
             elif st_ in self._device:
                 self.device[st] = torch.device(self._device[st_])
             else:
                 self.device[st] = torch.device(self._device['others'])
             if st not in self.weight_force:
                if st_ in self.weight_force:
                   self.weight_force[st] = self.weight_force[st_]
                else:
                   self.weight_force[st] = 1
          else:
             print('-  data status of {:s}: '.format(st),data_.status)
      self.nstrc  = len(strucs)
      self.generate_data(strucs)
      # self.memory(molecules=strucs)
      # print('-  generating dataset ...')
      return strucs

  def generate_data(self,strucs):
      ''' get data '''
      self.dft_energy                  = {}
      self.dft_forces                  = {}
      self.q                           = {}
      self.bdid                        = {}
      self.dilink,self.djlink          = {},{}
      self.nbd,self.b,self.a,self.t    = {},{},{},{}
      self.ang_i,self.ang_j,self.ang_k = {},{},{}
      self.abij,self.abjk              = {},{}
      self.tij,self.tjk,self.tkl       = {},{},{}
      self.tor_j,self.tor_k            = {},{}
      self.tor_i,self.tor_l            = {},{}
      self.atom_name                   = {}
      self.natom                       = {}
      self.nang                        = {}
      self.ntor                        = {}
      self.ns                          = {}
      self.s                           = {s:[] for s in self.spec}
      self.nv                          = {}
      self.na                          = {}
      self.nt                          = {}
      self.nhb                         = {}
      self.v                           = {}
      self.h                           = {}
      self.hb_i                        = {}
      self.hb_j                        = {}
      self.hb_k                        = {}
      self._data                       = {}
      self.estruc                      = {}
      for s in strucs:
          s_ = s.split('-')[0]
          self.natom[s]    = strucs[s].natom
          self.nang[s]     = strucs[s].nang
          self.ang_j[s]    = np.expand_dims(strucs[s].ang_j,axis=1)
          self.ang_i[s]    = np.expand_dims(strucs[s].ang_i,axis=1)
          self.ang_k[s]    = np.expand_dims(strucs[s].ang_k,axis=1)

          self.ntor[s]     = strucs[s].ntor
          self.tor_i[s]    = np.expand_dims(strucs[s].tor_i,axis=1)
          self.tor_j[s]    = np.expand_dims(strucs[s].tor_j,axis=1)
          self.tor_k[s]    = np.expand_dims(strucs[s].tor_k,axis=1)
          self.tor_l[s]    = np.expand_dims(strucs[s].tor_l,axis=1)

          self.hb_i[s]     = strucs[s].hb_i
          self.hb_j[s]     = strucs[s].hb_j
          self.hb_k[s]     = strucs[s].hb_k

          self.nbd[s]      = strucs[s].nbd
          self.na[s]       = strucs[s].na
          self.nt[s]       = strucs[s].nt
          # self.nv[s]     = strucs[s].nv
          self.nhb[s]      = strucs[s].nhb
          self.b[s]        = strucs[s].B
          self.a[s]        = strucs[s].A
          self.t[s]        = strucs[s].T

          self.bdid[s]     = strucs[s].bond  # bond index like pair (i,j).
          self.atom_name[s]= strucs[s].atom_name
          
          self.s[s]        = {sp:[] for sp in self.spec}
          for i,sp in enumerate(self.atom_name[s]):
              self.s[s][sp].append(i)
          self.ns[s]       = {sp:len(self.s[s][sp]) for sp in self.spec}

          self._data[s]    = Dataset(dft_energy=strucs[s].energy_dft,
                                     x=strucs[s].x,
                                     cell=strucs[s].cell,
                                     rcell=strucs[s].rcell,
                                     forces=strucs[s].forces,
                                     q=strucs[s].qij)

          self.dft_energy[s] = torch.tensor(self._data[s].dft_energy,device=self.device[s])
          self.q[s]          = torch.tensor(self._data[s].q,device=self.device[s])
          self.eself[s]      = torch.tensor(strucs[s].eself,device=self.device[s])  
          if self._data[s].forces is None or self.weight_force[s]==0:
             self.dft_forces[s] = None
          else:
             self.dft_forces[s] = torch.tensor(self._data[s].forces,device=self.device[s])

          if s_ in self.estruc:
             self.estruc[s] = self.estruc[s_]
          else:
             if s_ in self.MolEnergy_:
                self.pp[s_] = nn.Parameter(torch.tensor(self.MolEnergy_[s_],device=self.device['others']),
                                               requires_grad=True)
                self.estruc[s_] = self.pp[s_] 
                if s not in self.estruc: self.estruc[s]  = self.estruc[s_] 
             else:
                est = 0.0 # self.dft_energy[s] - self.E[s]
                self.pp[s_] = nn.Parameter(torch.tensor(est,device=self.device['others']),requires_grad=True) 
                self.estruc[s_] = self.pp[s_] 
                if s not in self.estruc: self.estruc[s]  = self.estruc[s_] 
  
  def set_m(self):
      self.m = set_matrix(self.m_,self.spec,self.bonds,
                          self.mfopt,self.beopt,self.bdopt,1,
                          (6,0),(6,0),0,0,
                          self.mf_layer,self.mf_layer_,self.MessageFunction_,self.MessageFunction,
                          self.be_layer,self.be_layer_,1,1,
                          (9,0),(9,0),1,1,
                          None,self.be_universal,self.mf_universal,None,
                          device=self.device['diff'])

    #   for key in self.m:
    #       k = key.split('_')[0]
    #       if k[0]=='f' and (k[-1]=='w' or k[-1]=='b'):
    #          for i,m in enumerate(self.m[key]):
    #             for dev in self.devices:
    #                 self.m[key][i].to(dev)   
    #       else:
    #          for dev in self.devices:
    #              self.m[key].to(dev)  

  def get_penalty(self,st):
      ''' structure-dependent penalty terms (called once per batch) '''
      penalty = torch.tensor(0.0,device=self.device['others'])
      self.penalty_bop     = {}
      self.penalty_bo      = {}
      self.penalty_bo_rcut = {}
      self.penalty_be_cut  = {}
      self.penalty_ang     = {}
      for bd in self.bonds:
          self.penalty_bop[bd]     = 0.0
          self.penalty_be_cut[bd]  = 0.0
          self.penalty_bo_rcut[bd] = 0.0
          self.penalty_bo[bd]      = 0.0
          rr   = self.log_/self.p['bo1_'+bd]
          self.rc_bo[bd]=self.p['rosi_'+bd]*torch.pow(rr,1.0/self.p['bo2_'+bd])

          if self.nbd[st][bd]>0:       
             b_    = self.b[st][bd]
             bdid  = self.bdid[st][b_[0]:b_[1]]

             bo0_  = self.bo0[st][:,bdid[:,0],bdid[:,1]]
             bop_  = self.bop[st][:,bdid[:,0],bdid[:,1]]

             if self.rc_bo[bd].device!=self.rbd[st][bd].device:
                rc_bo = self.rc_bo[bd].to(self.rbd[st][bd].device)
             else:
                rc_bo = self.rc_bo[bd]

             fbo  = torch.where(torch.less(self.rbd[st][bd],rc_bo),0.0,1.0)    # bop should be zero if r>rcut_bo
             # print(bd,'bop_',bop_.shape,'rbd',self.rbd[st][bd].shape)
             self.penalty_bop[bd]  =  self.penalty_bop[bd]  + torch.sum(bop_*fbo)                              #####  

             if bd in self.bo_clip:
                for pbo in self.bo_clip[bd]:
                    r,dil,diu,djl,dju,bo_l,bo_u = pbo
                    dbi = self.Dbi[st][bd] 
                    dbj = self.Dbj[st][bd] 
                    fe  = torch.where(torch.logical_and(torch.less_equal(self.rbd[st][bd],r),
                                        torch.logical_and(torch.logical_and(torch.greater_equal(dbi,dil),
                                                        torch.greater_equal(dbj,djl)), 
                                                        torch.logical_and(torch.less_equal(dbi,diu),
                                                        torch.less_equal(dbj,dju))  ) ),
                                       1.0,0.0)   ##### r< r_e that bo > bore_
                    self.penalty_bo[bd] += torch.sum(torch.relu((bo_l-bo0_)*fe)) 
                                                                                    #     self.bo0[bd]
                    fe   = torch.where(torch.logical_and(torch.greater_equal(self.rbd[st][bd],r),
                                        torch.logical_and(torch.logical_and(torch.greater_equal(dbi,dil),
                                                   torch.greater_equal(dbj,djl)), 
                                                       torch.logical_and(torch.less_equal(dbi,diu),
                                                            torch.less_equal(dbj,dju))  ) ),
                                                1.0,0.0)  ##### r> r_e that bo < bore_
                    self.penalty_bo[bd] += torch.sum(torch.relu((bo0_-bo_u)*fe))
             fao  = torch.where(torch.greater(self.rbd[st][bd],self.rcuta[bd]),1.0,0.0) ##### r> rcuta that bo = 0.0
             self.penalty_bo_rcut[bd] = self.penalty_bo_rcut[bd] + torch.sum(bo0_*fao)

             fesi = torch.where(torch.less_equal(bo0_,self.botol),1.0,0.0)              ##### bo <= 0.0 that e = 0.0
             self.penalty_be_cut[bd]  = self.penalty_be_cut[bd]  + torch.sum(torch.relu(self.esi[st][bd]*fesi))
             
          if self.lambda_ang>0.000001:
             self.penalty_ang[st] = torch.sum(self.thet2[st]*self.fijk[st])
          
          penalty  = penalty + self.penalty_be_cut[bd]*self.lambda_bd
          penalty  = penalty + self.penalty_bop[bd]*self.lambda_bd      
          penalty  = penalty + self.penalty_bo_rcut[bd]*self.lambda_bd
          penalty  = penalty + self.penalty_bo[bd]*self.lambda_bd

      return penalty

  def get_penalty_parameter(self):
      ''' parameter-only penalty: BO cutoff terms + NN weight L2.

      These terms do not depend on the structure, so get_loss() evaluates this
      once per epoch (scaled by nstrc) instead of rebuilding the same graph for
      every batch. Kept separate from get_penalty(st) for that reason.
      '''
      penalty   = torch.tensor(0.0,device=self.device['others'])
      penalty_w = torch.tensor(0.0,device=self.device['others'])
      penalty_b = torch.tensor(0.0,device=self.device['others'])
      self.penalty_rcut = {}
      w_n = ['wi','wo']
      b_n = ['bi','bo']

      for bd in self.bonds:
          rr    = self.log_/self.p['bo1_'+bd]
          rc_bo = self.p['rosi_'+bd]*torch.pow(rr,1.0/self.p['bo2_'+bd])
          if self.fixrcbo:
             rcut_si = torch.square(rc_bo-self.rcut[bd])
          else:
             rcut_si = torch.relu(rc_bo-self.rcut[bd])

          rc_bopi = self.p['ropi_'+bd]*torch.pow(self.log_/self.p['bo3_'+bd],1.0/self.p['bo4_'+bd])
          rcut_pi = torch.relu(rc_bopi-self.rcut[bd])

          rc_bopp = self.p['ropp_'+bd]*torch.pow(self.log_/self.p['bo5_'+bd],1.0/self.p['bo6_'+bd])
          rcut_pp = torch.relu(rc_bopp-self.rcut[bd])

          self.penalty_rcut[bd] = rcut_si + rcut_pi + rcut_pp
          penalty = penalty + self.penalty_rcut[bd]*self.lambda_bd

          if self.lambda_reg>0.000001:              # L2 of the energy network
             for k_ in w_n:
                 penalty_w = penalty_w + torch.sum(torch.square(self.m['fe'+k_+'_'+bd]))
             for k_ in b_n:
                 penalty_b = penalty_b + torch.sum(torch.square(self.m['fe'+k_+'_'+bd]))
             for l in range(self.be_layer[1]):
                 penalty_w = penalty_w + torch.sum(torch.square(self.m['few_'+bd][l]))
                 penalty_b = penalty_b + torch.sum(torch.square(self.m['feb_'+bd][l]))

      if self.lambda_reg>0.000001:                 # L2 of the message network
         for t in range(self.messages):
             for sp in self.spec:
                 for k_ in w_n:
                     penalty_w = penalty_w + torch.sum(torch.square(self.m['fm'+k_+'_'+sp]))
                 for k_ in b_n:
                     penalty_b = penalty_b + torch.sum(torch.square(self.m['fm'+k_+'_'+sp]))
                 for l in range(self.mf_layer[1]):
                     penalty_w = penalty_w + torch.sum(torch.square(self.m['fmw_'+sp][l]))
                     penalty_b = penalty_b + torch.sum(torch.square(self.m['fmb_'+sp][l]))
         self.penalty_w = penalty_w
         self.penalty_b = penalty_b
         penalty = penalty + self.lambda_reg*penalty_w
         penalty = penalty + self.lambda_reg*penalty_b
      return penalty

  def read_ffield(self,libfile):
      if libfile.endswith('.json'):
         lf                   = open(libfile,'r')
         j                    = js.load(lf)
         self.p_              = j['p']
         self.m_              = j['m']
         self.MolEnergy_      = j['MolEnergy']
         self.messages        = j['messages']
         self.BOFunction      = j['BOFunction']
         self.EnergyFunction_ =  j['EnergyFunction']
         self.MessageFunction_= j['MessageFunction']
         self.VdwFunction     = j['VdwFunction']
         self.mf_layer_       = j['mf_layer']
         self.be_layer_       = j['be_layer']
         rcut                 = j['rcut']
         rcuta                = j['rcutBond']
         re                   = j['rEquilibrium']
         lf.close()
         self.init_bonds()
         self.emol = 0.0
      else:
         (self.p_,zpe_,self.spec,self.bonds,self.offd,self.angs,
          self.torp,self.hbs) = read_ffield(libfile=libfile,zpe=False)
         self.m_        = None
         self.mf_layer_ = None
         self.be_layer_ = None
         self.emol      = 0.0
         rcut           = None
         rcuta          = None
         re             = None
         # self.vdwnn     = False
         self.EnergyFunction_ = 0
         self.MessageFunction_= 0
         self.VdwFunction     = 0
         self.p_['acut']   = 0.0001
         self.p_['hbtol']  = 0.0001
      if self.mf_layer is None:
         self.mf_layer = self.mf_layer_
      if self.be_layer is None:
         self.be_layer = self.be_layer_
      if self.m_ is None:
         self.nn=False
      # for sp in self.atom_name:
      #     if sp not in self.spec:
      #        self.spec.append(sp)
      return self.m_,rcut,rcuta,re
  
  def set_memory(self):
      self.r,self.vr,self.rbd      = {},{},{}
      self.frc,self.rc_bo          = {},{}
      self.cell_shifts             = None   # lazy cache for 27 cell-shift vectors (per structure)
      self._m_device               = self.device['diff']  # device the NN params were created on
      self._param_penalty_applied  = False   # parameter-only penalty pending for this epoch
      self._param_penalty_value    = 0.0     # detached value, for per-batch logging
      self.E                       = {}
      self.force                   = {}
      self.esi,self.ebd,self.ebond = {},{},{}
      self.bop,self.bop_si,self.bop_pi,self.bop_pp = {},{},{},{}
      self.bo,self.bo0,self.bosi,self.bopi,self.bopp = {},{},{},{},{}

      self.Pbo,self.Nlp = {},{}

      self.Deltap,self.Delta = {},{}
      # OPT: D_si/D_pi/D_pp removed (dead code)
      self.D,self.H,self.Hsi,self.Hpi,self.Hpp = {},{},{},{},{}

      self.Dbi   = {}
      self.Dbj   = {}
      for st in self.strcs:
          self.Dbi[st]   = {}
          self.Dbj[st]   = {}

      self.Delta_pi,self.delta_pi = {},{}
      self.SO,self.Delta_ang   = {},{}
      self.fbot,self.fhb = {},{}

      self.Elone,self.Eover,self.Eunder = {},{},{}
      self.elone,self.eover,self.eunder = {},{},{}
      self.eatomic,self.zpe             = {},{}

      self.Eang,self.Epen,self.Etcon    = {},{},{}
      self.eang,self.epen,self.etcon    = {},{},{}

      self.etor,self.Etor               = {},{}
      self.efcon,self.Efcon             = {},{}

      self.evdw,self.Evdw               = {},{}
      self.ecoul,self.Ecoul             = {},{}
      self.ehb,self.Ehb                 = {},{}

      self.vdw_trip = {}
      self.hb_trip  = {}
      if SPARSE_VDW:
         self.build_vdw_triplets()
      if SPARSE_HB:
         self.build_hb_triplets()

  def run(self,step=1000):
      optimizer = torch.optim.Adam(self.parameters(), lr=0.0001 )
      for i in range(step):
          self.forward()
          loss = self.get_loss()
          optimizer.zero_grad()
        
          if i%10==0:
             print( "{:8d} loss: {:10.5f}   energy: {:10.5f}   force: {:10.5f}".format(i,
                    loss.item(),self.loss_e.item(),self.loss_f.item()))
          if i%1000==0:
             self.save_ffield('ffield_{:d}.json'.format(i))
          
          loss.backward(retain_graph=True)
          optimizer.step()
          
      self.save_ffield('ffield.json')

  def save_ffield(self,ffield='ffield.json'):
      # print('save parameter file ...')
      for key in self.estruc:
          k = key.split('-')[0]
          self.MolEnergy_[k] = self.estruc[k].item()

      for k in self.p:
          key   = k.split('_')[0]
          unit  = self.unit if key in self.punit else 1.0
          value = float(self.p[k].item()/unit)
          # print(k,' = ',value)
          if key in ['V1','V2','V3','tor1','cot1']:
             k_ = k.split('_')[1]
             if k_ not in self.torp:
                self.p_.pop(k,None)
                continue
              
          if key in self.p_offd:
             b = k.split('_')[1]
             s = b.split('-')
             if s[0]==s[1]:
                self.p_[key+'_'+s[0]] = value
             self.p_[k] = value
          else:
             self.p_[k] = value
        # if k in self.ea_var:
        #    self.p_[k] = self.ea_var[k]
        # else:

      loss  = self.loss_e.item() + self.loss_f.item()
      score = loss if loss is None else -loss
         
      if ffield.endswith('.json'):
         for key in self.m:
             k_ = key.split('_')
             k  = k_[0]
             if len(k_)>1:
                if k[0]=='f' and (k[-1]=='w' or k[-1]=='b'):
                    for i,m in enumerate(self.m[key]):
                        # if isinstance(M, np.ndarray):
                        if self.device['diff'].type == 'cpu':
                           self.m_[key][i] = m.detach().numpy().tolist()
                        else:
                           self.m_[key][i] = m.cpu().detach().numpy().tolist()
                else:
                    if self.device['diff'].type == 'cpu':
                       self.m_[key] = self.m[key].detach().numpy().tolist()  # covert ndarray to list
                    else:
                       self.m_[key] = self.m[key].cpu().detach().numpy().tolist()
         # print(' * save parameters to file ...')
         fj = open(ffield,'w')
         j = {'p':self.p_,'m':self.m_,
              'score':score,
              'BOFunction':self.BOFunction,
              'EnergyFunction':self.EnergyFunction,
              'MessageFunction':self.MessageFunction, 
              'VdwFunction':self.VdwFunction,
              'messages':self.messages,
              'bo_layer':None,
              'mf_layer':self.mf_layer,
              'be_layer':self.be_layer,
              'vdw_layer':None,
              'rcut':self.rcut,
              'rcutBond':self.rcuta,
              'rEquilibrium':self.re,
              'MolEnergy':self.MolEnergy_}
         js.dump(j,fj,sort_keys=True,indent=2)
         fj.close()
      else:
         raise RuntimeError('Error: other format is not supported yet!')
  def close(self):
      self.set_memory()
      self.data = None
