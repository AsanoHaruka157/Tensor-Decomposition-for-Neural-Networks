#!/usr/bin/env python
# coding: utf-8

# ## Problem Definition
# 
# We consider the following boundary value problem:
# 
# $$
# \begin{cases}
# -\Delta u = \frac{\pi^2}{4} F(x) & \text{in } \Omega \\
# u = F(x) & \text{on } \partial\Omega
# \end{cases}
# $$
# 
# where the source term is given by:
# $$
# F(x) = \sum_{i=1}^d \sin\left(\frac{\pi x_i}{2}\right)
# $$
# 
# It is obvious that exact eigenfunction is F(x), with eigenvalue $\frac{\pi^2}{4}$

import torch
import torch.nn as nn
import torch.optim as optim
import time
from quadrature import *
from integration import *
from tnn import *
from torch.profiler import profile, record_function, ProfilerActivity
import os
import random

pi = 3.14159265358979323846

import sys
log_file = open('standard.log', 'a', buffering=0)
sys.stdout = log_file
sys.stderr = log_file

# ********** choose data type and device **********
dtype = torch.double    #This is extradinary crucial
check_devices()
device = torch.device('cpu')

pid = os.getpid()
print(f'pid: {pid}')

# computation domain: [a,b]^dim
a = 0
b = 1
dim = 6
name = f'standard_{pid}'
quad = 16   # number of quad points

# ********** Define file paths **********
model_dir = 'model'
log_dir = 'log'
os.makedirs(model_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

model_b_path = os.path.join(model_dir, f'{name}_model_b.pkl')
alpha_b_path = os.path.join(model_dir, f'{name}_alpha_b.pkl')
model_0_path = os.path.join(model_dir, f'{name}_model_0.pkl')
ADAM_EPOCHS = 5000
LBFGS_EPOCHS = 1000
ADAM_PATIENCE = 2000
LBFGS_PATIENCE = 400
ADAM_MIN_DELTA = 1e-3
LBFGS_MIN_DELTA = 1e-4

# ===== Early-stopping on small consecutive improvements =====
IMPROVE_THRESHOLD = 1e-4
IMPROVE_PATIENCE = 100  # stop when improvement < threshold for more than this many consecutive epochs

# ===== Global learning rates =====
ADAM_LR = 3e-3
LBFGS_LR = 1e-2

n = 10  # number of partitions for [a,b]

# ********** training parameters **********
ADAM_PRINT_EPOCH = 1000
LBFGS_PRINT_EPOCH = 100
PROFILER_WAIT = 50
PROFILER_WARMUP = 25
PROFILER_ACTIVE = 25

x, w = composite_quadrature_1d(quad, a, b, n, device=device, dtype=dtype) # quad ponits and quad weights.
N = len(x)

F = torch.ones((dim,dim,N),dtype=dtype,device=device)
for i in range(dim):
    F[i,i,:] = torch.sin(pi/2*x)
alpha_F = torch.ones(dim,dtype=dtype,device=device)

# gradient of exact eigenfunction
grad_F = torch.zeros((dim,dim,N),device=device,dtype=dtype)
for i in range(dim):
    grad_F[i,i,:] = pi/2*torch.cos(pi/2*x)

# value of F(x) on \partial\Omega
F_bd0 = torch.ones((dim,dim,N),dtype=dtype,device=device)
for i in range(dim):
    F_bd0[i,i,:] = torch.sin(pi/2*torch.zeros_like(x))


F_bd1 = torch.ones((dim,dim,N),dtype=dtype,device=device)
for i in range(dim):
    F_bd1[i,i,:] = torch.sin(pi/2*torch.ones_like(x))

# define forced boundary condition function.
def bd(x):
    return (x-a)*(b-x)

# define derivative of forced boundary condition function.
def grad_bd(x):
    return -2*x+a+b

def grad_grad_bd(x):
    return -2*torch.ones_like(x)

def print_time_cost(events):
    # key_averages() can be iterated over only once, so we convert it to a list
    events_list = list(events)

    print("\n--- Profiler Analysis ---")
    if not events_list:
        print("No events were recorded by the profiler.")
        print("-------------------------\n")
        return

    # Filter for our custom events and prepare to print them
    custom_events = [e for e in events_list if any(f"## {i}." in e.key for i in range(1, 7))]

    if custom_events:
        print("\nPerformance of Custom Events:")
        # Print a helpful header with both CPU and CUDA times
        header = f"{'Event':<75} | {'Count':<10} | {'CPU avg (ms)':<15} | {'CUDA avg (ms)':<15}"
        print(header)
        print("-" * len(header))
        
        for event in custom_events:
            # event.cpu_time is the average time in microseconds. Convert to milliseconds.
            cpu_avg_ms = event.cpu_time / 1000.0
            # event.cuda_time is the average time in microseconds. Convert to milliseconds.
            cuda_avg_ms = event.device_time / 1000.0 if hasattr(event, 'device_time') and event.device_time is not None else 0.0
            # Truncate long event keys for cleaner output
            event_key_short = (event.key[:72] + '...') if len(event.key) > 75 else event.key
            print(f"{event_key_short:<75} | {event.count:<10} | {cpu_avg_ms:<15.4f} | {cuda_avg_ms:<15.4f}")
    else:
        print("\nNo custom-labeled events (e.g., '## 1.') were found in the profiler results.")
    
    print("-------------------------\n")


# # Create TNN Models on $\partial \Omega$ and in $\Omega$
# here we define $$\Psi_j := \prod_{i=1}^{d}\phi_{i,j}(x_i,\theta_i)$$ as base function, and the solution $\Psi(x)$ is the $L^2$-optimal projection $$\Psi = \sum_{j=1}^{p}c_j \prod_{i=1}^{d}\phi_{i,j}(x_i,\theta_i)$$ onto linear span space of $\Psi_j$:
# $$
# \text{span}\left\{\Psi_j = \prod_{i=1}^d \phi_{i,j}(x_i) \right\}_{j=1}^p
# $$
p_b = 20
p_0 = 20
size_b = [1, 50, 50, 50, p_b]
size_0 = [1, 50, 50, 50, p_0]
# activation = TNN_Sin
# activation_b = TNN_Tanh
# activation_0 = TNN_Tanh

activation_b = TNN_Sin
activation_0 = TNN_Sin

# Random seeds for each round
seeds = [121, 212, 313, 424]

for round in range(3):
    unit_events = []  # collect profiler events per unit
    print('*'*30,f"THIS IS TEST ROUND {round}", "*"*30)
    
    # Set random seed for this round
    torch.manual_seed(seeds[round])
    random.seed(seeds[round])
    
    # 熔断标志
    timeout_occurred = False
    # TNN for bd condition on \partial\Omega
    model_b = TNN(dim,size_b,activation_b,bd=None,grad_bd=None,scaling=True).to(dtype).to(device)
    # print(model_b)
    # TNN for solution in \Omega
    model_0 = TNN(dim,size_0,activation_0,bd=bd,grad_bd=grad_bd,grad_grad_bd=grad_grad_bd,scaling=False).to(dtype).to(device)
    print(next(model_0.parameters()).device)


    # # Loss function for boundary condition 

    # *************** loss function for bd condition ************
    def criterion_b(model_b, w, x):
        alpha = torch.ones(p_b,device=device,dtype=dtype)
        # alpha = model_b.scaling_par()
        phi = model_b(w,x,need_grad=0,normed=False)

        norm = torch.sqrt(torch.sum(w*phi**2,dim=2)).unsqueeze(dim=-1)
        phi = phi / norm    # normalize

        # bd value of each \phi_{i,j}
        phi_bd0 = model_b(w,torch.zeros_like(x),need_grad=0,normed=False)
        # phi_bd0 = model_b(w,-torch.ones_like(x),need_grad=0,normed=False)
        phi_bd0 = phi_bd0 / norm

        phi_bd1 = model_b(w,torch.ones_like(x),need_grad=0,normed=False)
        phi_bd1 = phi_bd1 / norm

        A = Int2TNN_amend_1d(w, w, alpha, phi, alpha, phi, phi_bd0, phi_bd0, if_sum=False)\
            +Int2TNN_amend_1d(w, w, alpha, phi, alpha, phi, phi_bd1, phi_bd1, if_sum=False)
        B = torch.sum(Int2TNN_amend_1d(w, w, alpha_F, F, alpha, phi, F_bd0, phi_bd0, if_sum=False),dim=0)\
            +torch.sum(Int2TNN_amend_1d(w, w, alpha_F, F, alpha, phi, F_bd1, phi_bd1, if_sum=False),dim=0)
        alpha = torch.linalg.solve(A,B).to(device)

        loss_bd = Int2TNN_amend_1d(w, w, alpha, phi, alpha, phi, phi_bd0, phi_bd0)\
                +Int2TNN_amend_1d(w, w, alpha_F, F, alpha_F, F, F_bd0, F_bd0)\
                -2*Int2TNN_amend_1d(w, w, alpha, phi, alpha_F, F, phi_bd0, F_bd0)\
                +Int2TNN_amend_1d(w, w, alpha, phi, alpha, phi, phi_bd1, phi_bd1)\
                +Int2TNN_amend_1d(w, w, alpha_F, F, alpha_F, F, F_bd1, F_bd1)\
                -2*Int2TNN_amend_1d(w, w, alpha, phi, alpha_F, F, phi_bd1, F_bd1)
        
        loss_bd = torch.sqrt(loss_bd)

        return loss_bd, alpha


    import random

    # ===== Adam, Partial Omega =====
    print('=' * 20, 'Adam, Partial Omega', '=' * 20)
    print('Start time:', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()))

    # 熔断机制：记录训练单元开始时间
    unit_start_time = time.time()
    timeout_seconds = 5400  # 1.5小时

    lr = ADAM_LR
    epochs = ADAM_EPOCHS
    loss_curve = []
    best_loss = 114514
    patience = ADAM_PATIENCE  # Stop if improvement < min_delta for 500 epochs
    min_delta = ADAM_MIN_DELTA
    no_improve = 0

    optimizer = optim.Adam(model_b.parameters(), lr=lr)

    start_time = time.time()
    activities = [ProfilerActivity.CPU]
    prof = profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=PROFILER_WAIT,
            warmup=PROFILER_WARMUP,
            active=PROFILER_ACTIVE
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    )
    prof.start()
    i = len(size_b) - 2

    layers = model_b.ms
    for j in range(len(size_b)-1):
        layer = layers[f'TNN_Linear{j}']
        layer.weight.requires_grad = (i == j)

    # Print initial loss
    init_loss, _ = criterion_b(model_b, w, x)
    print(f"Initial loss: {init_loss.item()}")
    # Early stopping trackers (consecutive small improvements)
    prev_loss_value = None
    small_improve_count = 0

    for e in range(epochs):
        # 熔断机制：检查是否超时
        if time.time() - unit_start_time > timeout_seconds:
            print(f"⚠️  训练单元 'Adam, Partial Omega' 超时（1.5小时），跳过此单元")
            timeout_occurred = True
            break
            
        with record_function("## 1. compute_loss"):
            loss, _ = criterion_b(model_b, w, x)
            # CUDA同步已移除
        loss_curve.append(loss.item())

        # Consecutive small-improvement early stop
        if prev_loss_value is not None:
            improvement = prev_loss_value - loss.item()
            if 0 <= improvement < IMPROVE_THRESHOLD:
                small_improve_count += 1
            else:
                small_improve_count = 0
            if small_improve_count > IMPROVE_PATIENCE:
                print(f"Early stopping (Adam, Partial Omega): improvement < {IMPROVE_THRESHOLD} for {small_improve_count} consecutive epochs")
                break
        
        
        # Early stopping logic
        with torch.no_grad():
            if loss.item() <= min_delta:
                break


        optimizer.zero_grad()
        with record_function("## 2. compute_grad"):
            loss.backward()
            # CUDA同步已移除
        with record_function("## 3. param_update"):
            optimizer.step()
            # CUDA同步已移除
        if e%ADAM_PRINT_EPOCH == 0:
            print(f"Epoch {e} | time: {time.time() - start_time}s | Loss: {loss.item()}")    
        prev_loss_value = loss.item()
        prof.step()

    prof.stop()
    try:
        unit_events.append(prof.key_averages())
    except Exception as _e:
        print("Profiler data unavailable for this unit:", _e)

    events = prof.key_averages()

    end_time = time.time()
    print_time_cost(events)
    print(f'Training took: {end_time - start_time}s | Train used {e} epochs | Final Residual={loss.item()}')
    try:
        if not os.path.exists('model'): os.mkdir('model')
        torch.save(model_b, model_b_path)
    except Exception as e:
        print(f"Error saving models: {e} 喵！   _(┐ ◟;ﾟдﾟ)ノ")
    # === Per-round profiler summary ===
    if unit_events:
        for ui, ev in enumerate(unit_events, 1):
            print(f"\n===== Profiler Summary | Round {round} | Unit {ui} =====")
            print_time_cost(ev)
    else:
        print("\n(No profiler events collected for this round.)")


    # 检查是否超时，如果超时则跳过当前round
    if timeout_occurred:
        round -= 1  # 熔断时round-1
        continue

    # ===== LBFGS, Partial Omega =====

    print('='*20,'LBFGS, Partial Omega','='*20)
    print('Start time:', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()))
    
    # 熔断机制：记录训练单元开始时间
    unit_start_time = time.time()
    
    model_b = torch.load(model_b_path, weights_only=False).to(device)
    lr = LBFGS_LR
    epochs = LBFGS_EPOCHS
    best_loss = 114514
    patience = LBFGS_PATIENCE
    no_improve = 0
    min_delta = LBFGS_MIN_DELTA
    optimizer = torch.optim.LBFGS(model_b.parameters(), lr=lr, tolerance_grad=0, tolerance_change=0)
    start_time = time.time()
    loss_curve = []
    activities = [ProfilerActivity.CPU]
    prof = profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=PROFILER_WAIT,
            warmup=PROFILER_WARMUP,
            active=PROFILER_ACTIVE
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    )
    prof.start()
    i = len(size_b) - 2

    layers = model_b.ms
    for j in range(len(size_b)-1):
        layer = layers[f'TNN_Linear{j}']
        layer.weight.requires_grad = (i == j)

    # Print initial loss
    init_loss, _ = criterion_b(model_b, w, x)
    print(f"Initial loss: {init_loss.item()}")
    # Early stopping trackers (consecutive small improvements)
    prev_loss_value = None
    small_improve_count = 0

    for e in range(epochs):
        # 熔断机制：检查是否超时
        if time.time() - unit_start_time > timeout_seconds:
            print(f"⚠️  训练单元 'LBFGS, Partial Omega' 超时（1.5小时），跳过此单元")
            timeout_occurred = True
            break
            
        def closure():
            with record_function("## 1. compute_loss"):
                loss, _ = criterion_b(model_b, w, x)
                # CUDA同步已移除
            optimizer.zero_grad()
            with record_function("## 2. compute_grad"):
                loss.backward()
                # CUDA同步已移除
            return loss
        with record_function("## 3. param_update"):
            loss = optimizer.step(closure)
            # CUDA同步已移除
        
        # Consecutive small-improvement early stop
        if prev_loss_value is not None:
            improvement = prev_loss_value - loss.item()
            if 0 <= improvement < IMPROVE_THRESHOLD:
                small_improve_count += 1
            else:
                small_improve_count = 0
            if small_improve_count > IMPROVE_PATIENCE:
                print(f"Early stopping (LBFGS, Partial Omega): improvement < {IMPROVE_THRESHOLD} for {small_improve_count} consecutive epochs")
                break
        with torch.no_grad():
            if loss.item() <= min_delta:
                break
        if e%LBFGS_PRINT_EPOCH == 0:
            print(f"Epoch {e} | time: {time.time() - start_time}s | Loss: {loss.item()}")    
        prev_loss_value = loss.item()
        prof.step()


    prof.stop()
    try:
        unit_events.append(prof.key_averages())
    except Exception as _e:
        print("Profiler data unavailable for this unit:", _e)

    events = prof.key_averages()

    end_time = time.time()
    print_time_cost(events)
    print(f'Training took: {end_time - start_time}s | Train used {e} epochs | Final Residual={loss.item()}')

    _, alpha_b = criterion_b(model_b, w, x)


    try:
        if not os.path.exists('model'): os.mkdir('model')
        torch.save(model_b, model_b_path)
        torch.save(alpha_b, alpha_b_path)
    except Exception as e:
        print(f"Error saving models: {e} 喵！   _(┐ ◟;ﾟдﾟ)ノ")

    # 检查是否超时，如果超时则跳过当前round
    if timeout_occurred:
        round -= 1  # 熔断时round-1
        continue

    for par in model_b.parameters():
        par.requires_grad = False
    alpha_b.detach()

    # ********** define loss function in \Omega **********

    def criterion_0(model_0, alpha_b, model_b, w, x):
        alpha_0 = torch.ones(p_0,device=device,dtype=dtype)
        phi_0, grad_phi_0, grad_grad_phi_0 = model_0(w,x,need_grad=2)
        phi_b, grad_phi_b, grad_grad_phi_b = model_b(w,x,need_grad=2)

        phi_b_expand = phi_b.expand(dim,-1,-1,-1).clone()
        phi_b_expand[torch.arange(dim),torch.arange(dim),:,:] = grad_grad_phi_b
        Delta_phi_b = phi_b_expand.transpose(0,1).flatten(1,2)
        alpha_Delta_b = alpha_b.repeat(dim)

        A = Int2TNN_amend_1d(w, w, alpha_0, phi_0, alpha_0, phi_0, grad_phi_0, grad_phi_0, if_sum=False)
        B = pi**2/4*torch.sum(Int2TNN(w, alpha_F, F, alpha_0, phi_0, if_sum=False),dim=0)\
            -torch.sum(Int2TNN_amend_1d(w, w, alpha_b, phi_b, alpha_0, phi_0, grad_phi_b, grad_phi_0, if_sum=False),dim=0)
        alpha_0 = torch.linalg.solve(A,B).to(device)


        phi_0_expand = phi_0.expand(dim,-1,-1,-1).clone()
        phi_0_expand[torch.arange(dim),torch.arange(dim),:,:] = grad_grad_phi_0
        Delta_phi_0 = phi_0_expand.transpose(0,1).flatten(1,2)
        alpha_Delta_0 = alpha_0.repeat(dim)

        Delta_phi = torch.cat((Delta_phi_0,Delta_phi_b),dim=1)
        alpha_Delta = torch.cat((alpha_Delta_0,alpha_Delta_b),dim=0).to(device)

        Int_F_F = Int2TNN(w, alpha_F, F, alpha_F, F)

        Int_DeltaPhi_DeltaPhi = Int2TNN(w, alpha_Delta, Delta_phi, alpha_Delta, Delta_phi)

        Int_F_DeltaPhi = Int2TNN(w, alpha_F, F, alpha_Delta, Delta_phi)

        loss = pi**4/16*Int_F_F + Int_DeltaPhi_DeltaPhi + pi**2/2*Int_F_DeltaPhi
        loss = torch.sqrt(loss)

        return loss

    # ********** post_process **********

    def post_process(model_0, alpha_b, model_b, w, x):
        alpha_0 = torch.ones(p_0,device=device,dtype=dtype)
        phi_0, grad_phi_0, grad_grad_phi_0 = model_0(w,x,need_grad=2)
        phi_b, grad_phi_b, grad_grad_phi_b = model_b(w,x,need_grad=2)

        phi_b_expand = phi_b.expand(dim,-1,-1,-1).clone()
        phi_b_expand[torch.arange(dim),torch.arange(dim),:,:] = grad_grad_phi_b
        Delta_phi_b = phi_b_expand.transpose(0,1).flatten(1,2)
        alpha_Delta_b = alpha_b.repeat(dim)

        A = Int2TNN_amend_1d(w, w, alpha_0, phi_0, alpha_0, phi_0, grad_phi_0, grad_phi_0, if_sum=False)
        B = pi**2/4*torch.sum(Int2TNN(w, alpha_F, F, alpha_0, phi_0, if_sum=False),dim=0)\
            -torch.sum(Int2TNN_amend_1d(w, w, alpha_b, phi_b, alpha_0, phi_0, grad_phi_b, grad_phi_0, if_sum=False),dim=0)
        alpha_0 = torch.linalg.solve(A,B)


        alpha = torch.cat((alpha_0,alpha_b),dim=0)
        phi = torch.cat((phi_0,phi_b),dim=1)
        grad_phi = torch.cat((grad_phi_0,grad_phi_b),dim=1)

        inner0_phi_phi = Int2TNN(w, alpha, phi, alpha, phi)
        inner0_F_phi = Int2TNN(w, alpha_F, F, alpha, phi)
        inner0_F_F = Int2TNN(w, alpha_F, F, alpha_F, F)

        error0 = error0_estimate(w, alpha_F, F, alpha, phi, projection=False) / torch.sqrt(Int2TNN(w, alpha_F, F, alpha_F, F)) / (pi**2/4)
        error1 = error1_estimate(w, alpha_F, F, alpha, phi, grad_F, grad_phi, projection=False) / torch.sqrt(Int2TNN(w, alpha_F, F, alpha_F, F)) / (pi**2/4)

        return  error0, error1


    # ********** Adam, Omega **********
    print('='*20,'Adam, Omega','='*20)
    print('Start time:', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()))
    
    # 熔断机制：记录训练单元开始时间
    unit_start_time = time.time()
    
    model_b = torch.load(model_b_path, weights_only=False).to(device)
    alpha_b = torch.load(alpha_b_path, weights_only=False).to(device)
    for par in model_b.parameters():
        par.requires_grad = False

    lr = ADAM_LR
    epochs = ADAM_EPOCHS
    optimizer = optim.Adam(model_0.parameters(), lr=lr)
    min_delta = ADAM_MIN_DELTA
    loss_curve = []
    best_loss = 114514
    patience = ADAM_PATIENCE
    no_improve = 0
    error_curve = []
    start_time = time.time()
    activities = [ProfilerActivity.CPU]
    prof = profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=PROFILER_WAIT,
            warmup=PROFILER_WARMUP,
            active=PROFILER_ACTIVE
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    )
    prof.start()

    # Print initial loss
    init_loss = criterion_0(model_0, alpha_b, model_b, w, x)
    print(f"Initial loss: {init_loss.item()}")
    # Early stopping trackers (consecutive small improvements)
    prev_loss_value = None
    small_improve_count = 0

    for e in range(epochs):
        # 熔断机制：检查是否超时
        if time.time() - unit_start_time > timeout_seconds:
            print(f"⚠️  训练单元 'Adam, Omega' 超时（1.5小时），跳过此单元")
            timeout_occurred = True
            break
            
        with record_function("## 1. compute_loss"):
            loss = criterion_0(model_0, alpha_b, model_b, w, x)
            # CUDA同步已移除
        loss_curve.append(loss.item())
        
        # Consecutive small-improvement early stop
        if prev_loss_value is not None:
            improvement = prev_loss_value - loss.item()
            if 0 <= improvement < IMPROVE_THRESHOLD:
                small_improve_count += 1
            else:
                small_improve_count = 0
            if small_improve_count > IMPROVE_PATIENCE:
                print(f"Early stopping (Adam, Omega): improvement < {IMPROVE_THRESHOLD} for {small_improve_count} consecutive epochs")
                break
        
        with torch.no_grad():
            if loss.item() <= min_delta:
                break


        optimizer.zero_grad()
        with record_function("## 2. compute_grad"):
            loss.backward(retain_graph=True) 
            # CUDA同步已移除
        
        with record_function("## 3. param_update"):
            optimizer.step()
            # CUDA同步已移除
        if e%ADAM_PRINT_EPOCH == 0:
            print(f"Epoch {e} | time: {time.time() - start_time}s | Loss: {loss.item()}")    
        prev_loss_value = loss.item()
        prof.step()
    prof.stop()
    try:
        unit_events.append(prof.key_averages())
    except Exception as _e:
        print("Profiler data unavailable for this unit:", _e)

    events = prof.key_averages()

    print_time_cost(events)
    end_time = time.time()
    error0, error1 = post_process(model_0, alpha_b, model_b, w, x)
    print(f'Training took: {end_time - start_time}s | Train used {e} epochs | Final Residual:{loss.item()} | Final H0 Error:{error0.item()} | Final H1 Error:{error1.item()}')
    try:
        if not os.path.exists('model'): os.mkdir('model')
        torch.save(model_0, model_0_path)
    except Exception as e:
        print(f"Error saving models: {e} 喵！   _(┐ ◟;ﾟдﾟ)ノ") 

    # 检查是否超时，如果超时则跳过当前round
    if timeout_occurred:
        round -= 1  # 熔断时round-1
        continue

    # ===========LBFGS, Omega================
    print('='*20,'LBFGS, Omega','='*20)
    print('Start time:', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()))
    
    # 熔断机制：记录训练单元开始时间
    unit_start_time = time.time()
    
    model_0 = torch.load(model_0_path, weights_only=False).to(device)
    lr = LBFGS_LR
    epochs = LBFGS_EPOCHS
    best_loss = 114514
    patience = LBFGS_PATIENCE
    no_improve = 0
    min_delta = LBFGS_MIN_DELTA
    optimizer = torch.optim.LBFGS(model_0.parameters(), lr=lr, tolerance_grad=0, tolerance_change=0)
    start_time = time.time()
    loss_curve = []
    error_curve = []
    activities = [ProfilerActivity.CPU]
    prof = profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=PROFILER_WAIT,
            warmup=PROFILER_WARMUP,
            active=PROFILER_ACTIVE
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    )
    prof.start()

    # Print initial loss
    init_loss = criterion_0(model_0, alpha_b, model_b, w, x)
    print(f"Initial loss: {init_loss.item()}")
    # Early stopping trackers (consecutive small improvements)
    prev_loss_value = None
    small_improve_count = 0

    for e in range(epochs):
        # 熔断机制：检查是否超时
        if time.time() - unit_start_time > timeout_seconds:
            print(f"⚠️  训练单元 'LBFGS, Omega' 超时（1.5小时），跳过此单元")
            timeout_occurred = True
            break
            
        def closure():
            with record_function("## 1. compute_loss"):
                loss = criterion_0(model_0, alpha_b, model_b, w, x)
                # CUDA同步已移除
            optimizer.zero_grad()
            with record_function("## 2. compute_grad"):
                loss.backward()
                # CUDA同步已移除
            return loss
        with record_function("## 3. param_update"):
            loss = optimizer.step(closure)
            # CUDA同步已移除
        
        # Consecutive small-improvement early stop
        if prev_loss_value is not None:
            improvement = prev_loss_value - loss.item()
            if 0 <= improvement < IMPROVE_THRESHOLD:
                small_improve_count += 1
            else:
                small_improve_count = 0
            if small_improve_count > IMPROVE_PATIENCE:
                print(f"Early stopping (LBFGS, Omega): improvement < {IMPROVE_THRESHOLD} for {small_improve_count} consecutive epochs")
                break
        with torch.no_grad():
            if loss.item() <= min_delta:
                break
        if e%LBFGS_PRINT_EPOCH == 0:
            print(f"Epoch {e} | time: {time.time() - start_time}s | Loss: {loss.item()}")    
        prev_loss_value = loss.item()
        prof.step()


    prof.stop()
    try:
        unit_events.append(prof.key_averages())
    except Exception as _e:
        print("Profiler data unavailable for this unit:", _e)

    events = prof.key_averages()

    print_time_cost(events)
    end_time = time.time()
    error0, error1 = post_process(model_0, alpha_b, model_b, w, x)
    print(f'Training took: {end_time - start_time}s | Train used {e} epochs | Final Residual:{loss.item()} | Final H0 Error:{error0.item()} | Final H1 Error:{error1.item()}')


    try:
        if not os.path.exists('model'): os.mkdir('model')
        torch.save(model_0, model_0_path)
    except Exception as e:
        print(f"Error saving models: {e} 喵！   _(┐ ◟;ﾟдﾟ)ノ") 

    # 检查是否超时，如果超时则跳过当前round
    if timeout_occurred:
        round -= 1  # 熔断时round-1
        continue


