import numpy as np
import torch as pt
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import cProfile

#Features: Flattened instead of list of tensors (more suited to GPU), contiguous (faster) and minimises indexing (slow)

print(pt.cuda.is_available())
print(pt.cuda.get_device_name(device=0))

mG = 0.1
r_0 = 0.05

N = 2000
T_Steps = 1000
dt = 0.05

Side_Len = 150
Buffer_Len = 0.05 * Side_Len

Pos = pt.zeros((T_Steps + 1, 2, N)).to("cuda:0")
Vel = pt.zeros((T_Steps + 1, 2, N)).to("cuda:0")
Current_Acc = pt.zeros((2, N)).to("cuda:0")

Upper_Triangle_Indexes = pt.triu_indices(N, N, offset=1).to("cuda:0")
Lower_Triangle_Indexes = (Upper_Triangle_Indexes[1], Upper_Triangle_Indexes[0])

Pos_0 = Side_Len * pt.rand(2, N).to("cuda:0")
Pos[0] = Pos_0


def Velocity_Verlet(Current_Pos, Current_Vel, Current_Acc):
    Predicted_Pos = Current_Pos + Current_Vel * dt + 0.5 * Current_Acc * dt ** 2
    Predicted_Acc = Calc_acc(Predicted_Pos)
    Predicted_Vel = Current_Vel + 0.5 * dt * (Current_Acc + Predicted_Acc)
    return Predicted_Pos, Predicted_Vel, Predicted_Acc

def Step(i):
    global Current_Acc
    Pos[i + 1], Vel[i + 1], Current_Acc = Velocity_Verlet(Pos[i], Vel[i], Current_Acc)
    

def Loop():
    global Current_Acc
    for i in range(T_Steps): #to prevent overflow
        if(i == 0):
            Current_Acc = Calc_acc(Pos[i])
        Step(i)



def Calc_acc(Current_Pos):
    dist_Total = Current_Pos.reshape(2, N, 1) - Current_Pos.reshape(2, 1, N)
    dist = dist_Total[:,Upper_Triangle_Indexes[0], Upper_Triangle_Indexes[1]]
    r_2 = dist[0] ** 2 + dist[1] ** 2
    norm_dist = dist / pt.sqrt(r_2)
    
    acc = norm_dist * mG / (r_2) #since all masses are equal the m^2 becomes m
    #add heaviside function:
    r_to_close = r_2 < r_0
    acc[:,r_to_close] = 0
    
    acc_tot = pt.zeros((2, N, N), device="cuda:0")
    acc_tot[:,Upper_Triangle_Indexes[0], Upper_Triangle_Indexes[1]] = acc
    acc_tot = acc_tot - pt.transpose(acc_tot, 1, 2) #this is somehow way faster then directly writing only the bottom triangle
    
    acc_summed = pt.sum(acc_tot, axis = 1)
    
    return acc_summed