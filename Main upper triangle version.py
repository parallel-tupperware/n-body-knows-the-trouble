import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import math

mG = 0.1
r_0 = 0.05

N = 800
T_Steps = 1000
dt = 0.05

Side_Len = 150
Buffer_Len = 0.05 * Side_Len

Pos = np.zeros((2, N, T_Steps + 1))
Vel = np.zeros((2, N, T_Steps + 1))
Current_Acc = np.zeros((2,N))


#in order to be compatible with njit and not suffer huge performance hits
#we need to be able to use numba typed lists, making those takes a while
#so we predefine them here
r_glob = []
for i in range(N - 1):
    r_glob.append(np.zeros(N - 1 - i))
norm_vec_glob = []
for i in range(N - 1):
    norm_vec_glob.append(np.zeros((2, N - 1 - i)))
partial_acc_glob = []
for i in range(N - 1):
    partial_acc_glob.append(np.zeros((2, N - 1 - i)))


Pos_0 = Side_Len * np.random.rand(2, N)
Pos[:,:,0] = Pos_0

fig, ax = plt.subplots()
ax.set_xlim(-Buffer_Len, Side_Len + Buffer_Len) #set here the view limits of the x-axis
ax.set_ylim(-Buffer_Len, Side_Len + Buffer_Len) #same only for y-axis


def Velocity_Verlet(Current_Pos, Current_Vel, Current_Acc):
    Predicted_Pos = Current_Pos + Current_Vel * dt + 0.5 * Current_Acc * dt ** 2
    Predicted_Acc = Calc_acc(Predicted_Pos)
    Predicted_Vel = Current_Vel + 0.5 * dt * (Current_Acc + Predicted_Acc)
    return Predicted_Pos, Predicted_Vel, Predicted_Acc

def Step(i):
    global Current_Acc
    Pos[:,:,i + 1], Vel[:,:,i + 1], Current_Acc = Velocity_Verlet(Pos[:,:,i], Vel[:,:,i], Current_Acc)
    

def Loop():
    global Current_Acc
    for i in range(T_Steps): #to prevent overflow
        if(i == 0):
            Current_Acc = Calc_acc(Pos[:,:,i])
        Step(i)




def Reconstruct(Triangle):
    Partial = np.zeros((2, N, N))
    
    for i in range(N - 1):
        Partial[:, i, (i + 1):] = Triangle[i]
    
    for i in range(N - 1):
        Partial[:, N - 1 - i, :(N - 1 - i)] = -1 * Partial[:, :(N - 1 - i), N - 1 - i]
    
    return Partial   

def Calc_acc(Current_Pos):
    dist = Current_Pos.reshape(2, N, 1) - Current_Pos.reshape(2, 1, N)
    for i in range(N - 1):
        r_glob[i] = np.sqrt(dist[0, i, (i + 1):] ** 2 + dist[1, i, (i + 1):] ** 2)
        norm_vec_glob[i] = dist[:, i, (i + 1):] / r_glob[i]

        partial_acc_glob[i] = norm_vec_glob[i] * mG / (r_glob[i] ** 2) #since all masses are equal the m^2 becomes m
        #add heaviside function:
        r_to_close = r_glob[i] < r_0
        partial_acc_glob[i][:,r_to_close] = 0
        
    acc_tot = Reconstruct(partial_acc_glob)
    acc_summed = np.sum(acc_tot, axis=1)
    return acc_summed