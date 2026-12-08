from numba import cuda, float32, float64
import numpy as np
import math


N = 100
mG = float32(1)
r_0 = float32(0.001)
dt = 0.1
T_steps = 100


N_Tile_Width = 32    #side length of tile, currently 1 warp
N_Block_Height = 2 ** 3   #must be multiple of 2, bigger then 4 (better for occupancy anyways)
N_Tile_Height = int(N_Tile_Width * N_Block_Height * 0.5)
threadsperblock = (N_Tile_Width, N_Block_Height)
blockspergrid = int(math.ceil(N / threadsperblock[0]))

Pos_0 = np.float32(np.random.rand(2, N))
Vel_0 = np.float32(np.random.rand(2, N))

Pos = np.float32(np.random.rand(T_steps + 1, 2, N))
Vel = np.float32(np.random.rand(T_steps + 1, 2, N))
Pos[0] = Pos_0
Vel[0] = Vel_0

Pos_GPU = cuda.to_device(Pos)
Vel_GPU = cuda.to_device(Vel)




@cuda.jit(fastmath=True)
def Step(pos, vel, pos_new, vel_new): #combines both leapfrog and calc_acc, since the acceleration is in shared memory already
    tPos = cuda.shared.array(shape=(2, N_Tile_Height), dtype=float32) #position of target particles
    sAcc = cuda.shared.array(shape=(2, N_Block_Height, N_Tile_Width), dtype=float32)
    
    tx = cuda.threadIdx.x #x-coordinate within block, these neighbours share a warp (are next to eachother)
    ty = cuda.threadIdx.y #y-coordinate within block
    
    x, y = cuda.grid(2) #global x and y coordinates, remember first index is neighbouring threads
    
    acc_x = float32(0.0)
    acc_y = float32(0.0)
    # Preload data into shared memory
    particle_x = float32(0.0)
    particle_y = float32(0.0)
    if(x < N):
        particle_x = pos[0, x] #coalessed memory access
        particle_y = pos[1, x] #coalessed memory access
    for i in range(int(math.ceil(N / N_Tile_Height))):
        if(ty % 2 == 0):
            if(tx + int(ty/2) * N_Tile_Width + i * N_Tile_Height < N):
                tPos[0, tx + int(ty/2) * N_Tile_Width] = pos[0, tx + int(ty/2) * N_Tile_Width + i * N_Tile_Height] #coalessed memory access        
        else:
            if(tx + int((ty - 1)/2) * N_Tile_Width + i * N_Tile_Height < N):
                tPos[1, tx + int((ty - 1)/2) * N_Tile_Width] = pos[1, tx + int((ty - 1)/2) * N_Tile_Width + i * N_Tile_Height] #coalessed memory access        
        
        # Wait until all threads finish preloading
        cuda.syncthreads()
        
        for j in range(int(0.5 * N_Tile_Width)):
            #Calculate the acceleration between particles:
            dist_x = tPos[0, ty + j * N_Block_Height] - particle_x #important end - beginning, so this will be the acceleration on particle x
            dist_y = tPos[1, ty + j * N_Block_Height] - particle_y
    
            r_2 = dist_x ** 2 + dist_y ** 2

            if(r_2 >= r_0 and ty + j * N_Block_Height + i * N_Tile_Height < N):
                f = mG / (r_2 * math.sqrt(r_2))
                
                acc_x += dist_x * f
                acc_y += dist_y * f
        # Wait until all threads finished calculating this tile
        cuda.syncthreads()
        
    sAcc[0, ty, tx] = acc_x
    sAcc[1, ty, tx] = acc_y
    cuda.syncthreads() #prevents race-condition
    
    
    #now reduce the partial sums
    v_next = float32(0.0)
    Pos_next = float32(0.0)
    if(ty < 2 and x < N):
        acc_tot = float32(0.0)
        for i in range(N_Block_Height):
            acc_tot += sAcc[ty, i, tx]
    
        #Leapfrog:
        v_next = vel[ty, x] + acc_tot * dt
        
        if(ty == 0):
            Pos_next = particle_x + v_next * dt
        else:
            Pos_next = particle_y + v_next * dt
        
    cuda.syncthreads()
    #write to shared memory, co-opting sAcc
    if(ty < 2 and x < N):
        sAcc[0, ty, tx] = v_next
        sAcc[0, ty + 2, tx] = Pos_next
    
    cuda.syncthreads() #prevents race-condition
    #return final values, does not make a big difference but nice idea of parallising final write
    if(ty < 2 and x < N):
        vel[ty, x] = sAcc[0, ty, tx]
    elif(ty < 4 and x < N):
        pos[ty - 2, x] = sAcc[0, ty, tx]
        
        
def Loop():
    Kernel = Step[blockspergrid, threadsperblock]
    for i in range(T_steps):
        Kernel(Pos_GPU[i], Vel_GPU[i], Pos_GPU[i + 1], Vel_GPU[i + 1])
    
    
Loop()