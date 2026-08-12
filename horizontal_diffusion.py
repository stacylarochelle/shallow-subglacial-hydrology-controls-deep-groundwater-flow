## horizontal_diffusion.py
# This function computes horizontal 1D diffusion of pore pressure due to ice-sheet unloading for a
# zero-flux boundary condition on the left and a fixed p = 0 boundary condition on the right.

import numpy as np
from scipy.sparse.linalg import inv


def horizontal_diffusion(nx,dx,dt,nt,sigma_ice,k,mu,nu,B,K,alpha):

    # Set up inverse matrix
    A = np.zeros((nx, nx))

    p = np.zeros(nx)
    q = np.zeros((nx,nt-1))    
    p_all = np.zeros((nx,nt-1))      

    factor = (k/mu)*(K/alpha)

    for j in range(nx):
        if j==nx-1: # Fixed pore pressure boundary condition on the right
            A[j,j] = 1 
        elif j==0: # Zero-flux boundary condition on the left (for symmetry)
            A[j,j+1] = -2*factor/dx**2
            A[j,j] = 2*factor/dx**2+(1/B)/dt-2*alpha*(1-2*nu)/(3*(1-nu))/dt
        else:
            A[j,j+1] = -factor/dx**2
            A[j,j-1] = -factor/dx**2
            A[j,j] = 2*factor/dx**2+(1/B)/dt-2*alpha*(1-2*nu)/(3*(1-nu))/dt

    # Main time loop
    for n in range(nt-1):
        b = np.zeros(nx)
        for j in range(nx):
            if j == nx - 1: 
                b[j] = 0 # Zero pressure boundary condition on the right
            else:
                b[j] = ((1/B-2*alpha*(1-2*nu)/(3*(1-nu)))/dt)*p[j]-((1+nu)/(1-nu))*(sigma_ice[n+1,j]-sigma_ice[n,j])/(3*dt)
        
        p = np.linalg.solve(A,b) # Solve for pore pressure
        
        p_all[:,n] = p

        for j in range(nx-1):
            q[j,n] = -(k/mu)*(p[j+1]-p[j-1])/(2*dx) # Compute horizontal discharge 

    return p_all, q

