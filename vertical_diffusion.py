## vertical_diffusion.py
# This function computes vertical 1D diffusion of pore pressure due to ice-sheet unloading for a
# for a fixed pressure boundary condition at the top of the domain and a zero-flux boundary condition at the bottom.

import numpy as np
from scipy.sparse.linalg import inv

def vertical_diffusion(ny,dy,dt,nt,p_top,gamma,c,sigma_i,k,mu):

    # Set up inverse matrix
    A = np.zeros((ny, ny))

    for j in range(ny):
        if j==ny-1: # Fixed pore pressure boundary condition at the top
            A[j,j] = 1 
        elif j==0: # Zero-flux boundary condition at the bottom
            A[j,j+1] = -2/dy**2
            A[j,j] = 2/dy**2+1/(c*dt)
        else:
            A[j,j+1] = -1/dy**2
            A[j,j-1] = -1/dy**2
            A[j,j] = 2/dy**2+1/(c*dt)

    p = np.zeros(ny)
    q = np.zeros(nt-1)
    p_all = np.zeros((ny,nt-1))      

    # Main time loop
    for n in range(nt-1):
        b = np.zeros(ny)

        for j in range(ny):
            if j == ny - 1:
                b[j] = p_top[n+1] # Fixed pressure boundary condition at the top
            else:
                b[j] = 1/(c*dt)*p[j]-(gamma/c)*(sigma_i[n+1]-sigma_i[n])/dt

        p = np.linalg.solve(A, b)
        
        p_all[:,n] = p

        q[n] = -(k/mu)*(p[ny-1]-p[ny-2])/dy # Compute discharge 

    return p_all, q

